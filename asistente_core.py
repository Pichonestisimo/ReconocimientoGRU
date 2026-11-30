import os
import io
import time
import ctypes
import shutil
import smtplib
import imaplib
import email
import threading
from email.message import EmailMessage
from email.header import decode_header
import torch
import torch.nn as nn
import torchaudio
import sounddevice as sd
import soundfile as sf
import speech_recognition as sr
import pyttsx3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# UTILIDADES DE SISTEMA Y ESCRITORIO WINDOWS
# ============================================================

def obtener_indice_microfono():
    try:
        default_in = sd.default.device[0]
        if default_in is not None and default_in >= 0:
            return default_in
    except Exception:
        pass
    for idx, dev in enumerate(sd.query_devices()):
        if dev['max_input_channels'] > 0:
            return idx
    raise RuntimeError("No se encontró ningún micrófono activo.")


def obtener_rutas_escritorio():
    home = os.path.expanduser("~")
    rutas = []
    posibles_usuario = [
        os.path.join(home, "OneDrive", "Escritorio"),
        os.path.join(home, "OneDrive", "Desktop"),
        os.path.join(home, "Desktop"),
        os.path.join(home, "Escritorio"),
    ]
    for ruta in posibles_usuario:
        if os.path.isdir(ruta):
            rutas.append(ruta)
            break

    escritorio_publico = os.path.join(os.environ.get("PUBLIC", r"C:\Users\Public"), "Desktop")
    if os.path.isdir(escritorio_publico) and escritorio_publico not in rutas:
        rutas.append(escritorio_publico)

    return rutas


def reorganizar_iconos_izquierda():
    try:
        SHCNE_ASSOCCHANGED = 0x08000000
        SHCNF_IDLIST = 0x0000
        ctypes.windll.shell32.SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, None, None)
        time.sleep(0.3)

        user32 = ctypes.windll.user32
        progman = user32.FindWindowW("Progman", None)
        defview = user32.FindWindowExW(progman, 0, "SHELLDLL_DefView", None)

        if not defview:
            workerw = 0
            while True:
                workerw = user32.FindWindowExW(0, workerw, "WorkerW", None)
                if not workerw:
                    break
                defview = user32.FindWindowExW(workerw, 0, "SHELLDLL_DefView", None)
                if defview:
                    break

        if defview:
            WM_COMMAND = 0x0111
            user32.SendMessageW(defview, WM_COMMAND, 0x7103, 0)
            time.sleep(0.1)
            user32.SendMessageW(defview, WM_COMMAND, 0x7051, 0)
    except Exception:
        pass


# ============================================================
# MODELO GRU + MOTOR DE VOZ HÍBRIDO CON INTERRUPCIONES
# ============================================================

class GRUCommandClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes,
                 num_layers=2, bidirectional=True, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0
        )
        gru_out_dim = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Linear(gru_out_dim, num_classes)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        idx = (lengths - 1).view(-1, 1, 1).expand(out.size(0), 1, out.size(2))
        last_out = out.gather(1, idx).squeeze(1)
        return self.fc(last_out)


class MotorVozHibrido:
    def __init__(self, model_path='best_gru_asr.pt'):
        self.recognizer = sr.Recognizer()
        self.modelo_cargado = False
        self.cancelar_evento = threading.Event()
        self._tts_engine = None
        
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=DEVICE)
            self.idx2word = checkpoint['idx2word']
            self.model = GRUCommandClassifier(
                input_size=checkpoint['input_size'],
                hidden_size=checkpoint['hidden_size'],
                num_classes=len(self.idx2word),
                num_layers=checkpoint['num_layers'],
                bidirectional=checkpoint['bidirectional'],
            ).to(DEVICE)
            self.model.load_state_dict(checkpoint['model_state'])
            self.model.eval()
            self.modelo_cargado = True

    def cancelar_todo(self):
        """Detiene inmediatamente cualquier grabación, dictado o lectura en curso."""
        self.cancelar_evento.set()
        try:
            sd.stop()
        except Exception:
            pass
        try:
            if self._tts_engine is not None:
                self._tts_engine.stop()
        except Exception:
            pass

    def reiniciar_estado(self):
        """Limpia la bandera de cancelación antes de iniciar una nueva tarea."""
        self.cancelar_evento.clear()

    def _grabar_con_interrupcion(self, duracion, sr_rate=16000, dtype='float32'):
        """Graba audio comprobando cada 100ms si el usuario canceló la acción."""
        mic_idx = obtener_indice_microfono()
        frames = int(duracion * sr_rate)
        audio_np = sd.rec(frames, samplerate=sr_rate, channels=1, dtype=dtype, device=mic_idx)
        
        pasos = int(duracion / 0.1)
        for _ in range(pasos):
            if self.cancelar_evento.is_set():
                sd.stop()
                return None
            time.sleep(0.1)
        sd.wait()
        return None if self.cancelar_evento.is_set() else audio_np

    def hablar(self, texto):
        """Lee texto en voz alta respetando la señal de cancelación."""
        if self.cancelar_evento.is_set():
            return
        try:
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pass
            self._tts_engine = pyttsx3.init()
            self._tts_engine.setProperty('rate', 165)
            self._tts_engine.say(texto)
            self._tts_engine.runAndWait()
            self._tts_engine.stop()
        except Exception as e:
            print(f"[Error TTS]: {e}")
        finally:
            self._tts_engine = None

    def _transcribir_buffer(self, audio_int16, sr_rate=16000):
        if self.cancelar_evento.is_set():
            return ""
        buffer_wav = io.BytesIO()
        sf.write(buffer_wav, audio_int16, sr_rate, format='WAV', subtype='PCM_16')
        buffer_wav.seek(0)
        with sr.AudioFile(buffer_wav) as source:
            audio_sr = self.recognizer.record(source)
        try:
            return self.recognizer.recognize_google(audio_sr, language="es-ES").lower()
        except Exception:
            return ""

    def escuchar_comando_principal(self, duracion=4.5, sr_rate=16000):
        audio_np = self._grabar_con_interrupcion(duracion, sr_rate, dtype='float32')
        if audio_np is None:
            return "cancelado", 0.0

        palabra_gru, conf = "desconocido", 0.0
        if self.modelo_cargado:
            waveform = torch.from_numpy(audio_np.T)
            mfcc_transform = torchaudio.transforms.MFCC(
                sample_rate=sr_rate, n_mfcc=40,
                melkwargs={'n_fft': 400, 'hop_length': 160, 'n_mels': 40}
            )
            mfcc = mfcc_transform(waveform).squeeze(0).transpose(0, 1)
            mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)
            mfcc = mfcc.unsqueeze(0).to(DEVICE)
            lengths = torch.tensor([mfcc.size(1)], dtype=torch.long)

            with torch.no_grad():
                logits = self.model(mfcc, lengths)
                probs = logits.softmax(dim=1).squeeze(0)
            conf_t, pred_idx = probs.max(dim=0)
            palabra_gru = self.idx2word[int(pred_idx)]
            conf = float(conf_t)

        texto = self._transcribir_buffer((audio_np * 32767).astype('int16'), sr_rate)
        if self.cancelar_evento.is_set():
            return "cancelado", 0.0

        for cmd in ["enviar", "leer", "gamer", "trabajo", "normal", "mover"]:
            if cmd in texto:
                return cmd, 0.98

        if conf >= 0.75:
            return palabra_gru, conf

        return (texto if texto else palabra_gru), conf

    def dictar_frase_libre(self, duracion=7.0, sr_rate=16000):
        """Graba sin hablar (silencioso) y transcribe la frase."""
        audio_np = self._grabar_con_interrupcion(duracion, sr_rate, dtype='int16')
        if audio_np is None:
            return ""
        return self._transcribir_buffer(audio_np, sr_rate)

    def dictar_hasta_ya(self, on_progreso=None, max_bloques=15, sr_rate=16000):
        """
        Escucha silenciosamente en bloques de 3 segundos y acumula el texto
        hasta que el usuario diga 'ya' o se cancele la ventana/acción.
        """
        acumulado = []

        for _ in range(max_bloques):
            if self.cancelar_evento.is_set():
                return ""

            audio_np = self._grabar_con_interrupcion(3.0, sr_rate, dtype='int16')
            if audio_np is None or self.cancelar_evento.is_set():
                return ""

            fragmento = self._transcribir_buffer(audio_np, sr_rate).strip()
            if not fragmento:
                continue

            palabras = fragmento.split()
            if "ya" in palabras:
                idx_ya = palabras.index("ya")
                antes_de_ya = " ".join(palabras[:idx_ya]).strip()
                if antes_de_ya:
                    acumulado.append(antes_de_ya)
                if on_progreso and not self.cancelar_evento.is_set():
                    on_progreso(" ".join(acumulado))
                break
            else:
                acumulado.append(fragmento)
                if on_progreso and not self.cancelar_evento.is_set():
                    on_progreso(" ".join(acumulado))

        return " ".join(acumulado).strip()


# ============================================================
# 1. GESTIÓN DE CORREOS ELECTRÓNICOS
# ============================================================

def _decodificar_texto_mime(texto_codificado):
    if not texto_codificado:
        return "Sin información"
    partes = decode_header(texto_codificado)
    resultado = []
    for fragmento, charset in partes:
        if isinstance(fragmento, bytes):
            resultado.append(fragmento.decode(charset or "utf-8", errors="replace"))
        else:
            resultado.append(fragmento)
    return "".join(resultado)


def leer_ultimos_tres_correos(motor: MotorVozHibrido, correo_user: str, app_password: str):
    """ÚNICA función que usa TTS para leer en voz alta los últimos 3 correos."""
    mail = imaplib.IMAP4_SSL("imap.gmail.com")
    mail.login(correo_user, app_password)
    mail.select("inbox")
    _, data = mail.search(None, "ALL")
    ids = data[0].split()

    if motor.cancelar_evento.is_set():
        mail.logout()
        return "Lectura cancelada."

    if not ids:
        motor.hablar("Tu bandeja de entrada está vacía.")
        mail.logout()
        return "Bandeja vacía."

    ultimos_ids = ids[-3:][::-1]
    resumenes_pantalla = []

    motor.hablar(f"Tienes {len(ultimos_ids)} correos recientes. Te los leo:")
    for idx, mail_id in enumerate(ultimos_ids, start=1):
        if motor.cancelar_evento.is_set():
            mail.logout()
            return "Lectura interrumpida."

        _, msg_data = mail.fetch(mail_id, "(RFC822)")
        msg = email.message_from_bytes(msg_data[0][1])

        remitente_raw = _decodificar_texto_mime(msg["from"])
        remitente_limpio = remitente_raw.split("<")[0].strip().strip('"') or remitente_raw
        asunto = _decodificar_texto_mime(msg["subject"])

        frase_voz = f"Correo número {idx}, enviado por {remitente_limpio}. Asunto: {asunto}."
        motor.hablar(frase_voz)
        resumenes_pantalla.append(f"{idx}. {remitente_limpio}: {asunto}")

    mail.logout()
    return " | ".join(resumenes_pantalla)


def enviar_correo_smtp(correo_user: str, app_password: str, destinatario: str, asunto: str, cuerpo: str):
    msg = EmailMessage()
    msg.set_content(cuerpo)
    msg["Subject"] = asunto
    msg["From"] = correo_user
    msg["To"] = destinatario

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(correo_user, app_password)
        smtp.send_message(msg)


# ============================================================
# 2. MOVER ARCHIVOS POR VOZ
# ============================================================

def mover_archivo_por_voz(motor: MotorVozHibrido):
    escritorios = obtener_rutas_escritorio()
    escritorio_principal = escritorios[0]
    frase = motor.dictar_frase_libre(duracion=7.0)
    
    if motor.cancelar_evento.is_set():
        return "Acción cancelada."

    if "mover " in frase and " a " in frase:
        partes = frase.split("mover ", 1)[1].split(" a ", 1)
        nombre_buscado = partes[0].strip()
        destino_nombre = partes[1].strip()

        home = os.path.expanduser("~")
        rutas_conocidas = {
            "documentos": os.path.join(home, "Documents"),
            "descargas": os.path.join(home, "Downloads"),
            "escritorio": escritorio_principal,
            "imagenes": os.path.join(home, "Pictures"),
        }
        ruta_destino = rutas_conocidas.get(destino_nombre, os.path.join(home, destino_nombre))
        os.makedirs(ruta_destino, exist_ok=True)

        for carpeta_esc in escritorios:
            for archivo in os.listdir(carpeta_esc):
                if nombre_buscado in archivo.lower():
                    shutil.move(os.path.join(carpeta_esc, archivo), os.path.join(ruta_destino, archivo))
                    reorganizar_iconos_izquierda()
                    return f"Movido {archivo} a {destino_nombre}."
        return f"No hallé '{nombre_buscado}'."
    return f"Escuché: '{frase}'"


# ============================================================
# 3. MODOS DE ESCRITORIO + ALINEACIÓN A LA IZQUIERDA
# ============================================================

def cambiar_modo_escritorio(modo: str, motor: MotorVozHibrido):
    escritorios = obtener_rutas_escritorio()
    escritorio_principal = escritorios[0]
    boveda_usuario = os.path.join(os.path.expanduser("~"), "ModosEscritorio_Boveda", "usuario")
    boveda_publica = os.path.join(os.path.expanduser("~"), "ModosEscritorio_Boveda", "publico")
    os.makedirs(boveda_usuario, exist_ok=True)
    os.makedirs(boveda_publica, exist_ok=True)

    juegos_y_launchers = [
        "age of empires", "left 4 dead", "counter-strike", "overcooked",
        "medal of honor", "star wars", "battlefront", "league of legends",
        "riot client", "steam", "gameranger", "neoee", "mobile legends",
        "discord", "launcher", "epic", "valorant", "minecraft"
    ]

    for boveda, destino in [(boveda_usuario, escritorio_principal),
                            (boveda_publica, escritorios[-1] if len(escritorios) > 1 else escritorio_principal)]:
        for item in os.listdir(boveda):
            try:
                shutil.move(os.path.join(boveda, item), os.path.join(destino, item))
            except Exception:
                pass

    if modo == "normal":
        reorganizar_iconos_izquierda()
        return "Modo Normal: Escritorio restaurado y alineado."

    ocultados = 0
    for idx, carpeta_esc in enumerate(escritorios):
        boveda_destino = boveda_usuario if idx == 0 else boveda_publica
        
        for item in os.listdir(carpeta_esc):
            if item.lower() == "desktop.ini":
                continue
            ruta_item = os.path.join(carpeta_esc, item)
            nombre_lower = item.lower()
            es_juego = any(juego in nombre_lower for juego in juegos_y_launchers)
            debe_ocultarse = (not es_juego) if modo == "gamer" else es_juego

            if debe_ocultarse:
                try:
                    shutil.move(ruta_item, os.path.join(boveda_destino, item))
                    ocultados += 1
                except Exception:
                    pass

    reorganizar_iconos_izquierda()
    return f"Modo {modo.capitalize()} ({ocultados} ocultos, alineado)"
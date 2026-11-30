import tkinter as tk
import threading
from asistente_core import (
    MotorVozHibrido,
    leer_ultimos_tres_correos,
    mover_archivo_por_voz,
    cambiar_modo_escritorio
)
from ventana_correo import VentanaEnviarCorreo

MI_CORREO = "correo" 
MI_APP_PASSWORD = "contraseña"

class ToolTip:
    def __init__(self, widget, texto):
        self.widget = widget
        self.texto = texto
        self.tip = None
        widget.bind("<Enter>", self.mostrar)
        widget.bind("<Leave>", self.ocultar)

    def mostrar(self, _=None):
        x = self.widget.winfo_rootx() + 10
        y = self.widget.winfo_rooty() + 45
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(
            self.tip, text=self.texto, bg="#11111b", fg="#cdd6f4",
            font=("Segoe UI", 8), padx=6, pady=2, relief="solid", borderwidth=1
        ).pack()

    def ocultar(self, _=None):
        if self.tip:
            self.tip.destroy()
            self.tip = None

class MiniDockApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ASR Dock")
        self.root.geometry("450x115")
        self.root.resizable(False, False)
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#181825")

        self.motor = MotorVozHibrido('best_gru_asr.pt')
        self.ventana_correo_activa = None

        dock = tk.Frame(root, bg="#181825")
        dock.pack(fill="x", padx=8, pady=(8, 2))

        self.indicador = tk.Label(
            dock, text="●", font=("Segoe UI", 14), bg="#181825", fg="#a6e3a1"
        )
        self.indicador.pack(side="left", padx=(2, 6))

        botones = [
            ("🎙️", "#89b4fa", "Comando de voz (4.5s)", self.escuchar_voz_thread),
            ("📩", "#f5c2e7", "Leer últimos 3 correos", lambda: self.lanzar(self.accion_leer_correos)),
            ("📤", "#cba6f7", "Enviar correo (Paso a paso)", self.abrir_ventana_enviar),
            ("📂", "#a6e3a1", "Mover archivo por voz", lambda: self.lanzar(self.accion_mover)),
            ("🎮", "#f38ba8", "Modo Gamer", lambda: self.lanzar(self.accion_modo, "gamer")),
            ("💼", "#89dceb", "Modo Trabajo", lambda: self.lanzar(self.accion_modo, "trabajo")),
            ("🖥️", "#fab387", "Modo Normal (Restaurar)", lambda: self.lanzar(self.accion_modo, "normal")),
        ]

        for icono, color, tip, comando in botones:
            btn = tk.Button(
                dock, text=icono, font=("Segoe UI Emoji", 15),
                bg="#313244", fg=color, activebackground="#45475a",
                activeforeground=color, relief="flat", width=3, cursor="hand2",
                command=comando
            )
            btn.pack(side="left", padx=3, pady=2)
            ToolTip(btn, tip)

        self.lbl_mensaje = tk.Label(
            root, text="Listo. Pulsa 🎙️ o elige un icono.",
            font=("Segoe UI", 9), bg="#11111b", fg="#cdd6f4",
            anchor="w", padx=10, pady=6, wraplength=420
        )
        self.lbl_mensaje.pack(fill="x", padx=10, pady=(4, 8))

    def set_estado(self, color, texto):
        if self.root.winfo_exists():
            self.indicador.config(fg=color)
            self.lbl_mensaje.config(text=texto)

    def interrumpir_actual(self):
        """Cancela cualquier acción previa en ejecución y cierra subventanas abiertas."""
        self.motor.cancelar_todo()
        if self.ventana_correo_activa and self.ventana_correo_activa.win.winfo_exists():
            self.ventana_correo_activa.win.destroy()
            self.ventana_correo_activa = None
        self.motor.reiniciar_estado()

    def lanzar(self, func, *args):
        self.interrumpir_actual()
        threading.Thread(target=func, args=args, daemon=True).start()

    def escuchar_voz_thread(self):
        self.lanzar(self.procesar_voz)

    def procesar_voz(self):
        self.set_estado("#f38ba8", "Escuchando por 4.5 segundos...")
        comando, conf = self.motor.escuchar_comando_principal(duracion=4.5)
        
        if comando == "cancelado" or self.motor.cancelar_evento.is_set():
            return

        self.set_estado("#f9e2af", f"Detectado: '{comando}' (Confianza: {conf:.2f})")

        if comando in ["correo", "leer"]:
            self.accion_leer_correos()
        elif comando == "enviar":
            self.root.after(0, self.abrir_ventana_enviar)
        elif comando == "mover":
            self.accion_mover()
        elif comando in ["gamer", "trabajo", "normal"]:
            self.accion_modo(comando)
        else:
            self.set_estado("#a6e3a1", f"No reconocido: '{comando}'")

    def accion_leer_correos(self):
        self.set_estado("#f9e2af", "Leyendo en voz alta los últimos 3 correos...")
        try:
            res = leer_ultimos_tres_correos(self.motor, MI_CORREO, MI_APP_PASSWORD)
            if not self.motor.cancelar_evento.is_set():
                self.set_estado("#a6e3a1", res)
        except Exception as e:
            if not self.motor.cancelar_evento.is_set():
                self.set_estado("#f38ba8", f"Error leyendo correos: {e}")

    def abrir_ventana_enviar(self):
        self.interrumpir_actual()
        self.set_estado("#cba6f7", "Ventana de envío abierta (di 'YA' en cada paso)...")
        self.ventana_correo_activa = VentanaEnviarCorreo(
            self.root, self.motor, MI_CORREO, MI_APP_PASSWORD, self.set_estado
        )

    def accion_mover(self):
        self.set_estado("#f38ba8", "Di: 'mover [archivo] a [carpeta]' (7s)...")
        res = mover_archivo_por_voz(self.motor)
        if not self.motor.cancelar_evento.is_set():
            self.set_estado("#a6e3a1", res)

    def accion_modo(self, modo):
        self.set_estado("#f9e2af", f"Cambiando a modo {modo}...")
        res = cambiar_modo_escritorio(modo, self.motor)
        if not self.motor.cancelar_evento.is_set():
            self.set_estado("#a6e3a1", res)

if __name__ == "__main__":
    root = tk.Tk()
    app = MiniDockApp(root)
    root.mainloop()
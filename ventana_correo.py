import tkinter as tk
import threading
from asistente_core import enviar_correo_smtp

class VentanaEnviarCorreo:
    def __init__(self, parent, motor, correo_user, app_password, callback_estado=None):
        self.motor = motor
        self.correo_user = correo_user
        self.app_password = app_password
        self.callback_estado = callback_estado

        self.contactos = {
            "juan": "juan@gmail.com",
            "profesor": "profe@umss.edu.bo",
            "mi correo": correo_user
        }

        self.win = tk.Toplevel(parent)
        self.win.title("Enviar Correo por Voz")
        self.win.geometry("450x440")
        self.win.resizable(False, False)
        self.win.attributes("-topmost", True)
        self.win.configure(bg="#181825")

        # Interceptar el cierre de la ventana para cancelar grabaciones activas
        self.win.protocol("WM_DELETE_WINDOW", self.cerrar_ventana)

        tk.Label(
            self.win, text=" Redactar Correo por Voz",
            font=("Segoe UI", 13, "bold"), bg="#181825", fg="#cba6f7"
        ).pack(pady=(12, 2))

        tk.Label(
            self.win, text="Di 'YA' al terminar cada campo para pasar al siguiente",
            font=("Segoe UI", 8), bg="#181825", fg="#a6adc8"
        ).pack(pady=(0, 6))

        self.lbl_paso = tk.Label(
            self.win, text="Iniciando escucha...",
            font=("Segoe UI", 9, "bold"), bg="#11111b", fg="#89b4fa",
            padx=10, pady=5
        )
        self.lbl_paso.pack(fill="x", padx=18, pady=(0, 8))

        self.entry_para = self._crear_campo("Paso 1 — Destinatario (Para):", altura=1)
        self.entry_asunto = self._crear_campo("Paso 2 — Asunto:", altura=1)
        self.txt_cuerpo = self._crear_campo("Paso 3 — Mensaje:", altura=5, es_texto_largo=True)

        self.btn_enviar = tk.Button(
            self.win, text=" Confirmar y Enviar Correo",
            font=("Segoe UI", 10, "bold"), bg="#a6e3a1", fg="#11111b",
            activebackground="#94e2d5", relief="flat", padx=16, pady=8,
            cursor="hand2", command=self.confirmar_envio_thread
        )
        self.btn_enviar.pack(pady=14)

        self.motor.reiniciar_estado()
        threading.Thread(target=self._flujo_dictado_pasos, daemon=True).start()

    def cerrar_ventana(self):
        """Cancela cualquier escucha en curso y cierra la ventana limpiamente."""
        self.motor.cancelar_todo()
        if self.callback_estado:
            self.callback_estado("#a6e3a1", "Envío de correo cancelado.")
        if self.win.winfo_exists():
            self.win.destroy()

    def _crear_campo(self, etiqueta, altura=1, es_texto_largo=False):
        frame = tk.Frame(self.win, bg="#181825")
        frame.pack(fill="x", padx=18, pady=4)

        tk.Label(
            frame, text=etiqueta, font=("Segoe UI", 9, "bold"),
            bg="#181825", fg="#cdd6f4", anchor="w"
        ).pack(fill="x")

        if es_texto_largo:
            widget = tk.Text(
                frame, height=altura, font=("Segoe UI", 10),
                bg="#313244", fg="#cdd6f4", insertbackground="white",
                relief="flat", padx=8, pady=6, wrap="word"
            )
        else:
            widget = tk.Entry(
                frame, font=("Segoe UI", 10),
                bg="#313244", fg="#cdd6f4", insertbackground="white",
                relief="flat"
            )
        widget.pack(fill="x", pady=(2, 0), ipady=4 if not es_texto_largo else 0)
        return widget

    def _set_estado(self, texto, color="#89b4fa"):
        if self.win.winfo_exists():
            self.lbl_paso.config(text=texto, fg=color)

    def _actualizar_entry(self, entry, texto):
        if self.win.winfo_exists():
            entry.delete(0, tk.END)
            entry.insert(0, texto)

    def _actualizar_text(self, widget_text, texto):
        if self.win.winfo_exists():
            widget_text.delete("1.0", tk.END)
            widget_text.insert("1.0", texto)

    def _flujo_dictado_pasos(self):
        # --- PASO 1: DESTINATARIO (Silencioso) ---
        self._set_estado(" Paso 1/3: Di el destinatario y termina diciendo 'YA'", "#f38ba8")
        
        def on_prog_para(texto_parcial):
            limpio = self.contactos.get(
                texto_parcial.strip(),
                texto_parcial.replace(" ", "").replace("arroba", "@").replace("punto", ".")
            )
            self._actualizar_entry(self.entry_para, limpio)

        raw_para = self.motor.dictar_hasta_ya(on_progreso=on_prog_para)
        if self.motor.cancelar_evento.is_set() or not self.win.winfo_exists():
            return

        destino_final = self.contactos.get(
            raw_para.strip(),
            raw_para.replace(" ", "").replace("arroba", "@").replace("punto", ".")
        )
        self._actualizar_entry(self.entry_para, destino_final)

        # --- PASO 2: ASUNTO (Silencioso) ---
        self._set_estado(" Paso 2/3: Di el asunto y termina diciendo 'YA'", "#f38ba8")
        asunto = self.motor.dictar_hasta_ya(
            on_progreso=lambda t: self._actualizar_entry(self.entry_asunto, t.capitalize())
        )
        if self.motor.cancelar_evento.is_set() or not self.win.winfo_exists():
            return
        self._actualizar_entry(self.entry_asunto, asunto.capitalize())

        # --- PASO 3: CUERPO DEL MENSAJE (Silencioso) ---
        self._set_estado(" Paso 3/3: Dicta el mensaje y termina diciendo 'YA'", "#f38ba8")
        cuerpo = self.motor.dictar_hasta_ya(
            on_progreso=lambda t: self._actualizar_text(self.txt_cuerpo, t.capitalize())
        )
        if self.motor.cancelar_evento.is_set() or not self.win.winfo_exists():
            return
        self._actualizar_text(self.txt_cuerpo, cuerpo.capitalize())

        # --- FIN DEL DICTADO ---
        self._set_estado(" Listo. Revisa en pantalla y pulsa Confirmar y Enviar.", "#a6e3a1")

    def confirmar_envio_thread(self):
        # Si aún estaba escuchando algún paso, lo detiene antes de enviar
        self.motor.cancelar_todo()
        threading.Thread(target=self._ejecutar_envio, daemon=True).start()

    def _ejecutar_envio(self):
        para = self.entry_para.get().strip()
        asunto = self.entry_asunto.get().strip()
        cuerpo = self.txt_cuerpo.get("1.0", tk.END).strip()

        if not para or "@" not in para:
            self._set_estado(" Dirección de correo inválida. Corrígela arriba.", "#fab387")
            return

        self._set_estado(" Enviando correo...", "#f9e2af")
        try:
            enviar_correo_smtp(self.correo_user, self.app_password, para, asunto, cuerpo)
            if self.callback_estado:
                self.callback_estado("#a6e3a1", f"Correo enviado a {para}")
            if self.win.winfo_exists():
                self.win.destroy()
        except Exception as e:
            self._set_estado(f" Error al enviar: {e}", "#f38ba8")
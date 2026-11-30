import os
import time
import sounddevice as sd
import soundfile as sf

DATA_DIR = "./mis_comandos"
PALABRAS = ["correo", "mover", "gamer", "trabajo", "normal"]
MUESTRAS_POR_PALABRA = 15  # 15-20 muestras funcionan bien para uso personal
DURACION = 1.5             # Segundos por audio
SAMPLE_RATE = 16000        # Coincide exacto con tu evaluador.py

def grabar_dataset():
    print("=== GRABADOR DE DATASET PARA TU MODELO GRU ===")
    print("Consejo: Varía un poco tu tono, velocidad y distancia al micrófono.\n")

    for palabra in PALABRAS:
        carpeta = os.path.join(DATA_DIR, palabra)
        os.makedirs(carpeta, exist_ok=True)

        # Revisar cuántos audios ya existen para no sobrescribir si vuelves a correrlo
        existentes = len([f for f in os.listdir(carpeta) if f.endswith(".wav")])
        print(f"--- Palabra: '{palabra.upper()}' (Ya tienes {existentes} grabaciones) ---")
        input(f"Presiona ENTER cuando estés listo para grabar '{palabra}'...")

        for i in range(existentes, existentes + MUESTRAS_POR_PALABRA):
            print(f"  [{i+1}/{existentes + MUESTRAS_POR_PALABRA}] Di '{palabra.upper()}' AHORA...", end=" ", flush=True)
            
            audio = sd.rec(int(DURACION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
            sd.wait()
            
            ruta_archivo = os.path.join(carpeta, f"{palabra}_{i+1:03d}.wav")
            sf.write(ruta_archivo, audio, SAMPLE_RATE)
            print("¡Guardado!")
            time.sleep(0.4)  # Pausa breve entre tomas

        print(f"Completadas las muestras de '{palabra}'.\n")

    print("¡Dataset completo! Ahora puedes ejecutar 'entrenamiento.py'.")

if __name__ == "__main__":
    grabar_dataset()
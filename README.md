# Reconocimiento GRU

Asistente de escritorio para Windows que reconoce comandos de voz y permite:

- Leer los últimos tres correos electrónicos con texto a voz.
- Crear y enviar correos mediante dictado.
- Mover archivos del escritorio usando una descripción por voz.
- Cambiar entre modos Gamer, Trabajo y Normal, reorganizando iconos y carpetas.

La clasificación principal utiliza una red bidireccional GRU entrenada con características MFCC. También se usa reconocimiento de voz de Google como respaldo para comandos y dictado.

## Comandos reconocidos

| Comando | Función |
|---|---|
| `correo` / `leer` | Leer los últimos tres correos |
| `enviar` | Abrir la ventana de envío por voz |
| `mover` | Mover un archivo a una carpeta |
| `gamer` | Aplicar el modo Gamer |
| `trabajo` | Aplicar el modo Trabajo |
| `normal` | Restaurar el escritorio |

## Requisitos

- Windows 10/11
- Python 3.10 o 3.11 recomendado
- Micrófono activo
- Conexión a Internet para el reconocimiento de voz de Google
- Cuenta de Gmail con acceso IMAP habilitado y una contraseña de aplicación
- CUDA opcional; la aplicación usa GPU si PyTorch la detecta y CPU como alternativa

## Instalación

Desde la raíz del proyecto:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchaudio sounddevice soundfile speechrecognition pyttsx3
```

Ejecuta cada script desde la raíz del proyecto para conservar las rutas relativas.

## Configuración de correo

En `interfaz.py`, sustituye los valores de ejemplo:

```python
MI_CORREO = "tu-correo@gmail.com"
MI_APP_PASSWORD = "tu-contrasena-de-aplicacion"
```

No subas credenciales reales al repositorio. Para Gmail, genera una contraseña de aplicación desde la configuración de seguridad de tu cuenta y no uses tu contraseña normal.

La ventana de envío incluye los contactos rápidos `juan`, `profesor` y `mi correo`. Puedes ampliar o cambiar esta lista editando el diccionario `contactos` en `ventana_correo.py`.

## Uso

### Abrir la interfaz

```powershell
python interfaz.py
```

La interfaz muestra una ventana compacta con los siguientes controles:

- **Micrófono:** captura el comando durante 4.5 segundos.
- **Correo:** lee los últimos tres mensajes.
- **Enviar:** abre el asistente de dictado por pasos.
- **Mover:** dicta `mover [archivo] a [documentos|descargas|escritorio|imagenes]`.
- **Modos:** cambia a Gamer, Trabajo o Normal.

Al dictar correo o movimiento de archivos, termina cada bloque diciendo `ya`.

### Modos de escritorio

Los elementos del escritorio se guardan temporalmente en:

```text
%USERPROFILE%\ModosEscritorio_Boveda\usuario
%USERPROFILE%\ModosEscritorio_Boveda\publico
```

- **Gamer** oculta elementos que no parecen juegos o lanzadores.
- **Trabajo** oculta elementos identificados como juegos o lanzadores.
- **Normal** devuelve todos los elementos guardados al escritorio.

## Crear o actualizar el modelo GRU

El proyecto incluye un conjunto de ejemplo en `mis_comandos/`, organizado por una carpeta por clase. Para grabar nuevas muestras propias:

```powershell
python grabador_dataset.py
```

El grabador registra 15 muestras de 1.5 segundos por cada clase, variando el nombre de archivo sin sobrescribir las existentes.

Entrena y guarda el mejor modelo en `best_gru_asr.pt`:

```powershell
python entrenamiento.py
```

El entrenamiento carga audios WAV desde `mis_comandos`, divide los datos 80/20, extrae MFCC de 40 dimensiones y guarda automáticamente el mejor modelo según la precisión de validación.

Para evaluar un archivo nuevo, añade su ruta en `evaluador.py` y ejecuta:

```powershell
python evaluador.py
```

Por defecto, el evaluador busca `prueba.wav` en la raíz del proyecto.

## Archivos principales

```text
interfaz.py             Ventana principal y acciones de la interfaz
asistente_core.py       Modelo, audio, correo y gestión del escritorio
ventana_correo.py       Asistente visual para enviar correos
grabador_dataset.py     Captura nuevas muestras WAV
entrenamiento.py        Entrenamiento y validación del clasificador GRU
evaluador.py            Predicción sobre un WAV individual
best_gru_asr.pt         Pesos del modelo entrenado
mis_comandos/           Dataset organizado por palabras
```

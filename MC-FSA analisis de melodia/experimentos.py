# --- Importación de librerías ---
# Se importan las herramientas necesarias para el análisis y la visualización.
import soundfile as sf  # Para leer archivos de audio.
import librosa, librosa.display  # Para el análisis de audio y la visualización de espectrogramas.
import matplotlib.pyplot as plt  # Para crear gráficos.
import numpy as np  # Para operaciones numéricas, especialmente con arrays.

# Se importa la clase principal del paquete de análisis.
from src.melody_analysis import MelodyAnalyzer

# --- Análisis de la Melodía ---
# Se define la ruta al archivo de audio que se quiere analizar.
audio_path = "1.mp3"
# Se crea una instancia del analizador de melodías.
analyzer = MelodyAnalyzer()
# Se llama al método para analizar el archivo, que devuelve un objeto con los resultados.
resultado = analyzer.analyze_file(audio_path)

# Se imprime en la consola un resumen de los segmentos detectados.
print("Segmentos detectados:")
# Se itera sobre cada segmento en los resultados.
for s in resultado.segments:
    # Se imprime la etiqueta (ej. "pregunta", "respuesta"), la hora de inicio y la de final.
    print(f"{s.label:>12} | {s.segment.start_time:7.3f} → {s.segment.end_time:7.3f} s")

# --- Visualización del Mel-espectrograma ---
# Se carga el archivo de audio usando soundfile para obtener la señal (y) y la frecuencia de muestreo (sr).
y, sr = sf.read(audio_path)
# Si el audio es estéreo (tiene más de un canal), se convierte a mono promediando los canales.
if y.ndim > 1:
    y = np.mean(y, axis=1)

# Se calcula el Mel-espectrograma, una representación visual de las frecuencias de la señal a lo largo del tiempo.
S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
# Se convierte la potencia del espectrograma a decibelios (dB) para una mejor visualización.
Sdb = librosa.power_to_db(S, ref=np.max)

# --- Creación del Gráfico ---
# Se crea una figura para el gráfico con un tamaño específico.
plt.figure(figsize=(14,4))
# Se muestra el espectrograma en el gráfico, con el tiempo en el eje X y la frecuencia (en escala Mel) en el eje Y.
librosa.display.specshow(Sdb, sr=sr, x_axis='time', y_axis='mel')
# Se añade un título al gráfico.
plt.title("Mel-espectrograma")

# Se ajusta el diseño para que todo encaje bien.
plt.tight_layout()
# Se muestra el gráfico en una ventana.
plt.show()

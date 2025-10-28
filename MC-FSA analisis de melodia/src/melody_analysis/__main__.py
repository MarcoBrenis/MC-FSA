"""Interfaz de línea de comandos para el paquete de análisis de melodías."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import MelodyAnalyzer


def main() -> None:
    # --- Configuración del analizador de argumentos ---
    # Se crea un objeto para procesar los argumentos pasados por la línea de comandos.
    parser = argparse.ArgumentParser(
        description="Segmenta y clasifica la estructura melódica de un archivo de audio.",
    )
    # Argumento obligatorio: la ruta al archivo de audio que se va a analizar.
    parser.add_argument("audio", type=Path, help="Ruta al archivo de audio a analizar")
    # Argumento opcional: la ruta para guardar el resultado en formato JSON.
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Ruta opcional donde guardar el resultado en formato JSON.",
    )
    # Argumento opcional: la frecuencia de muestreo para cargar el audio.
    parser.add_argument(
        "--sr",
        type=int,
        default=22050,
        help="Frecuencia de muestreo objetivo para la carga del audio.",
    )
    # Argumento opcional: la longitud del salto (hop length) para la extracción de características.
    parser.add_argument(
        "--hop-length",
        type=int,
        default=512,
        help="Longitud del hop empleada para la extracción de características.",
    )

    # Procesa los argumentos proporcionados por el usuario.
    args = parser.parse_args()

    # --- Ejecución del análisis ---
    # Se inicializa el analizador con los parámetros de la línea de comandos.
    analyzer = MelodyAnalyzer(sample_rate=args.sr, hop_length=args.hop_length)
    # Se analiza el archivo de audio especificado.
    result = analyzer.analyze_file(str(args.audio))
    # Se convierte el resultado a un formato de diccionario para poder guardarlo como JSON.
    payload = result.to_dict()

    # --- Salida de resultados ---
    # Si no se especificó un archivo de salida, imprime el resultado en la consola.
    if args.output is None:
        json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
    # Si se especificó un archivo de salida, guarda el resultado en ese archivo.
    else:
        # Se asegura de que el directorio de salida exista.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


# Punto de entrada para la ejecución del script.
if __name__ == "__main__":
    main()
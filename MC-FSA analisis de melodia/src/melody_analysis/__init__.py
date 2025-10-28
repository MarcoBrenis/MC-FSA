"""Paquete de análisis y segmentación de melodías."""

# --- Importaciones de los módulos del paquete ---
# Importa las clases y funciones principales de cada módulo para exponerlas
# en el nivel superior del paquete. Esto facilita su uso.

from .features import MelodyFeatures, extract_melody_features
from .segmenter import MelodySegment, MelodySegmenter
from .classifier import MelodySegmentAnnotation, MelodyClassifier
from .pipeline import MelodyAnalyzer, analyze_melody

# --- Definición de la API Pública ---
# La variable `__all__` le dice a Python qué nombres deben ser importados
# cuando un usuario hace `from melody_analysis import *`. Es una buena práctica
# definirla explícitamente.
__all__ = [
    "MelodyFeatures",
    "MelodySegment",
    "MelodySegmentAnnotation",
    "MelodySegmenter",
    "MelodyClassifier",
    "MelodyAnalyzer",
    "extract_melody_features",
    "analyze_melody",
]
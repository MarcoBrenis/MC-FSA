"""Pipeline de alto nivel para la segmentación y clasificación de melodías."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .classifier import MelodyClassifier, MelodySegmentAnnotation
from .features import MelodyFeatures, extract_melody_features
from .segmenter import MelodySegmenter

try:  # pragma: no cover - dependencia opcional
    import librosa
except Exception:  # pragma: no cover
    librosa = None  # type: ignore


@dataclass
class MelodyAnalysisResult:
    """Resultado estructurado devuelto por :class:`MelodyAnalyzer`."""

    features: MelodyFeatures
    segments: List[MelodySegmentAnnotation]

    def to_dict(self) -> dict:
        """Serializa el análisis a un diccionario compatible con JSON."""

        return {
            "segments": [
                {
                    "start_time": ann.segment.start_time,
                    "end_time": ann.segment.end_time,
                    "label": ann.label,
                    "confidence": ann.confidence,
                    "descriptor": ann.descriptor,
                }
                for ann in self.segments
            ],
            "times": self.features.times.tolist(),
            "pitch_midi": self.features.pitch_midi.tolist(),
            "confidence": self.features.confidence.tolist(),
            "energy": self.features.energy.tolist(),
        }


class MelodyAnalyzer:
    """Encapsula la extracción de características, la segmentación y la clasificación."""

    def __init__(
        self,
        *,
        segmenter: Optional[MelodySegmenter] = None,
        classifier: Optional[MelodyClassifier] = None,
        hop_length: int = 512,
        sample_rate: int = 22050,
    ) -> None:
        self.segmenter = segmenter or MelodySegmenter()
        self.classifier = classifier or MelodyClassifier()
        self.hop_length = hop_length
        self.sample_rate = sample_rate

    def analyze_features(self, features: MelodyFeatures) -> MelodyAnalysisResult:
        """Analiza las características de la melodía para segmentarla y clasificarla."""
        segments = self.segmenter.segment(features)
        annotations = self.classifier.classify(features, segments)
        return MelodyAnalysisResult(features=features, segments=annotations)

    def analyze_audio(self, audio: np.ndarray, sample_rate: int) -> MelodyAnalysisResult:
        """Analiza una señal de audio para extraer características, segmentar y clasificar."""
        features = extract_melody_features(
            audio,
            sample_rate,
            hop_length=self.hop_length,
        )
        return self.analyze_features(features)

    def analyze_file(self, path: str) -> MelodyAnalysisResult:
        """Analiza un archivo de audio desde una ruta."""
        if librosa is None:
            raise ImportError("librosa es necesario para cargar archivos de audio")
        audio, sr = librosa.load(path, sr=self.sample_rate)
        return self.analyze_audio(audio, sr)


def analyze_melody(path: str) -> MelodyAnalysisResult:
    """Función de conveniencia para analizar una melodía desde la ruta de un archivo."""

    analyzer = MelodyAnalyzer()
    return analyzer.analyze_file(path)


__all__ = [
    "MelodyAnalyzer",
    "MelodyAnalysisResult",
    "analyze_melody",
]
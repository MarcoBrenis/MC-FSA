"""Utilidades para la clasificación de segmentos."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .features import MelodyFeatures
from .segmenter import MelodySegment


@dataclass
class MelodySegmentAnnotation:
    """Segmento anotado con estadísticas descriptivas y etiqueta."""

    segment: MelodySegment  # El segmento de melodía original.
    label: str  # La etiqueta de clasificación asignada al segmento.
    confidence: float  # La confianza de la clasificación.
    descriptor: dict  # Un diccionario con las características descriptivas del segmento.


def _safe_polyfit(times: np.ndarray, values: np.ndarray) -> float:
    """Calcula la pendiente con un respaldo para segmentos cortos."""

    # Si el segmento es demasiado corto para calcular una pendiente, devuelve 0.
    if times.size < 2:
        return 0.0
    # Normaliza los tiempos para empezar en 0 y evitar problemas numéricos.
    times = times - times[0]
    # Ajusta un polinomio de grado 1 (una línea) y devuelve la pendiente.
    slope = np.polyfit(times, values, 1)[0]
    return float(slope)


class MelodyClassifier:
    """Clasifica segmentos de melodía usando heurísticas de contorno simples."""

    def __init__(
        self,
        *,
        slope_threshold: float = 0.5,
        energy_threshold: float = 1.05,
        range_threshold: float = 1.5,
    ) -> None:
        # Umbral para la pendiente de la melodía.
        self.slope_threshold = slope_threshold
        # Umbral para la energía de la melodía.
        self.energy_threshold = energy_threshold
        # Umbral para el rango de notas de la melodía.
        self.range_threshold = range_threshold

    def _segment_descriptor(
        self, features: MelodyFeatures, segment: MelodySegment
    ) -> dict:
        """Calcula un conjunto de características descriptivas para un segmento."""
        # Extrae la porción de las características que corresponde a este segmento.
        idx = slice(segment.start_index, segment.end_index + 1)
        times = features.times[idx]
        pitch = features.pitch_midi[idx]
        energy = features.energy[idx]

        # Calcula la pendiente de la línea de pitch.
        slope = _safe_polyfit(times, pitch)
        # Calcula la diferencia de pitch entre el final y el principio del segmento.
        delta_pitch = float(pitch[-1] - pitch[0])
        # Calcula el rango de pitch (diferencia entre el máximo y el mínimo).
        pitch_range = float(np.max(pitch) - np.min(pitch))
        # Calcula la energía media del segmento.
        energy_mean = float(np.mean(energy))
        # Calcula la diferencia de energía entre el final y el principio.
        energy_delta = float(energy[-1] - energy[0])

        # Devuelve un diccionario con todas las características calculadas.
        descriptor = {
            "slope": slope,
            "delta_pitch": delta_pitch,
            "pitch_range": pitch_range,
            "energy_mean": energy_mean,
            "energy_delta": energy_delta,
        }
        return descriptor

    def _classify_descriptor(self, descriptor: dict, index: int, total: int) -> str:
        """Clasifica un segmento en base a sus características descriptivas."""
        slope = descriptor["slope"]
        delta_pitch = descriptor["delta_pitch"]
        pitch_range = descriptor["pitch_range"]
        energy_mean = descriptor["energy_mean"]
        energy_delta = descriptor["energy_delta"]

        slope_abs = abs(slope)

        # Reglas de clasificación basadas en las características.
        if index == 0 and slope_abs < self.slope_threshold and energy_mean >= 1.0:
            return "exposicion"

        if index == total - 1 and slope_abs < self.slope_threshold and energy_mean < 1.0:
            return "cadencia"

        if slope > self.slope_threshold or delta_pitch > self.range_threshold:
            return "pregunta"

        if slope < -self.slope_threshold or delta_pitch < -self.range_threshold:
            return "respuesta"

        if pitch_range > self.range_threshold and energy_mean > self.energy_threshold:
            return "desarrollo"

        if energy_delta > 0.1:
            return "transicion"

        # Si ninguna de las reglas anteriores coincide, se clasifica como "afirmacion".
        return "afirmacion"

    def classify(
        self, features: MelodyFeatures, segments: List[MelodySegment]
    ) -> List[MelodySegmentAnnotation]:
        """Clasifica una lista de segmentos de melodía."""
        annotations: List[MelodySegmentAnnotation] = []
        if not segments:
            return annotations

        # Normaliza la energía media para la clasificación.
        global_energy_mean = float(np.mean(features.energy)) or 1.0
        for i, segment in enumerate(segments):
            # Calcula las características descriptivas para cada segmento.
            descriptor = self._segment_descriptor(features, segment)
            descriptor["energy_mean"] /= global_energy_mean
            # Clasifica el segmento.
            label = self._classify_descriptor(descriptor, i, len(segments))
            slope = descriptor["slope"]
            # Calcula una puntuación de confianza.
            confidence = float(1.0 - min(abs(slope) / (self.slope_threshold + 1e-6), 1.0))
            # Crea y añade la anotación a la lista.
            annotations.append(
                MelodySegmentAnnotation(
                    segment=segment,
                    label=label,
                    confidence=confidence,
                    descriptor=descriptor,
                )
            )
        return annotations


__all__ = ["MelodySegmentAnnotation", "MelodyClassifier"]
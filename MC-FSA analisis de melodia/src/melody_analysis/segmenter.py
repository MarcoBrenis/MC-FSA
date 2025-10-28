"""Lógica de segmentación para el análisis de melodías."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .features import MelodyFeatures


@dataclass
class MelodySegment:
    """Representación de un segmento temporal dentro de la melodía."""

    start_time: float
    end_time: float
    start_index: int
    end_index: int

    def duration(self) -> float:
        """Duración del segmento en segundos."""

        return float(self.end_time - self.start_time)


class MelodySegmenter:
    """Detecta límites estructurales dentro de un contorno melódico."""

    def __init__(
        self,
        *,
        kernel_size: int = 2,
        peak_threshold: float = 0.2,
        min_separation: int = 6,
    ) -> None:
        """Crea un segmentador."""

        self.kernel_size = kernel_size
        self.peak_threshold = peak_threshold
        self.min_separation = min_separation

    def compute_novelty(self, features: MelodyFeatures) -> np.ndarray:
        """Calcula la curva de novedad utilizada para la segmentación."""

        pitch = features.pitch_midi
        energy = features.energy

        pitch_diff = np.abs(np.diff(pitch, prepend=pitch[0]))
        energy_diff = np.abs(np.diff(energy, prepend=energy[0]))

        if np.max(pitch_diff) > 0:
            pitch_diff = pitch_diff / np.max(pitch_diff)
        if np.max(energy_diff) > 0:
            energy_diff = energy_diff / np.max(energy_diff)

        novelty = 0.7 * pitch_diff + 0.3 * energy_diff
        novelty = gaussian_filter1d(novelty, sigma=self.kernel_size)
        return novelty

    def find_boundaries(self, novelty: np.ndarray) -> np.ndarray:
        """Localiza picos en la curva de novedad."""

        if novelty.size == 0:
            return np.array([], dtype=int)

        if np.max(novelty) > 0:
            height = self.peak_threshold * np.max(novelty)
        else:
            height = self.peak_threshold

        peaks, _ = find_peaks(novelty, height=height, distance=self.min_separation)
        return peaks.astype(int)

    def segment(self, features: MelodyFeatures) -> List[MelodySegment]:
        """Segmenta la melodía en base a las características extraídas."""

        novelty = self.compute_novelty(features)
        boundaries = self.find_boundaries(novelty)

        frame_indices = [0] + boundaries.tolist() + [len(features.times) - 1]
        segments: List[MelodySegment] = []
        for start, end in zip(frame_indices[:-1], frame_indices[1:]):
            start_idx = int(start)
            end_idx = int(end)
            if end_idx <= start_idx:
                continue
            segment = MelodySegment(
                start_time=float(features.times[start_idx]),
                end_time=float(features.times[end_idx]),
                start_index=start_idx,
                end_index=end_idx,
            )
            if segment.duration() <= 0:
                continue
            segments.append(segment)

        return segments


__all__ = ["MelodySegment", "MelodySegmenter"]
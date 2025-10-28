"""Utilidades para la extracción de características de la melodía."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:  # pragma: no cover - dependencia opcional cargada de forma diferida en las pruebas
    import librosa
except Exception:  # pragma: no cover - manejado de forma elegante
    librosa = None  # type: ignore


@dataclass
class MelodyFeatures:
    """Contenedor para las características derivadas de un contorno melódico."""

    times: np.ndarray
    """Marcas de tiempo (segundos) para cada fotograma."""

    pitch_midi: np.ndarray
    """Frecuencia fundamental estimada expresada en números de nota MIDI."""

    confidence: np.ndarray
    """Confianza de la estimación de pitch para cada fotograma en el rango [0, 1]."""

    energy: np.ndarray
    """Energía normalizada para cada fotograma."""

    @property
    def duration(self) -> float:
        """Devuelve la duración de la secuencia de características."""

        if self.times.size == 0:
            return 0.0
        return float(self.times[-1] - self.times[0])


def _interpolate_nans(values: np.ndarray) -> np.ndarray:
    """Interpola valores NaN usando interpolación lineal."""

    values = np.asarray(values, dtype=float)
    if np.isnan(values).all():
        return np.zeros_like(values)

    nans = np.isnan(values)
    if not np.any(nans):
        return values

    indices = np.arange(values.size)
    values[nans] = np.interp(indices[nans], indices[~nans], values[~nans])
    return values


def extract_melody_features(
    audio: np.ndarray,
    sample_rate: int,
    *,
    hop_length: int = 512,
    fmin: float = 65.0,
    fmax: float = 1000.0,
    frame_length: int = 2048,
) -> MelodyFeatures:
    """Estima las características de la melodía a partir de una señal de audio sin procesar."""

    if librosa is None:
        raise ImportError(
            "librosa es necesario para la extracción de características pero no está disponible."
        )

    audio = np.asarray(audio, dtype=float)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=0)

    # Normaliza el audio para evitar problemas numéricos con la extracción de pitch.
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))

    # Estima la frecuencia fundamental usando YIN probabilístico.
    pitch_hz, voiced_flag, voiced_prob = librosa.pyin(
        audio,
        fmin=fmin,
        fmax=fmax,
        sr=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
    )

    # Convierte a representación MIDI e interpola los fotogramas sin voz.
    pitch_midi = librosa.hz_to_midi(pitch_hz)
    pitch_midi = _interpolate_nans(pitch_midi)

    confidence = np.where(np.isnan(voiced_prob), 0.0, voiced_prob)

    # Calcula la energía usando RMS y la alinea con los fotogramas de pitch.
    energy = librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    ).flatten()

    energy = _interpolate_nans(energy)
    if energy.max() > 0:
        energy = energy / energy.max()

    times = librosa.frames_to_time(
        np.arange(len(pitch_midi)),
        sr=sample_rate,
        hop_length=hop_length,
    )

    return MelodyFeatures(times=times, pitch_midi=pitch_midi, confidence=confidence, energy=energy)


__all__ = ["MelodyFeatures", "extract_melody_features"]
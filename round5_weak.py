"""Whitened phase-coherent bearing evidence from both halves of a record."""

import numpy as np
import pandas as pd
from scipy import fft, ndimage, signal

from round1_signal import BIN_HZ, FFT_LENGTH, POWER_FLOOR, SAMPLE_RATE


FAULTS = ("bpfo", "bpfi", "ball")
BATCH_SIZE = 192
BACKGROUND_OFFSETS = np.rint(np.array([-12, -9, -6, 6, 9, 12]) / BIN_HZ).astype(int)


def _half_spectra(samples, input_window, half_window, carrier_weight):
    source = fft.rfft(samples * input_window, axis=1)
    background = ndimage.uniform_filter1d(np.abs(source) ** 2, size=31, axis=1)
    white = source * (carrier_weight / np.sqrt(np.maximum(background, POWER_FLOOR)))
    analytic = signal.hilbert(fft.irfft(white, n=SAMPLE_RATE, axis=1), axis=1)
    amplitude = np.abs(analytic) ** 2
    scale = np.maximum(amplitude.mean(axis=1, keepdims=True), POWER_FLOOR)
    halves = np.log1p(amplitude / scale).reshape(len(samples), 2, -1)
    halves -= halves.mean(axis=-1, keepdims=True)
    return fft.rfft(halves * half_window, n=FFT_LENGTH, axis=-1)


def _line_stats(spectra, fundamental_bins, harmonic):
    bins = harmonic * fundamental_bins
    rows = np.arange(len(spectra))[:, None, None]
    maxima = spectra.shape[-1] - 1
    neighbors = np.clip(bins[..., None] + BACKGROUND_OFFSETS, 1, maxima)
    first, second = spectra[:, 0], spectra[:, 1]
    a, b = first[rows, bins], second[rows, bins]
    power_a, power_b = np.abs(a) ** 2, np.abs(b) ** 2
    floor_a = np.median(np.abs(first[rows[..., None], neighbors]) ** 2, axis=-1)
    floor_b = np.median(np.abs(second[rows[..., None], neighbors]) ** 2, axis=-1)
    worst_contrast = np.minimum(power_a / np.maximum(floor_a, POWER_FLOOR),
                                power_b / np.maximum(floor_b, POWER_FLOOR))
    # The second half starts at 0.5 s relative to the first half.
    correction = np.exp(1j * np.pi * BIN_HZ * bins)
    correlation = np.real(a * b.conj() * correction)
    agreement = correlation / np.maximum(np.sqrt(power_a * power_b), POWER_FLOOR)
    return agreement * np.log1p(worst_contrast), np.log1p(worst_contrast), agreement


def _batch(samples, fault_hz, input_window, half_window, carrier_weight):
    spectra = _half_spectra(samples, input_window, half_window, carrier_weight)
    width = 0.75 + 0.008 * fault_hz
    window_radius = int(np.ceil(width.max() / BIN_HZ))
    offsets = np.arange(-window_radius, window_radius + 1)
    center = np.rint(fault_hz / BIN_HZ).astype(int)
    candidates = center[..., None] + offsets
    inside = np.abs(candidates * BIN_HZ - fault_hz[..., None]) <= width[..., None]
    first, contrast, phase = _line_stats(spectra, candidates, 1)
    second, _, _ = _line_stats(spectra, candidates, 2)
    # Restrict harmonic evidence to credible separations in the carrier band.
    weights = 0.55 * (2 * BIN_HZ * candidates <= 495.0)
    score = (first + weights * second) / (1 + weights)
    best = np.argmax(np.where(inside, score, -np.inf), axis=-1)[..., None]

    result = {}
    for i, fault in enumerate(FAULTS):
        for name, values in (("agreement", score), ("contrast", contrast), ("phase", phase)):
            result[f"wcyc_{fault}_{name}"] = np.take_along_axis(values, best, axis=-1)[:, i, 0]
    return pd.DataFrame(result, dtype=np.float32)


def extract_weak_bearing(waveforms, machines, bearings):
    """Return nine per-row weak cyclic features in the original machine order."""
    if waveforms.shape != (len(machines), SAMPLE_RATE) or not len(machines):
        raise ValueError("Expected one complete waveform per machine.")
    lookup = bearings.set_index("bearing_model", verify_integrity=True)
    geometry = lookup.reindex(machines["bearing_model"])[["bpfo_order", "bpfi_order", "bsf_order"]]
    fault_hz = geometry.to_numpy(dtype=np.float32) * np.array([1, 1, 2], dtype=np.float32)
    fault_hz *= machines["rpm"].to_numpy(dtype=np.float32)[:, None] / 60
    if not (np.isfinite(fault_hz) & (fault_hz > 8) & (fault_hz < 480)).all():
        raise ValueError("Fault frequency outside the expected analysis range.")
    frequencies = fft.rfftfreq(SAMPLE_RATE, d=1 / SAMPLE_RATE)
    taper = np.minimum((frequencies - 410) / 20, (1000 - frequencies) / 20)
    carrier_weight = np.clip(taper, 0, 1).astype(np.float32)
    input_window = signal.windows.tukey(SAMPLE_RATE, alpha=0.12).astype(np.float32)
    half_window = signal.windows.hann(SAMPLE_RATE // 2, sym=False).astype(np.float32)
    blocks = []
    for start in range(0, len(machines), BATCH_SIZE):
        section = slice(start, start + BATCH_SIZE)
        samples = np.asarray(waveforms[section], dtype=np.float32)
        if not np.isfinite(samples).all():
            raise ValueError(f"Non-finite vibration sample near row {start}.")
        blocks.append(_batch(samples, fault_hz[section], input_window, half_window, carrier_weight))
    return pd.concat(blocks, ignore_index=True)

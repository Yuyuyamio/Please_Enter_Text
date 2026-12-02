"""Measure stable pulse shapes by folding the bearing envelope into cycles."""

import numpy as np
import pandas as pd
from scipy import fft, signal

from round1_signal import BIN_HZ, FFT_LENGTH, POWER_FLOOR, SAMPLE_RATE


FAULT_COLUMNS = ["bpfo_order", "bpfi_order", "bsf_order"]
FAULT_NAMES = ("bpfo", "bpfi", "ball")
PHASE_BINS = 12
BATCH_SIZE = 192
EDGE_SAMPLES = 32


def _envelope_peak(power, expected_hz, harmonic):
    target_hz = harmonic * expected_hz
    center = np.rint(target_hz / BIN_HZ).astype(np.int32)
    tolerance = 1.0 + 0.008 * target_hz
    radius = int(np.ceil(tolerance.max() / BIN_HZ)) + 1
    bins = np.clip(center[..., None] + np.arange(-radius, radius + 1), 1, power.shape[1] - 2)
    within = np.abs(bins * BIN_HZ - target_hz[..., None]) <= tolerance[..., None]
    row = np.arange(len(power))[:, None]
    local = power[row[..., None], bins]
    best = np.argmax(np.where(within, local, -np.inf), axis=-1)
    peak = np.take_along_axis(bins, best[..., None], axis=-1)[..., 0]
    left = np.log(np.maximum(power[row, peak - 1], POWER_FLOOR))
    middle = np.log(np.maximum(power[row, peak], POWER_FLOOR))
    right = np.log(np.maximum(power[row, peak + 1], POWER_FLOOR))
    curvature = left - 2 * middle + right
    delta = np.zeros_like(left)
    np.divide(0.5 * (left - right), curvature, out=delta, where=curvature < -1e-7)
    refined = (peak + np.clip(delta, -0.5, 0.5)) * BIN_HZ / harmonic
    return np.where(within.any(axis=-1), refined, expected_hz)


def _fold_profiles(envelope, time, frequency):
    """Estimate two phase profiles from alternating quarters of the record."""
    n_rows, n_samples = envelope.shape
    group = (np.arange(n_samples) // (n_samples // 4)) % 2
    row_group = (2 * np.arange(n_rows)[:, None] + group) * PHASE_BINS
    phase = frequency.astype(np.float32)[:, None] * time
    phase -= np.floor(phase)
    phase *= PHASE_BINS
    whole = np.floor(phase)
    lower = whole.astype(np.int32)
    fraction = phase - whole
    left = (row_group + lower).ravel()
    right = (row_group + (lower + 1) % PHASE_BINS).ravel()
    remainder = (1 - fraction).ravel()
    fraction = fraction.ravel()
    values = envelope.ravel()
    size = 2 * n_rows * PHASE_BINS
    counts = np.bincount(left, remainder, size) + np.bincount(right, fraction, size)
    sums = np.bincount(left, values * remainder, size) + np.bincount(right, values * fraction, size)
    # Add one bin-equivalent of average signal to handle sparsely occupied bins.
    sums = sums.reshape(n_rows, 2, PHASE_BINS)
    counts = counts.reshape(n_rows, 2, PHASE_BINS)
    profiles = (sums + envelope.mean(axis=1)[:, None, None]) / (counts + 1)
    profiles -= profiles.mean(axis=-1, keepdims=True)
    first, second = profiles[:, 0], profiles[:, 1]
    agreement = np.mean(first * second, axis=-1)
    scale = np.sqrt(np.mean(first**2, axis=-1) * np.mean(second**2, axis=-1))
    similarity = agreement / np.maximum(scale, POWER_FLOOR)
    # At least one common phase must have an above-average profile in both folds.
    shared_peak = np.max(np.minimum(first, second), axis=-1)
    return np.column_stack((agreement, similarity, shared_peak))


def _batch_features(samples, geometry, bandpass, window, time):
    bandpassed = signal.sosfiltfilt(bandpass, samples, axis=1).astype(np.float32)
    carrier = signal.hilbert(bandpassed, axis=1)
    envelope = np.abs(carrier[:, EDGE_SAMPLES:-EDGE_SAMPLES]) ** 2
    # Suppress large transient outliers before testing for a repeating phase pattern.
    clip = np.quantile(envelope, 0.985, axis=1, keepdims=True)
    envelope = np.minimum(envelope, clip).astype(np.float32)
    den = np.maximum(envelope.mean(axis=1, keepdims=True), POWER_FLOOR)
    envelope /= den
    coefficients = fft.rfft((envelope - 1) * window, n=FFT_LENGTH, axis=1)
    power = np.abs(coefficients) ** 2
    first = _envelope_peak(power, geometry, 1)
    second = _envelope_peak(power, geometry, 2)

    features = {}
    for index, name in enumerate(FAULT_NAMES):
        candidate_freqs = np.column_stack((geometry[:, index], first[:, index], second[:, index]))
        scores = np.stack([
            _fold_profiles(envelope, time, candidate_freqs[:, choice])
            for choice in range(candidate_freqs.shape[1])
        ], axis=1)
        choice = np.argmax(scores[..., 0], axis=1)
        rows = np.arange(len(samples))
        features[f"phase_{name}_agreement"] = scores[rows, choice, 0]
        features[f"phase_{name}_similarity"] = scores[rows, choice, 1]
        features[f"phase_{name}_shared_peak"] = scores[rows, choice, 2]
    return pd.DataFrame(features, dtype=np.float32)


def extract_v3_bearing(
    waveforms: np.ndarray, machines: pd.DataFrame, bearings: pd.DataFrame
) -> pd.DataFrame:
    """Return phase-folded pulse evidence for one vibration record per machine."""
    if waveforms.shape != (len(machines), SAMPLE_RATE) or len(machines) == 0:
        raise ValueError("Expected one 2048-sample waveform per machine.")
    lookup = bearings.set_index("bearing_model", verify_integrity=True)
    geometry = lookup.reindex(machines["bearing_model"])[FAULT_COLUMNS].to_numpy(dtype=np.float32)
    geometry[:, 2] *= 2
    fault_hz = geometry * (machines["rpm"].to_numpy(dtype=np.float32) / 60)[:, None]
    if not (np.isfinite(fault_hz) & (fault_hz > 0) & (fault_hz < SAMPLE_RATE / 2)).all():
        raise ValueError("Expected positive, in-band fault frequencies and valid bearing geometry.")
    bandpass = signal.butter(4, (430, 960), btype="bandpass", fs=SAMPLE_RATE, output="sos")
    window = signal.windows.hann(SAMPLE_RATE - 2 * EDGE_SAMPLES, sym=False).astype(np.float32)
    time = np.arange(window.size, dtype=np.float32) / SAMPLE_RATE
    batches = []
    for first in range(0, len(machines), BATCH_SIZE):
        batch = slice(first, first + BATCH_SIZE)
        samples = np.asarray(waveforms[batch], dtype=np.float32)
        if not np.isfinite(samples).all():
            raise ValueError(f"Non-finite waveform in batch starting at {first}.")
        batches.append(_batch_features(samples, fault_hz[batch], bandpass, window, time))
    return pd.concat(batches, ignore_index=True)

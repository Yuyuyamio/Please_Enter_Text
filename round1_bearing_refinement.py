"""Measure persistence of bearing impacts across cycles and carrier bands."""

import numpy as np
import pandas as pd
from scipy import fft, signal

from round1_signal import (
    BIN_HZ,
    POWER_FLOOR,
    SAMPLE_RATE,
    _log_power,
    _spectral_lines,
    _spectrum,
)


FAULT_COLUMNS = ["bpfo_order", "bpfi_order", "bsf_order"]
FAULT_NAMES = ("bpfo", "bpfi", "ball")
CARRIER_BANDS = ((400, 780), (550, 920), (640, 1000))
BATCH_SIZE = 256
EDGE_SAMPLES = 24


def _row_interpolate(values, positions):
    positions = positions.clip(0, values.shape[1] - 1)
    left = positions.astype(np.int32)
    right = np.minimum(left + 1, values.shape[1] - 1)
    rows = np.arange(len(values)).reshape((-1,) + (1,) * (positions.ndim - 1))
    fraction = positions - left
    return (1 - fraction) * values[rows, left] + fraction * values[rows, right]


def _squared_envelope(samples, bandpass):
    filtered = signal.sosfiltfilt(bandpass, samples, axis=1).astype(np.float32)
    return np.abs(signal.hilbert(filtered, axis=1)) ** 2


def _repeat_scores(squared_envelope, fault_hz):
    # The overlap copy used by filtfilt depends on edge values, so omit a
    # short edge margin before measuring the repetition of the envelope.
    trimmed = squared_envelope[:, EDGE_SAMPLES:-EDGE_SAMPLES]
    centered = trimmed - trimmed.mean(axis=1, keepdims=True)
    n = centered.shape[1]
    coefficients = fft.rfft(centered, n=2 * SAMPLE_RATE, axis=1)
    covariance = fft.irfft(np.abs(coefficients) ** 2, axis=1)[:, :n]
    normalizer = np.maximum(covariance[:, :1], POWER_FLOOR)
    autocorr = (covariance / normalizer) * (n / np.arange(n, 0, -1))

    nominal_period = SAMPLE_RATE / fault_hz
    # All repetitions of any one candidate have the same fractional period
    # correction. Compare in-phase lags with nearby out-of-phase controls.
    periods = nominal_period[:, :, None, None] * np.array([0.985, 0.9925, 1.0, 1.0075, 1.015])[None, None, :, None]
    cycles = np.arange(1, 5)
    in_phase = _row_interpolate(autocorr, periods * cycles)
    before = _row_interpolate(autocorr, periods * (cycles - 0.25))
    after = _row_interpolate(autocorr, periods * (cycles + 0.25))
    contrast = in_phase - 0.5 * (before + after)
    score = contrast.mean(axis=-1)
    best = score.argmax(axis=-1, keepdims=True)
    repeat = np.take_along_axis(score, best, axis=-1)[..., 0]
    late = np.take_along_axis(contrast[..., 2:].mean(axis=-1), best, axis=-1)[..., 0]
    return repeat, late


def _harmonic_comb(power, fault_hz):
    # A shared candidate offset keeps unrelated neighboring peaks from being
    # counted as harmonics of the same impact train.
    harmonics = np.arange(1, 4)
    target = fault_hz[:, :, None] * harmonics
    limit = SAMPLE_RATE / 2 - 16
    valid = target <= limit
    centers = target.clip(max=limit).reshape(len(power), -1)
    peak, _, contrast = _spectral_lines(power, centers)
    noise_log_power = (_log_power(peak) - contrast).reshape(target.shape)

    radius_hz = 0.75 + 0.008 * fault_hz
    offsets = radius_hz[:, :, None] * np.linspace(-1.0, 1.0, 9)
    grid = (fault_hz[:, :, None] + offsets)[..., None] * harmonics
    line_log_power = _row_interpolate(_log_power(power), grid / BIN_HZ)
    weights = valid * np.array([1.0, 0.65, 0.35])
    evidence = (line_log_power - noise_log_power[:, :, None, :]).clip(min=0)
    support = (evidence * weights[:, :, None, :]).sum(axis=-1) / weights.sum(axis=-1, keepdims=True)
    return support.max(axis=-1)


def _batch_features(samples, fault_hz, broad_filter, carrier_filters, window):
    broad_envelope = _squared_envelope(samples, broad_filter)
    repeat, late_repeat = _repeat_scores(broad_envelope, fault_hz)
    comb = _harmonic_comb(_spectrum(broad_envelope, window), fault_hz)

    powers = []
    contrasts = []
    for carrier_filter in carrier_filters:
        envelope = _squared_envelope(samples, carrier_filter)
        peak, _, contrast = _spectral_lines(_spectrum(envelope, window), fault_hz, extra_tolerance_hz=0.5)
        powers.append(peak)
        contrasts.append(contrast)
    best_peaks = _log_power(np.maximum.reduce(powers))
    best_contrasts = np.maximum.reduce(contrasts)

    features = {}
    for index, name in enumerate(FAULT_NAMES):
        features[f"br_{name}_repeat"] = repeat[:, index]
        features[f"br_{name}_late_repeat"] = late_repeat[:, index]
        features[f"br_{name}_comb"] = comb[:, index]
        features[f"br_{name}_carrier_log_peak"] = best_peaks[:, index]
        features[f"br_{name}_carrier_contrast"] = best_contrasts[:, index]

    median, p95, p99 = np.quantile(broad_envelope, [0.5, 0.95, 0.99], axis=1)
    features["br_envelope_p95_over_median"] = _log_power(p95) - _log_power(median)
    features["br_envelope_p99_over_p95"] = _log_power(p99) - _log_power(p95)
    # Repeated impacts affect several time windows. An isolated process knock
    # can produce a tall envelope peak and concentrate most of the energy.
    chunk_means = broad_envelope.reshape(-1, 8, SAMPLE_RATE // 8).mean(axis=-1)
    features["br_envelope_chunk_variation"] = chunk_means.std(axis=1) / np.maximum(
        chunk_means.mean(axis=1), POWER_FLOOR
    )
    return pd.DataFrame(features, dtype=np.float32)


def extract_bearing_refinement(
    waveforms: np.ndarray, machines: pd.DataFrame, bearings: pd.DataFrame
) -> pd.DataFrame:
    """Build bearing-specific cyclic evidence in the input machine row order."""
    if waveforms.shape != (len(machines), SAMPLE_RATE) or len(machines) == 0:
        raise ValueError("Expected one 2048-sample vibration row per machine.")
    lookup = bearings.set_index("bearing_model", verify_integrity=True)
    geometry = lookup.reindex(machines["bearing_model"])[FAULT_COLUMNS].to_numpy(dtype=np.float32)
    geometry[:, 2] *= 2  # Ball impacts occur twice per ball rotation.
    shaft_hz = machines["rpm"].to_numpy(dtype=np.float32) / 60
    fault_hz = geometry * shaft_hz[:, None]
    if not (np.isfinite(fault_hz) & (fault_hz > 0) & (fault_hz < SAMPLE_RATE / 2 - 16)).all():
        raise ValueError("Missing bearing geometry or fault frequencies outside the analysis range.")

    broad_filter = signal.butter(4, (400, 1000), btype="bandpass", fs=SAMPLE_RATE, output="sos")
    carrier_filters = [
        signal.butter(4, band, btype="bandpass", fs=SAMPLE_RATE, output="sos")
        for band in CARRIER_BANDS
    ]
    window = signal.windows.hann(SAMPLE_RATE, sym=False).astype(np.float32)
    groups = []
    for start in range(0, len(machines), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        samples = np.asarray(waveforms[batch], dtype=np.float32)
        if not np.isfinite(samples).all():
            raise ValueError(f"Non-finite signal samples in the batch starting at row {start}.")
        groups.append(_batch_features(samples, fault_hz[batch], broad_filter, carrier_filters, window))
    return pd.concat(groups, ignore_index=True)

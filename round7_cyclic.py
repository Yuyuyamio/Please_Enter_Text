"""Measure fault-order sideband coherence separately across carrier bands."""

from itertools import pairwise

import numpy as np
import pandas as pd
from scipy import fft, ndimage, signal
from round1_signal import SAMPLE_RATE


CARRIER_EDGES = (180, 380, 550, 730, 900, 1024)
CONTROL_SHIFTS = (0, -15, -9, 9, 15)
FAULTS = ("bpfo", "bpfi", "ball")


def _cyclic_centers(samples, fault_hz, window, *, with_support=False):
    n = len(samples)
    halves = samples.reshape(n, 2, -1)
    halves -= halves.mean(axis=-1, keepdims=True)
    spectrum = fft.rfft(halves * window, n=SAMPLE_RATE, axis=-1)
    floor = ndimage.uniform_filter1d(np.abs(spectrum) ** 2, size=23, axis=-1)
    spectrum /= np.sqrt(np.maximum(floor, np.float32(1e-12)))
    spectrum *= np.minimum(1.0, 3.0 / np.maximum(np.abs(spectrum), 1e-6))
    width = 0.75 + 0.008 * fault_hz
    offsets = width[..., None] * np.linspace(-1.0, 1.0, 5, dtype=np.float32)
    trial_grid = fault_hz[:, :, None, None] + np.asarray(CONTROL_SHIFTS)[None, None, :, None]
    shifts = np.rint(trial_grid + offsets[:, :, None, :]).astype(np.int32).reshape(n, -1)

    # The interpolated FFT grid is 1 Hz. Use pairs on 2 Hz spacing.
    bins = np.arange(41, 1024, 2, dtype=np.int32)
    second_bins = shifts[..., None] + bins
    partner = spectrum[np.arange(n)[:, None, None, None], np.arange(2)[None, :, None, None],
                       second_bins[:, None, :, :].clip(0, 1024)]
    reference = spectrum[:, :, None, bins]
    product = partner * reference.conj()
    energy = (np.abs(partner) ** 2 + np.abs(reference) ** 2) / 2.0
    padding = ((0, 0), (0, 0), (0, 0), (1, 0))
    prefix = np.pad(np.cumsum(product, axis=-1), padding)
    total = np.pad(np.cumsum(energy, axis=-1), padding)
    profiles, supports = [], []
    for lo, hi in pairwise(CARRIER_EDGES):
        # Both sidebands stay between 41 and 1010 Hz; their center lies in the carrier band.
        lo_bin = np.searchsorted(bins, lo - shifts / 2.0)
        hi_bin = np.maximum(lo_bin, np.searchsorted(bins, np.minimum(hi - shifts / 2.0, 1011 - shifts)))
        start, stop = lo_bin[:, None, :, None], hi_bin[:, None, :, None]
        numerator = np.take_along_axis(prefix, stop, axis=-1) - np.take_along_axis(prefix, start, axis=-1)
        denominator = np.take_along_axis(total, stop, axis=-1) - np.take_along_axis(total, start, axis=-1)
        coherence = (numerator / np.maximum(denominator, 1e-6))[..., 0]
        phase = 1 - 2 * (shifts % 2)  # Correct the half-second phase shift.
        align = (coherence[:, 0] * coherence[:, 1].conj()).real * phase
        count = hi_bin - lo_bin
        score = np.where(count >= 8, np.sqrt(np.maximum(align, 0.0) * count), 0.0)
        windows = (n, len(FAULTS), len(CONTROL_SHIFTS), -1)
        if with_support:
            pair_peak = count.reshape(windows).max(axis=-1)
            score = np.where(count >= 8, score, -np.inf)
            peak = score.reshape(windows).max(axis=-1)
            profiles.append(np.where(pair_peak >= 8, peak, np.nan))
            supports.append(pair_peak)
        else:
            profiles.append(score.reshape(windows).max(axis=-1))
    profiles = np.stack(profiles, axis=-1)
    return (profiles, np.stack(supports, axis=-1)) if with_support else profiles


def extract_cyclic_features(waveforms, machines, bearings):
    """Return carrier-specific cyclic evidence against nearby off-order frequencies."""
    if waveforms.shape != (len(machines), SAMPLE_RATE) or not len(machines):
        raise ValueError("Waveform shape and machine rows do not match.")
    geometry = bearings.set_index("bearing_model", verify_integrity=True).reindex(machines["bearing_model"])
    faults = geometry[["bpfo_order", "bpfi_order", "bsf_order"]].to_numpy(dtype=np.float32).copy()
    faults[:, 2] *= 2.0
    faults *= machines["rpm"].to_numpy(dtype=np.float32)[:, None] / 60.0
    if not (np.isfinite(faults) & (faults > 18) & (faults < 480)).all():
        raise ValueError("Unexpected fault frequencies.")
    window = signal.windows.hann(SAMPLE_RATE // 2, sym=False).astype(np.float32)
    blocks = []
    for i in range(0, len(machines), 32):
        rows = slice(i, i + 32)
        samples = np.array(waveforms[rows], dtype=np.float32, copy=True)
        if not np.isfinite(samples).all():
            raise ValueError("Non-finite waveform.")
        values = _cyclic_centers(samples, faults[rows], window)
        observed = values[:, :, 0, :]
        contrast = np.log1p(observed) - np.median(np.log1p(values[:, :, 1:, :]), axis=2)
        result = {}
        for j, (lo, hi) in enumerate(pairwise(CARRIER_EDGES)):
            best = contrast[:, :, j].argmax(axis=1)
            result[f"cyc_{lo}_{hi}_contrast"] = contrast[:, :, j].max(axis=1)
            result[f"cyc_{lo}_{hi}_observed"] = observed[np.arange(len(samples)), best, j]
        for j, fault in enumerate(FAULTS):
            result[f"cyc_{fault}_max_contrast"] = contrast[:, j, :].max(axis=1)
        blocks.append(pd.DataFrame(result, dtype=np.float32))
    return pd.concat(blocks, ignore_index=True)

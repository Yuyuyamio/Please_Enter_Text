"""Represent unsupported cyclic trials as missing and keep their support for auditing."""

from itertools import pairwise

import numpy as np
import pandas as pd
from scipy import signal

from round7_cyclic import CARRIER_EDGES, FAULTS, SAMPLE_RATE, _cyclic_centers


MIN_CONTROL_WINDOWS = 2


def _valid_max(values, axis):
    peak = np.where(np.isfinite(values), values, -np.inf).max(axis=axis)
    return np.where(np.isfinite(peak), peak, np.nan)


def extract_supported_cyclic(waveforms, machines, bearings):
    if waveforms.shape != (len(machines), SAMPLE_RATE) or not len(machines):
        raise ValueError("Waveform shape and machine metadata do not match.")
    table = bearings.set_index("bearing_model", verify_integrity=True).reindex(machines["bearing_model"])
    hz = table[["bpfo_order", "bpfi_order", "bsf_order"]].to_numpy(dtype=np.float32).copy()
    hz[:, 2] *= 2
    hz *= machines["rpm"].to_numpy(dtype=np.float32)[:, None] / 60
    if not (np.isfinite(hz) & (hz > 18) & (hz < 480)).all():
        raise ValueError("Unexpected bearing fault frequencies.")
    window = signal.windows.hann(SAMPLE_RATE // 2, sym=False).astype(np.float32)
    features, audit = [], []
    for first in range(0, len(waveforms), 32):
        rows = slice(first, first + 32)
        samples = np.array(waveforms[rows], dtype=np.float32, copy=True)
        if not np.isfinite(samples).all():
            raise ValueError("Non-finite vibration samples.")
        values, pairs = _cyclic_centers(samples, hz[rows], window, with_support=True)
        observed = values[:, :, 0, :]
        controls = np.log1p(values[:, :, 1:, :])
        median = np.ma.median(np.ma.masked_invalid(controls), axis=2).filled(np.nan)
        contrast = np.log1p(observed) - median
        contrast[np.isfinite(controls).sum(axis=2) < MIN_CONTROL_WINDOWS] = np.nan
        columns, counts = {}, {}
        for band, (lo, hi) in enumerate(pairwise(CARRIER_EDGES)):
            prefix = f"cyc8_{lo}_{hi}"
            measure = contrast[:, :, band]
            valid = np.isfinite(measure)
            winner = np.where(valid, measure, -np.inf).argmax(axis=1)
            paired_observed = observed[np.arange(len(samples)), winner, band]
            columns[f"{prefix}_contrast"] = _valid_max(measure, axis=1)
            columns[f"{prefix}_observed"] = np.where(
                valid.any(axis=1), paired_observed, _valid_max(observed[:, :, band], axis=1)
            )
            counts[f"{prefix}_supported_geometry"] = (pairs[:, :, 0, band] >= 8).sum(axis=1)
            counts[f"{prefix}_max_target_pairs"] = pairs[:, :, 0, band].max(axis=1)
        for i, name in enumerate(FAULTS):
            columns[f"cyc8_{name}_max_contrast"] = _valid_max(contrast[:, i, :], axis=1)
        features.append(pd.DataFrame(columns, dtype=np.float32))
        audit.append(pd.DataFrame(counts))
    matrix, support = (pd.concat(group, ignore_index=True) for group in (features, audit))
    if np.isinf(matrix.to_numpy()).any():
        raise ValueError("Unexpected infinite spectral scores.")
    for lo, hi in pairwise(CARRIER_EDGES):
        prefix = f"cyc8_{lo}_{hi}"
        unsupported = support[f"{prefix}_supported_geometry"].eq(0)
        if not matrix[f"{prefix}_observed"].isna().equals(unsupported):
            raise ValueError(f"Geometric support and missing measurements differ for {prefix}.")
        if not matrix.loc[unsupported, f"{prefix}_contrast"].isna().all():
            raise ValueError(f"Contrasts on unsupported rows must remain missing for {prefix}.")
    return matrix, support

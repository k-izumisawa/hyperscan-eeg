"""Helpers for exploratory continuous-phase window analyses."""
from __future__ import annotations

import mne
import numpy as np
from scipy.signal import hilbert


def surrogate_starts(length, start, window_samples, sfreq, count, rng):
    """Select non-overlapping partner windows on a one-second grid."""
    starts = np.arange(0, length - window_samples + 1, max(1, round(sfreq)))
    eligible = starts[np.abs(starts - start) >= window_samples]
    if len(eligible) > count:
        eligible = rng.choice(eligible, count, replace=False)
    return np.sort(eligible)


def filtered_unit_phases(raw: mne.io.BaseRaw, band) -> tuple[np.ndarray, float]:
    """Filter continuous EEG before extracting windows and return unit phases."""
    sfreq = float(raw.info["sfreq"])
    data = raw.get_data(picks="eeg")
    kernel = mne.filter.create_filter(
        None, sfreq, band.fmin, band.fmax, method="fir", phase="zero",
        fir_design="firwin", verbose=False,
    )
    filtered = mne.filter.filter_data(
        data, sfreq, band.fmin, band.fmax, method="fir", phase="zero",
        fir_design="firwin", pad="reflect_limited", verbose=False,
    )
    analytic = hilbert(filtered, axis=1)
    amplitude = np.abs(analytic)
    if np.any(amplitude == 0) or not np.isfinite(amplitude).all():
        raise ValueError("Analytic signal contains zero amplitude or non-finite data")
    return (analytic / amplitude).astype(np.complex64), len(kernel) / (2 * sfreq)

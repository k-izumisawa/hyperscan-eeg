"""Trial-wise EEG QC for a triad; thresholds are explicitly provisional.

Inputs must already be aligned in time: this module does not synchronize devices.
All participants share one keep/drop decision for each nominal time window.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import mne

from .phase import make_pseudo_trial_epochs


@dataclass(frozen=True)
class EpochQCConfig:
    rms_uv: float = 50.0
    peak_to_peak_uv: float = 150.0
    max_abs_uv: float = 100.0
    max_step_uv: float = 50.0
    max_bad_channels_per_subject: int = 2
    min_epochs: int = 3

    def __post_init__(self) -> None:
        if any(not np.isfinite(v) or v <= 0 for v in (self.rms_uv, self.peak_to_peak_uv, self.max_abs_uv, self.max_step_uv)):
            raise ValueError("QC thresholds must be finite positive values in microvolts")
        if self.max_bad_channels_per_subject < 0 or self.min_epochs < 2:
            raise ValueError("Invalid QC channel limit or minimum epoch count")


def assess_triad_epochs(
    raws: list[mne.io.BaseRaw],
    subjects: list[int],
    epoch_length: float,
    config: EpochQCConfig,
    permanent_bads: dict[int, list[str]] | None = None,
    apply: bool = False,
) -> tuple[list[mne.Epochs] | None, pd.DataFrame]:
    """Flag each channel/epoch, interpolate locally, and jointly reject windows.

    RMS is uncentered; amplitudes are converted from volts to microvolts. The
    pre-existing permanent interpolations are excluded from independent QC and
    from the source set if local re-interpolation is necessary.
    """
    if len(raws) != 3 or len(set(subjects)) != 3 or len(subjects) != 3:
        raise ValueError("Exactly three distinct participants are required")
    sfreq = raws[0].info["sfreq"]
    if any(raw.info["sfreq"] != sfreq or raw.ch_names != raws[0].ch_names for raw in raws):
        raise ValueError("Participants must have matching sampling rates and channel order")
    if any(raw.info["bads"] for raw in raws):
        raise ValueError("Unresolved bad channels in input FIF: interpolate during preprocessing first")
    permanent_bads = permanent_bads or {}
    for subject, raw in zip(subjects, raws):
        unknown = set(permanent_bads.get(subject, [])) - set(raw.ch_names)
        if unknown:
            raise ValueError(f"Unknown permanent bad channels for sub{subject}: {sorted(unknown)}")

    samples = min(raw.n_times for raw in raws)
    cropped = [raw.copy().crop(tmin=0, tmax=(samples - 1) / sfreq) for raw in raws]
    epochs = [make_pseudo_trial_epochs(raw, epoch_length) for raw in cropped]
    relative_events = [ep.events[:, 0] - raw.first_samp for ep, raw in zip(epochs, cropped)]
    if any(not np.array_equal(relative_events[0], other) for other in relative_events[1:]):
        raise ValueError("Epoch sample positions differ between participants")
    arrays = [ep.get_data(copy=True) for ep in epochs]
    rows = []
    keep = []
    for i in range(len(epochs[0])):
        flagged_per_subject = []
        epoch_rows = []
        nonfinite_reconstructed = False
        for j, (subject, ep, data) in enumerate(zip(subjects, epochs, arrays)):
            uv = data[i] * 1e6
            with np.errstate(invalid="ignore", over="ignore"):
                values = np.stack((np.sqrt(np.mean(uv ** 2, axis=1)), np.ptp(uv, axis=1),
                                   np.max(np.abs(uv), axis=1), np.max(np.abs(np.diff(uv, axis=1)), axis=1)), axis=1)
            bad = []
            permanent = set(permanent_bads.get(subject, []))
            for channel, metrics in zip(ep.ch_names, values):
                reasons = [name for name, value, threshold in zip(
                    ("rms", "peak_to_peak", "max_abs", "max_step"), metrics,
                    (config.rms_uv, config.peak_to_peak_uv, config.max_abs_uv, config.max_step_uv))
                    if not np.isfinite(value) or value >= threshold]
                reconstructed = channel in permanent
                if reconstructed and not np.isfinite(metrics).all():
                    nonfinite_reconstructed = True
                if reasons and not reconstructed:
                    bad.append(channel)
                epoch_rows.append({"epoch": i, "start_seconds": relative_events[j][i] / sfreq,
                    "duration_seconds": data.shape[-1] / sfreq, "subject": subject, "channel": channel,
                    "rms_uv": metrics[0], "peak_to_peak_uv": metrics[1], "max_abs_uv": metrics[2],
                    "max_step_uv": metrics[3], "reasons": "|".join(reasons),
                    "previously_interpolated": reconstructed, "flagged": bool(reasons) and not reconstructed})
            flagged_per_subject.append(bad)
        dropped = nonfinite_reconstructed or any(len(bad) > config.max_bad_channels_per_subject for bad in flagged_per_subject)
        for row in epoch_rows:
            row["decision"] = "drop" if dropped else ("interpolate" if any(flagged_per_subject) else "keep")
        rows.extend(epoch_rows)
        if dropped:
            continue
        keep.append(i)
        if apply:
            for j, bad in enumerate(flagged_per_subject):
                if bad:
                    instance = epochs[j][i:i+1].copy()
                    instance.info["bads"] = list(dict.fromkeys(permanent_bads.get(subjects[j], []) + bad))
                    instance.interpolate_bads(reset_bads=True, verbose=False)
                    arrays[j][i] = instance.get_data(copy=True)[0]
    report = pd.DataFrame(rows)
    if not apply:
        return None, report
    if len(keep) < config.min_epochs:
        return None, report
    result = []
    for ep, data in zip(epochs, arrays):
        result.append(mne.EpochsArray(data[keep], ep.info.copy(), events=ep.events[keep],
                                     event_id=ep.event_id, tmin=ep.tmin, baseline=None, verbose=False))
    return result, report

"""Plot selected flagged epochs with neighboring channels; does not alter EEG."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from configs.gattai_hyperscan_study import DESIGN, PATHS  # noqa: E402
from hyperscan_eeg.pipeline import _load_segments  # noqa: E402


EXAMPLES = (
    (7, 1, "sub07_09_s01_20261031_preview", "state_both_unfused_01", "CP2", ("CP1", "C4", "P4", "Cz", "Pz")),
    (7, 2, "sub07_09_s02_20261031_preview", "state_own_team_fused_01", "FT9", ("F7", "T7", "FC5", "F3", "C3")),
    (11, 3, "sub10_12_s03_20261031_preview", "state_both_unfused_01", "CP1", ("C3", "P3", "CP2", "Cz", "Pz")),
    (10, 3, "sub10_12_s03_20261031_preview", "event_own_special_01", "CP2", ("CP1", "C4", "P4", "Cz", "Pz")),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summaries = []
    for subject, session, run, segment_name, target, neighbors in EXAMPLES:
        report_path = Path("data/qc_runs") / run / "qc" / segment_name / "alpha_channel_epoch.csv"
        report = pd.read_csv(report_path)
        candidates = report[(report.subject == subject) & (report.channel == target) & (report.flagged)]
        if candidates.empty:
            raise ValueError(f"No flagged epoch: {subject}, {session}, {segment_name}, {target}")
        row = candidates.loc[candidates.peak_to_peak_uv.idxmax()]
        source = PATHS.preprocessed_file(subject, "speaking", session)
        raw = mne.io.read_raw_fif(source, preload=True, verbose=False)
        segment = _load_segments(source, None, DESIGN.state_event_plans["speaking"])[segment_name]
        sfreq = raw.info["sfreq"]
        epoch_start = (segment.first_samp - raw.first_samp) / sfreq + float(row.start_seconds)
        epoch_end = epoch_start + float(row.duration_seconds)
        start = max(0, int(round((epoch_start - 2) * sfreq)))
        stop = min(raw.n_times, int(round((epoch_end + 2) * sfreq)))
        channels = [target, *[ch for ch in neighbors if ch in raw.ch_names]]
        data = raw.get_data(picks=channels, start=start, stop=stop) * 1e6
        times = np.arange(start, stop) / sfreq
        limit = max(125.0, np.ceil(np.max(np.abs(data)) / 25) * 25)
        fig, axes = plt.subplots(len(channels), 1, sharex=True, sharey=True, figsize=(12, 10), constrained_layout=True)
        for index, (ax, channel, signal) in enumerate(zip(axes, channels, data)):
            ax.axvspan(epoch_start, epoch_end, color="orange", alpha=.16, label="QC epoch")
            ax.axhline(100, color="red", linestyle="--", linewidth=.7)
            ax.axhline(-100, color="red", linestyle="--", linewidth=.7)
            ax.plot(times, signal, lw=.65, color="firebrick" if index == 0 else "#264b76")
            ax.set_ylim(-limit, limit)
            ax.set_ylabel(f"{channel}\nµV")
            ax.grid(alpha=.2)
        axes[-1].set_xlabel("Time from preprocessed FIF start (s)")
        fig.suptitle(f"sub{subject:02d} session{session:02d} | {segment_name} | alpha QC epoch {int(row.epoch)}\n"
            f"{target}: RMS {row.rms_uv:.1f}, P-P {row.peak_to_peak_uv:.1f}, "
            f"max abs {row.max_abs_uv:.1f}, max step {row.max_step_uv:.1f} µV | {row.reasons}\n"
            "Orange: QC window; dashed red: ±100 µV (provisional max-abs threshold)", fontsize=11)
        filename = f"sub{subject:02d}_session{session:02d}_{segment_name}_{target}_epoch{int(row.epoch):02d}.png"
        fig.savefig(args.output_dir / filename, dpi=150)
        plt.close(fig)
        summaries.append({"subject": subject, "session": session, "segment": segment_name,
            "channel": target, "epoch": int(row.epoch), "fif_start_seconds": epoch_start,
            "fif_end_seconds": epoch_end, "rms_uv": row.rms_uv, "peak_to_peak_uv": row.peak_to_peak_uv,
            "max_abs_uv": row.max_abs_uv, "max_step_uv": row.max_step_uv,
            "reasons": row.reasons, "figure": filename, "selection": "largest peak-to-peak among flagged target-channel epochs"})
    pd.DataFrame(summaries).to_csv(args.output_dir / "examples.csv", index=False)
    print(f"Saved {len(summaries)} waveform examples to {args.output_dir}")


if __name__ == "__main__":
    main()

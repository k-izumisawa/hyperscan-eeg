"""Compute between-team fake-pair PLV and channel-pair boxplots.

Each subject in group A is paired once with each subject in group B. Corresponding
state/event segments are aligned at their own starts; these are not simultaneous
recordings. The existing uncorrected pseudo-epoch PLV estimator is reused.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from configs.gattai_hyperscan_study import DESIGN, FREQ_BANDS, PATHS  # noqa: E402
from hyperscan_eeg import connectivity, phase, pipeline  # noqa: E402
from hyperscan_eeg.logging_utils import setup_logging  # noqa: E402


def create_figures(records: list[dict], output_dir: Path, session_a: int, session_b: int) -> None:
    rows = pd.DataFrame(records)
    succeeded = rows[rows.status == "ok"]
    for segment in sorted(succeeded.segment.unique()):
        selected = succeeded[succeeded.segment == segment]
        fig, axes = plt.subplots(len(FREQ_BANDS), 1, figsize=(14, 16), sharey=True, constrained_layout=True)
        for ax, band in zip(axes, FREQ_BANDS):
            band_rows = selected[selected.band == band.name].sort_values(["subject_a", "subject_b"])
            data, labels = [], []
            for row in band_rows.itertuples():
                data.append(pd.read_csv(row.output_file, index_col=0).to_numpy().ravel())
                labels.append(f"{row.subject_a:02d}-{row.subject_b:02d}\n(n={int(row.epoch_count)})")
            if data:
                boxes = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=True,
                    flierprops={"marker": ".", "markersize": 1, "alpha": .18})
                for box in boxes["boxes"]:
                    box.set(facecolor="#5a91bd", alpha=.75)
            ax.set_ylim(0, 1)
            ax.set_ylabel(f"{band.name}\nPLV")
            ax.grid(axis="y", alpha=.25)
        axes[-1].set_xlabel("Fake pair: sub A - sub B; n = number of pseudo-epochs")
        fig.suptitle(f"Between-team fake-pair PLV across electrode pairs | {segment}\n"
            f"sub07–09 session {session_a:02d} × sub10–12 session {session_b:02d}; "
            "not simultaneous; starts aligned by segment", fontsize=13)
        fig.savefig(output_dir / f"fake_pair_boxplot_{segment}.png", dpi=170)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory")
    parser.add_argument("--session-a", type=int, required=True)
    parser.add_argument("--session-b", type=int, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    setup_logging(log_file=args.output_dir / "analysis.log")
    log = logging.getLogger(__name__)
    paths = replace(PATHS, preprocessed_dir=args.preprocessed_dir)
    subjects_a, subjects_b = (7, 8, 9), (10, 11, 12)
    plan = DESIGN.state_event_plans["speaking"]
    segments_a = {s: pipeline._load_segments(paths.preprocessed_file(s, "speaking", args.session_a), None, plan) for s in subjects_a}
    segments_b = {s: pipeline._load_segments(paths.preprocessed_file(s, "speaking", args.session_b), None, plan) for s in subjects_b}
    metadata = {"group_a": subjects_a, "session_a": args.session_a, "group_b": subjects_b,
        "session_b": args.session_b, "input_dir": str(args.preprocessed_dir), "method": "plv",
        "created": datetime.now().isoformat(), "epoch_qc_applied": False,
        "warning": "Non-simultaneous cross-team pairs; segment starts aligned, truncated to shorter segment. "
                   "Epoch count can differ by pair and from real pairs; this is not a significance test."}
    (args.output_dir / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = []
    for a in subjects_a:
        for b in subjects_b:
            all_labels = set(segments_a[a]) | set(segments_b[b])
            for label in sorted(all_labels):
                if label not in segments_a[a] or label not in segments_b[b]:
                    rows.append({"subject_a": a, "subject_b": b, "segment": label,
                                 "status": "missing_segment", "error": "segment absent in one recording"})
                    log.warning("Missing segment %s for fake pair %s-%s", label, a, b)
                    continue
                combined, sfreq = phase.combine_dyad_raw(segments_a[a][label], segments_b[b][label])
                for band in FREQ_BANDS:
                    row = {"subject_a": a, "session_a": args.session_a, "subject_b": b, "session_b": args.session_b,
                        "segment": label, "band": band.name, "duration_seconds": combined.times[-1]}
                    try:
                        freqs = band.freqs()
                        cycles = np.clip(freqs / 2, connectivity._MIN_CYCLES, connectivity._MAX_CYCLES)
                        length = connectivity._determine_epoch_length(freqs, cycles, combined.times[-1],
                            connectivity._CORE_SECONDS, connectivity._MIN_EPOCHS, "plv")
                        epochs = phase.make_pseudo_trial_epochs(combined, length)
                        row.update(epoch_seconds=length, epoch_count=len(epochs))
                        log.info("fake pair %s-%s / %s / %s: %d epochs", a, b, label, band.name, len(epochs))
                        matrix = connectivity.compute_band_connectivity(combined, sfreq, freqs)
                        values = matrix.to_numpy()
                        if not np.isfinite(values).all() or np.any((values < -1e-8) | (values > 1 + 1e-8)):
                            raise ValueError("Invalid PLV matrix")
                        path = args.output_dir / "matrices" / label / f"fake_sub{a:02d}_s{args.session_a:02d}_sub{b:02d}_s{args.session_b:02d}_{band.name}.csv"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        matrix.to_csv(path)
                        row.update(status="ok", output_file=str(path), mean_plv=float(values.mean()),
                            median_plv=float(np.median(values)), std_plv=float(values.std()),
                            min_plv=float(values.min()), max_plv=float(values.max()), n_channel_pairs=int(values.size))
                    except (ValueError, RuntimeError) as exc:
                        log.exception("Failed fake pair %s-%s / %s / %s", a, b, label, band.name)
                        row.update(status="error", error=str(exc))
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(args.output_dir / "fake_pair_summary.csv", index=False)
    if any(row["status"] == "ok" for row in rows):
        create_figures(rows, args.output_dir, args.session_a, args.session_b)
    log.info("Finished %d results, %d errors", len(rows), sum(row["status"] != "ok" for row in rows))


if __name__ == "__main__":
    main()

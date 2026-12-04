"""Match temporal coverage and pseudo-epoch count for real and fake pairs.

For each state/event, all six recordings are truncated to the shortest segment.
All 3 + 3 real and 9 cross-team pairs then use the same consecutive epochs and
the same band parameters. No epoch-level rejection is applied. Pair-mean PLV
and real-minus-fake differences are descriptive, not inferential statistics.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
from itertools import combinations, product
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from configs.gattai_hyperscan_study import DESIGN, FREQ_BANDS, PATHS  # noqa: E402
from hyperscan_eeg import connectivity, phase, pipeline  # noqa: E402
from hyperscan_eeg.logging_utils import setup_logging  # noqa: E402


def paired_groups(group_a: tuple[int, ...], group_b: tuple[int, ...]):
    return (
        [("real_a", a, b) for a, b in combinations(group_a, 2)]
        + [("real_b", a, b) for a, b in combinations(group_b, 2)]
        + [("fake", a, b) for a, b in product(group_a, group_b)]
    )


def make_summaries(rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(rows)
    summary = []
    for (segment, band), part in frame.groupby(["segment", "band"], sort=False):
        # Never present an incomplete set of pairs as the planned comparison.
        part = part[part.status == "ok"]
        counts = part.groupby("pair_type").size().to_dict()
        if counts != {"fake": 9, "real_a": 3, "real_b": 3}:
            continue
        if part.epoch_count.nunique() != 1 or part.epoch_samples.nunique() != 1:
            raise ValueError(f"Mismatched epoch count or duration in {segment} / {band}")
        controls = part.loc[part.pair_type == "fake", "mean_plv"]
        for kind in ("real_a", "real_b", "fake"):
            values = part.loc[part.pair_type == kind, "mean_plv"]
            summary.append({"segment": segment, "band": band, "pair_type": kind,
                "epoch_count": int(part.epoch_count.iloc[0]),
                "epoch_seconds": float(part.epoch_seconds.iloc[0]),
                "n_pairs": len(values), "mean_of_pair_means": float(values.mean()),
                "median_of_pair_means": float(values.median()),
                "sd_of_pair_means": float(values.std(ddof=0)),
                "min_pair_mean": float(values.min()), "max_pair_mean": float(values.max()),
                "mean_difference_from_fake": float(values.mean() - controls.mean()) if kind != "fake" else 0.0})
    return frame, pd.DataFrame(summary)


def plot_comparison(frame: pd.DataFrame, output: Path, session_a: int, session_b: int) -> None:
    segments = [x for x in ("state_both_unfused_01", "state_own_team_fused_01", "event_own_special_01")
                if x in set(frame.segment)]
    complete = frame[frame.status == "ok"]
    if not segments or complete.empty:
        return
    colors = {"real_a": "#2878b5", "real_b": "#41a678", "fake": "#e38b3b"}
    fig, axes = plt.subplots(len(segments), 1, figsize=(16, 4.4 * len(segments)),
                             sharey=True, squeeze=False, constrained_layout=True)
    for ax, segment in zip(axes[:, 0], segments):
        for band_index, band in enumerate(FREQ_BANDS):
            band_rows = complete[(complete.segment == segment) & (complete.band == band.name)]
            for j, kind in enumerate(("real_a", "real_b", "fake")):
                values = band_rows.loc[band_rows.pair_type == kind, "mean_plv"].to_numpy()
                if not len(values):
                    continue
                pos = band_index + (j - 1) * .25
                box = ax.boxplot([values], positions=[pos], widths=.19, patch_artist=True,
                                 manage_ticks=False, showfliers=False,
                                 medianprops={"color": "black"})
                box["boxes"][0].set(facecolor=colors[kind], alpha=.75)
                ax.scatter(pos + np.linspace(-.055, .055, len(values)), values,
                           c=colors[kind], edgecolors="black", linewidths=.3, s=14, zorder=3)
        labels = []
        for band in FREQ_BANDS:
            vals = complete[(complete.segment == segment) & (complete.band == band.name)].epoch_count.unique()
            labels.append(f"{band.name}\n{int(vals[0])} epochs" if len(vals) == 1 else f"{band.name}\nmissing")
        ax.set_xticks(range(len(FREQ_BANDS)), labels)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean PLV per participant pair")
        ax.set_title(segment, loc="left")
        ax.grid(axis="y", alpha=.2)
    legend = [Patch(facecolor=colors["real_a"], label=f"Real sub07–09 session {session_a:02d} (3 pairs)"),
              Patch(facecolor=colors["real_b"], label=f"Real sub10–12 session {session_b:02d} (3 pairs)"),
              Patch(facecolor=colors["fake"], label="Cross-team fake (9 pairs)")]
    axes[0, 0].legend(handles=legend, loc="upper right", fontsize=9)
    fig.suptitle("Matched-epoch real vs fake pairs: distributions of pair-mean PLV\n"
                 "Epoch counts matched across all six recordings; pairs share participants", fontsize=13)
    fig.savefig(output / "matched_pair_mean_plv_comparison.png", dpi=170)
    plt.close(fig)


def plot_channel_pair_distributions(frame: pd.DataFrame, output: Path, session_a: int, session_b: int) -> None:
    """Show the 32x32 electrode-pair distributions separately for each pair."""
    complete = frame[frame.status == "ok"]
    colors = {"real_a": "#2878b5", "real_b": "#41a678", "fake": "#e38b3b"}
    order = {"real_a": 0, "real_b": 1, "fake": 2}
    for segment in sorted(complete.segment.unique()):
        fig, axes = plt.subplots(len(FREQ_BANDS), 1, figsize=(17, 17), sharey=True, constrained_layout=True)
        for ax, band in zip(axes, FREQ_BANDS):
            part = complete[(complete.segment == segment) & (complete.band == band.name)].copy()
            part["_order"] = part.pair_type.map(order)
            part = part.sort_values(["_order", "subject_a", "subject_b"])
            data, labels = [], []
            for row in part.itertuples():
                data.append(pd.read_csv(row.output_file, index_col=0).to_numpy().ravel())
                labels.append(f"{row.subject_a:02d}-{row.subject_b:02d}")
            if data:
                box = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=True,
                    flierprops={"marker": ".", "markersize": 1, "alpha": .15},
                    medianprops={"color": "black"})
                for patch, kind in zip(box["boxes"], part.pair_type):
                    patch.set(facecolor=colors[kind], alpha=.75)
            counts = part.epoch_count.unique()
            ax.set_ylabel(f"{band.name}\nPLV")
            ax.set_title(f"{int(counts[0])} matched epochs" if len(counts) == 1 else "Incomplete or mismatched", loc="right", fontsize=9)
            ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=.2)
        axes[-1].set_xlabel("Participant pair; each box contains 32×32 channel-pair PLVs")
        axes[0].legend(handles=[Patch(facecolor=colors["real_a"], label=f"Real 07–09 session {session_a:02d}"),
                                Patch(facecolor=colors["real_b"], label=f"Real 10–12 session {session_b:02d}"),
                                Patch(facecolor=colors["fake"], label="Cross-team fake")], loc="upper right")
        fig.suptitle(f"Matched-epoch electrode-pair PLV distributions | {segment}\n"
                     "Real and fake participant pairs share subjects; channel pairs are not independent", fontsize=12)
        fig.savefig(output / f"matched_channel_pair_boxplots_{segment}.png", dpi=170)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--session-a", type=int, required=True)
    parser.add_argument("--session-b", type=int, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    setup_logging(log_file=args.output_dir / "analysis.log")
    log = logging.getLogger(__name__)
    paths = replace(PATHS, preprocessed_dir=args.preprocessed_dir)
    group_a, group_b = (7, 8, 9), (10, 11, 12)
    sessions = {**{s: args.session_a for s in group_a}, **{s: args.session_b for s in group_b}}
    recordings = {}
    for subject, session in sessions.items():
        source = paths.preprocessed_file(subject, "speaking", session)
        recordings[subject] = pipeline._load_segments(source, None, DESIGN.state_event_plans["speaking"])
    label_sets = [set(item) for item in recordings.values()]
    if any(labels != label_sets[0] for labels in label_sets[1:]):
        raise ValueError("State/event segment labels differ across six participants; inspect markers")
    metadata = {"group_a": group_a, "session_a": args.session_a, "group_b": group_b,
        "session_b": args.session_b, "input_dir": str(args.preprocessed_dir),
        "method": "plv", "epoch_qc_applied": False, "created": datetime.now().isoformat(),
        "selection": "Shortest segment across all six, starting at each segment start; consecutive non-overlapping epochs",
        "warning": "Separate recordings are not simultaneous; 3+3 real and 9 fake pairs share subjects. "
                   "No clock drift correction, inferential test, or epoch rejection applied."}
    (args.output_dir / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = []
    for label in sorted(label_sets[0]):
        raw_segments = {s: item[label] for s, item in recordings.items()}
        sfreq = raw_segments[group_a[0]].info["sfreq"]
        if any(raw.info["sfreq"] != sfreq for raw in raw_segments.values()):
            raise ValueError(f"Sampling frequency differs across {label}")
        if any(raw.ch_names != raw_segments[group_a[0]].ch_names for raw in raw_segments.values()):
            raise ValueError(f"EEG channel order differs across {label}")
        n_samples = min(raw.n_times for raw in raw_segments.values())
        duration = (n_samples - 1) / sfreq
        cropped = {s: raw.copy().crop(tmin=0, tmax=duration) for s, raw in raw_segments.items()}
        for band in FREQ_BANDS:
            freqs = band.freqs()
            cycles = np.clip(freqs / 2, connectivity._MIN_CYCLES, connectivity._MAX_CYCLES)
            length = connectivity._determine_epoch_length(freqs, cycles, duration,
                connectivity._CORE_SECONDS, connectivity._MIN_EPOCHS, "plv")
            expected_count, expected_samples = None, None
            for kind, a, b in paired_groups(group_a, group_b):
                row = {"segment": label, "band": band.name, "pair_type": kind,
                    "subject_a": a, "session_a": sessions[a], "subject_b": b, "session_b": sessions[b],
                    "common_samples": n_samples, "sfreq": sfreq, "common_duration_seconds": duration,
                    "segment_a_first_sample": raw_segments[a].first_samp,
                    "segment_b_first_sample": raw_segments[b].first_samp}
                try:
                    combined, _ = phase.combine_dyad_raw(cropped[a], cropped[b])
                    epochs = phase.make_pseudo_trial_epochs(combined, length)
                    count, samples = len(epochs), len(epochs.times)
                    if expected_count is None:
                        expected_count, expected_samples = count, samples
                    if (count, samples) != (expected_count, expected_samples):
                        raise ValueError("Pair epoch count or samples do not match the other pairs")
                    row.update(epoch_count=count, epoch_samples=samples, epoch_seconds=samples / sfreq)
                    log.info("%s %s %s %s-%s: %d matched epochs", label, band.name, kind, a, b, count)
                    matrix = connectivity.compute_band_connectivity(combined, sfreq, freqs,
                        cwt_n_cycles=cycles, prepared_epochs=epochs)
                    values = matrix.to_numpy()
                    if values.shape != (32, 32) or not np.isfinite(values).all() or np.any((values < -1e-8) | (values > 1 + 1e-8)):
                        raise ValueError("Invalid PLV matrix; expected finite 32x32 values in [0,1]")
                    target = args.output_dir / "matrices" / label / f"{kind}_sub{a:02d}_s{sessions[a]:02d}_sub{b:02d}_s{sessions[b]:02d}_{band.name}.csv"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    matrix.to_csv(target)
                    row.update(status="ok", output_file=str(target), n_channel_pairs=values.size,
                        mean_plv=float(values.mean()), median_plv=float(np.median(values)),
                        std_plv=float(values.std()), min_plv=float(values.min()), max_plv=float(values.max()))
                except (ValueError, RuntimeError) as exc:
                    log.exception("Failed %s / %s / %s %s-%s", label, band.name, kind, a, b)
                    row.update(status="error", error=str(exc))
                rows.append(row)
                pd.DataFrame(rows).to_csv(args.output_dir / "matched_pair_results.csv", index=False)
    frame, summary = make_summaries(rows)
    summary.to_csv(args.output_dir / "matched_group_summary.csv", index=False)
    plot_comparison(frame, args.output_dir, args.session_a, args.session_b)
    plot_channel_pair_distributions(frame, args.output_dir, args.session_a, args.session_b)
    log.info("Finished %d pair-band-segment calculations; %d errors; %d summary rows",
             len(rows), sum(row["status"] != "ok" for row in rows), len(summary))


if __name__ == "__main__":
    main()

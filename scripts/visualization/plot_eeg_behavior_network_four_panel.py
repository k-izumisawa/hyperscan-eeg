"""Plot matched 5 s behavioral and EEG network metrics in four panels.

Only existing CSV results are read. Marker positions are participant-pair EEG
marker means and do not establish synchronization to the behavioral stream.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

STATES = (("state_both_unfused_01", "#e8f2fb", "State 1: neither team fused"),
          ("state_own_team_fused_01", "#fff0df", "State 2: own team fused"))


def marker_times(diagnostics: pd.DataFrame, a: int, b: int) -> dict:
    pair = diagnostics[diagnostics.subject.isin([a, b])]
    fusion = pair[pair.marker == 2]
    if len(fusion) != 2 or set(fusion.subject) != {a, b}:
        raise ValueError(f"Expected exactly one EEG marker 2 for each of {a} and {b}")
    end = pair[pair.marker.isin([5, 6])]
    if len(end) != 2 or set(end.subject) != {a, b}:
        raise ValueError(f"Expected exactly one EEG marker 5/6 for each of {a} and {b}")
    return {"fusion_marker_eeg_seconds": float(fusion.eeg_seconds.mean()),
            "fusion_marker_participant_difference_seconds": float(fusion.eeg_seconds.max() - fusion.eeg_seconds.min()),
            "fusion_marker_behavior_seconds": float(fusion.behavior_seconds.mean()),
            "first_special_marker_eeg_seconds": float(end.eeg_seconds.min())}


def plot_pair(rows: pd.DataFrame, markers: dict, destination: Path, title: str):
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True, constrained_layout=True)
    fusion, end = markers["fusion_marker_eeg_seconds"], markers["first_special_marker_eeg_seconds"]
    for ax in axes:
        ax.axvspan(0, fusion, color=STATES[0][1], zorder=0)
        ax.axvspan(fusion, end, color=STATES[1][1], zorder=0)
        ax.axvline(fusion, color="#aa4937", linestyle="--", linewidth=1.3, zorder=2)
        ax.grid(alpha=.23)
    for state, _, _ in STATES:
        group = rows[rows.segment == state].sort_values("center_eeg_seconds")
        if group.empty:
            continue
        x = group.center_eeg_seconds
        axes[0].plot(x, group.joystick_cosine_mean_qualified, color="#23824f", linewidth=1.45)
        axes[1].plot(x, group.joystick_both_active_fraction, color="#81609f", linewidth=1.45)
        axes[2].plot(x, group.mean_plv, color="#286fa8", linewidth=1.4)
        axes[3].plot(x, group.one_minus_jaccard, color="#bf6a30", linewidth=1.4)
    axes[0].axhline(0, color="gray", linewidth=.65, alpha=.6)
    axes[0].set_ylabel("Joystick mean cosine\n(qualified)"); axes[0].set_ylim(-1.05, 1.05)
    axes[1].axhline(.5, color="gray", linestyle=":", linewidth=1)
    axes[1].set_ylabel("Both-active fraction"); axes[1].set_ylim(-.03, 1.05)
    axes[2].set_ylabel("Mean PLV\n(alpha, temporal)")
    axes[3].set_ylabel("1 − Jaccard\n(p90, prior window)"); axes[3].set_ylim(-.03, 1.03)
    axes[3].set_xlabel("Window center in seconds from assumed EEG game start")
    axes[0].text(fusion, .99, "  Fusion marker 2", transform=axes[0].get_xaxis_transform(),
                 color="#963b2b", fontsize=9, va="top")
    legend = [Patch(facecolor=color, edgecolor="none", label=label) for _, color, label in STATES]
    axes[0].legend(handles=legend, loc="lower left", ncol=2, framealpha=.9, fontsize=8)
    fig.suptitle(title + "\n5 s windows, 1 s step: 4 s overlap; EEG–controller alignment unverified", fontsize=12)
    for ax in axes:
        ax.set_xlim(0, end)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--marker-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = pd.read_csv(args.input_csv)
    required = {"session", "subject_a", "subject_b", "pair", "segment", "center_eeg_seconds", "window_seconds",
                "joystick_cosine_mean_qualified", "joystick_both_active_fraction", "mean_plv", "edge_jaccard"}
    if not required.issubset(rows.columns):
        raise ValueError(f"Missing required columns: {sorted(required - set(rows.columns))}")
    if not (rows.window_seconds == 5).all() or rows.duplicated(["session", "pair", "segment", "center_eeg_seconds"]).any():
        raise ValueError("Expected uniquely identified five-second windows")
    if not rows.edge_jaccard.dropna().between(0, 1).all():
        raise ValueError("Jaccard outside [0, 1]")
    rows["one_minus_jaccard"] = 1 - rows.edge_jaccard
    args.output_dir.mkdir(parents=True, exist_ok=False)
    markers_by_pair = []
    for (session, pair), group in rows.groupby(["session", "pair"], sort=True):
        diagnostic_file = args.marker_root / f"session{session:02d}" / "marker_alignment_diagnostics.csv"
        diagnostics = pd.read_csv(diagnostic_file)
        a, b = int(group.subject_a.iloc[0]), int(group.subject_b.iloc[0])
        markers = marker_times(diagnostics, a, b)
        if not group[group.segment == STATES[0][0]].center_eeg_seconds.lt(markers["fusion_marker_eeg_seconds"]).all():
            raise ValueError(f"State 1 center falls after marker: {session}, {pair}")
        if not group[group.segment == STATES[1][0]].center_eeg_seconds.gt(markers["fusion_marker_eeg_seconds"]).all():
            raise ValueError(f"State 2 center falls before marker: {session}, {pair}")
        plot_pair(group, markers, args.output_dir / f"session{session:02d}" / f"{pair}_behavior_plv_edgechange.png",
                  f"{pair} / session {session:02d}")
        markers_by_pair.append({"session": session, "pair": pair, **markers})
    rows.to_csv(args.output_dir / "four_panel_values.csv", index=False)
    pd.DataFrame(markers_by_pair).to_csv(args.output_dir / "marker_times_by_pair.csv", index=False)
    config = {"input_csv": str(args.input_csv), "marker_root": str(args.marker_root),
        "plot": "cosine, both-active fraction, mean alpha PLV, 1-minus-p90-Jaccard", "window_seconds": 5,
        "step_seconds": 1, "marker_line": "mean of the two EEG marker 2 times relative to each FIF first sample",
        "warnings": ["EEG controller clock alignment unverified", "FIF first sample assumed game start",
                     "overlap 4s", "within-state previous-window Jaccard; first point missing",
                     "PLV y-axis autoscaled", "cosine missing when both-active fraction below 50%",
                     "event marker 5/6 onward excluded", "temporal Hilbert PLV"]}
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Completed: {len(markers_by_pair)} pair figures; {len(rows)} input windows")


if __name__ == "__main__":
    main()

"""Align existing 5 s temporal PLV windows with legacy joystick records.

EEG FIF first sample is assumed to match the legacy behavioral marker 1.
The legacy per-controller clock is reconstructed, not independently verified.
No EEG or game files are modified, and no inferential statistics are computed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.run_pair_temporal_analysis import CASES, game_window, interpolated_vectors, load_case_behavior  # noqa: E402


def joystick_measurements(controller_a, controller_b, start, duration=5.0, hz=20.0):
    """Return previously used qualified cosine plus transparent active-sample details."""
    result = game_window(controller_a, controller_b, start, duration, hz)
    grid = start + np.arange(int(round(duration * hz))) / hz
    va, oka = interpolated_vectors(controller_a, grid)
    vb, okb = interpolated_vectors(controller_b, grid)
    ma, mb = np.linalg.norm(va, axis=1), np.linalg.norm(vb, axis=1)
    both_available = oka & okb
    both_active = both_available & (ma > .1) & (mb > .1)
    if both_active.any():
        cosine = np.sum(va[both_active] * vb[both_active], axis=1) / (ma[both_active] * mb[both_active])
        raw_cosine = float(np.mean(np.clip(cosine, -1, 1)))
    else:
        raw_cosine = np.nan
    return {"joystick_cosine_mean_qualified": result["joystick_cosine_mean"],
            "joystick_cosine_conditional_unqualified": raw_cosine,
            "joystick_qualified": bool(result["joystick_both_active_fraction"] >= .5),
            "joystick_both_active_fraction": result["joystick_both_active_fraction"],
            "joystick_both_available_fraction": float(both_available.mean()),
            "joystick_valid_samples": result["joystick_valid_samples"],
            "joystick_grid_samples": result["joystick_grid_samples"],
            "controller_a_coverage": result["controller_a_coverage"],
            "controller_b_coverage": result["controller_b_coverage"],
            "controller_a_max_gap_seconds": result["controller_a_max_gap_seconds"],
            "controller_b_max_gap_seconds": result["controller_b_max_gap_seconds"]}


def plot_pair(frame, destination, title):
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, constrained_layout=True)
    states = [("state_both_unfused_01", "#e8f1f8", "State 1: neither team fused"),
              ("state_own_team_fused_01", "#fff0de", "State 2: own team fused")]
    for state, color, label in states:
        group = frame[frame.segment == state].sort_values("center_eeg_seconds")
        if group.empty:
            continue
        start, end = group.window_start_eeg_seconds.min(), group.window_end_eeg_seconds.max()
        for ax in axes:
            ax.axvspan(start, end, color=color, alpha=.75, zorder=0)
        x = group.center_eeg_seconds
        axes[0].plot(x, group.joystick_cosine_mean_qualified, color="#338552", linewidth=1.5)
        axes[1].plot(x, group.joystick_both_active_fraction, color="#8b64a4", linewidth=1.4)
        axes[2].plot(x, group.mean_plv, color="#287ab1", linewidth=1.4, label="Observed EEG PLV")
        axes[2].plot(x, group.control_mean_plv, color="#dc8739", linewidth=1.1, label="EEG shifted-control mean")
        axes[0].text((start + end) / 2, .96, label, ha="center", va="top", fontsize=8,
                     transform=axes[0].get_xaxis_transform())
    axes[0].set_ylabel("Joystick mean cosine\n(qualified)"); axes[0].set_ylim(-1.05, 1.05)
    axes[1].set_ylabel("Both-active fraction"); axes[1].set_ylim(0, 1.05)
    axes[1].axhline(.5, color="gray", linestyle="--", linewidth=.9, label="Cosine qualification: 50%")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[2].set_ylabel("Mean temporal PLV\n(alpha, non-thresholded)")
    handles, labels = axes[2].get_legend_handles_labels(); unique = dict(zip(labels, handles))
    axes[2].legend(unique.values(), unique.keys(), fontsize=8)
    axes[2].set_xlabel("Window center in seconds from assumed game start")
    for ax in axes:
        ax.grid(alpha=.22)
    fig.suptitle(title + "\n5 s window / 1 s step / 4 s overlap; EEG–controller clock alignment unverified", fontsize=11)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plv-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    frames, metadata = [], []
    for session, (subjects, game_name) in CASES.items():
        windows = pd.read_csv(args.plv_root / f"session{session:02d}" / "window_metrics.csv")
        windows = windows[windows.window_seconds == 5].copy()
        if windows.duplicated(["segment", "pair", "center_segment_seconds"]).any():
            raise ValueError("Duplicate EEG windows")
        controllers, behavior, alignment = load_case_behavior(Path("data/game_metrics") / game_name, subjects)
        behavioral_start = float(behavior["analysis_start_lsl_timestamp"])
        calculated = []
        for row in windows.itertuples(index=False):
            if abs(float(row.window_end_eeg_seconds) - float(row.window_start_eeg_seconds) - 5) > 1e-7:
                raise ValueError("EEG window is not 5 seconds")
            calculated.append(joystick_measurements(controllers[row.subject_a], controllers[row.subject_b],
                                                   behavioral_start + row.window_start_eeg_seconds))
        merged = pd.concat([windows.reset_index(drop=True), pd.DataFrame(calculated)], axis=1)
        merged["behavior_start_lsl_assumed"] = behavioral_start
        frames.append(merged)
        session_dir = args.output_dir / f"session{session:02d}"
        session_dir.mkdir()
        merged.to_csv(session_dir / "five_second_eeg_joystick_windows.csv", index=False)
        alignment.to_csv(session_dir / "legacy_controller_clock_alignment.csv", index=False)
        for pair, group in merged.groupby("pair"):
            plot_pair(group, session_dir / "plots" / f"{pair}_plv_joystick_5s.png", f"{pair} / session {session:02d}")
        metadata.append({"session": session, "subjects": list(subjects), "behavior_source": behavior["xdf_path"],
                         "subject_map": behavior.get("subject_map"), "player_map": behavior.get("player_map"),
                         "behavior_marker1_lsl": behavioral_start, "eeg_source": str(args.plv_root / f"session{session:02d}"),
                         "window_rows": len(merged), "qualified_cosine_windows": int(merged.joystick_qualified.sum())})
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows.to_csv(args.output_dir / "all_five_second_eeg_joystick_windows.csv", index=False)
    summary = all_rows.groupby(["session", "segment", "pair"], as_index=False).agg(
        n_windows=("mean_plv", "size"), n_cosine_qualified=("joystick_qualified", "sum"),
        mean_both_active_fraction=("joystick_both_active_fraction", "mean"),
        mean_cosine_qualified=("joystick_cosine_mean_qualified", "mean"), mean_plv=("mean_plv", "mean"),
        n_state_boundary_flags=("filter_support_crosses_state_boundary", "sum"))
    summary.to_csv(args.output_dir / "pair_state_summary.csv", index=False)
    config = {"source_sessions": metadata, "window_seconds": 5, "step_seconds": 1, "controller_grid_hz": 20,
        "stick_deadzone": .1, "minimum_both_active_fraction": .5, "max_interpolation_gap_seconds": .1,
        "timestamp_assumption": "FIF first sample equals legacy CSV marker 1; no verified device clock drift correction",
        "cosine_definition": "mean cosine of simultaneous nonzero stick vectors; only qualified if >=50% of grid both active",
        "notes": ["One-second steps overlap by four seconds", "EEG is temporal Hilbert PLV, not epoch-ensemble PLV",
                  "EEG participant clocks and game/controller alignment not verified", "no statistical inference",
                  "state boundary filter leakage flagged", "special marker 5/6 and later excluded in EEG source"]}
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Completed: {len(all_rows)} pair windows; {int(all_rows.joystick_qualified.sum())} qualified; {args.output_dir}")


if __name__ == "__main__":
    main()

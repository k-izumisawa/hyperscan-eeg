"""Produce matched-center descriptive figures from temporal PLV window runs."""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run_temporal_plv_window_comparison import plot_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    frames = [pd.read_csv(p / "window_metrics.csv") for p in sorted(args.root.glob("session*")) if p.is_dir()]
    if not frames:
        raise ValueError("No completed session directories")
    windows = pd.concat(frames, ignore_index=True)
    for (session, pair), subset in windows[windows.window_seconds == 5].groupby(["session", "pair"]):
        plot_pair(subset, args.root / f"session{session:02d}" / "plots" / f"{pair}_alpha_5s.png",
                  f"{pair} / session {session:02d}")
    key = ["session", "segment", "pair", "center_segment_seconds"]
    common = windows[windows.groupby(key).window_seconds.transform("nunique") == 4].copy()
    # Make state-boundary support comparable across all window lengths at a center.
    common["any_length_crosses_state_boundary"] = common.groupby(key).filter_support_crosses_state_boundary.transform("any")
    common.to_csv(args.root / "matched_centers_all_lengths.csv", index=False)
    summary = common.groupby(["session", "segment", "pair", "window_seconds"], as_index=False).agg(
        n_centers=("mean_plv", "size"), mean_plv=("mean_plv", "mean"),
        n_control_centers=("control_mean_plv", "count"), control_mean_plv=("control_mean_plv", "mean"),
        mean_observed_minus_control=("observed_minus_control", "mean"),
        centers_near_boundary=("any_length_crosses_state_boundary", "sum"))
    summary.to_csv(args.root / "matched_center_comparison.csv", index=False)
    for session, session_frame in summary.groupby("session"):
        pairs = sorted(session_frame.pair.unique())
        fig, axes = plt.subplots(2, len(pairs), figsize=(5 * len(pairs), 8), squeeze=False, sharey=True, constrained_layout=True)
        for col, pair in enumerate(pairs):
            for row, state in enumerate(("state_both_unfused_01", "state_own_team_fused_01")):
                ax = axes[row, col]
                part = session_frame[(session_frame.pair == pair) & (session_frame.segment == state)].sort_values("window_seconds")
                ax.plot(part.window_seconds, part.mean_plv, marker="o", label="Observed")
                ax.plot(part.window_seconds, part.control_mean_plv, marker="s", label="Shifted control mean")
                ax.set_xticks([4, 5, 8, 10]); ax.set_title(f"{pair} / state {row + 1}")
                ax.set_xlabel("Window length (seconds)"); ax.set_ylabel("Temporal mean PLV")
                ax.grid(alpha=.25)
        axes[0, 0].legend()
        fig.suptitle(f"Session {session:02d} / alpha: matched center times for 4, 5, 8, 10 s\nOverlapping windows; shifted controls descriptive only")
        fig.savefig(args.root / f"session{session:02d}_window_length_comparison.png", dpi=160); plt.close(fig)
    print(f"Summarized {len(common)} matched rows; {len(summary)} groups")


if __name__ == "__main__":
    main()

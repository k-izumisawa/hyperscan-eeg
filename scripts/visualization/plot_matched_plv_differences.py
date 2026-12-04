"""Plot descriptive differences in pair-mean PLV for matched-epoch comparisons."""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.run_dir / "matched_group_summary.csv")
    segments = [s for s in ("state_both_unfused_01", "state_own_team_fused_01", "event_own_special_01") if s in set(data.segment)]
    bands = ("delta", "theta", "alpha", "beta", "gamma")
    fig, axes = plt.subplots(len(segments), 1, figsize=(12, 3.5 * len(segments)), squeeze=False, constrained_layout=True)
    for ax, segment in zip(axes[:, 0], segments):
        selected = data[data.segment == segment]
        for j, (kind, color) in enumerate((("real_a", "#2878b5"), ("real_b", "#41a678"))):
            rows = selected[selected.pair_type == kind].set_index("band")
            values = [rows.loc[band, "mean_difference_from_fake"] if band in rows.index else np.nan for band in bands]
            ax.bar(np.arange(len(bands)) + (j - .5) * .34, values, width=.31, color=color)
        ax.axhline(0, color="black", lw=.8)
        labels = []
        for band in bands:
            counts = selected.loc[selected.band == band, "epoch_count"].unique()
            labels.append(f"{band}\n{int(counts[0])} epochs" if len(counts) == 1 else f"{band}\nmissing")
        ax.set_xticks(range(len(bands)), labels)
        ax.set_ylabel("Mean pair PLV\nreal − fake")
        ax.set_title(segment, loc="left")
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(handles=[Patch(facecolor="#2878b5", label="Real sub07–09 − fake"),
                               Patch(facecolor="#41a678", label="Real sub10–12 − fake")])
    fig.suptitle("Matched-epoch descriptive differences (no inference)\n"
                 "Pairs share participants; time selection and sessions differ", fontsize=12)
    fig.savefig(args.run_dir / "matched_real_minus_fake_difference.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()

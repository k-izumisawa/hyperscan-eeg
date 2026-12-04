"""Render descriptive matched edge differences with a per-figure color scale."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.run_dir / "edge_comparison_symmetric.csv", encoding="utf-8-sig")
    metadata = json.loads((args.run_dir / "method.json").read_text(encoding="utf-8"))
    interpolated = set().union(*(set(v) for v in metadata["permanent_interpolations"].values()))
    for (segment, band), group in frame.groupby(["segment", "band"], sort=True):
        channels = list(dict.fromkeys(group.channel_a))
        if len(channels) != 32:
            raise ValueError(f"Missing channels for {segment} / {band}")
        index = {channel: i for i, channel in enumerate(channels)}
        matrices = {}
        for comparison in ("real_a", "real_b"):
            part = group[group.comparison == comparison]
            if len(part) != 528:
                raise ValueError(f"Missing edges for {segment} / {band} / {comparison}")
            mat = np.zeros((32, 32))
            for row in part.itertuples():
                i, j = index[row.channel_a], index[row.channel_b]
                mat[i, j] = mat[j, i] = row.real_minus_fake
            matrices[comparison] = mat
        limit = max(np.max(np.abs(mat)) for mat in matrices.values()) or 1.0
        labels = [f"{name}*" if name in interpolated else name for name in channels]
        fig, axes = plt.subplots(1, 2, figsize=(17, 8), constrained_layout=True)
        for ax, comparison, title in zip(axes, ("real_a", "real_b"),
                (f"Real sub07–09 s{metadata['session_a']:02d} − fake",
                 f"Real sub10–12 s{metadata['session_b']:02d} − fake")):
            image = ax.imshow(matrices[comparison], cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
            ax.set_title(title)
            ax.set_xticks(range(32), labels, rotation=90, fontsize=6)
            ax.set_yticks(range(32), labels, fontsize=6)
            ax.set_xlabel("Electrode label")
            ax.set_ylabel("Electrode label")
        fig.colorbar(image, ax=list(axes), shrink=.78, label="PLV difference")
        fig.suptitle(f"Real − fake | {segment} | {band} | {int(group.epoch_count.iloc[0])} matched epochs\n"
                     "LOCAL COLOR SCALE: do not compare color intensity across figures; * interpolated in at least one recording", fontsize=11)
        target = args.run_dir / "heatmaps_local_scale" / segment
        target.mkdir(parents=True, exist_ok=True)
        fig.savefig(target / f"{band}_real_minus_fake_local.png", dpi=160)
        plt.close(fig)
    print(f"Saved local-scale edge heatmaps to {args.run_dir / 'heatmaps_local_scale'}")


if __name__ == "__main__":
    main()

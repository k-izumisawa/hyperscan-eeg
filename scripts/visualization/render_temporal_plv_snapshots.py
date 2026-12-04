"""Draw early/middle/late example graphs for each 5-second result archive."""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.run_pair_temporal_analysis import plot_snapshot  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    count = 0
    for archive in sorted(args.root.glob("session*/matrices/*/*.npz")):
        with np.load(archive, allow_pickle=False) as data:
            matrices = data["matrices"]
            centers = data["center_eeg_seconds"]
            rows, columns = data["channels_a"].tolist(), data["channels_b"].tolist()
        if not len(matrices):
            continue
        for label, index in zip(("early", "middle", "late"), (0, len(matrices) // 2, len(matrices) - 1)):
            matrix = pd.DataFrame(matrices[index], index=rows, columns=columns)
            selected = matrix.to_numpy() >= np.percentile(matrix.to_numpy(), 90)
            destination = archive.parents[2] / "network_snapshots_examples" / archive.parent.name / f"{archive.stem}_{label}.png"
            label_pair = re.sub(r"_alpha_5s$", "", archive.stem)
            title = f"{archive.parents[2].name} / {archive.parent.name} / {label_pair}\ncenter {centers[index]:.2f} s; 5 s temporal PLV"
            plot_snapshot(matrix, selected, destination, title, 90)
            count += 1
    print(f"Rendered {count} representative snapshots")


if __name__ == "__main__":
    main()

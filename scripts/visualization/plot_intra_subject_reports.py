"""Create per-subject graphs from a completed intra-brain network analysis."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import pandas as pd  # noqa: E402
from scripts.run_intra_brain_exploratory import plot_subject  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.run_dir / "intra_network_metrics.csv")
    good = frame[(frame.status == "ok") & (frame["mode"] == "exclude_interpolated")]
    generated = 0
    for (session, subject), part in good.groupby(["session", "subject"]):
        if len(part) != 10:
            raise ValueError(f"Expected 10 state/band rows for sub{subject} session{session}, got {len(part)}")
        percentiles = part.percentile.unique()
        if len(percentiles) != 1:
            raise ValueError("Mixed percentile thresholds")
        path = args.run_dir / f"session{session:02d}" / f"sub{subject:02d}" / "intra_state_comparison.png"
        plot_subject(part, path, f"sub{subject:02d} / session{session:02d} / p{percentiles[0]:g} / interpolated nodes excluded")
        generated += 1
    if generated != 9:
        raise ValueError(f"Expected 9 subject/session plots, generated {generated}")
    print(f"Saved {generated} subject comparison plots")


if __name__ == "__main__":
    main()

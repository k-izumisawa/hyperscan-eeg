"""Plot the distribution across channel pairs in saved inter-brain PLV matrices."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from configs.gattai_hyperscan_study import DESIGN, FREQ_BANDS, PATHS  # noqa: E402
from hyperscan_eeg.network_reporting import segment_sort_key, subject_groups_from_pairs  # noqa: E402


PATTERN = re.compile(r"pair_(\d+)_(\d+)_plv_([A-Za-z0-9_-]+)\.csv$")
SEGMENT_TITLES = {
    "state_both_unfused_01": "Both teams unfused (state 1)",
    "state_own_team_fused_01": "Own team fused (state 2)",
    "event_own_special_01": "Own special event (8 s)",
}


def load_matrices(result_root: Path, subjects: tuple[int, ...], bands: tuple[str, ...]):
    """Keep each saved, unthresholded matrix separate by segment, band, and pair."""
    members = set(subjects)
    matrices = {}
    for path in sorted(result_root.glob("*/*.csv")):
        match = PATTERN.fullmatch(path.name)
        if match is None:
            continue
        first, second = int(match.group(1)), int(match.group(2))
        band = match.group(3)
        if first not in members or second not in members or band not in bands:
            continue
        frame = pd.read_csv(path, index_col=0)
        matrix = frame.to_numpy(dtype=float)
        if not matrix.size or not np.all(np.isfinite(matrix)):
            raise ValueError(f"PLV matrix is empty or contains non-finite values: {path}")
        if np.any((matrix < -1e-8) | (matrix > 1 + 1e-8)):
            raise ValueError(f"PLV values are outside [0, 1]: {path}")
        key = (path.parent.name, band, first, second)
        if key in matrices:
            raise ValueError(f"Duplicate PLV matrix for {key}: {path}")
        matrices[key] = (matrix.ravel(), path, matrix.shape)
    return matrices


def box_statistics(values: np.ndarray) -> dict[str, float | int]:
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    in_range = values[(values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)]
    return {
        "n_channel_pairs": int(values.size),
        "mean_plv": float(np.mean(values)),
        "std_plv": float(np.std(values)),
        "min_plv": float(np.min(values)),
        "q1_plv": float(q1),
        "median_plv": float(median),
        "q3_plv": float(q3),
        "max_plv": float(np.max(values)),
        "lower_whisker": float(np.min(in_range)),
        "upper_whisker": float(np.max(in_range)),
        "n_outliers": int(values.size - in_range.size),
    }


def write_report(matrices, subjects, condition, session, bands, output_dir):
    segments = sorted({key[0] for key in matrices}, key=segment_sort_key)
    pairs = [(subjects[i], subjects[j]) for i in range(len(subjects)) for j in range(i + 1, len(subjects))]
    colors = ["#2878B5", "#E07B39", "#3C9C75", "#AC73B4"]
    figure, axes = plt.subplots(
        len(segments), 1, figsize=(15, max(4, 3.7 * len(segments))),
        sharex=True, sharey=True, squeeze=False,
    )
    stats_rows = []
    x = np.arange(len(bands), dtype=float)
    width = 0.75 / max(len(pairs), 1)
    for axis, segment in zip(axes[:, 0], segments):
        for pair_index, (a, b) in enumerate(pairs):
            for band_index, band in enumerate(bands):
                key = (segment, band, a, b)
                if key not in matrices:
                    continue
                values, path, shape = matrices[key]
                offset = (pair_index - (len(pairs) - 1) / 2) * width
                box = axis.boxplot(
                    [values], positions=[x[band_index] + offset], widths=width * 0.83,
                    patch_artist=True, showfliers=True,
                    flierprops={"marker": ".", "markersize": 1.2, "alpha": 0.2},
                    medianprops={"color": "black", "linewidth": 1.2},
                    whiskerprops={"linewidth": 0.8}, capprops={"linewidth": 0.8},
                    manage_ticks=False,
                )
                box["boxes"][0].set(facecolor=colors[pair_index % len(colors)], alpha=0.75)
                stats_rows.append({
                    "condition": condition, "session": session, "segment": segment,
                    "frequency_band": band, "subject_a": a, "subject_b": b,
                    "player_pair": f"sub{a:02d}-sub{b:02d}",
                    "matrix_rows": shape[0], "matrix_columns": shape[1],
                    **box_statistics(values), "source_file": str(path),
                })
        axis.set_title(SEGMENT_TITLES.get(segment, segment), loc="left")
        axis.set_ylabel("PLV")
        axis.set_ylim(0, 1)
        axis.set_xlim(-0.55, len(bands) - 0.45)
        axis.set_xticks(x, bands)
        axis.grid(axis="y", alpha=0.25)
    axes[-1, 0].set_xlabel("Frequency band")
    subject_label = ", ".join(f"sub{number:02d}" for number in subjects)
    figure.suptitle(
        f"Inter-brain PLV distribution across channel pairs\n"
        f"{subject_label} | {condition} | session {session:02d}\n"
        "Each box: one subject pair, one band, one segment; unthresholded channel-pair values",
        fontsize=13,
    )
    legend = [Patch(facecolor=colors[i % len(colors)], label=f"sub{a:02d} - sub{b:02d}")
              for i, (a, b) in enumerate(pairs)]
    figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.935),
                  ncol=len(pairs), frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / "plv_channel_pair_boxplots.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    pd.DataFrame(stats_rows).to_csv(
        output_dir / "plv_channel_pair_boxplot_summary.csv", index=False, encoding="utf-8-sig"
    )
    return len(stats_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=PATHS.results_dir)
    parser.add_argument("--output-dir", type=Path, default=Path("data/plv_boxplots"))
    parser.add_argument("--condition", nargs="+", default=list(DESIGN.conditions))
    parser.add_argument("--session", nargs="+", type=int)
    args = parser.parse_args()
    bands = tuple(band.name for band in FREQ_BANDS)
    groups = subject_groups_from_pairs(tuple(DESIGN.subjects), tuple(DESIGN.pairs))
    generated = 0
    for condition in args.condition:
        root = args.results_dir / condition
        sessions = sorted(path for path in root.glob("session*")
                          if path.is_dir() and re.fullmatch(r"session\d+", path.name))
        for session_dir in sessions:
            session = int(session_dir.name.removeprefix("session"))
            if args.session is not None and session not in args.session:
                continue
            for subjects in groups:
                matrices = load_matrices(session_dir, subjects, bands)
                if not matrices:
                    continue
                slug = "_".join(f"sub{number:02d}" for number in subjects)
                output = args.output_dir / slug / condition / session_dir.name
                count = write_report(matrices, subjects, condition, session, bands, output)
                print(f"[OK] {output}: {count} boxes")
                generated += 1
    print(f"[SUMMARY] sessions={generated}")
    return 0 if generated else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""PLV行列をplayerペア単位で要約し、帯域別の棒グラフを出力する。

各PLV CSV（32 x 32 channel-pair）について mean / median / std / min / max
を計算する。sessionごとに区間をパネル、周波数帯域を横軸、playerペアを
色分けした棒として描画する。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from configs.gattai_hyperscan_study import DESIGN, FREQ_BANDS, PATHS  # noqa: E402
from hyperscan_eeg.network_reporting import (  # noqa: E402
    segment_sort_key,
    subject_groups_from_pairs,
)

_FILE_PATTERN = re.compile(
    r"pair_(?P<a>\d+)_(?P<b>\d+)_plv_(?P<band>[A-Za-z0-9_-]+)\.csv$"
)
_STATISTICS = ("mean_plv", "median_plv", "std_plv", "min_plv", "max_plv")
_SEGMENT_TITLES = {
    "state_both_unfused_01": "Both teams unfused",
    "state_own_team_fused_01": "Own team fused",
    "event_own_special_01": "Own special event",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PLVをplayerペア単位で要約し、帯域別棒グラフを作成します。"
    )
    parser.add_argument(
        "--condition",
        nargs="+",
        default=list(DESIGN.conditions),
        choices=DESIGN.conditions,
    )
    parser.add_argument(
        "--session",
        nargs="+",
        type=int,
        default=None,
        help="対象session。省略時はresults内の全sessionを自動検出",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/plv_reports")
    )
    parser.add_argument("--results-dir", type=Path, default=PATHS.results_dir)
    return parser.parse_args()


def summarize_matrix(path: Path) -> dict[str, float | int]:
    matrix = pd.read_csv(path, index_col=0).to_numpy(dtype=float)
    if matrix.size == 0 or not np.all(np.isfinite(matrix)):
        raise ValueError(f"PLV行列が空、または非有限値を含みます: {path}")
    return {
        "mean_plv": float(np.mean(matrix)),
        "median_plv": float(np.median(matrix)),
        "std_plv": float(np.std(matrix)),
        "min_plv": float(np.min(matrix)),
        "max_plv": float(np.max(matrix)),
        "n_channel_pairs": int(matrix.size),
    }


def collect_rows(
    result_root: Path,
    subjects: tuple[int, ...],
    bands: tuple[str, ...],
) -> pd.DataFrame:
    group_pairs = {
        (subject_a, subject_b)
        for index, subject_a in enumerate(subjects)
        for subject_b in subjects[index + 1 :]
    }
    rows: list[dict[str, object]] = []
    if not result_root.exists():
        return pd.DataFrame()

    for path in result_root.glob("*/*.csv"):
        match = _FILE_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        pair = (int(match.group("a")), int(match.group("b")))
        band = match.group("band")
        if pair not in group_pairs or band not in bands:
            continue
        rows.append(
            {
                "segment": path.parent.name,
                "frequency_band": band,
                "subject_a": pair[0],
                "subject_b": pair[1],
                "player_pair": f"sub{pair[0]:02d}-sub{pair[1]:02d}",
                **summarize_matrix(path),
                "source_file": str(path),
            }
        )
    return pd.DataFrame(rows)


def plot_statistic(
    summary: pd.DataFrame,
    statistic: str,
    bands: tuple[str, ...],
    subjects: tuple[int, ...],
    condition: str,
    session: int,
    save_path: Path,
) -> None:
    segments = sorted(summary["segment"].unique(), key=segment_sort_key)
    pairs = sorted(summary["player_pair"].unique())
    figure, axes = plt.subplots(
        1,
        len(segments),
        figsize=(6.0 * len(segments), 5.2),
        sharey=True,
        squeeze=False,
    )
    x = np.arange(len(bands), dtype=float)
    width = 0.8 / len(pairs)
    colors = plt.get_cmap("Set2")(np.linspace(0.0, 0.8, len(pairs)))

    for axis, segment in zip(axes[0], segments):
        segment_rows = summary[summary["segment"] == segment]
        for pair_index, (pair, color) in enumerate(zip(pairs, colors)):
            pair_rows = segment_rows[segment_rows["player_pair"] == pair]
            values_by_band = pair_rows.set_index("frequency_band")[statistic]
            values = [float(values_by_band.get(band, np.nan)) for band in bands]
            offset = (pair_index - (len(pairs) - 1) / 2) * width
            axis.bar(x + offset, values, width=width, label=pair, color=color)
        axis.set_title(_SEGMENT_TITLES.get(segment, segment))
        axis.set_xticks(x, bands, rotation=30, ha="right")
        axis.set_xlabel("Frequency band")
        axis.grid(axis="y", alpha=0.25)

    axes[0, 0].set_ylabel(statistic)
    max_value = float(summary[statistic].max())
    axes[0, 0].set_ylim(0.0, max_value * 1.12 if max_value > 0 else 1.0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=len(pairs),
        frameon=False,
    )
    subject_label = ", ".join(f"sub{subject:02d}" for subject in subjects)
    figure.suptitle(
        f"PLV {statistic} by frequency band and player pair\n"
        f"{subject_label} / {condition} / session {session:02d}",
        y=0.99,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.80))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    bands = tuple(band.name for band in FREQ_BANDS)
    groups = subject_groups_from_pairs(tuple(DESIGN.subjects), tuple(DESIGN.pairs))
    generated = 0

    for condition in args.condition:
        condition_root = args.results_dir / condition
        if args.session is None:
            sessions = sorted(
                int(match.group(1))
                for path in condition_root.glob("session*")
                if path.is_dir()
                and (match := re.fullmatch(r"session(\d+)", path.name)) is not None
            )
        else:
            sessions = args.session

        for session in sessions:
            result_root = condition_root / f"session{session:02d}"
            for subjects in groups:
                summary = collect_rows(result_root, subjects, bands)
                if summary.empty:
                    continue
                subject_slug = "_".join(f"sub{subject:02d}" for subject in subjects)
                output_root = (
                    args.output_dir / subject_slug / condition / f"session{session:02d}"
                )
                output_root.mkdir(parents=True, exist_ok=True)
                segment_order = {
                    segment: index
                    for index, segment in enumerate(
                        sorted(summary["segment"].unique(), key=segment_sort_key)
                    )
                }
                band_order = {band: index for index, band in enumerate(bands)}
                summary["_segment_order"] = summary["segment"].map(segment_order)
                summary["_band_order"] = summary["frequency_band"].map(band_order)
                summary = summary.sort_values(
                    ["_segment_order", "_band_order", "subject_a", "subject_b"]
                ).drop(columns=["_segment_order", "_band_order"])
                summary.to_csv(
                    output_root / "plv_summary_by_segment_band_pair.csv",
                    index=False,
                    encoding="utf-8-sig",
                )
                for statistic in _STATISTICS:
                    plot_statistic(
                        summary,
                        statistic,
                        bands,
                        subjects,
                        condition,
                        session,
                        output_root / f"{statistic}_by_band_player_pair.png",
                    )
                    generated += 1
                print(f"[DONE] {subject_slug} / {condition} / session{session:02d}")

    print(f"[SUMMARY] generated_figures={generated}")


if __name__ == "__main__":
    main()

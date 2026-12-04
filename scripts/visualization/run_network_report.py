"""既存PLV CSVから発表向けnetwork reportを一括生成する。

引数を省略すると、設定済みの全被験者group・全条件・結果として存在する
全セグメント・全帯域を巡回する。

例:
    python scripts/visualization/run_network_report.py
    python scripts/visualization/run_network_report.py --condition speaking \
        --segments gattai_mae gattai_ato
"""

from __future__ import annotations

import argparse
import importlib
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from hyperscan_eeg.network_reporting import (  # noqa: E402
    analyze_network_for_report,
    plot_network_metrics,
    plot_participant_network_comparison,
    segment_sort_key,
    subject_groups_from_pairs,
    load_pair_matrices,
)
from hyperscan_eeg.network import (  # noqa: E402
    build_hyperbrain_matrix, graph_from_adjacency, threshold_hyperbrain_matrix,
)


def parse_args() -> argparse.Namespace:
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config-module", default="configs.gattai_hyperscan_study")
    known, _ = preliminary.parse_known_args()
    config = importlib.import_module(known.config_module)
    DESIGN, FREQ_BANDS, PATHS = config.DESIGN, config.FREQ_BANDS, config.PATHS
    parser = argparse.ArgumentParser(
        description="保存済みPLV CSVから状態・帯域別network figureを作成します。"
    )
    parser.add_argument("--config-module", default=known.config_module, help="Importable experiment configuration module")
    parser.add_argument(
        "--condition",
        nargs="+",
        default=list(DESIGN.conditions),
        choices=DESIGN.conditions,
        help="対象条件。省略時は全条件",
    )
    parser.add_argument(
        "--segments",
        nargs="+",
        default=None,
        help="比較する区間名。省略時はresults内の全セグメント",
    )
    parser.add_argument(
        "--session",
        nargs="+",
        type=int,
        default=None,
        help="対象session番号。省略時はresults内の全sessionを自動検出",
    )
    parser.add_argument(
        "--bands",
        nargs="+",
        default=[band.name for band in FREQ_BANDS],
        help="対象帯域（既定: 設定ファイルの全帯域）",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=98.0,
        help="channel-level図で保持するedgeのpercentile（既定: 98）",
    )
    parser.add_argument(
        "--metrics-percentile",
        type=float,
        default=90.0,
        help="network metrics算出用のpercentile（既定: 90）",
    )
    parser.add_argument("--method", default="plv")
    parser.add_argument("--results-dir", type=Path, default=PATHS.results_dir)
    parser.add_argument("--output-dir", type=Path, default=Path("data/network_reports"))
    parser.add_argument(
        "--strict",
        action="store_true",
        help="入力CSVがない組合せをスキップせずエラーにする",
    )
    return parser.parse_args()


def _pair_files(
    pairs: tuple[tuple[int, int], ...],
    result_root: Path,
    segment: str,
    band: str,
    method: str,
) -> dict[tuple[int, int], Path]:
    return {
        pair: result_root
        / segment
        / f"pair_{pair[0]:02d}_{pair[1]:02d}_{method}_{band}.csv"
        for pair in pairs
    }


def main() -> None:
    args = parse_args()
    DESIGN = importlib.import_module(args.config_module).DESIGN
    subject_groups = subject_groups_from_pairs(
        tuple(DESIGN.subjects), tuple(DESIGN.pairs)
    )
    completed = 0
    skipped = 0

    for subjects in subject_groups:
        subject_label = "_".join(f"sub{subject:02d}" for subject in subjects)
        group_pairs = tuple(
            (subject_a, subject_b)
            for index, subject_a in enumerate(subjects)
            for subject_b in subjects[index + 1 :]
        )
        for condition in args.condition:
            condition_dir = args.results_dir / condition
            if args.session is not None:
                session_roots: list[tuple[int | None, Path]] = [
                    (session, condition_dir / f"session{session:02d}")
                    for session in args.session
                ]
            else:
                discovered = []
                if condition_dir.exists():
                    for path in condition_dir.iterdir():
                        match = re.fullmatch(r"session(\d+)", path.name)
                        if path.is_dir() and match:
                            discovered.append((int(match.group(1)), path))
                session_roots = sorted(discovered)
                if not session_roots:
                    session_roots = [(None, condition_dir)]

            for session, result_root in session_roots:
                if args.segments is None:
                    segments = (
                        sorted(
                            (path.name for path in result_root.iterdir() if path.is_dir()),
                            key=segment_sort_key,
                        )
                        if result_root.exists()
                        else []
                    )
                else:
                    segments = args.segments

                session_label = f"session{session:02d}" if session is not None else "legacy"
                output_dir = args.output_dir / subject_label / condition
                if session is not None:
                    output_dir = output_dir / session_label
                metrics_rows: list[dict[str, int | float | bool | str]] = []
                participant_graphs_by_band: dict[str, dict] = {
                    band: {} for band in args.bands
                }

                for band in args.bands:
                    for segment in segments:
                        pair_files = _pair_files(
                            group_pairs, result_root, segment, band, args.method
                        )
                        missing = [path for path in pair_files.values() if not path.exists()]
                        if missing:
                            message = (
                                f"入力CSV不足: {subject_label} / {condition} / "
                                f"{session_label} / {segment} / {band} ({len(missing)}件)"
                            )
                            if args.strict:
                                raise FileNotFoundError(f"{message}: {missing}")
                            print(f"[SKIP] {message}")
                            skipped += 1
                            continue

                        stem = (
                            f"{subject_label}_{segment}_{args.method}_{band}_p{args.percentile:g}"
                        )
                        metrics, participant_graph, plotted_adjacency = analyze_network_for_report(
                            subjects=subjects,
                            pair_files=pair_files,
                            output_dir=output_dir / segment,
                            output_stem=stem,
                            title=(
                                f"Channel-level network: {subject_label} / "
                                f"{args.method.upper()} / {band} / {condition} / "
                                f"{session_label} / {segment} (p{args.percentile:g})"
                            ),
                            percentile=args.percentile,
                            metrics_percentile=args.metrics_percentile,
                        )
                        if args.percentile == args.metrics_percentile:
                            metrics_adjacency = plotted_adjacency
                        else:
                            full_adjacency = build_hyperbrain_matrix(subjects, load_pair_matrices(pair_files))
                            metrics_adjacency, _ = threshold_hyperbrain_matrix(
                                full_adjacency, percentile=args.metrics_percentile, by_absolute_value=True
                            )
                        metrics_graph = graph_from_adjacency(metrics_adjacency)
                        if metrics_graph.number_of_edges():
                            communities = list(nx.community.greedy_modularity_communities(metrics_graph, weight="weight"))
                            modularity = float(nx.community.modularity(metrics_graph, communities, weight="weight"))
                        else:
                            communities = [{n} for n in metrics_graph.nodes]
                            modularity = 0.0
                        metrics_rows.append(
                            {
                                "subjects": subject_label,
                                "condition": condition,
                                "session": session_label,
                                "segment": segment,
                                "band": band,
                                **metrics.as_dict(),
                                "weighted_modularity_greedy": modularity,
                                "n_communities_greedy": len(communities),
                            }
                        )
                        participant_graphs_by_band[band][segment] = participant_graph
                        completed += 1

                    if participant_graphs_by_band[band]:
                        figure = plot_participant_network_comparison(
                            participant_graphs_by_band[band],
                            subjects,
                            title=(
                                f"Participant-level mean {args.method.upper()} / {band} / "
                                f"{condition} / {session_label} / {subject_label}"
                            ),
                            save_path=(
                                output_dir
                                / f"participant_network_{subject_label}_{args.method}_{band}.png"
                            ),
                        )
                        plt.close(figure)

                if metrics_rows:
                    metrics_frame = pd.DataFrame(metrics_rows)
                    metrics_path = output_dir / "network_metrics_by_segment_band.csv"
                    metrics_path.parent.mkdir(parents=True, exist_ok=True)
                    metrics_frame.to_csv(metrics_path, index=False)
                    figure = plot_network_metrics(
                        metrics_frame,
                        output_dir / "network_metrics_by_segment_band.png",
                    )
                    plt.close(figure)
                    print(f"[DONE] network report: {output_dir}")
                    print(f"[DONE] metrics: {metrics_path}")

    print(f"[SUMMARY] completed={completed}, skipped={skipped}")


if __name__ == "__main__":
    main()

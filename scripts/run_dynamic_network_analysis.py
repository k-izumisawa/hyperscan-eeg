"""Compute and plot PLV hyperbrain metrics for consecutive time windows."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.gattai_hyperscan_study import DESIGN, FREQ_BANDS, PATHS
from hyperscan_eeg.connectivity import compute_band_connectivity
from hyperscan_eeg.network import (
    build_hyperbrain_matrix,
    compute_network_metrics,
    graph_from_adjacency,
    threshold_hyperbrain_matrix,
)
from hyperscan_eeg.network_reporting import segment_sort_key, subject_groups_from_pairs
from hyperscan_eeg.phase import combine_dyad_raw
from hyperscan_eeg.pipeline import _load_segments


METRICS = (
    ("average_clustering", "Average clustering (CC)"),
    ("characteristic_path_length", "Characteristic path length (CPL)"),
    ("global_efficiency", "Global efficiency (GE)"),
    ("local_efficiency", "Local efficiency (LE)"),
    ("modularity", "Modularity"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PLV network analysis in consecutive fixed-length windows."
    )
    parser.add_argument("--condition", default="speaking")
    parser.add_argument("--session", type=int, nargs="+")
    parser.add_argument("--window-length", type=float, default=8.0)
    parser.add_argument(
        "--step",
        type=float,
        default=8.0,
        help="Window step in seconds (default: 8, i.e. no overlap).",
    )
    parser.add_argument("--percentile", type=float, default=90.0)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/dynamic_network_results")
    )
    return parser.parse_args()


def common_sessions(subjects: tuple[int, ...], condition: str) -> list[int]:
    available = []
    for subject in subjects:
        available.append(
            {
                session
                for session in PATHS.raw_sessions(subject, condition)
                if PATHS.preprocessed_file(subject, condition, session).exists()
            }
        )
    return sorted(set.intersection(*available)) if available else []


def crop_samples(
    raw: mne.io.BaseRaw, start_sample: int, n_samples: int
) -> mne.io.BaseRaw:
    sfreq = float(raw.info["sfreq"])
    return raw.copy().crop(
        tmin=start_sample / sfreq,
        tmax=(start_sample + n_samples - 1) / sfreq,
        include_tmax=True,
    )


def graph_modularity(graph: nx.Graph) -> tuple[float, int]:
    if graph.number_of_edges() == 0:
        return 0.0, graph.number_of_nodes()
    communities = list(
        nx.community.greedy_modularity_communities(graph, weight="weight")
    )
    value = nx.community.modularity(graph, communities, weight="weight")
    return float(value), len(communities)


def plot_metrics(frame: pd.DataFrame, save_path: Path, title: str) -> None:
    figure, axes = plt.subplots(3, 2, figsize=(14, 12), sharex=True)
    colors = plt.get_cmap("tab10")
    bands = list(dict.fromkeys(frame["band"]))
    for axis, (column, label) in zip(axes.flat, METRICS):
        for index, band in enumerate(bands):
            subset = frame[frame["band"] == band].sort_values("window_mid_seconds")
            axis.plot(
                subset["window_mid_seconds"],
                subset[column],
                marker="o",
                linewidth=1.8,
                markersize=4,
                color=colors(index),
                label=band,
            )
        axis.set_title(label)
        axis.set_ylabel("Value")
        axis.grid(alpha=0.25)
    axes[2, 0].set_xlabel("Time from segment start (s)")
    axes[2, 1].set_axis_off()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.96, 0.08))
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.window_length <= 0 or args.step <= 0:
        raise ValueError("window-length and step must be positive")

    bands = tuple(FREQ_BANDS)
    groups = subject_groups_from_pairs(tuple(DESIGN.subjects), tuple(DESIGN.pairs))
    all_rows: list[dict[str, object]] = []

    for subjects in groups:
        sessions = common_sessions(subjects, args.condition)
        if args.session is not None:
            sessions = [session for session in sessions if session in args.session]
        subject_label = "_".join(f"sub{subject:02d}" for subject in subjects)
        pairs = tuple(
            (a, b)
            for index, a in enumerate(subjects)
            for b in subjects[index + 1 :]
        )

        for session in sessions:
            segments_by_subject = {
                subject: _load_segments(
                    PATHS.preprocessed_file(subject, args.condition, session),
                    DESIGN.condition_segments.get(args.condition),
                    DESIGN.state_event_plans.get(args.condition),
                )
                for subject in subjects
            }
            common_segments = set.intersection(
                *(set(segments) for segments in segments_by_subject.values())
            )

            for segment in sorted(common_segments, key=segment_sort_key):
                raws = {
                    subject: segments_by_subject[subject][segment]
                    for subject in subjects
                }
                sfreqs = {float(raw.info["sfreq"]) for raw in raws.values()}
                if len(sfreqs) != 1:
                    raise ValueError(
                        f"Sampling frequencies differ: {subject_label}, session{session:02d}"
                    )
                sfreq = sfreqs.pop()
                window_samples = int(round(args.window_length * sfreq))
                step_samples = int(round(args.step * sfreq))
                available_samples = min(raw.n_times for raw in raws.values())
                starts = range(0, available_samples - window_samples + 1, step_samples)
                segment_rows: list[dict[str, object]] = []

                for window_index, start_sample in enumerate(starts, start=1):
                    pair_windows: dict[tuple[int, int], tuple[mne.io.BaseRaw, float]] = {}
                    for pair in pairs:
                        pair_windows[pair] = combine_dyad_raw(
                            crop_samples(raws[pair[0]], start_sample, window_samples),
                            crop_samples(raws[pair[1]], start_sample, window_samples),
                        )

                    for band in bands:
                        pair_matrices = {
                            pair: compute_band_connectivity(
                                combined,
                                pair_sfreq,
                                band.freqs(),
                                method="plv",
                            )
                            for pair, (combined, pair_sfreq) in pair_windows.items()
                        }
                        adjacency = build_hyperbrain_matrix(subjects, pair_matrices)
                        thresholded, threshold = threshold_hyperbrain_matrix(
                            adjacency,
                            percentile=args.percentile,
                            by_absolute_value=True,
                        )
                        graph = graph_from_adjacency(thresholded)
                        metrics = compute_network_metrics(
                            graph, threshold, args.percentile, True
                        )
                        modularity, n_communities = graph_modularity(graph)
                        row = {
                            "subjects": subject_label,
                            "condition": args.condition,
                            "session": f"session{session:02d}",
                            "segment": segment,
                            "window_index": window_index,
                            "window_start_seconds": start_sample / sfreq,
                            "window_end_seconds": (start_sample + window_samples) / sfreq,
                            "window_mid_seconds": (start_sample + window_samples / 2) / sfreq,
                            "window_length_seconds": args.window_length,
                            "step_seconds": args.step,
                            "band": band.name,
                            **metrics.as_dict(),
                            "modularity": modularity,
                            "n_communities": n_communities,
                            "mean_plv": float(
                                np.mean(
                                    [matrix.to_numpy().mean() for matrix in pair_matrices.values()]
                                )
                            ),
                        }
                        segment_rows.append(row)
                        all_rows.append(row)

                    print(
                        f"[WINDOW] {subject_label} / session{session:02d} / {segment} / "
                        f"{window_index}: {start_sample / sfreq:.1f}-"
                        f"{(start_sample + window_samples) / sfreq:.1f}s"
                    )

                if not segment_rows:
                    print(
                        f"[SKIP] shorter than {args.window_length:g}s: "
                        f"{subject_label} / session{session:02d} / {segment}"
                    )
                    continue
                segment_frame = pd.DataFrame(segment_rows)
                output_root = (
                    args.output_dir
                    / subject_label
                    / args.condition
                    / f"session{session:02d}"
                )
                plot_metrics(
                    segment_frame,
                    output_root / f"{segment}_network_metrics_over_time.png",
                    (
                        f"PLV network metrics over time (p{args.percentile:g})\n"
                        f"{subject_label} / session{session:02d} / {segment} / "
                        f"{args.window_length:g}s windows"
                    ),
                )

    if not all_rows:
        raise RuntimeError("No complete windows were found")
    results = pd.DataFrame(all_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = args.output_dir / "dynamic_network_metrics.csv"
    results.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"[DONE] {len(results)} rows: {output_csv}")


if __name__ == "__main__":
    main()

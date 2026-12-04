"""Exploratory within-person sensor-space PLV network for matched state windows.

All subjects/states within one session use the same band-specific, consecutive
non-overlapping pseudo-epochs from the beginning of the shorter state. The
existing between-brain cwt-Morlet PLV estimator is reused for unique within-
head electrode pairs. This is descriptive and does not apply epoch QC.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
from mne_connectivity import spectral_connectivity_epochs  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from configs.gattai_hyperscan_study import DESIGN, FREQ_BANDS, PATHS  # noqa: E402
from hyperscan_eeg import connectivity, phase, pipeline  # noqa: E402
from hyperscan_eeg.logging_utils import setup_logging  # noqa: E402
from hyperscan_eeg.network import (  # noqa: E402
    compute_network_metrics, graph_from_adjacency, threshold_hyperbrain_matrix,
)

STATES = ("state_both_unfused_01", "state_own_team_fused_01")
SESSION_SUBJECTS = {1: (7, 8, 9), 2: (7, 8, 9), 3: (10, 11, 12)}


def calculate_intra_matrix(raw: mne.io.BaseRaw, freqs: np.ndarray, epoch_seconds: float):
    """Return symmetric PLV, matched epoch count and actual analyzed frequencies."""
    epochs = phase.make_pseudo_trial_epochs(raw, epoch_seconds)
    if len(epochs) < 3:
        raise ValueError(f"Need at least 3 epochs, got {len(epochs)}")
    n = len(raw.ch_names)
    if n != 32:
        raise ValueError(f"Expected 32 EEG channels, found {n}")
    indices = np.triu_indices(n, 1)
    cycles = np.clip(freqs / 2.0, connectivity._MIN_CYCLES, connectivity._MAX_CYCLES)
    con = spectral_connectivity_epochs(
        epochs, method="plv", mode="cwt_morlet", cwt_freqs=freqs,
        cwt_n_cycles=cycles, indices=indices, sfreq=raw.info["sfreq"], verbose=False,
    )
    data = con.get_data()
    values = data.mean(axis=tuple(range(1, data.ndim)))
    if not np.isfinite(values).all() or np.any((values < -1e-8) | (values > 1 + 1e-8)):
        raise ValueError("Invalid within-brain PLV values")
    matrix = np.zeros((n, n), dtype=float)
    matrix[indices] = values
    matrix[(indices[1], indices[0])] = values
    return pd.DataFrame(matrix, index=raw.ch_names, columns=raw.ch_names), len(epochs), list(con.freqs)


def evaluate_matrix(matrix: pd.DataFrame, bads: list[str], exclude_interpolated: bool, percentile: float):
    if exclude_interpolated:
        matrix = matrix.drop(index=bads, columns=bads)
    thresholded, threshold = threshold_hyperbrain_matrix(matrix, percentile=percentile)
    graph = graph_from_adjacency(thresholded)
    metrics = compute_network_metrics(graph, threshold, percentile, True)
    comms = list(nx.community.greedy_modularity_communities(graph, weight="weight")) if graph.number_of_edges() else []
    modularity = float(nx.community.modularity(graph, comms, weight="weight")) if comms else float("nan")
    mean_plv = float(matrix.to_numpy()[np.triu_indices(len(matrix), 1)].mean())
    return matrix, thresholded, graph, {**metrics.as_dict(), "mean_plv": mean_plv,
        "weighted_modularity_greedy": modularity, "n_communities": len(comms)}


def plot_subject(frame: pd.DataFrame, path: Path, title: str) -> None:
    metrics = (("mean_plv", "Mean unthresholded PLV"), ("average_clustering", "Clustering (CC)"),
               ("characteristic_path_length", "Path length (CPL, largest component)"),
               ("global_efficiency", "Global efficiency"), ("local_efficiency", "Local efficiency"),
               ("weighted_modularity_greedy", "Weighted modularity"))
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), constrained_layout=True)
    x = np.arange(len(FREQ_BANDS))
    for ax, (metric, ylabel) in zip(axes.flat, metrics):
        for j, (state, display, color) in enumerate(zip(STATES, ("Both unfused", "Own team fused"), ("#317bb6", "#e18a35"))):
            rows = frame[frame.segment == state].set_index("band")
            vals = [rows.loc[b.name, metric] if b.name in rows.index else np.nan for b in FREQ_BANDS]
            ax.bar(x + (j - .5) * .36, vals, width=.34, label=display, color=color)
        ax.set_xticks(x, [band.name for band in FREQ_BANDS])
        ax.set_title(ylabel)
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend()
    fig.suptitle(title + "\nWithin-person sensor-space, matched epochs; exploratory", fontsize=12)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_network(graph: nx.Graph, raw: mne.io.BaseRaw, path: Path, title: str) -> None:
    montage = raw.get_montage()
    if montage is None:
        raise ValueError("Missing montage for network plot")
    locations = montage.get_positions()["ch_pos"]
    # Graph labels retain electrode names from the adjacency DataFrame.
    nodes = list(graph.nodes)
    pos = {node: np.asarray(locations[graph.nodes[node]["label"]][:2]) for node in nodes}
    fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
    nx.draw_networkx_nodes(graph, pos, node_color="#83b8dc", edgecolors="black", node_size=260, ax=ax)
    nx.draw_networkx_edges(graph, pos, width=.75, alpha=.35, edge_color="#555555", ax=ax)
    nx.draw_networkx_labels(graph, pos, labels={i: graph.nodes[i]["label"] for i in nodes}, font_size=7, ax=ax)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title + "\nSensor-level PLV; edge thickness not weighted")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--percentile", type=float, default=90.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    setup_logging(log_file=args.output_dir / "analysis.log")
    log = logging.getLogger(__name__)
    paths = replace(PATHS, preprocessed_dir=args.preprocessed_dir)
    metadata = {"input_dir": str(args.preprocessed_dir), "sessions_subjects": SESSION_SUBJECTS,
        "states": STATES, "percentile": args.percentile, "phase_method": "PLV, cwt_morlet",
        "epoch_selection": "same band-specific epoch length and count across subjects and states within session; first non-overlapping windows",
        "created": datetime.now().isoformat(), "epoch_qc_applied": False,
        "warning": "Exploratory scalp networks; average reference, volume conduction, residual artifacts and interpolation may create spurious edges. "
                   "States can overlap event windows; no statistical inference, no timestamp drift correction."}
    (args.output_dir / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = []
    for session, subjects in SESSION_SUBJECTS.items():
        recordings, bads = {}, {}
        for subject in subjects:
            path = paths.preprocessed_file(subject, "speaking", session)
            info_path = path.with_name(path.name.replace("_raw.fif", "_qc.json"))
            if not info_path.exists():
                raise FileNotFoundError(f"No permanent bad-channel metadata: {info_path}")
            bads[subject] = json.loads(info_path.read_text(encoding="utf-8"))["permanent_bad_channels_interpolated"]
            recordings[subject] = pipeline._load_segments(path, None, DESIGN.state_event_plans["speaking"])
            if not set(STATES).issubset(recordings[subject]):
                raise ValueError(f"Missing states for sub{subject} session{session}")
        all_raws = [recordings[subject][state] for subject in subjects for state in STATES]
        sfreq = all_raws[0].info["sfreq"]
        if any(raw.info["sfreq"] != sfreq or raw.ch_names != all_raws[0].ch_names for raw in all_raws):
            raise ValueError("Sampling frequency or EEG channel order differs within session")
        n_samples = min(raw.n_times for raw in all_raws)
        duration = (n_samples - 1) / sfreq
        for band in FREQ_BANDS:
            freqs = band.freqs()
            cycles = np.clip(freqs / 2.0, connectivity._MIN_CYCLES, connectivity._MAX_CYCLES)
            length = connectivity._determine_epoch_length(freqs, cycles, duration,
                connectivity._CORE_SECONDS, connectivity._MIN_EPOCHS, "plv")
            expected = None
            for state in STATES:
                for subject in subjects:
                    row_base = {"subject": subject, "session": session, "segment": state, "band": band.name,
                                "common_duration_seconds": duration, "common_samples": n_samples,
                                "sfreq": sfreq, "bad_channels_interpolated": "|".join(bads[subject])}
                    try:
                        raw = recordings[subject][state].copy().crop(tmin=0, tmax=duration)
                        matrix, count, used_freqs = calculate_intra_matrix(raw, freqs, length)
                        if expected is None:
                            expected = count
                        if count != expected:
                            raise ValueError("Epoch count differs among states or participants")
                        out = args.output_dir / f"session{session:02d}" / f"sub{subject:02d}" / state
                        out.mkdir(parents=True, exist_ok=True)
                        matrix.to_csv(out / f"intra_plv_{band.name}.csv")
                        for mode in ("all_32", "exclude_interpolated"):
                            mat, thresholded, graph, metrics = evaluate_matrix(matrix, bads[subject], mode == "exclude_interpolated", args.percentile)
                            thresholded.to_csv(out / f"intra_plv_{band.name}_{mode}_p{args.percentile:g}_adjacency.csv")
                            row = {**row_base, "mode": mode, "status": "ok", "epoch_count": count,
                                "epoch_seconds": len(phase.make_pseudo_trial_epochs(raw, length).times) / sfreq,
                                "used_frequencies_hz": "|".join(str(x) for x in used_freqs), **metrics}
                            rows.append(row)
                            if band.name == "alpha" and mode == "all_32":
                                plot_network(graph, raw, out / f"intra_alpha_{mode}_p{args.percentile:g}_network.png",
                                             f"sub{subject:02d} / session{session:02d} / {state} / alpha / p{args.percentile:g}")
                        log.info("session%s sub%s %s %s: %s epochs", session, subject, state, band.name, count)
                    except (ValueError, RuntimeError, KeyError) as exc:
                        log.exception("Error: session%s sub%s %s %s", session, subject, state, band.name)
                        rows.append({**row_base, "status": "error", "error": str(exc)})
                    pd.DataFrame(rows).to_csv(args.output_dir / "intra_network_metrics.csv", index=False)
    frame = pd.DataFrame(rows)
    good = frame[(frame.status == "ok") & (frame["mode"] == "exclude_interpolated")]
    for (session, subject), part in good.groupby(["session", "subject"]):
        plot_subject(part, args.output_dir / f"session{session:02d}" / f"sub{subject:02d}" / "intra_state_comparison.png",
                     f"sub{subject:02d} / session{session:02d} / p{args.percentile:g} / interpolated nodes excluded")
    print(f"Completed: {sum(frame.status == 'ok')} metric rows, {sum(frame.status == 'error')} errors; {args.output_dir}")


if __name__ == "__main__":
    main()

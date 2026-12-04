"""Exploratory within-window temporal PLV, pair networks and shifted controls.

Uses the exact bandpass/Hilbert method of audit_plv_window_lengths, not the
existing across-epoch Morlet PLV. No inferential p values are calculated.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import logging
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from configs.gattai_hyperscan_study import DESIGN, FREQ_BANDS, PATHS  # noqa: E402
from hyperscan_eeg import io, pipeline  # noqa: E402
from hyperscan_eeg.logging_utils import setup_logging  # noqa: E402
from hyperscan_eeg.temporal_phase import filtered_unit_phases, surrogate_starts  # noqa: E402

CASES = {1: (7, 8, 9), 2: (7, 8, 9), 3: (10, 11, 12)}
STATES = ("state_both_unfused_01", "state_own_team_fused_01")


def graph_metrics(matrix, percentile=90):
    threshold = float(np.percentile(matrix, percentile))
    mask = matrix >= threshold
    left, right = mask.shape
    adjacency = np.zeros((left + right, left + right), dtype=np.uint8)
    adjacency[:left, left:] = mask
    adjacency[left:, :left] = mask.T
    n_components, membership = connected_components(adjacency, directed=False)
    sizes = np.bincount(membership)
    largest_nodes = np.flatnonzero(membership == np.argmax(sizes))
    distances = shortest_path(adjacency, directed=False, unweighted=True)
    valid = np.isfinite(distances) & (distances > 0)
    inv = np.zeros_like(distances)
    inv[valid] = 1 / distances[valid]
    efficiency = float(inv.sum() / (len(adjacency) * (len(adjacency) - 1)))
    largest_dist = distances[np.ix_(largest_nodes, largest_nodes)]
    cpl = float(largest_dist.sum() / (len(largest_nodes) * (len(largest_nodes) - 1))) if len(largest_nodes) > 1 else np.nan
    return mask, {"threshold_plv": threshold, "n_edges": int(mask.sum()),
                  "edge_density": float(mask.mean()), "n_components": int(n_components),
                  "isolates": int((adjacency.sum(axis=1) == 0).sum()),
                  "largest_component_nodes": len(largest_nodes), "global_efficiency": efficiency,
                  "cpl_largest_component": cpl}


def phase_matrix(a, b):
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or a.shape[1] < 1:
        raise ValueError("Expected two channel-by-time matrices with equal nonzero time length")
    return np.abs(a @ b.conj().T) / a.shape[1]


def transition(previous, matrix, selected):
    if previous is None:
        return {"edge_jaccard": np.nan, "rank_spearman": np.nan, "edges_added": np.nan, "edges_removed": np.nan}
    old_matrix, old_selected = previous
    union = np.logical_or(old_selected, selected).sum()
    rho = spearmanr(old_matrix.ravel(), matrix.ravel()).statistic
    return {"edge_jaccard": float(np.logical_and(old_selected, selected).sum() / union) if union else np.nan,
            "rank_spearman": float(rho) if np.isfinite(rho) else np.nan,
            "edges_added": int(np.logical_and(~old_selected, selected).sum()),
            "edges_removed": int(np.logical_and(old_selected, ~selected).sum())}


def plot_pair(rows, output, title):
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True, constrained_layout=True)
    for _, group in rows.groupby("segment", sort=False):
        group = group.sort_values("center_eeg_seconds")
        x = group.center_eeg_seconds
        axes[0].plot(x, group.mean_plv, color="#226aa1", label="Observed")
        axes[0].plot(x, group.control_mean_plv, color="#dc7c26", label="Shifted control mean")
        axes[1].plot(x, group.edge_jaccard, color="#694d9e")
        axes[2].plot(x, group.rank_spearman, color="#3e9972")
        axes[3].plot(x, group.global_efficiency, color="#396899", label="GE")
    axes[0].set_ylabel("Mean temporal PLV")
    axes[1].set_ylabel("Jaccard: previous\n5 s window"); axes[1].set_ylim(0, 1)
    axes[2].set_ylabel("PLV rank Spearman"); axes[2].set_ylim(-1, 1)
    axes[3].set_ylabel("Binary GE"); axes[3].set_xlabel("Window center seconds from assumed EEG game start")
    for ax in axes: ax.grid(alpha=.25)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[0].legend(unique.values(), unique.keys())
    fig.suptitle(title + "\n5 s temporal PLV, 1 s step, p90; 4 s overlap; shifted controls are descriptive")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=int, choices=sorted(CASES), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--surrogates", type=int, default=9)
    parser.add_argument("--seed", type=int, default=20261102)
    args = parser.parse_args()
    if args.surrogates < 1:
        raise ValueError("surrogates must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    setup_logging(log_file=args.output_dir / "analysis.log")
    log = logging.getLogger(__name__)
    mne.set_log_level("ERROR")
    rng = np.random.default_rng(args.seed + args.session)
    subjects = CASES[args.session]
    paths = {s: PATHS.preprocessed_dir.parent / "preprocessed_qc" / PATHS.preprocessed_file(s, "speaking", args.session).name for s in subjects}
    raws, segments, phases, guards, bads, events = {}, {}, {}, {}, {}, {}
    band = next(b for b in FREQ_BANDS if b.name == "alpha")
    for s in subjects:
        path = paths[s]
        raws[s] = mne.io.read_raw_fif(path, preload=True, verbose=False)
        segments[s] = pipeline._load_segments(path, None, DESIGN.state_event_plans["speaking"])
        phases[s], guards[s] = filtered_unit_phases(raws[s], band)
        events[s] = io.get_marker_events(raws[s], allowed_markers={2, 5, 6})
        meta = path.with_name(path.name.replace("_raw.fif", "_qc.json"))
        bads[s] = json.loads(meta.read_text(encoding="utf-8"))["permanent_bad_channels_interpolated"]
    sfreq = float(raws[subjects[0]].info["sfreq"])
    if any(float(raws[s].info["sfreq"]) != sfreq for s in subjects):
        raise ValueError("Sampling frequencies differ")
    config = {"session": args.session, "subjects": subjects, "input_paths": {str(s): str(paths[s]) for s in subjects},
        "band": "alpha", "bandpass_hz": [band.fmin, band.fmax], "method": "continuous FIR, Hilbert, mean phase vector over time",
        "window_seconds": [4, 5, 8, 10], "step_seconds": 1, "percentile": 90,
        "surrogate": "same-state non-overlapping partner window, 1 s start grid", "max_surrogates": args.surrogates,
        "seed": args.seed + args.session, "permanent_bad_channels_interpolated_and_excluded": bads,
        "cutoff": "before first marker 5 or 6, no extra pre-event buffer", "epoch_qc_applied": False,
        "warnings": ["FIF start assumed game start", "EEG clocks not independently synchronized", "phase samples correlated",
                     "zero-phase filtering spreads across state boundaries", "overlapping windows are dependent",
                     "time-shift surrogate may preserve task and autocorrelation confounds", "descriptive; not a significance test"]}
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    window_rows, control_rows, node_rows = [], [], []
    for state in STATES:
        for a, b in combinations(subjects, 2):
            if state not in segments[a] or state not in segments[b]:
                log.warning("Missing state %s for %s-%s", state, a, b); continue
            seg_a, seg_b = segments[a][state], segments[b][state]
            starts = {s: segments[s][state].first_samp - raws[s].first_samp for s in (a, b)}
            limits = []
            for s in (a, b):
                seg = segments[s][state]
                special = [int(e[0]) for e in events[s] if int(e[2]) in (5, 6) and seg.first_samp <= int(e[0]) <= seg.last_samp]
                limits.append(min(seg.n_times, min(special) - seg.first_samp) if special else seg.n_times)
            count = min(limits)
            indices = {s: [i for i, name in enumerate(raws[s].ch_names) if name not in bads[s]] for s in (a, b)}
            labels = {s: [raws[s].ch_names[i] for i in indices[s]] for s in (a, b)}
            pa = phases[a][indices[a], starts[a]:starts[a] + count]
            pb = phases[b][indices[b], starts[b]:starts[b] + count]
            if pa.shape[1] != count or pb.shape[1] != count:
                raise ValueError("Segment extends beyond participant recording")
            base_a, base_b = starts[a] / sfreq, starts[b] / sfreq
            absolute_base = (base_a + base_b) / 2
            previous, matrices, center_values = None, [], []
            for width_sec in (4, 5, 8, 10):
                width = round(width_sec * sfreq)
                # Integer-second centers, shared across lengths wherever all fit.
                centers = np.arange(int(np.ceil(width_sec / 2)), int(np.floor((count - width / 2) / sfreq)) + 1)
                for center in centers:
                    first = int(round(center * sfreq - width / 2)); end = first + width
                    if first < 0 or end > count:
                        continue
                    guard = max(guards[a], guards[b])
                    recording_margin = min(starts[a] + first, raws[a].n_times - starts[a] - end,
                                           starts[b] + first, raws[b].n_times - starts[b] - end) / sfreq
                    if recording_margin < guard:
                        continue
                    matrix = phase_matrix(pa[:, first:end], pb[:, first:end])
                    possible = surrogate_starts(count, first, width, sfreq, args.surrogates, rng)
                    scores = []
                    for ctrl in possible:
                        ctrl = int(ctrl)
                        partner_margin = min(starts[b] + ctrl, raws[b].n_times - starts[b] - ctrl - width) / sfreq
                        if partner_margin < guards[b]:
                            continue
                        ctrl_mean = float(phase_matrix(pa[:, first:end], pb[:, ctrl:ctrl + width]).mean())
                        scores.append(ctrl_mean)
                        control_rows.append({"session": args.session, "segment": state, "pair": f"sub{a:02d}-sub{b:02d}",
                            "window_seconds": width_sec, "center_eeg_seconds": absolute_base + center,
                            "partner_start_segment_seconds": ctrl / sfreq, "shift_seconds": (ctrl - first) / sfreq,
                            "control_mean_plv": ctrl_mean,
                            "control_near_state_boundary": min(ctrl, count - ctrl - width) / sfreq < guards[b]})
                    margin = min(first, count - end) / sfreq
                    row = {"session": args.session, "segment": state, "pair": f"sub{a:02d}-sub{b:02d}",
                        "subject_a": a, "subject_b": b, "window_seconds": width_sec,
                        "center_segment_seconds": int(center), "center_eeg_seconds": absolute_base + center,
                        "window_start_eeg_seconds": absolute_base + first / sfreq,
                        "window_end_eeg_seconds": absolute_base + end / sfreq,
                        "participant_start_difference_seconds": base_a - base_b,
                        "n_channels_a": len(labels[a]), "n_channels_b": len(labels[b]),
                        "bad_excluded_a": "|".join(bads[a]), "bad_excluded_b": "|".join(bads[b]),
                        "mean_plv": float(matrix.mean()), "median_plv": float(np.median(matrix)),
                        "n_shifted_controls": len(scores), "control_mean_plv": float(np.mean(scores)) if scores else np.nan,
                        "control_std_plv": float(np.std(scores)) if scores else np.nan,
                        "observed_minus_control": float(matrix.mean() - np.mean(scores)) if scores else np.nan,
                        "filter_half_length_seconds": guard, "boundary_margin_seconds": margin,
                        "filter_support_crosses_state_boundary": margin < guard,
                        "common_center_all_lengths": center >= 5 and center <= (count / sfreq - 5)}
                    if width_sec == 5:
                        selected, metrics = graph_metrics(matrix)
                        row.update(metrics); row.update(transition(previous, matrix, selected)); previous = (matrix, selected)
                        matrices.append(matrix.astype(np.float32)); center_values.append(absolute_base + center)
                        for s, chs, axis, denom in ((a, labels[a], 1, len(labels[b])), (b, labels[b], 0, len(labels[a]))):
                            for ch, degree, strength in zip(chs, selected.sum(axis=axis), matrix.mean(axis=axis)):
                                node_rows.append({"session": args.session, "segment": state, "pair": row["pair"],
                                    "center_eeg_seconds": row["center_eeg_seconds"], "subject": s, "channel": ch,
                                    "degree_fraction_p90": float(degree / denom), "mean_plv": float(strength)})
                    window_rows.append(row)
            if matrices:
                output = args.output_dir / "matrices" / state
                output.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(output / f"sub{a:02d}-sub{b:02d}_alpha_5s.npz", matrices=np.stack(matrices),
                    center_eeg_seconds=np.asarray(center_values), channels_a=np.asarray(labels[a]), channels_b=np.asarray(labels[b]))
            log.info("%s %s-%s duration %.2fs", state, a, b, count / sfreq)
    windows = pd.DataFrame(window_rows)
    windows.to_csv(args.output_dir / "window_metrics.csv", index=False)
    pd.DataFrame(control_rows).to_csv(args.output_dir / "shifted_controls.csv", index=False)
    pd.DataFrame(node_rows).to_csv(args.output_dir / "node_metrics_5s.csv", index=False)
    key = ["segment", "pair", "center_segment_seconds"]
    complete = windows.groupby(key).window_seconds.transform("nunique") == 4
    common = windows[windows.common_center_all_lengths & complete]
    summary = common.groupby(["segment", "pair", "window_seconds"], as_index=False).agg(
        n_windows=("mean_plv", "size"), mean_plv=("mean_plv", "mean"),
        n_with_control=("control_mean_plv", "count"), control_mean_plv=("control_mean_plv", "mean"),
        mean_observed_minus_control=("observed_minus_control", "mean"),
        boundary_flag_count=("filter_support_crosses_state_boundary", "sum"))
    summary.to_csv(args.output_dir / "common_center_summary.csv", index=False)
    five = windows[windows.window_seconds == 5]
    for pair, rows in five.groupby("pair"):
        plot_pair(rows, args.output_dir / "plots" / f"{pair}_alpha_5s.png", f"{pair} / session {args.session:02d}")
    log.info("Complete: %d rows, %d control rows", len(windows), len(control_rows))
    print(f"Completed session{args.session:02d}: {len(windows)} windows, {len(control_rows)} controls")


if __name__ == "__main__":
    main()

"""Exploratory player-pair PLV network dynamics and legacy game behavior.

EEG windows start within a state, end before the first marker 5/6, and are
matched across all three participants. Controller timestamps are reconstructed
from legacy receiver-row anchors; alignment to EEG is approximate and unverified.
No epoch-level artifact rejection or inferential tests are applied.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
from itertools import combinations
import json
import logging
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from configs.gattai_hyperscan_study import DESIGN, FREQ_BANDS, PATHS  # noqa: E402
from hyperscan_eeg import connectivity, io, phase, pipeline  # noqa: E402
from hyperscan_eeg.legacy_game_csv import load_legacy_game_csv  # noqa: E402
from hyperscan_eeg.logging_utils import setup_logging  # noqa: E402

CASES = {1: ((7, 8, 9), "sub7-9_session1"), 2: ((7, 8, 9), "sub7-9_session2"),
         3: ((10, 11, 12), "sub10-12_session3")}
STATES = ("state_both_unfused_01", "state_own_team_fused_01")
ROIS = {
    "fronto_central": ("Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz", "FC1", "FC2", "FC5", "FC6", "FT9", "FT10"),
    "central_temporal": ("C3", "C4", "Cz", "CP1", "CP2", "CP5", "CP6", "T7", "T8"),
    "parieto_occipital": ("P3", "P4", "P7", "P8", "Pz", "PO9", "PO10", "O1", "O2", "Oz"),
}
ROI_BY_CHANNEL = {ch: roi for roi, channels in ROIS.items() for ch in channels}


def previous_transition(previous: dict | None, matrix: np.ndarray, selected: np.ndarray, start: float, end: float):
    if previous is None:
        return {"jaccard": np.nan, "rank_correlation": np.nan, "edges_added": np.nan,
                "edges_removed": np.nan, "previous_state": "", "overlap_seconds": np.nan,
                "gap_seconds": np.nan, "previous_start_seconds": np.nan}
    if previous["matrix"].shape != matrix.shape:
        raise ValueError("Node set changed within a participant pair")
    earlier = previous["selected"]
    union = np.logical_or(earlier, selected).sum()
    rho = spearmanr(previous["matrix"].ravel(), matrix.ravel()).statistic
    return {"jaccard": float(np.logical_and(earlier, selected).sum() / union) if union else np.nan,
            "rank_correlation": float(rho) if np.isfinite(rho) else np.nan,
            "edges_added": int(np.logical_and(~earlier, selected).sum()),
            "edges_removed": int(np.logical_and(earlier, ~selected).sum()),
            "previous_state": previous["state"],
            "previous_start_seconds": previous["start"],
            "overlap_seconds": max(0.0, min(previous["end"], end) - max(previous["start"], start)),
            "gap_seconds": max(0.0, start - previous["end"])}


def preprocess_controller(stream):
    times = np.asarray(stream.timestamps, dtype=float)
    values = np.asarray(stream.time_series, dtype=float)
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError(f"Non-increasing controller timestamps: {stream.name}")
    labels = list(stream.channel_labels)
    x, y = labels.index("Stick_X"), labels.index("Stick_Y")
    buttons = [j for j, name in enumerate(labels) if name.startswith("Button_")]
    samples = values[:, buttons]
    valid = np.isfinite(samples)
    states = samples > .5
    rising = states[1:] & ~states[:-1] & valid[1:] & valid[:-1]
    rising &= (np.diff(times) <= .1)[:, np.newaxis]
    press_times = np.repeat(times[1:], rising.sum(axis=1))
    return {"name": stream.name, "times": times, "xy": values[:, [x, y]],
            "press_times": press_times, "button_count": len(buttons)}


def interpolated_vectors(controller: dict, grid: np.ndarray, max_gap: float = .1):
    times, xy = controller["times"], controller["xy"]
    right = np.searchsorted(times, grid, side="left")
    ok = (right > 0) & (right < len(times))
    right = np.clip(right, 1, len(times) - 1)
    ok &= (times[right] - times[right - 1]) <= max_gap
    result = np.column_stack([np.interp(grid, times, xy[:, k]) for k in (0, 1)])
    ok &= np.isfinite(result).all(axis=1)
    return result, ok


def game_window(controller_a: dict, controller_b: dict, start: float, duration: float, hz: float = 20.0):
    grid = start + np.arange(int(round(duration * hz))) / hz
    va, oka = interpolated_vectors(controller_a, grid)
    vb, okb = interpolated_vectors(controller_b, grid)
    ma, mb = np.linalg.norm(va, axis=1), np.linalg.norm(vb, axis=1)
    both_active = oka & okb & (ma > .1) & (mb > .1)
    n_valid = int(both_active.sum())
    valid_fraction = n_valid / len(grid)
    cosine = float(np.mean(np.sum(va[both_active] * vb[both_active], axis=1) /
                           (ma[both_active] * mb[both_active]))) if valid_fraction >= .5 and n_valid else np.nan
    result = {"joystick_cosine_mean": cosine, "joystick_both_active_fraction": valid_fraction,
              "joystick_valid_samples": n_valid, "joystick_grid_samples": len(grid)}
    for label, controller, ok in (("a", controller_a, oka), ("b", controller_b, okb)):
        coverage = float(ok.mean())
        times = controller["times"]
        begin, finish = np.searchsorted(times, [start, start + duration], side="left")
        gaps = np.diff(times[max(0, begin - 1):min(len(times), finish + 1)])
        max_gap = float(gaps.max()) if len(gaps) else float("nan")
        # Do not report a press rate when missing samples prevent reliable edge counting.
        reliable = coverage >= .9 and np.isfinite(max_gap) and max_gap <= .1
        events = controller["press_times"]
        count = int(np.searchsorted(events, start + duration, side="left") - np.searchsorted(events, start, side="left"))
        result.update({f"controller_{label}_coverage": coverage, f"controller_{label}_max_gap_seconds": max_gap,
                       f"button_{label}_press_count": count if reliable else np.nan,
                       f"button_{label}_presses_per_second": count / duration if reliable else np.nan})
    return result


def load_case_behavior(game_dir: Path, subjects: tuple[int, ...]):
    summary = json.loads((game_dir / "summary.json").read_text(encoding="utf-8"))
    source = Path(summary["xdf_path"])
    player_map = summary.get("player_map") or {}
    loaded = load_legacy_game_csv(source, player_map=player_map)
    controllers = {s.name: preprocess_controller(s) for s in loaded.recording.streams if s.stream_type == "Controller"}
    mapping = {}
    for player, subject in summary["subject_map"].items():
        m = re.fullmatch(r"sub0*(\d+)", subject, flags=re.I)
        if not m:
            raise ValueError(f"Invalid subject mapping: {subject}")
        mapping[int(m.group(1))] = controllers[f"ControllerStream{player.removeprefix('P')}"]
    if set(mapping) != set(subjects):
        raise ValueError("Controller/subject mapping does not match the selected triad")
    return mapping, summary, loaded.clock_alignment


def make_graph(matrix: pd.DataFrame, percentile: float):
    values = matrix.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite PLV matrix")
    threshold = float(np.percentile(values, percentile))
    selected = values >= threshold
    graph = nx.Graph()
    left = [f"A:{ch}" for ch in matrix.index]
    right = [f"B:{ch}" for ch in matrix.columns]
    graph.add_nodes_from(left, side="a")
    graph.add_nodes_from(right, side="b")
    for i, j in zip(*np.nonzero(selected)):
        graph.add_edge(left[i], right[j], weight=float(values[i, j]))
    components = list(nx.connected_components(graph))
    largest = graph.subgraph(max(components, key=len))
    cpl = float(nx.average_shortest_path_length(largest)) if len(largest) > 1 else np.nan
    return selected, graph, {"mean_plv": float(values.mean()), "median_plv": float(np.median(values)),
        "threshold_plv": threshold, "n_edges": graph.number_of_edges(), "possible_edges": values.size,
        "density_possible_bipartite": float(selected.mean()), "isolates": nx.number_of_isolates(graph),
        "n_components": len(components), "largest_component_nodes": len(largest),
        "global_efficiency_binary": float(nx.global_efficiency(graph)), "cpl_largest_component": cpl}


def plot_snapshot(matrix: pd.DataFrame, selected: np.ndarray, path: Path, title: str, percentile: float):
    montage = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    names = {name.casefold(): name for name in montage}
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    pos = {}
    for side, channels, shift in (("a", matrix.index, -.13), ("b", matrix.columns, .13)):
        for channel in channels:
            xy = np.asarray(montage[names[channel.casefold()]][:2])
            pos[(side, channel)] = (xy[0] + shift, xy[1])
    for i, j in zip(*np.nonzero(selected)):
        p, q = pos[("a", matrix.index[i])], pos[("b", matrix.columns[j])]
        ax.plot([p[0], q[0]], [p[1], q[1]], color="#577083", linewidth=.6, alpha=.35)
    for side, channels, color in (("a", matrix.index, "#65a9d6"), ("b", matrix.columns, "#e9ad61")):
        for channel in channels:
            p = pos[(side, channel)]
            ax.scatter(*p, s=33, color=color, edgecolors="black", linewidths=.25, zorder=3)
            ax.text(p[0], p[1], channel, ha="center", va="center", fontsize=4.5, zorder=4)
    ax.set_aspect("equal"); ax.set_axis_off(); ax.set_title(title + f"\nalpha p{percentile:g}, unweighted plotted edges; within-person edges absent")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150); plt.close(fig)


def plot_pair_summary(frame: pd.DataFrame, path: Path, title: str):
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True, constrained_layout=True)
    colors = {"theta": "#8b65a8", "alpha": "#347ab6", "beta": "#e08938", "gamma": "#55a477"}
    for band, color in colors.items():
        for _, part in frame[frame.band == band].groupby("segment"):
            part = part.sort_values("window_center_seconds")
            axes[0].plot(part.window_center_seconds, part.mean_plv, marker="o", color=color, label=band)
            axes[1].plot(part.window_center_seconds, part.jaccard, marker="o", color=color, label=band)
    alpha = frame[frame.band == "alpha"].sort_values("window_center_seconds")
    for _, part in alpha.groupby("segment"):
        axes[2].plot(part.window_center_seconds, part.joystick_cosine_mean, marker="o", color="#5b7f3b")
        axes[3].plot(part.window_center_seconds, part.button_a_presses_per_second, marker="o", color="#347ab6", label="A")
        axes[3].plot(part.window_center_seconds, part.button_b_presses_per_second, marker="o", color="#e08938", label="B")
    axes[0].set_ylabel("Mean PLV"); axes[1].set_ylabel("Previous window\nedge Jaccard")
    axes[1].set_ylim(0, 1); axes[2].set_ylabel("Pair joystick\nmean cosine"); axes[2].set_ylim(-1, 1)
    axes[3].set_ylabel("Button presses/s\n(all buttons)"); axes[3].set_xlabel("Seconds from EEG game start (approx. behavior alignment)")
    for ax in axes: ax.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels(); unique = dict(zip(labels, handles)); axes[0].legend(unique.values(), unique.keys())
    handles, labels = axes[3].get_legend_handles_labels(); unique = dict(zip(labels, handles)); axes[3].legend(unique.values(), unique.keys())
    fig.suptitle(title + "\n30 s windows / 10 s step; overlap and legacy clock alignment limit interpretation")
    fig.savefig(path, dpi=160); plt.close(fig)


def plot_roi(frame: pd.DataFrame, path: Path, title: str):
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharey=True, constrained_layout=True)
    labels = list(ROIS)
    colors = plt.get_cmap("tab10")
    for ax, state in zip(axes, STATES):
        subset = frame[(frame.segment == state) & (frame.band == "alpha")]
        for i, (ra, rb) in enumerate((a, b) for a in labels for b in labels):
            values = subset[(subset.roi_a == ra) & (subset.roi_b == rb)].sort_values("window_center_seconds")
            if not values.empty:
                ax.plot(values.window_center_seconds, values.mean_plv, color=colors(i), marker="o", markersize=3,
                        label=f"{ra} – {rb}")
        ax.set_title(state); ax.set_ylabel("Mean unthresholded PLV"); ax.grid(alpha=.2)
    axes[-1].set_xlabel("Seconds from EEG game start")
    handles, labels = axes[0].get_legend_handles_labels(); fig.legend(handles, labels, loc="center right", fontsize=7)
    fig.suptitle(title + " / alpha / ROI labels are anatomical approximations")
    fig.savefig(path, dpi=160); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=int, choices=sorted(CASES), required=True)
    parser.add_argument("--preprocessed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-seconds", type=float, default=30.0)
    parser.add_argument("--step-seconds", type=float, default=10.0)
    parser.add_argument("--percentile", type=float, default=90.0)
    parser.add_argument("--min-epochs", type=int, default=5)
    parser.add_argument("--pre-event-buffer-seconds", type=float, default=0.0)
    args = parser.parse_args()
    if args.window_seconds <= 0 or args.step_seconds <= 0 or args.pre_event_buffer_seconds < 0 or args.min_epochs < 2:
        raise ValueError("Invalid window, step, buffer, or minimum epoch count")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    setup_logging(log_file=args.output_dir / "analysis.log")
    log = logging.getLogger(__name__)
    subjects, game_name = CASES[args.session]
    game_dir = Path("data/game_metrics") / game_name
    controllers, behavior, alignment = load_case_behavior(game_dir, subjects)
    alignment.to_csv(args.output_dir / "controller_clock_alignment.csv", index=False)
    paths = replace(PATHS, preprocessed_dir=args.preprocessed_dir)
    raws, segments, bads, events = {}, {}, {}, {}
    for subject in subjects:
        path = paths.preprocessed_file(subject, "speaking", args.session)
        meta = path.with_name(path.name.replace("_raw.fif", "_qc.json"))
        bads[subject] = json.loads(meta.read_text(encoding="utf-8"))["permanent_bad_channels_interpolated"]
        raws[subject] = mne.io.read_raw_fif(path, preload=True, verbose=False)
        segments[subject] = pipeline._load_segments(path, None, DESIGN.state_event_plans["speaking"])
        events[subject] = io.get_marker_events(raws[subject], allowed_markers={2, 5, 6})
    sfreq = float(raws[subjects[0]].info["sfreq"])
    if any(float(raw.info["sfreq"]) != sfreq for raw in raws.values()):
        raise ValueError("Participant sampling frequencies differ")
    if set(raws[subjects[0]].ch_names) != set(ROI_BY_CHANNEL):
        raise ValueError("ROI mapping does not cover exactly the 32 EEG labels")
    behavior_start = float(behavior["analysis_start_lsl_timestamp"])
    markers = pd.read_csv(game_dir / "marker_events.csv")
    diagnostics = []
    for subject in subjects:
        for ev in events[subject]:
            match = markers[markers.marker_value == int(ev[2])]
            if len(match) == 1:
                eeg_relative = (int(ev[0]) - raws[subject].first_samp) / sfreq
                diagnostics.append({"subject": subject, "marker": int(ev[2]), "eeg_seconds": eeg_relative,
                    "behavior_seconds": float(match.relative_seconds.iloc[0]),
                    "difference_seconds": eeg_relative - float(match.relative_seconds.iloc[0])})
    pd.DataFrame(diagnostics).to_csv(args.output_dir / "marker_alignment_diagnostics.csv", index=False)
    config = {"session": args.session, "subjects": subjects, "preprocessed_dir": str(args.preprocessed_dir),
        "behavior_source": str(behavior["xdf_path"]), "player_map": behavior.get("player_map"),
        "subject_map": behavior.get("subject_map"), "window_seconds": args.window_seconds,
        "step_seconds": args.step_seconds, "percentile": args.percentile, "min_epochs": args.min_epochs,
        "pre_event_buffer_seconds": args.pre_event_buffer_seconds, "epoch_qc_applied": False,
        "rois": ROIS, "game_stick_deadzone": .1, "game_min_active_fraction": .5,
        "game_sample_rate_hz": 20, "max_controller_interpolation_gap_seconds": .1,
        "created": datetime.now().isoformat(), "note": "Game controllers use legacy row-anchor clock reconstruction. "
        "EEG start marker aligned to behavior marker 1; independent EEG/controller synchronization is not verified. "
        "FIF filtering may spread post-event activity across cutoff. Overlapping windows and pairs are not independent."}
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    pairs = tuple(combinations(subjects, 2))
    win_n, step_n = int(round(args.window_seconds * sfreq)), int(round(args.step_seconds * sfreq))
    window_rows, node_rows, roi_rows, skip_rows = [], [], [], []
    prev = {}
    for state in STATES:
        if any(state not in segments[s] for s in subjects):
            raise ValueError(f"State {state} missing for one or more subjects")
        limits = []
        for subject in subjects:
            raw = segments[subject][state]
            later = [int(e[0]) for e in events[subject] if int(e[2]) in (5, 6)
                     and raw.first_samp <= int(e[0]) <= raw.last_samp]
            limit = min(raw.n_times, min(later) - raw.first_samp - int(round(args.pre_event_buffer_seconds * sfreq))) if later else raw.n_times
            limits.append(max(0, limit))
        common = min(limits)
        starts = list(range(0, common - win_n + 1, step_n))
        if not starts:
            skip_rows.append({"segment": state, "reason": "shorter_than_window", "available_seconds": common / sfreq})
        log.info("%s: usable duration %.3f seconds, %d windows (pre-event cutoff)", state, common / sfreq, len(starts))
        for w, start in enumerate(starts, 1):
            cropped = {s: segments[s][state].copy().crop(tmin=start / sfreq,
                tmax=(start + win_n - 1) / sfreq, include_tmax=True) for s in subjects}
            for a, b in pairs:
                combined, _ = phase.combine_dyad_raw(cropped[a], cropped[b])
                eeg_a_start = (cropped[a].first_samp - raws[a].first_samp) / sfreq
                eeg_b_start = (cropped[b].first_samp - raws[b].first_samp) / sfreq
                eeg_start = (eeg_a_start + eeg_b_start) / 2
                behavior_row = game_window(controllers[a], controllers[b], behavior_start + eeg_start, args.window_seconds)
                for band in FREQ_BANDS:
                    freqs = band.freqs()
                    cycles = np.clip(freqs / 2, connectivity._MIN_CYCLES, connectivity._MAX_CYCLES)
                    epoch_len = connectivity._determine_epoch_length(freqs, cycles, combined.times[-1],
                        connectivity._CORE_SECONDS, connectivity._MIN_EPOCHS, "plv")
                    epochs = phase.make_pseudo_trial_epochs(combined, epoch_len)
                    if len(epochs) < args.min_epochs:
                        skip_rows.append({"segment": state, "window_index": w, "pair": f"{a:02d}-{b:02d}",
                            "band": band.name, "epoch_count": len(epochs), "reason": "below_minimum_epochs"})
                        continue
                    matrix = connectivity.compute_band_connectivity(combined, sfreq, freqs, prepared_epochs=epochs, min_epochs=args.min_epochs)
                    matrix = matrix.drop(index=bads[a], columns=bads[b])
                    selected, graph, metrics = make_graph(matrix, args.percentile)
                    end = eeg_start + args.window_seconds
                    key = (a, b, band.name)
                    change = previous_transition(prev.get(key), matrix.to_numpy(), selected, eeg_start, end)
                    prev[key] = {"matrix": matrix.to_numpy(), "selected": selected, "state": state, "start": eeg_start, "end": end}
                    row = {"session": args.session, "segment": state, "window_index": w, "subject_a": a, "subject_b": b,
                        "pair": f"sub{a:02d}-sub{b:02d}", "band": band.name,
                        "window_start_seconds": eeg_start, "window_end_seconds": end,
                        "window_center_seconds": eeg_start + args.window_seconds / 2,
                        "participant_start_difference_seconds": eeg_a_start - eeg_b_start,
                        "epoch_count": len(epochs), "epoch_seconds": len(epochs.times) / sfreq,
                        "excluded_interpolated_a": "|".join(bads[a]), "excluded_interpolated_b": "|".join(bads[b]),
                        **metrics, **change, **behavior_row}
                    window_rows.append(row)
                    for side, subject, channels, axis in (("a", a, matrix.index, 1), ("b", b, matrix.columns, 0)):
                        degrees = selected.sum(axis=axis)
                        strengths = matrix.to_numpy().mean(axis=axis)
                        for channel, degree, strength in zip(channels, degrees, strengths):
                            node_rows.append({"session": args.session, "segment": state, "window_index": w,
                                "pair": row["pair"], "band": band.name, "window_center_seconds": row["window_center_seconds"],
                                "subject": subject, "side": side, "channel": channel, "roi": ROI_BY_CHANNEL[channel],
                                "degree_p90": int(degree), "degree_fraction": float(degree / (len(matrix.columns) if side == "a" else len(matrix.index))),
                                "mean_plv_to_other": float(strength)})
                    for roi_a, labels_a in ROIS.items():
                        ca = [ch for ch in matrix.index if ch in labels_a]
                        for roi_b, labels_b in ROIS.items():
                            cb = [ch for ch in matrix.columns if ch in labels_b]
                            roi_rows.append({"session": args.session, "segment": state, "window_index": w,
                                "pair": row["pair"], "band": band.name, "window_center_seconds": row["window_center_seconds"],
                                "roi_a": roi_a, "roi_b": roi_b, "n_channels_a": len(ca), "n_channels_b": len(cb),
                                "mean_plv": float(matrix.loc[ca, cb].to_numpy().mean()) if ca and cb else np.nan})
                    target = args.output_dir / "matrices" / state / row["pair"] / f"window{w:02d}"
                    target.mkdir(parents=True, exist_ok=True)
                    matrix.to_csv(target / f"{band.name}_plv.csv")
                    pd.DataFrame(np.where(selected, matrix.to_numpy(), 0), index=matrix.index, columns=matrix.columns).to_csv(target / f"{band.name}_p{args.percentile:g}.csv")
                    if band.name == "alpha":
                        plot_snapshot(matrix, selected, args.output_dir / "network_snapshots" / state / row["pair"] / f"window{w:02d}_alpha_p{args.percentile:g}.png",
                            f"{row['pair']} / session{args.session:02d} / {state} / {eeg_start:.1f}–{end:.1f} s", args.percentile)
                    log.info("%s %s %s %s: %s epochs", state, w, row["pair"], band.name, len(epochs))
                pd.DataFrame(window_rows).to_csv(args.output_dir / "pair_window_metrics.csv", index=False)
                pd.DataFrame(skip_rows).to_csv(args.output_dir / "skipped.csv", index=False)
    if not window_rows:
        raise RuntimeError("No analyzable windows; inspect duration and epoch constraints")
    windows = pd.DataFrame(window_rows); nodes = pd.DataFrame(node_rows); rois = pd.DataFrame(roi_rows)
    nodes.to_csv(args.output_dir / "pair_node_metrics.csv", index=False)
    rois.to_csv(args.output_dir / "pair_roi_metrics.csv", index=False)
    pd.DataFrame(skip_rows).to_csv(args.output_dir / "skipped.csv", index=False)
    correlations = []
    for (pair, state, band), part in windows.groupby(["pair", "segment", "band"]):
        for variable in ("joystick_cosine_mean", "button_a_presses_per_second", "button_b_presses_per_second"):
            valid = part[["mean_plv", variable]].dropna()
            rho = spearmanr(valid.mean_plv, valid[variable]).statistic if len(valid) >= 4 and valid.mean_plv.nunique() > 1 and valid[variable].nunique() > 1 else np.nan
            correlations.append({"session": args.session, "pair": pair, "segment": state, "band": band,
                "behavior": variable, "n_overlapping_windows": len(valid), "spearman_rho_descriptive": rho,
                "warning": "Overlapping windows; legacy alignment unverified; no inference"})
    pd.DataFrame(correlations).to_csv(args.output_dir / "behavior_correlations_exploratory.csv", index=False)
    plots = args.output_dir / "plots"; plots.mkdir(exist_ok=True)
    for pair, part in windows.groupby("pair"):
        plot_pair_summary(part, plots / f"{pair}_time_series.png", f"{pair} / session{args.session:02d}")
        plot_roi(rois[rois.pair == pair], plots / f"{pair}_alpha_roi_time_series.png", f"{pair} / session{args.session:02d}")
    print(f"Completed session{args.session:02d}: {len(windows)} pair-window-band rows; {len(skip_rows)} skipped; {args.output_dir}")


if __name__ == "__main__":
    main()

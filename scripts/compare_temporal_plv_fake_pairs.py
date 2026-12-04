"""Descriptive five-second real versus cross-team fake pairs at matched state-relative times."""
from __future__ import annotations
import argparse
from itertools import combinations, product
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from configs.gattai_hyperscan_study import DESIGN, FREQ_BANDS, PATHS  # noqa: E402
from hyperscan_eeg import io, pipeline  # noqa: E402
from hyperscan_eeg.temporal_phase import filtered_unit_phases  # noqa: E402
from scripts.run_temporal_plv_window_comparison import phase_matrix, STATES  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session-a", type=int, choices=(1, 2), required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    mne.set_log_level("ERROR")
    pairs_a, pairs_b = (7, 8, 9), (10, 11, 12)
    ids = [(args.session_a, s) for s in pairs_a] + [(3, s) for s in pairs_b]
    band = next(b for b in FREQ_BANDS if b.name == "alpha")
    source = {}
    for session, sub in ids:
        path = PATHS.preprocessed_dir.parent / "preprocessed_qc" / PATHS.preprocessed_file(sub, "speaking", session).name
        raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
        phase, guard = filtered_unit_phases(raw, band)
        meta = path.with_name(path.name.replace("_raw.fif", "_qc.json"))
        bads = json.loads(meta.read_text(encoding="utf-8"))["permanent_bad_channels_interpolated"]
        indices = [i for i, name in enumerate(raw.ch_names) if name not in bads]
        source[(session, sub)] = {"raw": raw, "phase": phase[indices], "guard": guard, "bad": bads,
            "segments": pipeline._load_segments(path, None, DESIGN.state_event_plans["speaking"]),
            "events": io.get_marker_events(raw, allowed_markers={5, 6})}
    sfreq = float(source[ids[0]]["raw"].info["sfreq"])
    if any(float(source[key]["raw"].info["sfreq"]) != sfreq for key in ids):
        raise ValueError("Sampling frequency mismatch")
    width = round(5 * sfreq)
    records = []
    for state in STATES:
        prepared = {}
        for key in ids:
            item = source[key]; raw = item["raw"]; seg = item["segments"][state]
            start = seg.first_samp - raw.first_samp
            special = [int(e[0]) for e in item["events"] if int(e[2]) in (5, 6) and seg.first_samp <= int(e[0]) <= seg.last_samp]
            count = min(seg.n_times, min(special) - seg.first_samp) if special else seg.n_times
            prepared[key] = (start, count)
        common = min(count for _, count in prepared.values())
        a_ids = [(args.session_a, s) for s in pairs_a]
        b_ids = [(3, s) for s in pairs_b]
        sets = [("real_team_a", list(combinations(a_ids, 2))), ("real_team_b", list(combinations(b_ids, 2))),
                ("fake_cross_team", list(product(a_ids, b_ids)))]
        centers = np.arange(3, int(np.floor(common / sfreq - 2.5)) + 1)
        for center in centers:
            first, end = round((center - 2.5) * sfreq), round((center + 2.5) * sfreq)
            if any(min(prepared[k][0] + first, source[k]["raw"].n_times - prepared[k][0] - end) / sfreq < source[k]["guard"] for k in ids):
                continue
            for kind, pair_list in sets:
                for key_a, key_b in pair_list:
                    start_a, _ = prepared[key_a]; start_b, _ = prepared[key_b]
                    a = source[key_a]["phase"][:, start_a + first:start_a + end]
                    b = source[key_b]["phase"][:, start_b + first:start_b + end]
                    matrix = phase_matrix(a, b)
                    records.append({"comparison": f"session{args.session_a:02d}_vs_session03", "segment": state,
                        "kind": kind, "pair": f"s{key_a[0]:02d}sub{key_a[1]:02d}-s{key_b[0]:02d}sub{key_b[1]:02d}",
                        "center_state_seconds": int(center), "mean_plv": float(matrix.mean()),
                        "n_channels_a": a.shape[0], "n_channels_b": b.shape[0],
                        "filter_support_crosses_state_boundary": min(first, common - end) / sfreq < max(source[key_a]["guard"], source[key_b]["guard"])})
    values = pd.DataFrame(records)
    values.to_csv(args.output_dir / "five_second_window_values.csv", index=False)
    summary = values.groupby(["comparison", "segment", "kind", "pair"], as_index=False).agg(
        n_overlapping_windows=("mean_plv", "size"), mean_plv=("mean_plv", "mean"),
        boundary_flagged_windows=("filter_support_crosses_state_boundary", "sum"))
    summary.to_csv(args.output_dir / "pair_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True, constrained_layout=True)
    kinds = ("real_team_a", "real_team_b", "fake_cross_team")
    for ax, state in zip(axes, STATES):
        subset = summary[summary.segment == state]
        arrays = [subset[subset.kind == kind].mean_plv.to_numpy() for kind in kinds]
        ax.boxplot(arrays, tick_labels=["Real A", "Real B", "Fake A–B"], showfliers=False)
        for pos, data in enumerate(arrays, 1):
            ax.scatter(np.linspace(pos - .12, pos + .12, len(data)), data, alpha=.8, s=25)
        ax.set_title(state); ax.set_ylabel("Mean 5 s temporal PLV across matched state-relative windows"); ax.grid(alpha=.2)
    fig.suptitle(f"session{args.session_a:02d} team vs session03 team / alpha / exploratory\nPair dots share participants; overlapping windows, different sessions, no significance test")
    fig.savefig(args.output_dir / "real_vs_fake_pair_mean_plv.png", dpi=160); plt.close(fig)
    config = {"session_a": args.session_a, "session_b": 3, "band": "alpha 8–13 Hz", "window_seconds": 5,
        "step_seconds": 1, "state_alignment": "matched elapsed time from respective state starts; not matched stimuli or task events",
        "common_duration": "minimum of six participant durations per state, cut before first marker 5/6",
        "bad_channels": {f"session{k[0]:02d}_sub{k[1]:02d}": source[k]["bad"] for k in ids},
        "warnings": ["descriptive pilot only", "different sessions and game context", "same participants recur across fake pairs",
                     "overlapping windows are not independent", "EEG device clock synchronization unverified",
                     "zero-phase filtering may mix state boundaries", "no epoch QC", "no inferential test"]}
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Completed: {len(values)} window-pair observations; {len(summary)} pair summaries")


if __name__ == "__main__":
    main()

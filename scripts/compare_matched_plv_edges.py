"""Descriptively compare matched-epoch real and fake PLV edge by edge.

Primary analysis averages both electrode-label orientations, since PLV is
undirected and participant ordering is arbitrary. Ordered values are also
exported. No p-values are calculated: pairs and electrodes are not independent.
"""
from __future__ import annotations

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd


def symmetrize_electrode_labels(matrix: np.ndarray) -> np.ndarray:
    """Average M[channel_i, channel_j] and M[channel_j, channel_i]."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Expected a square inter-participant channel matrix")
    return (matrix + matrix.T) / 2


def read_checked_matrix(path: str, expected: list[str] | None) -> tuple[list[str], np.ndarray]:
    frame = pd.read_csv(path, index_col=0)
    channels = list(frame.index)
    if channels != list(frame.columns) or len(channels) != 32 or len(set(channels)) != 32:
        raise ValueError(f"Unexpected channel labels or shape: {path}")
    if expected is not None and channels != expected:
        raise ValueError(f"Channel ordering differs: {path}")
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any((values < -1e-8) | (values > 1 + 1e-8)):
        raise ValueError(f"Invalid PLV matrix: {path}")
    return channels, values


def interpolation_flags(row: pd.Series, bads: dict[tuple[int, int], set[str]],
                        ch_i: str, ch_j: str, symmetric: bool) -> bool:
    a = bads[(int(row.subject_a), int(row.session_a))]
    b = bads[(int(row.subject_b), int(row.session_b))]
    if symmetric:
        return bool({ch_i, ch_j} & (a | b))
    return ch_i in a or ch_j in b


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matched_dir", type=Path)
    parser.add_argument("--preprocessed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    frame = pd.read_csv(args.matched_dir / "matched_pair_results.csv")
    if len(frame) != 225 or (frame.status != "ok").any():
        raise ValueError("Matched input must contain all 225 successful pair-band-segment results")
    run_metadata = json.loads((args.matched_dir / "run_config.json").read_text(encoding="utf-8"))
    expected_pairs = {
        "real_a": set(combinations(run_metadata["group_a"], 2)),
        "real_b": set(combinations(run_metadata["group_b"], 2)),
        "fake": set(product(run_metadata["group_a"], run_metadata["group_b"])),
    }
    bads = {}
    for subject, session in set(zip(frame.subject_a, frame.session_a)) | set(zip(frame.subject_b, frame.session_b)):
        metadata_path = args.preprocessed_dir / f"sub{subject:02d}_session{session:02d}_speaking_preprocessed_qc.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing interpolation metadata: {metadata_path}")
        bads[(int(subject), int(session))] = set(json.loads(metadata_path.read_text(encoding="utf-8"))["permanent_bad_channels_interpolated"])
    all_bads = sorted(set().union(*bads.values()))
    (args.output_dir / "method.json").write_text(json.dumps({
        "input": str(args.matched_dir), "subjects_per_group": run_metadata["group_a"],
        "other_group": run_metadata["group_b"], "session_a": run_metadata["session_a"],
        "session_b": run_metadata["session_b"],
        "edge_measure": "Mean of both channel-label orientations, computed independently for each participant pair",
        "comparison": "Arithmetic mean across three real pair matrices minus arithmetic mean across nine fake pair matrices",
        "permanent_interpolations": {f"sub{s:02d}_session{t:02d}": sorted(v) for (s, t), v in bads.items()},
        "note": "Descriptive only: pairs share participants, channel pairs are dependent, no statistical inference."
    }, indent=2), encoding="utf-8")
    symmetric_rows, ordered_rows, matrices = [], [], {}
    for (segment, band), part in frame.groupby(["segment", "band"], sort=True):
        if len(part) != 15 or any(part[c].nunique() != 1 for c in ("epoch_count", "epoch_samples", "common_samples", "sfreq")):
            raise ValueError(f"Unmatched windows for {segment}/{band}")
        channels = None
        arrays = {}
        pair_rows = {}
        for kind in ("real_a", "real_b", "fake"):
            group = part[part.pair_type == kind].sort_values(["subject_a", "subject_b"])
            if set(zip(group.subject_a, group.subject_b)) != expected_pairs[kind] or len(group) != len(expected_pairs[kind]):
                raise ValueError(f"Unexpected {kind} pairs for {segment}/{band}")
            pair_rows[kind] = [row for _, row in group.iterrows()]
            for _, row in group.iterrows():
                channels, values = read_checked_matrix(row.output_file, channels)
                arrays[(kind, int(row.subject_a), int(row.subject_b))] = values
        assert channels is not None
        for symmetric, destination in ((True, symmetric_rows), (False, ordered_rows)):
            transformed = {key: symmetrize_electrode_labels(value) if symmetric else value for key, value in arrays.items()}
            group_means = {kind: np.mean(np.stack([transformed[(kind, int(r.subject_a), int(r.subject_b))]
                                                  for r in pair_rows[kind]]), axis=0)
                           for kind in pair_rows}
            for group in ("real_a", "real_b"):
                difference = group_means[group] - group_means["fake"]
                if symmetric:
                    matrices[(segment, band, group)] = difference
                for i, ch_i in enumerate(channels):
                    for j, ch_j in enumerate(channels):
                        if symmetric and j < i:
                            continue
                        record = {"segment": segment, "band": band, "comparison": group,
                            "channel_a": ch_i, "channel_b": ch_j, "epoch_count": int(part.epoch_count.iloc[0]),
                            "epoch_seconds": float(part.epoch_seconds.iloc[0]),
                            "real_mean": group_means[group][i, j], "fake_mean": group_means["fake"][i, j],
                            "real_minus_fake": difference[i, j],
                            "real_interpolated_pair_count": sum(interpolation_flags(r, bads, ch_i, ch_j, symmetric) for r in pair_rows[group]),
                            "fake_interpolated_pair_count": sum(interpolation_flags(r, bads, ch_i, ch_j, symmetric) for r in pair_rows["fake"])}
                        for kind in (group, "fake"):
                            for r in pair_rows[kind]:
                                name = f"{kind}_sub{int(r.subject_a):02d}_sub{int(r.subject_b):02d}"
                                record[name] = transformed[(kind, int(r.subject_a), int(r.subject_b))][i, j]
                        destination.append(record)
    sym = pd.DataFrame(symmetric_rows)
    sym.to_csv(args.output_dir / "edge_comparison_symmetric.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ordered_rows).to_csv(args.output_dir / "edge_comparison_ordered.csv", index=False, encoding="utf-8-sig")
    top = pd.concat([part.nlargest(15, "real_minus_fake").assign(direction="positive")
                     for _, part in sym.groupby(["segment", "band", "comparison"]) ] +
                    [part.nsmallest(15, "real_minus_fake").assign(direction="negative")
                     for _, part in sym.groupby(["segment", "band", "comparison"])], ignore_index=True)
    top.to_csv(args.output_dir / "largest_edge_differences.csv", index=False, encoding="utf-8-sig")
    absolute_limit = max(float(np.max(np.abs(m))) for m in matrices.values())
    limit = absolute_limit if absolute_limit > 0 else 1.0
    bands = ["delta", "theta", "alpha", "beta", "gamma"]
    ordered_segments = ["state_both_unfused_01", "state_own_team_fused_01", "event_own_special_01"]
    labels = [f"{ch}*" if ch in all_bads else ch for ch in channels]
    for segment in ordered_segments:
        for band in bands:
            fig, axes = plt.subplots(1, 2, figsize=(17, 8), constrained_layout=True)
            for ax, group, title in zip(axes, ("real_a", "real_b"),
                                        (f"Real sub07–09 s{run_metadata['session_a']:02d} − fake",
                                         f"Real sub10–12 s{run_metadata['session_b']:02d} − fake")):
                mat = matrices[(segment, band, group)]
                im = ax.imshow(mat, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), origin="upper")
                ax.set_title(title)
                ax.set_xticks(range(32), labels, rotation=90, fontsize=6)
                ax.set_yticks(range(32), labels, fontsize=6)
                ax.set_xlabel("Electrode label")
                ax.set_ylabel("Electrode label")
            fig.colorbar(im, ax=list(axes), shrink=.78, label="PLV difference")
            n = int(sym[(sym.segment == segment) & (sym.band == band)].epoch_count.iloc[0])
            fig.suptitle(f"Matched-epoch real − fake edge differences | {segment} | {band} | {n} epochs\n"
                         "Orientation-averaged; * electrode was interpolated in at least one recording; descriptive only", fontsize=11)
            target = args.output_dir / "heatmaps" / segment
            target.mkdir(parents=True, exist_ok=True)
            fig.savefig(target / f"{band}_real_minus_fake.png", dpi=160)
            plt.close(fig)
    print(f"Wrote {len(sym)} symmetric edge comparisons and {len(ordered_rows)} ordered comparisons to {args.output_dir}")


if __name__ == "__main__":
    main()

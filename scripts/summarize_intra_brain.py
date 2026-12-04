"""Summarize paired within-person state differences and p90 edge turnover."""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BEFORE = "state_both_unfused_01"
AFTER = "state_own_team_fused_01"
METRICS = ("mean_plv", "average_clustering", "characteristic_path_length", "global_efficiency",
           "local_efficiency", "weighted_modularity_greedy", "n_isolates", "largest_component_nodes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.run_dir / "intra_network_metrics.csv")
    frame = frame[(frame.status == "ok") & (frame["mode"] == "exclude_interpolated")]
    rows = []
    for (session, subject, band), group in frame.groupby(["session", "subject", "band"]):
        indexed = group.set_index("segment")
        if len(indexed) != 2 or set(indexed.index) != {BEFORE, AFTER}:
            raise ValueError(f"Missing or duplicate state: {session}, {subject}, {band}")
        left, right = indexed.loc[BEFORE], indexed.loc[AFTER]
        if left.epoch_count != right.epoch_count or left.epoch_seconds != right.epoch_seconds:
            raise ValueError("State epoch counts or lengths differ")
        if left.percentile != right.percentile:
            raise ValueError("State network thresholds differ")
        row = {"session": session, "subject": subject, "band": band,
               "epoch_count": int(left.epoch_count), "epoch_seconds": float(left.epoch_seconds),
               "bad_channels_interpolated": left.bad_channels_interpolated}
        for metric in METRICS:
            row[f"{metric}_before"] = left[metric]
            row[f"{metric}_after"] = right[metric]
            row[f"{metric}_change"] = right[metric] - left[metric]
        folder = args.run_dir / f"session{session:02d}" / f"sub{subject:02d}"
        suffix = f"intra_plv_{band}_exclude_interpolated_p{float(left.percentile):g}_adjacency.csv"
        adj_a = pd.read_csv(folder / BEFORE / suffix, index_col=0)
        adj_b = pd.read_csv(folder / AFTER / suffix, index_col=0)
        if list(adj_a.index) != list(adj_b.index):
            raise ValueError("State node labels differ")
        ij = np.triu_indices(len(adj_a), 1)
        mask_a, mask_b = adj_a.to_numpy()[ij] != 0, adj_b.to_numpy()[ij] != 0
        row["edge_intersection"] = int((mask_a & mask_b).sum())
        row["edge_union"] = int((mask_a | mask_b).sum())
        row["edge_jaccard"] = row["edge_intersection"] / row["edge_union"] if row["edge_union"] else np.nan
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(args.run_dir / "intra_state_differences.csv", index=False, encoding="utf-8-sig")
    alpha = result[result.band == "alpha"]
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), constrained_layout=True)
    metrics = (("mean_plv_change", "Mean PLV"), ("average_clustering_change", "Clustering (CC)"),
               ("global_efficiency_change", "Global efficiency (GE)"))
    for i, session in enumerate((1, 2, 3)):
        part = alpha[alpha.session == session].sort_values("subject")
        for j, (column, title) in enumerate(metrics):
            ax = axes[i, j]
            values = part[column].to_numpy()
            ax.bar([f"sub{s:02d}" for s in part.subject], values,
                   color=["#dd8547" if x >= 0 else "#3f80a9" for x in values])
            ax.axhline(0, color="black", lw=.8)
            limit = max(float(alpha[column].abs().max()) * 1.1, 1e-6)
            ax.set_ylim(-limit, limit)
            ax.set_title(f"Session {session:02d} / {title}")
            ax.set_ylabel("Own team fused − both unfused")
            ax.grid(axis="y", alpha=.2)
    percentiles = frame.percentile.unique()
    threshold_label = f"p{float(percentiles[0]):g}" if len(percentiles) == 1 else "varied percentile"
    fig.suptitle("Within-person alpha PLV networks: descriptive paired changes\n"
                 f"Matched epochs within session, {threshold_label}, permanently interpolated nodes excluded", fontsize=12)
    fig.savefig(args.run_dir / "alpha_intra_state_changes.png", dpi=170)
    plt.close(fig)
    print(f"Saved {len(result)} paired state rows: {args.run_dir}")


if __name__ == "__main__":
    main()

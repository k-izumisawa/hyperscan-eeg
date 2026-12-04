"""Summarize completed exploratory pair-window runs without inferential tests."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    summaries, correlations = [], []
    for folder in sorted(args.run_dir.glob("session*")):
        if not folder.is_dir():
            continue
        windows = pd.read_csv(folder / "pair_window_metrics.csv")
        nodes = pd.read_csv(folder / "pair_node_metrics.csv")
        plots = folder / "plots"
        for (pair, state, band), group in windows.groupby(["pair", "segment", "band"]):
            within = group[group.previous_state == state]
            summaries.append({"session": int(group.session.iloc[0]), "pair": pair, "segment": state,
                "band": band, "n_windows": len(group), "n_within_state_transitions": len(within),
                "mean_plv_across_windows": group.mean_plv.mean(),
                "mean_within_state_jaccard": within.jaccard.mean(),
                "mean_within_state_edge_spearman": within.rank_correlation.mean(),
                "mean_global_efficiency_binary": group.global_efficiency_binary.mean(),
                "mean_largest_component_cpl": group.cpl_largest_component.mean(),
                "mean_joystick_cosine": group.joystick_cosine_mean.mean(),
                "n_joystick_windows": int(group.joystick_cosine_mean.notna().sum())})
            for metric in ("mean_plv", "jaccard", "rank_correlation", "global_efficiency_binary", "cpl_largest_component"):
                eligible = within if metric in ("jaccard", "rank_correlation") else group
                for behavior in ("joystick_cosine_mean", "button_a_presses_per_second", "button_b_presses_per_second"):
                    valid = eligible[[metric, behavior]].dropna()
                    rho = (spearmanr(valid[metric], valid[behavior]).statistic
                           if len(valid) >= 4 and valid[metric].nunique() > 1 and valid[behavior].nunique() > 1 else np.nan)
                    correlations.append({"session": int(group.session.iloc[0]), "pair": pair, "segment": state,
                        "band": band, "metric": metric, "behavior": behavior, "n_overlapping_windows": len(valid),
                        "spearman_rho_descriptive": rho,
                        "warning": "Descriptive only; windows overlap; EEG/game alignment unverified"})
        for pair, part in windows.groupby("pair"):
            fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True, constrained_layout=True)
            fields = [("jaccard", "Edge Jaccard"), ("rank_correlation", "PLV rank Spearman"),
                      ("global_efficiency_binary", "Binary global efficiency"),
                      ("cpl_largest_component", "CPL (largest component)")]
            for band, color in {"theta": "#8b65a8", "alpha": "#347ab6", "beta": "#e08938", "gamma": "#55a477"}.items():
                for _, segment in part[part.band == band].groupby("segment"):
                    segment = segment.sort_values("window_center_seconds")
                    for ax, (field, ylabel) in zip(axes, fields):
                        ax.plot(segment.window_center_seconds, segment[field], marker="o", markersize=3, label=band, color=color)
                        ax.set_ylabel(ylabel); ax.grid(alpha=.2)
            handles, labels = axes[0].get_legend_handles_labels(); unique = dict(zip(labels, handles))
            axes[0].legend(unique.values(), unique.keys()); axes[-1].set_xlabel("Seconds from EEG game start")
            fig.suptitle(f"{pair} / {folder.name}: p90 pair-specific bipartite networks\n30 s windows, 10 s step; adjacent windows overlap")
            fig.savefig(plots / f"{pair}_edge_network_time_series.png", dpi=160); plt.close(fig)
            alpha = nodes[(nodes.pair == pair) & (nodes.band == "alpha")]
            subjects = sorted(alpha.subject.unique())
            fig, axes = plt.subplots(len(subjects), 1, figsize=(13, 8), squeeze=False, constrained_layout=True)
            for ax, subject in zip(axes[:, 0], subjects):
                part_nodes = alpha[alpha.subject == subject]
                top = part_nodes.groupby("channel").degree_fraction.mean().nlargest(8).index
                pivot = part_nodes[part_nodes.channel.isin(top)].pivot(index="channel", columns="window_center_seconds", values="degree_fraction").reindex(top)
                image = ax.imshow(pivot.to_numpy(), aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap="viridis")
                ax.set_yticks(np.arange(len(pivot)), pivot.index); ax.set_title(f"sub{subject:02d}: top 8 channels by mean degree")
                state_lookup = part_nodes.drop_duplicates("window_center_seconds").set_index("window_center_seconds").segment
                states = [state_lookup[x] for x in pivot.columns]
                labels = [f"{x:.1f}\n{'S1' if 'both_unfused' in state else 'S2'}" for x, state in zip(pivot.columns, states)]
                ax.set_xticks(np.arange(len(pivot.columns)), labels, rotation=45)
                for i in range(1, len(states)):
                    if states[i] != states[i - 1]:
                        ax.axvline(i - .5, color="white", linewidth=2)
                ax.set_xlabel("Window sequence: center seconds and state; gaps not to scale")
                fig.colorbar(image, ax=ax, label="Fraction of other player's nodes connected")
            fig.suptitle(f"{pair} / {folder.name}: alpha p90 node degree\nTop channels selected over all displayed windows; exploratory")
            fig.savefig(plots / f"{pair}_alpha_node_degree_heatmap.png", dpi=160); plt.close(fig)
    pd.DataFrame(summaries).to_csv(args.run_dir / "session_pair_state_band_summary.csv", index=False)
    pd.DataFrame(correlations).to_csv(args.run_dir / "behavior_correlations_all_metrics.csv", index=False)
    print(f"Summarized {len(summaries)} pair/state/band combinations")


if __name__ == "__main__":
    main()

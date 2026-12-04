"""Join controller button transitions with exploratory aligned EEG windows."""
from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scripts.run_pair_temporal_analysis import CASES, game_window, load_case_behavior

OUT = ROOT / 'data' / 'button_intra_inter_dynamics_20261106'
EEG = ROOT / 'data' / 'intra_inter_dynamics_20261106' / 'aligned_window_metrics.csv'

def corr(frame, behavioral, network):
    good = frame[[behavioral, network]].dropna()
    if len(good) < 5 or good[behavioral].nunique() < 2 or good[network].nunique() < 2:
        return len(good), np.nan
    return len(good), float(spearmanr(good[behavioral], good[network]).statistic)

def main():
    OUT.mkdir(parents=True, exist_ok=False)
    eeg = pd.read_csv(EEG); results = []; metadata = []
    for session, (subjects, name) in CASES.items():
        controllers, summary, alignment = load_case_behavior(ROOT / 'data' / 'game_metrics' / name, subjects)
        start = float(summary['analysis_start_lsl_timestamp'])
        alignment.to_csv(OUT / f'session{session:02d}_controller_clock_alignment.csv', index=False)
        subset = eeg[eeg.session == session].copy()
        for row in subset.itertuples(index=False):
            start_time = start + row.center_eeg_s - 2.5
            btn = game_window(controllers[row.subject_a], controllers[row.subject_b], start_time, 5.0)
            results.append({**row._asdict(), **{k:v for k,v in btn.items() if k.startswith('button_') or k.startswith('controller_')},
                'button_pair_press_count':btn['button_a_press_count'] + btn['button_b_press_count'],
                'button_pair_presses_per_second':btn['button_a_presses_per_second'] + btn['button_b_presses_per_second']})
        metadata.append({'session':session, 'source_csv':summary['xdf_path'], 'subject_map':summary['subject_map'],
                         'player_map':summary.get('player_map'), 'marker1_lsl':start})
        print(f'Loaded session {session}', flush=True)
    df = pd.DataFrame(results); df.to_csv(OUT / 'button_network_windows.csv', index=False)
    summary_rows = []
    corrs = []
    for key, g in df.groupby(['session','pair','state']):
        g = g.sort_values('center_segment_s'); nonboundary = g[~g.boundary_crossing].copy()
        if not nonboundary.empty:
            base = int(nonboundary.center_segment_s.iloc[0])
            independent = nonboundary[(nonboundary.center_segment_s-base) % 5 == 0]
        else: independent = nonboundary
        d = dict(zip(['session','pair','state'], key)); d.update(n_windows=len(g), n_nonoverlap=len(independent))
        for c in ['button_a_presses_per_second','button_b_presses_per_second','button_pair_presses_per_second']:
            d[c] = g[c].mean(); d[c+'_available_windows'] = int(g[c].notna().sum())
        summary_rows.append(d)
        pairs = [('button_a_presses_per_second','intra_a_mean_plv'),('button_b_presses_per_second','intra_b_mean_plv'),
                 ('button_a_presses_per_second','intra_a_jaccard_5s'),('button_b_presses_per_second','intra_b_jaccard_5s'),
                 ('button_a_presses_per_second','intra_a_cc'),('button_b_presses_per_second','intra_b_cc'),
                 ('button_pair_presses_per_second','inter_mean_plv'),('button_pair_presses_per_second','inter_minus_shifted'),
                 ('button_pair_presses_per_second','inter_jaccard_5s')]
        for behavior, network in pairs:
            n, rho = corr(independent,behavior,network)
            corrs.append({**dict(zip(['session','pair','state'],key)), 'behavior':behavior, 'network':network,'n_nonoverlap':n,'spearman_rho':rho})
    pd.DataFrame(summary_rows).to_csv(OUT / 'button_state_summary.csv',index=False)
    pd.DataFrame(corrs).to_csv(OUT / 'exploratory_correlations.csv',index=False)
    for (session,pair), group in df.groupby(['session','pair']):
        fig, axes = plt.subplots(4,1,figsize=(13,10),sharex=True,constrained_layout=True)
        for state,g in group.groupby('state',sort=False):
            g=g.sort_values('center_eeg_s'); x=g.center_eeg_s
            for ax in axes: ax.axvspan(x.min()-2.5,x.max()+2.5,color='#dceaf4' if 'both_unfused' in state else '#fbe6ce',alpha=.45)
            for c,label,color in [('button_a_presses_per_second','A','#2477ae'),('button_b_presses_per_second','B','#dc7925')]: axes[0].plot(x,g[c],color=color,label=label)
            for c,label,color in [('intra_a_mean_plv','Intra A','#2477ae'),('intra_b_mean_plv','Intra B','#dc7925')]: axes[1].plot(x,g[c],color=color,label=label)
            axes[2].plot(x,g.inter_mean_plv,color='#694c9d',label='Inter PLV'); axes[2].plot(x,g.inter_shifted_mean_plv,color='gray',ls='--',label='Shift control')
            for c,label,color in [('intra_a_jaccard_5s','Intra A','#2477ae'),('intra_b_jaccard_5s','Intra B','#dc7925'),('inter_jaccard_5s','Inter','#694c9d')]: axes[3].plot(x,g[c],color=color,label=label)
        for ax,label in zip(axes,['Button presses/s','Intra mean PLV','Inter mean PLV','Jaccard vs 5 s earlier']):
            ax.set_ylabel(label); ax.grid(alpha=.2); h,l=ax.get_legend_handles_labels(); unique=dict(zip(l,h)); ax.legend(unique.values(),unique.keys(),fontsize=8)
        axes[-1].set_xlabel('Seconds from assumed EEG start (approximate behavior alignment)')
        fig.suptitle(f'Session {session:02d}, {pair}: 5 s window / 1 s step\nBlue: neither team fused; orange: own team fused; exploratory')
        fig.savefig(OUT / f'session{session:02d}_{pair}_button_network.png',dpi=150); plt.close(fig)
    (OUT / 'run_config.json').write_text(json.dumps({'sources':metadata,'window_seconds':5,'step_seconds':1,
        'button_definition':'all button rising transitions, not duration held; simultaneous different buttons count separately',
        'coverage':'>= 90% interpolated grid coverage and max timestamp gap <= 0.1s; invalid is NaN',
        'correlation':'within-state Spearman, first eligible 5s grid, boundary-flagged windows excluded; descriptive',
        'alignment':'FIF start assumed marker 1, controller clock reconstructed against marker; EEG device synchronization and game-to-EEG timing not independently confirmed',
        'warning':'input timing gaps can underestimate button presses; user input is not necessarily game action; shared participants and windows are dependent'},indent=2),encoding='utf-8')
    print(f'Saved {len(df)} rows to {OUT}',flush=True)

if __name__ == '__main__': main()

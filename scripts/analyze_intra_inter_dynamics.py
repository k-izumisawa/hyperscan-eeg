"""Descriptive within-/between-brain temporal networks, aligned to existing 5 s runs."""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from configs.gattai_hyperscan_study import DESIGN, FREQ_BANDS, PATHS
from hyperscan_eeg import pipeline
from hyperscan_eeg.temporal_phase import filtered_unit_phases
from scripts.run_temporal_plv_window_comparison import phase_matrix

CASES = {1: (7, 8, 9), 2: (7, 8, 9), 3: (10, 11, 12)}
OUT = ROOT / 'data' / 'intra_inter_dynamics_20261106'
SOURCE = ROOT / 'data' / 'temporal_plv_5s_runs' / '20261102_alpha'

def describe(v, density=90):
    v = np.asarray(v)
    mask = v >= np.percentile(v, density)
    return mask, float(v.mean())

def comparison(v, old):
    if old is None:
        return np.nan, np.nan
    m, _ = describe(v); m0, _ = describe(old)
    union = np.count_nonzero(m | m0)
    rho = spearmanr(v, old).statistic
    return np.count_nonzero(m & m0) / union if union else np.nan, float(rho)

def intra(phase):
    m = phase_matrix(phase, phase)
    n = len(m); ix = np.triu_indices(n, 1); vals = m[ix]
    mask, mean = describe(vals)
    g = nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(zip(ix[0][mask], ix[1][mask]))
    return vals, mean, nx.average_clustering(g), nx.global_efficiency(g)

def run():
    OUT.mkdir(parents=True, exist_ok=False)
    mne.set_log_level('ERROR')
    band = next(b for b in FREQ_BANDS if b.name == 'alpha')
    records = []
    for session, subjects in CASES.items():
        src = SOURCE / f'session{session:02d}'
        w = pd.read_csv(src / 'window_metrics.csv'); w = w[w.window_seconds == 5]
        raws, phases, segments, bads = {}, {}, {}, {}
        for s in subjects:
            f = PATHS.preprocessed_dir.parent / 'preprocessed_qc' / PATHS.preprocessed_file(s, 'speaking', session).name
            raws[s] = mne.io.read_raw_fif(f, preload=True, verbose=False)
            phases[s], _ = filtered_unit_phases(raws[s], band)
            segments[s] = pipeline._load_segments(f, None, DESIGN.state_event_plans['speaking'])
            qc = f.with_name(f.name.replace('_raw.fif', '_qc.json'))
            bads[s] = json.loads(qc.read_text(encoding='utf-8'))['permanent_bad_channels_interpolated']
        for (state, pair), rows in w.groupby(['segment', 'pair'], sort=True):
            rows = rows.sort_values('center_segment_seconds')
            first = rows.iloc[0]; a, b = int(first.subject_a), int(first.subject_b)
            data = np.load(src / 'matrices' / state / f'{pair}_alpha_5s.npz')
            lookup = {round(float(t), 5): mat for t, mat in zip(data['center_eeg_seconds'], data['matrices'])}
            history = {}
            for row in rows.itertuples(index=False):
                center = int(row.center_segment_seconds)
                matrix = lookup[round(float(row.center_eeg_seconds), 5)]
                intervec = matrix.ravel(); i_mask, i_mean = describe(intervec)
                values, stats = {}, {}
                for s in (a, b):
                    start = segments[s][state].first_samp - raws[s].first_samp
                    sf = float(raws[s].info['sfreq'])
                    ix = [i for i, name in enumerate(raws[s].ch_names) if name not in bads[s]]
                    lo = start + round((center - 2.5) * sf); hi = lo + round(5 * sf)
                    vals, mean, cc, ge = intra(phases[s][ix, lo:hi]); values[s] = vals
                    stats[s] = (mean, cc, ge)
                prev = history.get(center - 5)
                ji, ri = comparison(intervec, prev[0] if prev else None)
                ja, ra = comparison(values[a], prev[1] if prev else None)
                jb, rb = comparison(values[b], prev[2] if prev else None)
                records.append({'session':session, 'state':state, 'pair':pair, 'subject_a':a, 'subject_b':b,
                    'center_segment_s':center, 'center_eeg_s':row.center_eeg_seconds,
                    'participant_start_difference_s':row.participant_start_difference_seconds,
                    'boundary_crossing':row.filter_support_crosses_state_boundary,
                    'intra_a_mean_plv':stats[a][0], 'intra_a_cc':stats[a][1], 'intra_a_ge':stats[a][2],
                    'intra_b_mean_plv':stats[b][0], 'intra_b_cc':stats[b][1], 'intra_b_ge':stats[b][2],
                    'inter_mean_plv':i_mean, 'inter_shifted_mean_plv':row.control_mean_plv,
                    'inter_minus_shifted':row.observed_minus_control,
                    'intra_a_jaccard_5s':ja, 'intra_b_jaccard_5s':jb, 'inter_jaccard_5s':ji,
                    'intra_a_rank_5s':ra, 'intra_b_rank_5s':rb, 'inter_rank_5s':ri})
                history[center] = (intervec, values[a], values[b])
            print(f'session {session} {state} {pair}: {len(rows)} windows', flush=True)
    frame = pd.DataFrame(records); frame.to_csv(OUT / 'aligned_window_metrics.csv', index=False)
    summ = []
    cols = ['intra_a_mean_plv','intra_b_mean_plv','inter_mean_plv','inter_minus_shifted',
            'intra_a_jaccard_5s','intra_b_jaccard_5s','inter_jaccard_5s',
            'intra_a_cc','intra_b_cc','intra_a_ge','intra_b_ge']
    for key, group in frame.groupby(['session','pair','state']):
        d = dict(zip(['session','pair','state'], key)); d['n_windows'] = len(group)
        d['n_nonoverlap_transitions'] = group.inter_jaccard_5s.notna().sum()
        d['n_boundary_crossing'] = int(group.boundary_crossing.sum())
        d.update({c:group[c].mean() for c in cols}); summ.append(d)
    pd.DataFrame(summ).to_csv(OUT / 'state_summary.csv', index=False)
    for (session,pair), group in frame.groupby(['session','pair']):
        fig, axs = plt.subplots(4, 1, figsize=(13,10), sharex=True, constrained_layout=True)
        for state, rows in group.groupby('state', sort=False):
            rows=rows.sort_values('center_eeg_s'); x=rows.center_eeg_s
            for col,label,color in [('intra_a_mean_plv','Intra A','#2477ae'),('intra_b_mean_plv','Intra B','#dc7925')]:
                axs[0].plot(x, rows[col], label=label, color=color)
            axs[1].plot(x, rows.inter_mean_plv, color='#694c9d',label='Inter observed')
            axs[1].plot(x, rows.inter_shifted_mean_plv, color='gray',linestyle='--',label='Inter shifted control')
            for col,label,color in [('intra_a_jaccard_5s','Intra A','#2477ae'),('intra_b_jaccard_5s','Intra B','#dc7925'),('inter_jaccard_5s','Inter','#694c9d')]:
                axs[2].plot(x,rows[col],color=color,label=label)
            axs[3].plot(x,rows.intra_a_cc,color='#2477ae',label='Intra A CC')
            axs[3].plot(x,rows.intra_b_cc,color='#dc7925',label='Intra B CC')
            for ax in axs: ax.axvspan(x.min()-2.5,x.max()+2.5,color='#dceaf4' if 'both_unfused' in state else '#fbe6ce',alpha=.45)
        for ax,y in zip(axs,['Intra mean PLV','Inter mean PLV','Jaccard vs 5 s earlier','Intra clustering (p90)']):
            ax.set_ylabel(y); ax.grid(alpha=.2); handles,labels=ax.get_legend_handles_labels(); ax.legend(dict(zip(labels,handles)).values(),dict(zip(labels,handles)).keys(),loc='best',fontsize=8)
        axs[-1].set_xlabel('Seconds from assumed EEG start; pair-average event alignment')
        fig.suptitle(f'Session {session:02d} {pair}: alpha 8–13 Hz, 5 s window / 1 s step\nBlue: both unfused; orange: own team fused; exploratory')
        fig.savefig(OUT / f'session{session:02d}_{pair}.png',dpi=150); plt.close(fig)
    print('Saved', OUT, flush=True)

if __name__ == '__main__': run()

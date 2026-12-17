"""Learned SpikingGamma encoder filters h_r(tau) of all stage-2 runs (10 images/class), per variant, cue condition,
role and seed, with the fixed ON/OFF/SUS filters for reference.
usage (from code/): python fig_learned_filters.py  -> results/encoding_study/figures/learned_filters_n10.png"""
import glob, json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))
K, F, L = 8, 0.7, 40
al = np.linspace(0.1, 0.9, K) ** F
kap = np.zeros((L, K)); b = np.zeros(K)
for t in range(L):
    p = b.copy(); b = al * p; b[1:] += (1 - al[1:]) * p[:-1]; b[0] += (t == 0); kap[t] = b
ref = {0: np.r_[0.27, -0.27, np.zeros(6)], 1: np.r_[-0.27, 0.27, np.zeros(6)], 2: np.full(K, 0.03)}
ROLE, RC = ['ON', 'OFF', 'SUS'], ['#B5541A', '#2B6CB0', '#6B6B6B']
runs = {}
for p in sorted(ROOT.glob('*encgamma*/summary.json')):
    s = json.loads(p.read_text()); c = s['design']['config']; e = s['encoding']
    if not c['gamma_enc_train'] or c['samples_per_class'] != 10:
        continue
    var = f'gamma{c["gamma_enc_roles"]} {"ON/OFF init" if c["gamma_enc_init"] == "onoff" else "random init"}'
    runs.setdefault((var, c['use_timing_cue']), []).append((c['seed'], np.array(e['encoder_filters_final']),
                                                            e['encoder_spikes_per_role_train']))
vars_ = ['gamma2 ON/OFF init', 'gamma3 ON/OFF init', 'gamma2 random init', 'gamma3 random init']
fig, axes = plt.subplots(len(vars_), 6, figsize=(19, 12), sharex=True)
for i, v in enumerate(vars_):
    for j, cue in enumerate((True, False)):
        for rr in range(3):
            ax = axes[i, 3 * j + rr]
            ax.axhline(0, color='k', lw=0.5)
            if rr == 2 and v.startswith('gamma2'):
                ax.axis('off'); continue
            ax.plot(kap @ ref[rr], color='k', ls='--', lw=1, label='fixed')
            for (seed, W, spr), ls in zip(sorted(runs.get((v, cue), [])), ['-', '-.', ':']):
                h = kap @ W[rr]
                ax.plot(h, color=RC[rr], ls=ls, lw=1.6, label=f's{seed}: sum {h.sum():+.2f}, {spr[rr]:.0f} spk/img')
            ax.set_title(f'{v}, {"cue" if cue else "no cue"}: {ROLE[rr]}', fontsize=9)
            ax.legend(fontsize=6.5, loc='upper right')
            if i == len(vars_) - 1:
                ax.set_xlabel('lag tau (steps)')
fig.suptitle('Learned encoder filters h_r(tau) = sum_k W_r^k kappa_k(tau) after training (10 images/class); dashed = '
             'fixed filter (ON [+a,-a,0..], OFF = -ON, SUS = 0.03/bucket); legend: area and spikes per image', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.97])
out = ROOT / 'figures' / 'learned_filters_n10.png'
fig.savefig(out, dpi=130)
print(out)

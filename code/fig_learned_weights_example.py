"""Example: fixed vs learned encoder weights (γ3, 100/class, cue, seed 7), their filters, and the drive they give
for one column with two strokes. usage: python fig_learned_weights_example.py"""
import glob, os
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))
W = {}
for tag, name in (('onoffFx', 'fixed'), ('onoffTr', 'learned')):
    p = glob.glob(str(ROOT / f'cue_*n100*encgamma3{tag}*seed7' / 'gamma_checkpoint.pt'))[0]
    W[name] = torch.load(p, map_location='cpu', weights_only=False)['final_model_state_dict']['encoder.W'].numpy()
K = 8; al = np.linspace(0.1, 0.9, K) ** 0.7; L = 51
kap = np.zeros((L, K)); b = np.zeros(K)
for t in range(L):
    p = b.copy(); b = al * p; b[1:] += (1 - al[1:]) * p[:-1]; b[0] += (t == 0); kap[t] = b
col = np.zeros(L); col[5:10] = 1; col[16:22] = 1                     # one column: strokes at rows 5-9 and 16-21
B = np.zeros((L, K)); b = np.zeros(K)
for t in range(L):
    p = b.copy(); b = al * p; b[1:] += (1 - al[1:]) * p[:-1]; b[0] += col[t]; B[t] = b
ROLE, RC = ['ON', 'OFF', 'SUS'], ['#B5541A', '#2B6CB0', '#6B6B6B']
fig, ax = plt.subplots(3, 3, figsize=(16, 10.5))
for r in range(3):
    a = ax[r, 0]
    a.bar(np.arange(K) - 0.2, W['fixed'][r], 0.4, color=RC[r], alpha=0.4, label='fixed (start)')
    a.bar(np.arange(K) + 0.2, W['learned'][r], 0.4, color=RC[r], label='learned (end)')
    a.axhline(0, color='k', lw=0.6); a.set_xticks(range(K))
    a.set_xticklabels([f'{k}\n(peak {pk})' for k, pk in enumerate([0, 1, 2, 5, 7, 10, 15, 24])], fontsize=7)
    a.set_ylabel(f'{ROLE[r]}: weight W^k')
    a.set_title(f'{ROLE[r]} weights per bucket (sum: fixed {W["fixed"][r].sum():+.2f}, learned {W["learned"][r].sum():+.2f})', fontsize=9)
    a.legend(fontsize=7)
    a = ax[r, 1]
    for name, ls, alp in (('fixed', '--', 0.6), ('learned', '-', 1)):
        a.plot(kap[:40] @ W[name][r], color=RC[r], ls=ls, alpha=alp, lw=1.8, label=name)
    a.axhline(0, color='k', lw=0.6); a.set_xlabel('steps after one ink pixel'); a.legend(fontsize=7)
    a.set_title(f'{ROLE[r]} filter h(τ): how one ink pixel affects the drive later', fontsize=9)
    a = ax[r, 2]
    a.fill_between(range(L), 0, col * 0.0001 + col, step='mid', color='0.9', label='ink (column)')
    for name, ls, alp in (('fixed', '--', 0.6), ('learned', '-', 1)):
        y = np.maximum(0, B @ W[name][r])
        a.plot(range(L), y / max(y.max(), 1e-9), color=RC[r], ls=ls, alpha=alp, lw=1.8,
               label=f'{name} (drive > 0 at T: {"yes" if y[27] > 1e-6 else "no"})')
    a.axvline(27, color='#D62728', ls=':'); a.text(27.5, 0.9, 'T=27\n(only here the\nencoder gets\ngradient)', fontsize=7, color='#D62728')
    a.set_xlabel('time step t'); a.set_ylabel('drive y(t) (normalised)'); a.legend(fontsize=7, loc='upper left')
    a.set_title(f'{ROLE[r]} drive for a column with two strokes', fontsize=9)
fig.suptitle('Learned vs fixed encoder weights (γ3, 100 images/class, cue, seed 7): weight moves onto the slow buckets, '
             'so the drive stays on until the decision time', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = ROOT / 'figures' / 'learned_weights_example_n100.png'
fig.savefig(out, dpi=130); print(out)

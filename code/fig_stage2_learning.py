"""Figure for 'why learning the encoder does not help' (reads stage2_learning_analysis.json).
usage: python fig_stage2_learning.py -> results/encoding_study/figures/stage2_why_learning_fails.png"""
import json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))
A = json.load(open(ROOT / 'stage2_learning_analysis.json'))
VC = {'fixed': '#2B6CB0', 'onoffinit': '#2E8B57', 'random': '#C0392B'}
fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))

# (a) where the encoder gets gradient at initialisation
for cue, ls in (('cue', '-'), ('nocue', '--')):
    gi = A[f'gamma3-onoffinit_{cue}_s7']['init_gradient']
    tot = np.array(gi['abs_grad_per_t']); act = np.array(gi['abs_grad_per_t_where_active'])
    a = ax[0, 0]
    a.plot(tot / tot.max(), color='k', ls=ls, lw=1.4, label=f'|dL/dy_enc(t)|, {cue}')
    a.plot(act / tot.max(), color='#E69F00', ls=ls, lw=1.4, label=f'... where y_enc > 0, {cue}')
ax[0, 0].axvspan(0, 27.5, color='0.9', zorder=0); ax[0, 0].text(1, 0.9, 'image rows 0-27', fontsize=8)
ax[0, 0].axvline(27, color='#D62728', ls=':'); ax[0, 0].set_xlim(0, 60)
ax[0, 0].set_xlabel('time step t'); ax[0, 0].set_ylabel('gradient (normalised)')
ax[0, 0].set_title('(a) at initialisation, the encoder gets gradient only at t >= 27\n'
                   '(gamma3, ON/OFF init, seed 7; share at t>=20: '
                   f'{A["gamma3-onoffinit_cue_s7"]["init_gradient"]["share_t_ge_20"]:.4f})', fontsize=10)
ax[0, 0].legend(fontsize=7)

# (b) gradient per role and bucket at init
gW = np.array(A['gamma3-onoffinit_cue_s7']['init_gradient']['dL_dW_init'])
for r, (name, c) in enumerate(zip(['ON', 'OFF', 'SUS'], ['#B5541A', '#2B6CB0', '#6B6B6B'])):
    ax[0, 1].bar(np.arange(8) + (r - 1) * 0.27, -gW[r], width=0.27, color=c, label=name)
ax[0, 1].axhline(0, color='k', lw=0.6); ax[0, 1].set_xlabel('bucket k (peak delay 0,1,2,5,7,10,15,24)')
ax[0, 1].set_ylabel('-dL/dW (direction of the first update)')
ax[0, 1].set_title('(b) first update: SUS and OFF grow on slow buckets,\nON gets almost no gradient (cue, seed 7)',
                   fontsize=10)
ax[0, 1].legend(fontsize=8)

# (c) when the trained encoders fire (held-out), mean over seeds
for var in ('fixed', 'onoffinit', 'random'):
    v = np.mean([A[f'gamma3-{var}_cue_s{s}']['enc_per_t'] for s in (7, 8, 9)], 0)
    ax[0, 2].plot(v, color=VC[var], lw=1.8, label=f'{var} ({np.sum(v):.0f} spikes/img)')
ax[0, 2].axvline(27, color='#D62728', ls=':'); ax[0, 2].axvspan(27.5, 50, color='0.93', zorder=0)
ax[0, 2].text(29, ax[0, 2].get_ylim()[1] * 0.85 if ax[0, 2].get_ylim()[1] else 1, 'after the image', fontsize=8)
ax[0, 2].set_xlim(0, 50); ax[0, 2].set_xlabel('time step t'); ax[0, 2].set_ylabel('encoder spikes / image / step')
ax[0, 2].set_title('(c) trained encoders fire more, and keep firing after the image\n(gamma3, cue, held-out, mean of 3 seeds)',
                   fontsize=10)
ax[0, 2].legend(fontsize=8)

# (d) share of encoder spikes in time windows
wins = ['t<20', '20-26', '27-29', '>=30']
for j, cue in enumerate(('cue', 'nocue')):
    pass
x = np.arange(4); w = 0.13; k = 0
for roles in (2, 3):
    for var in ('fixed', 'onoffinit', 'random'):
        v = np.mean([[A[f'gamma{roles}-{var}_cue_s{s}']['enc_share'][wd] for wd in wins] for s in (7, 8, 9)], 0)
        ax[1, 0].bar(x + (k - 2.5) * w, v, width=w, color=VC[var], alpha=0.55 if roles == 2 else 1,
                     label=f'gamma{roles} {var}')
        k += 1
ax[1, 0].set_xticks(x); ax[1, 0].set_xticklabels(wins); ax[1, 0].set_ylabel('share of encoder spikes')
ax[1, 0].set_title('(d) learned encoders move spikes to and past the decision time (cue)', fontsize=10)
ax[1, 0].legend(fontsize=7, ncol=2)

# (e) ablation: what the network relies on
labels, keep_early, keep_late = [], [], []
for roles in (2, 3):
    for var in ('fixed', 'onoffinit', 'random'):
        rs = [A[f'gamma{roles}-{var}_cue_s{s}'] for s in (7, 8, 9)]
        f = np.mean([r['final_strict'] for r in rs])
        labels.append(f'γ{roles}\n{var}')
        keep_early.append(np.mean([r['ablate_t>=20_strict'] for r in rs]) / f)   # only early spikes kept
        keep_late.append(np.mean([r['ablate_t<20_strict'] for r in rs]) / f)     # only late spikes kept
xx = np.arange(len(labels))
ax[1, 1].bar(xx - 0.2, keep_early, 0.4, color='#7FB3D5', label='only encoder spikes t<20 kept')
ax[1, 1].bar(xx + 0.2, keep_late, 0.4, color='#E59866', label='only encoder spikes t>=20 kept')
ax[1, 1].set_xticks(xx); ax[1, 1].set_xticklabels(labels, fontsize=8)
ax[1, 1].set_ylabel('held-out strict / intact strict')
ax[1, 1].set_title('(e) fixed nets need the early rows (shape); learned nets\nlean on the late encoder activity (cue)',
                   fontsize=10)
ax[1, 1].legend(fontsize=8); ax[1, 1].axhline(1, color='k', lw=0.5)

# (f) best checkpoint vs final, and fixed vs learned
for i, roles in enumerate((2, 3)):
    for j, var in enumerate(('fixed', 'onoffinit', 'random')):
        rs = [A[f'gamma{roles}-{var}_cue_s{s}'] for s in (7, 8, 9)]
        xpos = i * 4 + j
        ax[1, 2].bar(xpos - 0.2, np.mean([r['final_strict'] for r in rs]), 0.4, color=VC[var])
        ax[1, 2].bar(xpos + 0.2, np.mean([r['best_strict'] for r in rs]), 0.4, color=VC[var], alpha=0.4)
ax[1, 2].set_xticks([0, 1, 2, 4, 5, 6]); ax[1, 2].set_xticklabels(['γ2\nfixed', 'γ2\nON/OFF→', 'γ2\nrandom→', 'γ3\nfixed', 'γ3\nON/OFF→', 'γ3\nrandom→'], fontsize=8)
ax[1, 2].set_ylabel('held-out strict (cue)')
ax[1, 2].set_title('(f) final model (dark) vs early best-on-training checkpoint (light):\n'
                   'final is always better: no over-training', fontsize=10)
fig.suptitle('Why does learning the SpikingGamma encoder not help? (10 images/class)', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = ROOT / 'figures' / 'stage2_why_learning_fails.png'
fig.savefig(out, dpi=130); print(out)

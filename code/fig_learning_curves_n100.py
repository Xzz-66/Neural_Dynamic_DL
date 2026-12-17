"""Learning curves of the 100/class runs (seed 7): training strict, first-spike accuracy, curve loss and hidden
spikes per image over the optimizer steps; diamonds at the end = held-out value of the final model.
usage: python fig_learning_curves_n100.py -> results/encoding_study/figures/learning_curves_n100.png"""
import json, os
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))


def nm(c):
    e = c['input_encoding']
    if e != 'gamma':
        return {'binary': 'binary', 'lif_bin': 'LIF'}.get(e, e)
    return f"γ{c['gamma_enc_roles']} {'fixed' if not c['gamma_enc_train'] else 'learned'}"


ORDER = ['binary', 'LIF', 'γ2 fixed', 'γ3 fixed', 'γ2 learned', 'γ3 learned']
COL = {'binary': '#555555', 'LIF': '#9467BD', 'γ2 fixed': '#2B6CB0', 'γ3 fixed': '#5B9BD5',
       'γ2 learned': '#2E8B57', 'γ3 learned': '#7CC47F'}
D = {}
for p in ROOT.glob('*_n100_*seed7/gamma_checkpoint.pt'):
    s = json.loads((p.parent / 'summary.json').read_text()); c = s['design']['config']
    if c.get('enc_activity_penalty', 0):
        continue
    ev = p.parent / 'summary_eval.json'
    ho = json.loads(ev.read_text())['models']['GAMMA']['first_spike_accuracy_heldout'] if ev.exists() else None
    D[(nm(c), c['use_timing_cue'])] = (torch.load(p, map_location='cpu', weights_only=False)['history'], ho)
rows = [('strict_rate', 'training strict', 'held-out strict'),
        ('first_spike_accuracy', 'training first-spike acc', 'held-out first-spike acc'),
        ('train_curve_loss', 'training curve loss (log)', None),
        ('hidden_spikes_per_sample', 'hidden spikes / training image', None)]
fig, ax = plt.subplots(len(rows), 2, figsize=(15, 15), sharex=True)
k = 25                                                   # moving mean over 25 evaluations = 250 steps
for j, cue in enumerate((True, False)):
    for i, (key, lab, ho_lab) in enumerate(rows):
        a = ax[i, j]
        for n in ORDER:
            if (n, cue) not in D:
                continue
            h, ho = D[(n, cue)]
            x = np.array(h['step']); y = np.array(h[key], dtype=float)
            if key != 'train_curve_loss':
                a.plot(x, y, color=COL[n], lw=0.4, alpha=0.25)
            sm = np.convolve(y, np.ones(k) / k, mode='valid')
            a.plot(x[k - 1:], sm, color=COL[n], lw=1.7, label=n)
            if ho_lab and ho:
                v = ho['strict_rate'] if key == 'strict_rate' else ho['all']['accuracy']
                a.scatter([10350], [v], marker='D', s=40, color=COL[n], edgecolor='k', lw=0.6, zorder=4, clip_on=False)
        if key == 'train_curve_loss':
            a.set_yscale('log')
        if key in ('strict_rate', 'first_spike_accuracy'):
            a.set_ylim(0, 1.02)
            a.text(10350, 1.04, 'held-out\n(final)', ha='center', fontsize=7, va='bottom')
        a.set_ylabel(lab); a.grid(alpha=0.2); a.set_xlim(0, 10600)
    ax[0, j].set_title(f'100 images/class, {"cue" if cue else "no cue"} (seed 7); thin = raw, thick = moving mean '
                       f'over 250 epochs', fontsize=10)
    ax[-1, j].set_xlabel('epoch')
ax[0, 0].legend(fontsize=8, ncol=3, loc='lower right')
fig.suptitle('Learning curves, 100 images/class: training set over 10,000 epochs (full batch: 1 step = 1 epoch); diamonds = held-out (2,500 test '
             'images) of the final model', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.97])
out = ROOT / 'figures' / 'learning_curves_n100.png'
fig.savefig(out, dpi=130); print(out)

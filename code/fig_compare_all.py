"""Stage 1 + 2 overview (10 images/class): held-out strict, first-spike accuracy, hidden spikes and input events per
encoding, cue and no cue, mean ± sd over seeds with the individual seeds as dots.
usage: python fig_compare_all.py -> results/encoding_study/figures/compare_all_n10.png"""
import csv, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))
rows = [r for f in ('eval_summary_stage1.csv', 'eval_summary_stage2.csv') for r in csv.DictReader(open(ROOT / f))
        if r['n'] == '10']
enc = ['binary', 'lif_bin', 'onoff', 'onoff_sus', 'gamma2-fixed', 'gamma3-fixed', 'gamma2-onoffinit',
       'gamma3-onoffinit', 'gamma2-random', 'gamma3-random']
lab = ['binary', 'LIF', 'ON/OFF', 'ON/OFF\n+SUS', 'γ2\nfixed', 'γ3\nfixed', 'γ2\nON/OFF→', 'γ3\nON/OFF→', 'γ2\nrandom→',
       'γ3\nrandom→']
col = ['#888888', '#9467BD', '#B5541A', '#D9925B', '#2B6CB0', '#5B9BD5', '#2E8B57', '#66BB6A', '#C0392B', '#E57373']
metrics = [('heldout_strict', 'held-out strict'), ('heldout_fs_acc', 'held-out first-spike acc'),
           ('j0_hidden_spikes_per_image_t50', 'hidden spikes / image'),
           ('j0_input_events_per_image', 'input events / image\n(γ: encoder spikes)')]
fig, axes = plt.subplots(len(metrics), 2, figsize=(15, 13), sharex=True)
for j, cue in enumerate(('True', 'False')):
    for i, (k, name) in enumerate(metrics):
        ax = axes[i, j]
        for x, e in enumerate(enc):
            v = [float(r[k]) for r in rows if r['encoding'] == e and r['cue'] == cue]
            ax.bar(x, np.mean(v), yerr=np.std(v), color=col[x], alpha=0.85, capsize=3)
            ax.scatter(np.full(len(v), x), v, color='k', s=10, zorder=3)
        ax.axvline(3.5, color='k', lw=0.6, ls=':')
        if i < 2:
            ax.axhline(0.2, color='grey', lw=0.8, ls=':')
        ax.set_ylabel(name); ax.grid(axis='y', alpha=0.2)
        if i == 0:
            ax.set_title(f'10 images/class, {"cue" if cue == "True" else "no cue"}  (left of dotted line: stage 1, '
                         f'right: stage 2 gamma encoder; → = learned)', fontsize=10)
    axes[-1, j].set_xticks(range(len(enc))); axes[-1, j].set_xticklabels(lab, fontsize=8)
fig.suptitle('All encodings: held-out (2,500 test images) and activity, mean ± sd over 3 seeds (dots = seeds); '
             'chance = 0.20', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.97])
out = ROOT / 'figures' / 'compare_all_n10.png'
fig.savefig(out, dpi=130); print(out)

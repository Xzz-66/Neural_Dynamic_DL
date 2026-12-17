"""Training-size comparison (10 vs 100 images/class): held-out strict, first-spike acc, hidden spikes, jitter.
Reads summary.json / summary_eval.json / jitter.json of all runs. 10/class: mean ± sd of 3 seeds; 100/class: the
seeds that exist (dots).  usage: python fig_scale.py -> results/encoding_study/figures/scale_n10_n100.png + .md table"""
import json, os
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))


def name(c):
    e = c['input_encoding']
    if e != 'gamma':
        return e
    v = 'fixed' if not c['gamma_enc_train'] else ('onoffinit' if c['gamma_enc_init'] == 'onoff' else 'random')
    return f'gamma{c["gamma_enc_roles"]}-{v}'


R = defaultdict(list)
for p in ROOT.glob('*/summary_eval.json'):
    s = json.loads(p.read_text()); c = s['design']['config']; m = s['models']['GAMMA']
    tr = json.loads((p.parent / 'summary.json').read_text())['models']['GAMMA']
    j = json.loads((p.parent / 'jitter.json').read_text())['report']
    h = m['first_spike_accuracy_heldout']
    R[(name(c), c['use_timing_cue'], c['samples_per_class'])].append({
        'seed': c['seed'], 'train': tr['final_strict_rate'], 'strict': h['strict_rate'], 'acc': h['all']['accuracy'],
        'hid': j['0']['hidden_spikes_per_image_t50']['mean'], 'ev': j['0']['input_events_per_image']['mean'],
        'acc4': j['4']['first_spike_accuracy']['mean']})
ENC = ['binary', 'lif_bin', 'onoff', 'onoff_sus', 'gamma2-fixed', 'gamma3-fixed', 'gamma2-onoffinit', 'gamma3-onoffinit']
LAB = {'binary': 'binary', 'lif_bin': 'LIF', 'onoff': 'ON/OFF', 'onoff_sus': 'ON/OFF+SUS', 'gamma2-fixed': 'γ2 fixed',
       'gamma3-fixed': 'γ3 fixed', 'gamma2-onoffinit': 'γ2 learned', 'gamma3-onoffinit': 'γ3 learned'}
COL = {'binary': '#888888', 'lif_bin': '#9467BD', 'onoff': '#B5541A', 'onoff_sus': '#D9925B', 'gamma2-fixed': '#2B6CB0',
       'gamma3-fixed': '#5B9BD5', 'gamma2-onoffinit': '#2E8B57', 'gamma3-onoffinit': '#66BB6A'}
encs = [e for e in ENC if R.get((e, True, 100))]
lines = ['| cue | encoding | n/class | seeds | train strict | held-out strict | held-out fs-acc | hidden spikes/img | '
         'input events/img | fs-acc jitter d=4 |', '|' + '---|' * 10]
for cue in (True, False):
    for e in encs:
        for n in (10, 100):
            rs = R.get((e, cue, n), [])
            if not rs:
                continue
            f = lambda k, d=2: f'{np.mean([r[k] for r in rs]):.{d}f}' + (f' ± {np.std([r[k] for r in rs]):.{d}f}' if len(rs) > 1 else '')
            lines.append(f'| {"cue" if cue else "no"} | {LAB[e]} | {n} | {len(rs)} | {f("train")} | {f("strict")} | '
                         f'{f("acc")} | {f("hid", 1)} | {f("ev", 0)} | {f("acc4")} |')
(ROOT / 'scale_n10_n100.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
metrics = [('strict', 'held-out strict'), ('acc', 'held-out first-spike acc'), ('hid', 'hidden spikes / image'),
           ('acc4', 'first-spike acc, jitter d=4')]
fig, ax = plt.subplots(len(metrics), 2, figsize=(14, 13), sharex=True)
for j, cue in enumerate((True, False)):
    for i, (k, lab) in enumerate(metrics):
        a = ax[i, j]
        for x, e in enumerate(encs):
            for dx, n, alpha in ((-0.2, 10, 0.45), (0.2, 100, 1.0)):
                rs = R.get((e, cue, n), [])
                if not rs:
                    continue
                v = [r[k] for r in rs]
                a.bar(x + dx, np.mean(v), 0.38, color=COL[e], alpha=alpha,
                      yerr=np.std(v) if len(v) > 1 else None, capsize=2)
                a.scatter(np.full(len(v), x + dx), v, color='k', s=8, zorder=3)
        a.set_ylabel(lab); a.grid(axis='y', alpha=0.2)
        if k in ('strict', 'acc', 'acc4'):
            a.axhline(0.2, color='grey', ls=':', lw=0.8)
    ax[0, j].set_title(f'{"cue" if cue else "no cue"}: light = 10/class (3 seeds), dark = 100/class', fontsize=10)
    ax[-1, j].set_xticks(range(len(encs))); ax[-1, j].set_xticklabels([LAB[e] for e in encs], fontsize=8, rotation=20)
fig.suptitle('More training data: 10 vs 100 images/class (held-out 2,500 test images; dots = seeds)', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.97])
out = ROOT / 'figures' / 'scale_n10_n100.png'
fig.savefig(out, dpi=130); print(out)

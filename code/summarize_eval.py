"""Stage 1b / 2b summary: held-out accuracy and jitter robustness of every evaluated run.

usage (from code/):  python summarize_eval.py [--stage 1 | 2]
Reads results/encoding_study/*/summary_eval.json + jitter.json and writes, next to them:
  eval_summary_stage<S>.csv / .md     held-out strict, first-spike acc, hidden spikes; jitter accuracy at d = 0..4
  jitter_stage<S>.png                 accuracy, input events and hidden spikes vs jitter d (mean over seeds)

Held-out = 2,500 MNIST test images (500/class). Jitter numbers count events up to t = 50 (as in the notebook).
"""
import argparse, csv, json, os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))
ORDER = ['binary', 'lif_bin', 'onoff', 'onoff_sus']


def encoding_name(cfg):
    enc = cfg['input_encoding']
    if enc != 'gamma':
        return enc
    var = 'fixed' if not cfg['gamma_enc_train'] else ('onoffinit' if cfg['gamma_enc_init'] == 'onoff' else 'random')
    return f'gamma{cfg["gamma_enc_roles"]}-{var}'


def load(stage):
    rows = []
    for path in sorted(ROOT.glob('*/summary_eval.json')):
        s = json.loads(path.read_text())
        cfg = s['design']['config']
        if (cfg['input_encoding'] == 'gamma') != (stage == 2):
            continue
        jpath = path.parent / 'jitter.json'
        if not jpath.exists():
            continue
        j = json.loads(jpath.read_text())['report']
        m = s['models']['GAMMA']
        h = m['first_spike_accuracy_heldout']
        internals = m.get('internals') or {}
        row = {
            'run': path.parent.name, 'encoding': encoding_name(cfg), 'cue': cfg['use_timing_cue'],
            'n': cfg['samples_per_class'], 'seed': cfg['seed'],
            'heldout_strict': h['strict_rate'], 'heldout_fs_acc': h['all']['accuracy'],
            'heldout_no_event': h['no_event'] / h['all']['count'], 'heldout_ties': h['ties'] / h['all']['count'],
            'heldout_strict_t50': (m.get('heldout_t50') or {}).get('strict_rate'),
            'train_strict': m['final_strict_rate'],
        }
        for d, r in j.items():
            for k in ('strict_rate', 'first_spike_accuracy', 'input_events_per_image', 'hidden_spikes_per_image_t50'):
                row[f'j{d}_{k}'] = r[k]['mean']
        rows.append(row)
    return rows


def fmt(v, digits=2):
    v = [x for x in v if x is not None]
    if not v:
        return '–'
    return f'{np.mean(v):.{digits}f} ± {np.std(v):.{digits}f}' if len(v) > 1 else f'{v[0]:.{digits}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=int, default=1, choices=[1, 2])
    a = ap.parse_args()
    rows = load(a.stage)
    if not rows:
        print(f'no evaluated stage-{a.stage} runs in {ROOT}')
        return
    keys = list(rows[0])
    with (ROOT / f'eval_summary_stage{a.stage}.csv').open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    deltas = sorted({int(k[1:].split('_')[0]) for k in keys if k.startswith('j') and k.endswith('_strict_rate')})
    groups = defaultdict(list)
    for r in rows:
        groups[(r['n'], r['cue'], r['encoding'])].append(r)
    order = {e: i for i, e in enumerate(ORDER)}
    jit_cols = ' | '.join(f'fs-acc d={d}' for d in deltas)
    lines = [f'# Held-out (2,500 test images) and jitter, stage {a.stage} (mean ± sd over seeds)\n',
             f'| n/class | cue | encoding | seeds | train strict | held-out strict | held-out fs-acc | no event | '
             f'hidden spikes/img (t<=50) | input events/img | {jit_cols} | strict d=0 → d=4 |',
             '|' + '---|' * (10 + len(deltas))]
    for key in sorted(groups, key=lambda g: (g[0], not g[1], order.get(g[2], 99), g[2])):
        g = groups[key]
        n, cue, enc = key
        jit = ' | '.join(fmt([r[f'j{d}_first_spike_accuracy'] for r in g]) for d in deltas)
        lines.append(
            f'| {n} | {"cue" if cue else "no"} | {enc} | {len(g)} | {fmt([r["train_strict"] for r in g])} | '
            f'{fmt([r["heldout_strict"] for r in g])} | {fmt([r["heldout_fs_acc"] for r in g])} | '
            f'{fmt([r["heldout_no_event"] for r in g])} | {fmt([r["j0_hidden_spikes_per_image_t50"] for r in g], 1)} | '
            f'{fmt([r["j0_input_events_per_image"] for r in g], 1)} | {jit} | '
            f'{np.mean([r["j0_strict_rate"] for r in g]):.2f} → {np.mean([r[f"j{deltas[-1]}_strict_rate"] for r in g]):.2f} |')
    text = '\n'.join(lines) + '\n'
    (ROOT / f'eval_summary_stage{a.stage}.md').write_text(text)
    print(text)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    combos = sorted({(r['n'], r['cue']) for r in rows}, key=lambda c: (c[0], not c[1]))
    encs = sorted({r['encoding'] for r in rows}, key=lambda e: (order.get(e, 99), e))
    colors = {e: plt.get_cmap('tab10')(i) for i, e in enumerate(encs)}
    metrics = [('first_spike_accuracy', 'held-out first-spike acc'), ('strict_rate', 'held-out strict'),
               ('input_events_per_image', 'input events / image'), ('hidden_spikes_per_image_t50', 'hidden spikes / image')]
    fig, axes = plt.subplots(len(metrics), len(combos), figsize=(3.8 * len(combos), 2.6 * len(metrics)), squeeze=False)
    for j, (n, cue) in enumerate(combos):
        for e in encs:
            g = [r for r in rows if r['n'] == n and r['cue'] == cue and r['encoding'] == e]
            if not g:
                continue
            for i, (k, label) in enumerate(metrics):
                vals = np.array([[r[f'j{d}_{k}'] for d in deltas] for r in g])
                axes[i, j].errorbar(deltas, vals.mean(0), yerr=vals.std(0), color=colors[e], marker='o', ms=3,
                                    lw=1.2, capsize=2, label=e)
                axes[i, j].set_ylabel(label)
        axes[0, j].set_title(f'{n}/class, {"cue" if cue else "no cue"}')
        axes[-1, j].set_xlabel('jitter d (rows)')
        for ax in axes[:, j]:
            ax.grid(alpha=0.2)
            ax.set_xticks(deltas)
    for i in (0, 1):
        for ax in axes[i]:
            ax.axhline(0.2, color='grey', lw=0.8, ls=':')
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / f'jitter_stage{a.stage}.png', dpi=160)
    print(f'saved {ROOT}/eval_summary_stage{a.stage}.(csv|md) and jitter_stage{a.stage}.png')


if __name__ == '__main__':
    main()

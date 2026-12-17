"""Stage 1a / 2 summary: training accuracy of every finished encoding-study run.

usage (from code/):  python summarize_training.py [--stage 1 | 2]
Reads results/encoding_study/*/summary.json + gamma_checkpoint.pt (history) and writes, next to them:
  training_summary_stage<S>.csv      one row per run
  training_summary_stage<S>.md       mean ± sd over seeds per (encoding, cue, n)
  training_curves_stage<S>.png       strict rate and hidden spikes over training (mean over seeds)

Columns
  final_strict / final_fs_acc   training set, final model (strict: correct output fires once, exactly at T=27,
                                no other output event, events counted to t=100)
  window_strict                 mean strict over the last 200 evaluations (= 1,000 steps)
  first_strict1_step            first step at which strict = 1.0 (all training images)
  stable_step                   first step after 25 consecutive evaluations with strict = 1.0 (None = never)
  best_strict (best_step)       best strict during training
  hidden_spikes                 layer-1 spikes per training image (t <= 100), final model
  input_events                  input events per training image (gamma: encoder spikes)
  categories                    final error breakdown: wrong output / missing / extra / early>=2 / late>=2 / +-1
"""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import os
ROOT = Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))
CATS = ('strict', 'off_by_one', 'early_by_2plus', 'late_by_2plus', 'wrong_output', 'missing_event', 'extra_events')
ORDER = ['binary', 'lif_bin', 'onoff', 'onoff_sus']


def encoding_name(cfg):
    enc = cfg['input_encoding']
    if enc != 'gamma':
        return enc
    var = 'fixed' if not cfg['gamma_enc_train'] else ('onoffinit' if cfg['gamma_enc_init'] == 'onoff' else 'random')
    return f'gamma{cfg["gamma_enc_roles"]}-{var}'


def load(stage):
    rows = []
    for summary_path in sorted(ROOT.glob('*/summary.json')):
        s = json.loads(summary_path.read_text())
        cfg = s['design']['config']
        if (cfg['input_encoding'] == 'gamma') != (stage == 2):
            continue
        ck = torch.load(summary_path.parent / 'gamma_checkpoint.pt', map_location='cpu', weights_only=False)
        h = ck['history']
        m = s['models']['GAMMA']
        strict = np.array(h['strict_rate'])
        steps = np.array(h['step'])
        hit = np.nonzero(strict >= 1.0)[0]
        final_cats = ck['tail_categories'][-1].numpy()
        enc = s.get('encoding', {})
        rows.append({
            'run': summary_path.parent.name,
            'encoding': encoding_name(cfg), 'cue': cfg['use_timing_cue'], 'n': cfg['samples_per_class'],
            'seed': cfg['seed'],
            'final_strict': m['final_strict_rate'],
            'final_fs_acc': m['first_spike_accuracy_train']['all']['accuracy'],
            'window_strict': m['stability']['population_strict_rate']['mean'],
            'first_strict1_step': int(steps[hit[0]]) if hit.size else None,
            'stable_step': m['full_memorization_step'],
            'best_strict': m['best_strict_rate'], 'best_step': m['best_step'],
            'hidden_spikes': m['hidden_spikes_per_sample_final'],
            'input_events': enc.get('encoder_spikes_per_image_train',
                                    enc.get('input_events_train', {}).get('mean_per_image')),
            'calibration_gain': enc.get('calibration', {}).get('gain'),
            'parameters': s['design']['parameters'],
            'minutes': m['run_minutes'],
            **{f'cat_{c}': float((final_cats == i).mean()) for i, c in enumerate(CATS)},
            '_curve': (steps, strict, np.array(h['hidden_spikes_per_sample'])),
        })
    return rows


def fmt(values, digits=2):
    v = [x for x in values if x is not None]
    if not v:
        return '–'
    if len(v) == 1:
        return f'{v[0]:.{digits}f}'
    return f'{np.mean(v):.{digits}f} ± {np.std(v):.{digits}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=int, default=1, choices=[1, 2])
    a = ap.parse_args()
    rows = load(a.stage)
    if not rows:
        print(f'no finished stage-{a.stage} runs in {ROOT}')
        return
    keys = [k for k in rows[0] if not k.startswith('_')]
    with (ROOT / f'training_summary_stage{a.stage}.csv').open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})

    groups = defaultdict(list)
    for r in rows:
        groups[(r['n'], r['cue'], r['encoding'])].append(r)
    order = {e: i for i, e in enumerate(ORDER)}
    lines = [f'# Training accuracy, stage {a.stage} (mean ± sd over seeds)\n',
             '| n/class | cue | encoding | seeds | final strict | final fs-acc | window strict | '
             'reached strict 1.0 (step) | stable (step) | best strict | hidden spikes/img | input events/img | '
             'wrong / missing / extra / early / late |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for (n, cue, enc) in sorted(groups, key=lambda g: (g[0], not g[1], order.get(g[2], 99), g[2])):
        g = groups[(n, cue, enc)]
        reached = [r['first_strict1_step'] for r in g]
        stable = [r['stable_step'] for r in g]
        cats = ' / '.join(f'{np.mean([r[f"cat_{c}"] for r in g]):.2f}'
                          for c in ('wrong_output', 'missing_event', 'extra_events', 'early_by_2plus', 'late_by_2plus'))
        lines.append(
            f'| {n} | {"cue" if cue else "no"} | {enc} | {len(g)} | {fmt([r["final_strict"] for r in g])} | '
            f'{fmt([r["final_fs_acc"] for r in g])} | {fmt([r["window_strict"] for r in g])} | '
            f'{sum(x is not None for x in reached)}/{len(g)} ({fmt(reached, 0)}) | '
            f'{sum(x is not None for x in stable)}/{len(g)} ({fmt(stable, 0)}) | '
            f'{fmt([r["best_strict"] for r in g])} | {fmt([r["hidden_spikes"] for r in g], 1)} | '
            f'{fmt([r["input_events"] for r in g], 1)} | {cats} |')
    text = '\n'.join(lines) + '\n'
    (ROOT / f'training_summary_stage{a.stage}.md').write_text(text)
    print(text)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    combos = sorted({(r['n'], r['cue']) for r in rows}, key=lambda c: (c[0], not c[1]))
    fig, axes = plt.subplots(2, len(combos), figsize=(4.2 * len(combos), 6.5), squeeze=False, sharex=True)
    encs = sorted({r['encoding'] for r in rows}, key=lambda e: (order.get(e, 99), e))
    colors = {e: plt.get_cmap('tab10')(i) for i, e in enumerate(encs)}
    for j, (n, cue) in enumerate(combos):
        for e in encs:
            g = [r for r in rows if r['n'] == n and r['cue'] == cue and r['encoding'] == e]
            if not g:
                continue
            L = min(len(r['_curve'][0]) for r in g)
            steps = g[0]['_curve'][0][:L]
            for row, k in ((0, 1), (1, 2)):
                y = np.mean([r['_curve'][k][:L] for r in g], axis=0)
                axes[row, j].plot(steps, y, color=colors[e], lw=1.2, label=f'{e} ({len(g)})')
        axes[0, j].set_title(f'{n}/class, {"cue" if cue else "no cue"}')
        axes[0, j].set_ylim(-0.02, 1.02)
        axes[0, j].set_ylabel('training strict rate')
        axes[1, j].set_ylabel('hidden spikes / image')
        axes[1, j].set_xlabel('optimizer step')
        for ax in axes[:, j]:
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / f'training_curves_stage{a.stage}.png', dpi=160)
    print(f'saved {ROOT}/training_summary_stage{a.stage}.(csv|md) and training_curves_stage{a.stage}.png')


if __name__ == '__main__':
    main()

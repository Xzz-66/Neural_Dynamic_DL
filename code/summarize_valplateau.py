"""Summary of the 100/class runs with a validation set + reduce-on-plateau lr (seed 7), compared with the earlier
100/class runs (constant lr 1e-3, best checkpoint on training strict).

usage (from code/): python summarize_valplateau.py [--seed 7] [--sched plateau|cosine]
-> results/encoding_study/val{plateau,cosine}_n100.md / .json, figures/val{plateau,cosine}_curves_n100.png
(cosine: the table also lists the plateau run's held-out strict for comparison)

New runs: held-out (2,500 test images) of the checkpoint chosen on validation strict (100 images/class from the
MNIST train split) and of the final model; jitter d=4 for the chosen checkpoint. Old runs: held-out of the final
model (summary_eval.json) and of the best-on-training checkpoint (best_vs_final_n100.json).
"""
import argparse, json, os, re
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))
ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--sched', choices=['plateau', 'cosine'], default='plateau')
ap.add_argument('--zero-sum', action='store_true', help='cosine: γ fixed, learned and learned zero-sum only (cue)')
ap.add_argument('--out-dir', default=None, help='write the table and figure here instead of the results folder')
ap.add_argument('--hidden2', type=int, default=0, help='runs with a second hidden layer of this size (all 8 encoders)')
ap.add_argument('--variant', nargs='+', default=[], help="name parts the runs must contain, without the dash: actL lr0.0003 (default: neither)")
a = ap.parse_args()
MARK = {'plateau': '-val100-lrplat', 'cosine': '-val100-lrcos'}[a.sched]
OUT = f'val{a.sched}' + ('_zs' if a.zero_sum else '') + (f'_h2x{a.hidden2}' if a.hidden2 else '') + ''.join(f'_{v}' for v in a.variant)
OUT_DIR = Path(a.out_dir) if a.out_dir else ROOT
PLATEAU_JSON = ROOT / 'valplateau_n100.json'
plateau_rows = ({(r['cue'], r['model']): r for r in json.loads(PLATEAU_JSON.read_text())}
                if a.sched == 'cosine' and PLATEAU_JSON.exists() else {})
NAMES = [('binary', 'encbinary-'), ('LIF', 'enclif_bin-'),
         ('γ2 fixed', 'encgamma2onoffFxa0.27'), ('γ3 fixed', 'encgamma3onoffFxa0.27'),
         ('γ2 learned', 'encgamma2onoffTra0.27'), ('γ3 learned', 'encgamma3onoffTra0.27')]
if a.zero_sum:
    NAMES = NAMES[2:] + [('γ2 learned zero-sum', 'encgamma2onoffTra0.27-zs'), ('γ3 learned zero-sum', 'encgamma3onoffTra0.27-zs')]
OLD_KEY = {'binary': 'binary', 'LIF': 'lif_bin', 'γ2 fixed': 'gamma2-fixed', 'γ3 fixed': 'gamma3-fixed',
           'γ2 learned': 'gamma2-learned', 'γ3 learned': 'gamma3-learned'}
old_best = json.loads((ROOT / 'best_vs_final_n100.json').read_text())
OLD_KEY.update({'γ2 learned zero-sum': None, 'γ3 learned zero-sum': None})
if a.hidden2:                     # two hidden layers: all eight encoders; no constant-lr or plateau runs to compare with
    NAMES = NAMES + [('γ2 learned zero-sum', 'encgamma2onoffTra0.27-zs'), ('γ3 learned zero-sum', 'encgamma3onoffTra0.27-zs')]
    plateau_rows, old_best = {}, {}


def run_dir(cue, tag, new):
    pre = 'cue' if cue else 'nocue'
    hits = [p for p in ROOT.glob(f'{pre}_digits01234_n100_*{tag}*seed{a.seed}')
            if (MARK in p.name if new else '-val100-' not in p.name) and ('encact' not in p.name)
            and (('-zs-' in p.name) == tag.endswith('-zs'))
            and ((f'gamma12+{a.hidden2}-' in p.name) if a.hidden2 else ('gamma12+' not in p.name))
            and (all(f'-{v}-' in p.name for v in a.variant) if a.variant else not re.search(r'-actL|-lr[0-9]', p.name))]
    return hits[0] if hits else None


rows, curves = [], {}
for cue in (True, False):
    for name, tag in NAMES:
        new, old = run_dir(cue, tag, True), run_dir(cue, tag, False)
        if new is None or not (new / 'summary_eval.json').exists():
            continue
        s = json.loads((new / 'summary_eval.json').read_text())
        m = s['models']['GAMMA']; h = m['first_spike_accuracy_heldout']; cs = s['checkpoint_selection']
        jit = json.loads((new / 'jitter.json').read_text())['report']
        ck = torch.load(new / 'gamma_checkpoint.pt', map_location='cpu', weights_only=False)
        hist = ck['history']; st = np.array(hist['step']); lr = np.array(hist['lr'])
        floor = st[lr <= 1.0001e-5]
        i_best = int(np.where(st == cs['best_step'])[0][0])
        r = {'cue': 'cue' if cue else 'no', 'model': name, 'best_epoch': cs['best_step'],
             'val_strict_best': cs['best_val_strict_rate'],
             'train_strict_best': hist['strict_rate'][i_best], 'train_strict_final': hist['strict_rate'][-1],
             'train_fs_best': hist['first_spike_accuracy'][i_best], 'train_fs_final': hist['first_spike_accuracy'][-1],
             'val_strict_final': hist['val_strict_rate'][-1],
             'val_fs_best': hist['val_first_spike_accuracy'][i_best], 'val_fs_final': hist['val_first_spike_accuracy'][-1],
             'heldout_strict_best': h['strict_rate'], 'heldout_fs_best': h['all']['accuracy'],
             'heldout_strict_final': s['heldout_final_model']['strict_rate'],
             'heldout_fs_final': s['heldout_final_model']['first_spike_accuracy'],
             'lr_at_best': hist['lr'][i_best], 'epoch_lr_floor': int(floor[0]) if floor.size else None,
             'n_lr_reductions': int(np.sum(np.diff(lr) < 0)),
             'jitter4_fs_best': jit['4']['first_spike_accuracy']['mean'],
             'hidden_t50_best': jit['0']['hidden_spikes_per_image_t50']['mean']}
        if old is not None and (old / 'summary_eval.json').exists():
            so = json.loads((old / 'summary_eval.json').read_text())['models']['GAMMA']['first_spike_accuracy_heldout']
            r['old_heldout_strict_final'] = so['strict_rate']; r['old_heldout_fs_final'] = so['all']['accuracy']
        ob = old_best.get(f'{OLD_KEY[name]}_{"cue" if cue else "nocue"}_n100_s{a.seed}') if OLD_KEY[name] else None
        if ob:
            r['old_heldout_strict_trainbest'] = ob['best_heldout_strict']; r['old_best_epoch'] = ob['best_step']
        if (r['cue'], name) in plateau_rows:
            r['plateau_heldout_strict'] = plateau_rows[(r['cue'], name)]['heldout_strict_best']
        rows.append(r)
        curves[(r['cue'], name)] = {k: hist[k] for k in ('step', 'loss', 'val_loss', 'strict_rate', 'val_strict_rate', 'lr')}
        if old is not None and (old / 'gamma_checkpoint.pt').exists():
            ho = torch.load(old / 'gamma_checkpoint.pt', map_location='cpu', weights_only=False)['history']
            curves[(r['cue'], name)]['old_loss'] = ho['loss']; curves[(r['cue'], name)]['old_step'] = ho['step']


def f(v, d=2):
    return '–' if v is None else (f'{v:,}' if isinstance(v, int) else f'{v:.{d}f}')


lines = ['| cue | model | chosen epoch (val) | train strict: chosen / final | train fs-acc: chosen / final | val strict: chosen / final | val fs-acc: chosen / final '
         '| held-out strict: chosen / final | held-out fs-acc: chosen / final '
         '| constant (old): best / final | ' + ('plateau held-out strict | ' if a.sched == 'cosine' else 'lr floor reached at | ')
         + 'jitter d=4 fs-acc |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
for r in rows:
    lines.append(f"| {r['cue']} | {r['model']} | {f(r['best_epoch'])} | "
                 f"{f(r['train_strict_best'])} / {f(r['train_strict_final'])} | {f(r['train_fs_best'])} / {f(r['train_fs_final'])} | "
                 f"{f(r['val_strict_best'])} / {f(r['val_strict_final'])} | {f(r['val_fs_best'])} / {f(r['val_fs_final'])} | "
                 f"**{f(r['heldout_strict_best'])}** / {f(r['heldout_strict_final'])} | "
                 f"{f(r['heldout_fs_best'])} / {f(r['heldout_fs_final'])} | "
                 f"{f(r.get('old_heldout_strict_trainbest'))} / {f(r.get('old_heldout_strict_final'))} | "
                 + (f"{f(r.get('plateau_heldout_strict'))} | " if a.sched == 'cosine' else f"{f(r['epoch_lr_floor'])} | ")
                 + f"{f(r['jitter4_fs_best'])} |")
md = '\n'.join(lines) + ('\n\nChosen = the checkpoint with the highest validation strict (the best checkpoint on validation); '
                          'final = the model at epoch 10,000. Train = the 500 training images, evaluated in that epoch.'
                          + ('\nConstant (old) = constant-lr runs of 2026-12-04 (no validation set): best = checkpoint with the highest '
                             'training strict, final = model at epoch 10,000.' if a.sched == 'cosine' else ''))
print(md)
(OUT_DIR / f'{OUT}_n100.md').write_text(md + '\n')
(OUT_DIR / f'{OUT}_n100.json').write_text(json.dumps(rows, indent=1))

if curves:
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models = [n for n, _ in NAMES]
    fig, axes = plt.subplots(6, len(models), figsize=(2.9 * len(models), 13), sharex=True, squeeze=False)
    for b, cue in enumerate(('cue', 'no')):
        for j, name in enumerate(models):
            ax0, ax1, ax2 = axes[3 * b, j], axes[3 * b + 1, j], axes[3 * b + 2, j]
            c = curves.get((cue, name))
            if c is None:
                continue
            st = np.array(c['step'])
            lo = 0.5 * min(min(c['loss']), min(c['val_loss']))
            if 'old_loss' in c:
                ax0.plot(c['old_step'], np.clip(c['old_loss'], lo, None), color='0.7', lw=0.5,
                         label='train loss, old run (lr 1e-3)')
            ax0.plot(st, c['loss'], color='C0', lw=0.6, label='train loss')
            ax0.plot(st, c['val_loss'], color='C1', lw=0.6, label='validation loss')
            ax0.set_yscale('log'); ax0.set_ylim(bottom=lo)
            ax0.set_title(f'{name}, {"cue" if cue == "cue" else "no cue"}', fontsize=10)
            ax1.plot(st, c['strict_rate'], color='C0', lw=0.6, label='train strict')
            ax1.plot(st, c['val_strict_rate'], color='C1', lw=0.6, label='validation strict')
            r = [x for x in rows if x['cue'] == cue and x['model'] == name][0]
            ax1.axvline(r['best_epoch'], color='k', ls=':', lw=0.8)
            ax1.set_ylim(0, 1)
            ax1.text(0.98, 0.04, f"chosen @ {r['best_epoch']:,}\nheld-out {r['heldout_strict_best']:.2f}",
                     transform=ax1.transAxes, ha='right', va='bottom', fontsize=7)
            ax2.plot(st, c['lr'], color='k', lw=1); ax2.set_yscale('log')
            if b == 1:
                ax2.set_xlabel('epoch')
        axes[3 * b, 0].set_ylabel('loss'); axes[3 * b + 1, 0].set_ylabel('strict'); axes[3 * b + 2, 0].set_ylabel('learning rate')
    axes[0, 0].legend(fontsize=6); axes[1, 0].legend(fontsize=6, loc='center right')
    fig.suptitle('100 images/class, seed 7: validation set (100/class) + '
                 + ('reduce-on-plateau lr on validation loss (x0.5 after 500 epochs without improvement, floor 1e-5)'
                    if a.sched == 'plateau' else 'cosine lr 1e-3 -> 1e-5')
                 + '; 10,000 epochs, full batch. '
                 'Top 3 rows: cue; bottom 3 rows: no cue. Dotted line = checkpoint chosen on validation strict.',
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    (OUT_DIR / 'figures').mkdir(exist_ok=True)
    fig.savefig(OUT_DIR / 'figures' / f'{OUT}_curves_n100.png', dpi=120)
    print(OUT_DIR / 'figures' / f'{OUT}_curves_n100.png')

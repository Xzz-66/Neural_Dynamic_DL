"""One hidden layer vs two (12 + 12), cue, 100 images/class, validation 100/class, cosine lr, seed 7.

Reads the summary tables (summarize_valplateau.py), the activity files (activity_best_vs_final.py) and each run's
gamma_checkpoint.pt (history, tail_categories). Writes
  hidden2_comparison_n100.md / .json   accuracy, jitter, spikes, training stability, one vs two layers
  hidden2_curves_n100.json             validation strict / train loss curves for the figures
"""
import os
import argparse, json, re
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=str(Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))))
ap.add_argument('--act-dir', default=None, help='folder with the activity_valcosine*.json files (default: --root)')
a = ap.parse_args()
ROOT = Path(a.root)
ACT = Path(a.act_dir) if a.act_dir else ROOT

MODELS = [('binary', 'binary', 'encbinary-'), ('LIF', 'lif_bin', 'enclif_bin-'),
          ('γ2 fixed', 'gamma2-fixed', 'encgamma2onoffFxa0.27-'), ('γ3 fixed', 'gamma3-fixed', 'encgamma3onoffFxa0.27-'),
          ('γ2 learned', 'gamma2-learned', 'encgamma2onoffTra0.27-'), ('γ3 learned', 'gamma3-learned', 'encgamma3onoffTra0.27-'),
          ('γ2 zero-sum', 'gamma2-learned-zs', 'encgamma2onoffTra0.27-zs-'), ('γ3 zero-sum', 'gamma3-learned-zs', 'encgamma3onoffTra0.27-zs-')]
SUMMARY_NAME = {'γ2 zero-sum': 'γ2 learned zero-sum', 'γ3 zero-sum': 'γ3 learned zero-sum'}

# ---- summary rows (held-out / validation / jitter), cue only
one = {r['model']: r for f in ('valcosine_n100.json', 'valcosine_zs_n100.json')
       for r in json.loads((ROOT / f).read_text()) if r['cue'] == 'cue'}
two = {r['model']: r for r in json.loads((ROOT / 'valcosine_h2x12_n100.json').read_text()) if r['cue'] == 'cue'}

# ---- activity at the chosen and final checkpoints (2,500 held-out images)
act1, act2 = {}, {}
for f in ('activity_valcosine_n100.json', 'activity_valcosine_zs_g2_n100.json', 'activity_valcosine_zs_g3_n100.json',
          'activity_valcosine_binlif_n100.json'):
    act1.update(json.loads((ACT / f).read_text()))
for f in ('activity_valcosine_h2x12_gamma_n100.json', 'activity_valcosine_h2x12_lif_n100.json',
          'activity_valcosine_h2x12_bin_n100.json'):
    if (ACT / f).exists():
        act2.update(json.loads((ACT / f).read_text()))


def run_dir(tag, layers):
    arch = 'gamma12+12-' if layers == 2 else 'gamma12-'
    hits = [p for p in ROOT.glob(f'cue_digits01234_n100_{arch}*{tag}*seed7')
            if '-val100-lrcos' in p.name and 'encact' not in p.name and (('-zs-' in p.name) == ('-zs-' in tag))
            and not re.search(r'-actL|-lr[0-9]', p.name)]
    assert len(hits) <= 1, hits
    return hits[0] if hits else None


def stability(ck):
    """Strict status of the 500 training images over the last 200 evaluations (epochs 8,010-10,000)."""
    tail = ck['tail_categories']
    tail = torch.stack(list(tail)) if not torch.is_tensor(tail) else tail
    s = (tail == 0).numpy()                         # (200, 500) strict yes/no
    frac = s.mean(0)
    ch = (s[1:] != s[:-1]).sum(1)                   # status changes between consecutive evaluations
    h = len(ch) // 2
    return {'n_evals': int(s.shape[0]), 'nonstrict_per_eval': float((~s).sum(1).mean()),
            'always_strict': int((frac == 1).sum()), 'flipping': int(((frac > 0) & (frac < 1)).sum()),
            'flipping_mostly_strict': int(((frac >= 0.9) & (frac < 1)).sum()), 'never_strict': int((frac == 0).sum()),
            'changes_first_half': float(ch[:h].mean()), 'changes_second_half': float(ch[h:].mean())}


rows, curves = [], {}
for name, akey, tag in MODELS:
    for layers, summ, act in ((1, one, act1), (2, two, act2)):
        r = summ.get(SUMMARY_NAME.get(name, name))
        d = run_dir(tag, layers)
        if r is None or d is None or not (d / 'gamma_checkpoint.pt').exists():
            continue
        ck = torch.load(d / 'gamma_checkpoint.pt', map_location='cpu', weights_only=False)
        h = ck['history']
        ac = act.get(f'{akey}_cue_n100_s7')
        assert ac is None or ac['best_step'] == r['best_epoch'], (name, layers, ac['best_step'], r['best_epoch'])
        b = ac['best'] if ac else {}
        tl = np.array(h['train_loss'])
        row = {'model': name, 'layers': layers, 'run': d.name, 'chosen_epoch': r['best_epoch'],
               'val_strict_chosen': r['val_strict_best'], 'val_strict_final': r['val_strict_final'],
               'val_fs_chosen': r['val_fs_best'], 'val_fs_final': r['val_fs_final'],
               'heldout_strict_chosen': r['heldout_strict_best'], 'heldout_strict_final': r['heldout_strict_final'],
               'heldout_fs_chosen': r['heldout_fs_best'], 'heldout_fs_final': r['heldout_fs_final'],
               'jitter4_fs_chosen': r['jitter4_fs_best'],
               'train_strict_chosen': r['train_strict_best'], 'train_strict_final': r['train_strict_final'],
               'input_events': b.get('enc_t100', b.get('in_t100')),
               'hid1_t50': b.get('hid_t50'), 'hid2_t50': b.get('hid2_t50'),
               'hid_total_t50': (b.get('hid_t50') or 0) + (b.get('hid2_t50') or 0) if b else None,
               'train_loss_min': float(tl.min()), 'train_loss_min_epoch': int(h['step'][int(tl.argmin())]),
               'train_loss_final': float(tl[-1]),
               'curve_loss_min': float(np.min(h['train_curve_loss'])),
               'curve_loss_min_epoch': int(h['step'][int(np.argmin(h['train_curve_loss']))]),
               'curve_loss_end': float(np.mean(h['train_curve_loss'][-25:])),      # last 250 epochs
               'act_loss_end': float(np.mean(h['train_activity_loss'][-25:])),
               'grad_norm_end': float(np.mean(h['gradient_norm'][-25:])),
               'run_minutes': h.get('run_minutes')}
        row.update(stability(ck))
        rows.append(row)
        curves[f'{name}|{layers}'] = {'step': h['step'], 'val_strict': h['val_strict_rate'], 'train_loss': h['train_loss'],
                                      'curve_loss': h['train_curve_loss'], 'act_loss': h['train_activity_loss'],
                                      'hidden_spikes': h['hidden_spikes_per_sample'],
                                      'train_strict': h['strict_rate'], 'chosen': r['best_epoch']}

for r in rows:                                     # binary / LIF input is the same with one or two hidden layers
    if r['input_events'] is None:
        twin = [q for q in rows if q['model'] == r['model'] and q['input_events'] is not None]
        r['input_events'] = twin[0]['input_events'] if twin else None
(ROOT / 'hidden2_comparison_n100.json').write_text(json.dumps(rows, indent=1))
(ROOT / 'hidden2_curves_n100.json').write_text(json.dumps(curves))


def f2(x):
    return '—' if x is None else f'{x:.2f}'


def lossfmt(x):
    return f'{x:.1e}' if x > 1e-10 else '0'


def f0(x):
    return '—' if x is None else f'{x:.0f}'


by = {(r['model'], r['layers']): r for r in rows}
md = ['| model | hidden layers | chosen epoch | val strict: chosen / final | val fs-acc: chosen / final | '
      'held-out strict: chosen / final | held-out fs-acc: chosen / final | jitter d=4 fs-acc | input events | '
      'hidden spikes t≤50: L1 / L2 |', '|' + '---|' * 10]
for name, _, _ in MODELS:
    for L in (1, 2):
        r = by.get((name, L))
        if r is None:
            continue
        hid = f0(r['hid1_t50']) + (f' / {f0(r["hid2_t50"])}' if L == 2 else '')
        md.append(f"| {name if L == 1 else ''} | {L} | {r['chosen_epoch']:,} | {f2(r['val_strict_chosen'])} / {f2(r['val_strict_final'])} | "
                  f"{f2(r['val_fs_chosen'])} / {f2(r['val_fs_final'])} | **{f2(r['heldout_strict_chosen'])}** / {f2(r['heldout_strict_final'])} | "
                  f"{f2(r['heldout_fs_chosen'])} / {f2(r['heldout_fs_final'])} | {f2(r['jitter4_fs_chosen'])} | {f0(r['input_events'])} | {hid} |")
md += ['', 'Chosen = checkpoint with the highest validation strict; final = epoch 10,000. Held-out = 2,500 test images; '
       'validation = 500 training-split images not trained on. Spikes per image at the chosen checkpoint (held-out); '
       'input events = encoder spikes (γ) or input events (binary pixels, LIF spikes), t ≤ 100.', '']
md += ['| model | change in held-out strict (chosen / final) | change in fs-acc (chosen) | change in jitter d=4 | hidden spikes, 1 → 2 layers |',
       '|---|---|---|---|---|']
for name, _, _ in MODELS:
    r1, r2 = by.get((name, 1)), by.get((name, 2))
    if r1 is None or r2 is None:
        continue
    md.append(f"| {name} | {r2['heldout_strict_chosen'] - r1['heldout_strict_chosen']:+.2f} / "
              f"{r2['heldout_strict_final'] - r1['heldout_strict_final']:+.2f} | {r2['heldout_fs_chosen'] - r1['heldout_fs_chosen']:+.2f} | "
              f"{r2['jitter4_fs_chosen'] - r1['jitter4_fs_chosen']:+.2f} | {f0(r1['hid_total_t50'])} → {f0(r2['hid_total_t50'])} |")
md += ['', '| model | hidden layers | non-strict train images / evaluation | always strict | flipping (strict ≥ 90%) | never strict | '
       'status changes / evaluation, 8–9k → 9–10k | task loss: lowest (epoch) | end of training: task loss / activity penalty |', '|' + '---|' * 9]
for name, _, _ in MODELS:
    for L in (1, 2):
        r = by.get((name, L))
        if r is None:
            continue
        md.append(f"| {name if L == 1 else ''} | {L} | {r['nonstrict_per_eval']:.1f} | {r['always_strict']} | {r['flipping']} "
                  f"({r['flipping_mostly_strict']}) | {r['never_strict']} | {r['changes_first_half']:.1f} → {r['changes_second_half']:.1f} | "
                  f"{lossfmt(r['curve_loss_min'])} ({r['curve_loss_min_epoch']:,}) | {r['curve_loss_end']:.1e} / {r['act_loss_end']:.1e} |")
md += ['', 'Stability: the 500 training images at each of the last 200 evaluations (every 10 epochs, epochs 8,010–10,000). '
       'Task loss = the curve loss on the output; activity penalty = λ·mean((hidden signal / 2θ)²), λ = 1e-5, summed over the '
       'hidden layers; end of training = mean of the last 25 evaluations (epochs 9,760–10,000).']
(ROOT / 'hidden2_comparison_n100.md').write_text('\n'.join(md) + '\n')
print('\n'.join(md))

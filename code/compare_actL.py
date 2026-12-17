"""Two hidden layers with the per-layer activity penalty and starting lr 3e-4, vs the earlier runs.

For each encoder given (default: γ2 and γ3 zero-sum) three runs: one hidden layer (cosine 1e-3), two hidden layers
(cosine 1e-3, one penalty mean over 24 neurons), two hidden layers with ACTIVITY_NORM = 'layer' and LEARNING_RATE = 3e-4.
Reads summary_eval.json, jitter.json, gamma_checkpoint.pt (history, tail_categories) and the activity files. Writes
actL_comparison_n100.md / .json and actL_curves_n100.json.
"""
import os
import argparse, json, re
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=str(Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))))
ap.add_argument('--act-dir', default=None, help='folder with the activity_valcosine*.json files (default: --root)')
ap.add_argument('--models', nargs='+', default=['γ2 zero-sum', 'γ3 zero-sum'])
a = ap.parse_args()
ROOT = Path(a.root)
ACT = Path(a.act_dir) if a.act_dir else ROOT
TAG = {'binary': ('encbinary-', 'binary'), 'LIF': ('enclif_bin-', 'lif_bin'),
       'γ2 fixed': ('encgamma2onoffFxa0.27-', 'gamma2-fixed'), 'γ3 fixed': ('encgamma3onoffFxa0.27-', 'gamma3-fixed'),
       'γ2 learned': ('encgamma2onoffTra0.27-', 'gamma2-learned'), 'γ3 learned': ('encgamma3onoffTra0.27-', 'gamma3-learned'),
       'γ2 zero-sum': ('encgamma2onoffTra0.27-zs-', 'gamma2-learned-zs'), 'γ3 zero-sum': ('encgamma3onoffTra0.27-zs-', 'gamma3-learned-zs')}
VERSIONS = [('1 layer', 'gamma12-', False), ('2 layers', 'gamma12+12-', False), ('2 layers, per-layer penalty, lr 3e-4', 'gamma12+12-', True)]
ACT_FILES = {False: ['activity_valcosine_n100.json', 'activity_valcosine_zs_g2_n100.json', 'activity_valcosine_zs_g3_n100.json',
                     'activity_valcosine_binlif_n100.json'],
             True: ['activity_valcosine_h2x12_gamma_n100.json', 'activity_valcosine_h2x12_lif_n100.json',
                    'activity_valcosine_h2x12_bin_n100.json'],
             'new': ['activity_valcosine_h2x12_actL_lr3e-4_n100.json']}


def load_act(files):
    out = {}
    for f in files:
        if (ACT / f).exists():
            out.update(json.loads((ACT / f).read_text()))
    return out


def run_dir(tag, arch, new):
    hits = [p for p in ROOT.glob(f'cue_digits01234_n100_{arch}*{tag}*seed7')
            if '-val100-lrcos' in p.name and 'encact' not in p.name and (('-zs-' in p.name) == ('-zs-' in tag))
            and (('-actL-' in p.name and '-lr0.0003-' in p.name) if new else not re.search(r'-actL|-lr[0-9]', p.name))]
    assert len(hits) <= 1, hits
    return hits[0] if hits else None


def stability(ck):
    tail = ck['tail_categories']
    tail = torch.stack(list(tail)) if not torch.is_tensor(tail) else tail
    s = (tail == 0).numpy()
    frac = s.mean(0)
    ch = (s[1:] != s[:-1]).sum(1)
    h = len(ch) // 2
    return {'nonstrict_per_eval': float((~s).sum(1).mean()), 'always_strict': int((frac == 1).sum()),
            'flipping': int(((frac > 0) & (frac < 1)).sum()), 'never_strict': int((frac == 0).sum()),
            'changes_first_half': float(ch[:h].mean()), 'changes_second_half': float(ch[h:].mean())}


rows, curves = [], {}
for name in a.models:
    tag, akey = TAG[name]
    for label, arch, new in VERSIONS:
        d = run_dir(tag, arch, new)
        if d is None or not (d / 'summary_eval.json').exists():
            continue
        s = json.loads((d / 'summary_eval.json').read_text())
        jit = json.loads((d / 'jitter.json').read_text())['report']
        ck = torch.load(d / 'gamma_checkpoint.pt', map_location='cpu', weights_only=False)
        h, cs = ck['history'], s['checkpoint_selection']
        hm = s['models']['GAMMA']['first_spike_accuracy_heldout']
        i = h['step'].index(cs['best_step'])
        act = load_act(ACT_FILES['new' if new else (arch == 'gamma12+12-')]).get(f'{akey}_cue_n100_s7')
        assert act is None or act['best_step'] == cs['best_step'], (name, label)
        b, f = (act['best'], act['final']) if act else ({}, {})
        row = {'model': name, 'version': label, 'run': d.name, 'lr_start': h['lr'][0], 'activity_norm': ck['config'].get('activity_norm', 'all'),
               'chosen_epoch': cs['best_step'],
               'val_strict_chosen': cs['best_val_strict_rate'], 'val_strict_final': h['val_strict_rate'][-1],
               'val_fs_chosen': h['val_first_spike_accuracy'][i], 'val_fs_final': h['val_first_spike_accuracy'][-1],
               'train_strict_chosen': h['strict_rate'][i], 'train_strict_final': h['strict_rate'][-1],
               'heldout_strict_chosen': hm['strict_rate'], 'heldout_strict_final': s['heldout_final_model']['strict_rate'],
               'heldout_fs_chosen': hm['all']['accuracy'], 'heldout_fs_final': s['heldout_final_model']['first_spike_accuracy'],
               'jitter4_fs_chosen': jit['4']['first_spike_accuracy']['mean'],
               'enc_events_chosen': b.get('enc_t100'), 'hid1_t50_chosen': b.get('hid_t50'), 'hid2_t50_chosen': b.get('hid2_t50'),
               'hid1_t50_final': f.get('hid_t50'), 'hid2_t50_final': f.get('hid2_t50'),
               'l1_pen_final': f.get('hid_pen'), 'l2_pen_final': f.get('hid2_pen'),
               'curve_loss_end': float(np.mean(h['train_curve_loss'][-25:])), 'act_loss_end': float(np.mean(h['train_activity_loss'][-25:])),
               'curve_loss_min': float(np.min(h['train_curve_loss'])),
               'curve_loss_min_epoch': int(h['step'][int(np.argmin(h['train_curve_loss']))]),
               'grad_norm_end': float(np.mean(h['gradient_norm'][-25:])), 'run_minutes': h.get('run_minutes')}
        row.update(stability(ck))
        rows.append(row)
        curves[f'{name}|{label}'] = {'step': h['step'], 'val_strict': h['val_strict_rate'], 'curve_loss': h['train_curve_loss'],
                                     'act_loss': h['train_activity_loss'], 'lr': h['lr'], 'chosen': cs['best_step']}

(ROOT / 'actL_comparison_n100.json').write_text(json.dumps(rows, indent=1))
(ROOT / 'actL_curves_n100.json').write_text(json.dumps(curves))


def f2(x):
    return '—' if x is None else f'{x:.2f}'


def f0(x):
    return '—' if x is None else f'{x:.0f}'


md = ['| model | version | chosen epoch | val strict: chosen / final | training strict: chosen / final | held-out strict: chosen / final | '
      'held-out fs-acc: chosen / final | jitter d=4 fs-acc | encoder events | hidden spikes t≤50, chosen (L1 / L2) |', '|' + '---|' * 10]
for r in rows:
    hid = f0(r['hid1_t50_chosen']) + ('' if r['version'] == '1 layer' else f" / {f0(r['hid2_t50_chosen'])}")
    md.append(f"| {r['model']} | {r['version']} | {r['chosen_epoch']:,} | {f2(r['val_strict_chosen'])} / {f2(r['val_strict_final'])} | "
              f"{f2(r['train_strict_chosen'])} / {f2(r['train_strict_final'])} | **{f2(r['heldout_strict_chosen'])}** / {f2(r['heldout_strict_final'])} | "
              f"{f2(r['heldout_fs_chosen'])} / {f2(r['heldout_fs_final'])} | {f2(r['jitter4_fs_chosen'])} | {f0(r['enc_events_chosen'])} | {hid} |")
md += ['', '| model | version | end of training: task loss / activity penalty | final model: mean (y/2θ)² L1 / L2 | '
       'hidden spikes t≤50, final (L1 / L2) | non-strict train images / evaluation | flipping / never strict | gradient norm (end) |',
       '|' + '---|' * 8]
for r in rows:
    pen = f2(r['l1_pen_final']) + ('' if r['version'] == '1 layer' else f" / {f2(r['l2_pen_final'])}")
    hidf = f0(r['hid1_t50_final']) + ('' if r['version'] == '1 layer' else f" / {f0(r['hid2_t50_final'])}")
    md.append(f"| {r['model']} | {r['version']} | {r['curve_loss_end']:.1e} / {r['act_loss_end']:.1e} | {pen} | {hidf} | "
              f"{r['nonstrict_per_eval']:.1f} | {r['flipping']} / {r['never_strict']} | {r['grad_norm_end']:.3f} |")
md += ['', 'Chosen = checkpoint with the highest validation strict (100 images/class); final = epoch 10,000. Held-out = 2,500 test images. '
       'Activity penalty: "1 layer" and "2 layers" = λ · mean over all hidden neurons (λ/2 per layer with two layers); per-layer '
       'penalty = λ · (layer-1 mean + layer-2 mean). λ = 1e-5; gradient clipped at norm 1.0 in all runs (norm shown before clipping). '
       'End of training = mean of the last 25 evaluations; stability over the last 200 evaluations (epochs 8,010–10,000).']
(ROOT / 'actL_comparison_n100.md').write_text('\n'.join(md) + '\n')
print('\n'.join(md))

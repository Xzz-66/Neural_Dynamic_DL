"""Re-read every two-layer value from the run files and from an independent re-evaluation (activity files)."""
import os
import json, numpy as np, torch
from pathlib import Path
ROOT = Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))
ACT = ROOT
rows = json.loads((ROOT / 'hidden2_comparison_n100.json').read_text())
KEY = {'binary': 'binary', 'LIF': 'lif_bin', 'γ2 fixed': 'gamma2-fixed', 'γ3 fixed': 'gamma3-fixed', 'γ2 learned': 'gamma2-learned',
       'γ3 learned': 'gamma3-learned', 'γ2 zero-sum': 'gamma2-learned-zs', 'γ3 zero-sum': 'gamma3-learned-zs'}
act = {}
for f in sorted(ACT.glob('activity_valcosine*_n100.json')):
    if 'actL' in f.name:            # the later per-layer-penalty test has its own runs (compare_actL.py)
        continue
    lay = 2 if 'h2x12' in f.name else 1
    for k, v in json.loads(f.read_text()).items():
        act[(k, lay)] = v
bad = 0
for r in rows:
    d = ROOT / r['run']; s = json.loads((d / 'summary_eval.json').read_text()); j = json.loads((d / 'jitter.json').read_text())['report']
    ck = torch.load(d / 'gamma_checkpoint.pt', map_location='cpu', weights_only=False); h = ck['history']
    a = act[(f"{KEY[r['model']]}_cue_n100_s7", r['layers'])]
    checks = {
        'val strict at chosen epoch = max (ties: the later epoch is kept)':
            (h['val_strict_rate'][h['step'].index(r['chosen_epoch'])], max(h['val_strict_rate'])),
        'chosen epoch = checkpoint best_step': (r['chosen_epoch'], ck['best_step']),
        'val strict chosen = max history': (r['val_strict_chosen'], max(h['val_strict_rate'])),
        'held-out strict chosen: summary vs re-run': (r['heldout_strict_chosen'], a['best']['strict']),
        'held-out strict final: summary vs re-run': (r['heldout_strict_final'], a['final']['strict']),
        'held-out fs chosen: summary vs re-run': (r['heldout_fs_chosen'], a['best']['acc']),
        'held-out fs final: summary vs re-run': (r['heldout_fs_final'], a['final']['acc']),
        'jitter d=4 fs': (r['jitter4_fs_chosen'], j['4']['first_spike_accuracy']['mean']),
        'jitter d=0 fs = held-out fs chosen': (j['0']['first_spike_accuracy']['mean'], r['heldout_fs_chosen']),
        'hidden t50 (jitter d=0) vs layer-1 re-run': (j['0']['hidden_spikes_per_image_t50']['mean'], a['best']['hid_t50']),
    }
    for k, (x, y) in checks.items():
        ok = abs(float(x) - float(y)) <= 2e-3 * max(1.0, abs(float(y)))
        if not ok:
            bad += 1
            print('MISMATCH', r['model'], r['layers'], k, x, y)
print(f'{len(rows)} runs, {len(rows) * len(checks)} checks, {bad} mismatches')

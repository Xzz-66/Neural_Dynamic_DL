"""Table for the image-level stroke jitter (image_jitter.py --mode stroke) on the 14 one-layer runs.
The binarised test image is jittered before every encoder: each vertical run of ink in a column moves as one
piece by U{-d..d} rows, keeping its length. Writes jitter_image_onelayer_n100.csv / .md (stroke jitter only,
same layout as jitter_onelayer_n100.md) and checks d = 0 against each run's jitter.json."""
import os
import csv, json
from pathlib import Path
RUNS = Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))
RES = RUNS
ORDER = ['binary', 'LIF', 'γ2 fixed', 'γ3 fixed', 'γ2 learned', 'γ3 learned', 'γ2 zero-sum', 'γ3 zero-sum']
KEYS = ['strict_rate', 'first_spike_accuracy', 'no_event', 'input_events_per_image', 'hidden_spikes_per_image_t50']

S = json.load(open(RES / 'jitter_image_stroke_onelayer_n100.json'))
assert S['mode'] == 'stroke'
rows, problems = [], []
for run, v in S['runs'].items():
    ev0 = json.load(open(RUNS / run / 'jitter.json'))['report']['0']
    for k in KEYS:                                    # d = 0 is the unjittered held-out test
        if abs(v['report']['0'][k]['mean'] - ev0[k]['mean']) > 1e-6:
            problems.append(f'{run} d=0 {k}')
    for d in map(str, S['deltas']):
        r = {'cue': v['cue'], 'model': v['model'], 'd': int(d)}
        for k in KEYS + ['ink_pixels_per_image']:
            r[k + '_mean'], r[k + '_sd'] = v['report'][d][k]['mean'], v['report'][d][k]['std']
        rows.append(r)
print('runs', len(S['runs']), '| d = 0 check:', 'all passed' if not problems else problems)
print('largest sd over repeats, strict:', round(max(r['strict_rate_sd'] for r in rows), 4))

with open(RES / 'jitter_image_onelayer_n100.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]

def get(cue, model, d, k):
    return next(r[k + '_mean'] for r in rows if r['cue'] == cue and r['model'] == model and r['d'] == d)

L = ['| cue | encoder | strict: d=0 → d=4 (kept) | first-spike acc: d=0 → d=4 (kept) | no output event: d=0 → d=4 | input events/img: d=0 → d=4 | hidden spikes/img (t≤50): d=0 → d=4 |',
     '|---|---|---|---|---|---|---|']
for cue in ('cue', 'nocue'):
    for m in ORDER:
        if not any(r['model'] == m and r['cue'] == cue for r in rows):
            continue
        g = lambda k, d: get(cue, m, d, k)
        L.append(f"| {'cue' if cue == 'cue' else 'no cue'} | {m} "
                 f"| {g('strict_rate', 0):.2f} → {g('strict_rate', 4):.2f} ({100 * g('strict_rate', 4) / g('strict_rate', 0):.0f}%) "
                 f"| {g('first_spike_accuracy', 0):.2f} → {g('first_spike_accuracy', 4):.2f} ({100 * g('first_spike_accuracy', 4) / g('first_spike_accuracy', 0):.0f}%) "
                 f"| {100 * g('no_event', 0):.0f}% → {100 * g('no_event', 4):.0f}% "
                 f"| {g('input_events_per_image', 0):.0f} → {g('input_events_per_image', 4):.0f} "
                 f"| {g('hidden_spikes_per_image_t50', 0):.0f} → {g('hidden_spikes_per_image_t50', 4):.0f} |")
L += ['', 'Strict accuracy at every d, with the cue:', '', '| encoder | d = 0 | d = 1 | d = 2 | d = 3 | d = 4 |', '|---|---|---|---|---|---|']
for m in ORDER:
    L.append(f'| {m} | ' + ' | '.join(f"{get('cue', m, d, 'strict_rate'):.3f}" for d in range(5)) + ' |')
L += ['', 'One hidden layer (12), 100 training images/class, seed 7, cosine lr 1e-3 → 1e-5, checkpoint chosen on validation strict. '
      'Held-out 2,500 test images. Stroke jitter of the binarised image, before every encoder: each vertical run of ink in a column '
      'moves as one piece by U{−d..d} rows, keeping its length; 5 repeats per d (sd ≤ 0.013), events counted to t = 50. '
      'Each encoder then processes the jittered image (binary: as is; LIF: LIF spikes; γ: the model\'s encoder); the cue is never shifted. '
      'Input events: binary = ink pixels, LIF = LIF spikes, γ = encoder spikes in rows 0–27. No zero-sum runs without the cue.']
(RES / 'jitter_image_onelayer_n100.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))

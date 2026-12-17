"""Image-level timing jitter: shift the ink of the binarised test image, then let every encoder process it.

The existing jitter test (notebook jitter_test, jitter.json) shifts each encoder's OUTPUT events: binary pixels,
LIF spikes, or γ encoder spikes after the encoder filters. Here the jitter is applied to the binarised image
BEFORE any encoder, so all encoders see the same perturbed stimulus:
  binary  -> the jittered pixels are the input
  LIF     -> lif_bin_spikes(jittered pixels)
  γ       -> the jittered pixels go into the model, whose SpikingGamma encoder filters them
The timing cue is never moved. Modes:
  stroke  each vertical run of ink in a column (a stroke segment) moves as one piece by U{-d..d} rows,
          keeping its length (start clipped to 0..28-length); segments that land on each other merge
  pixel   every ink pixel moves on its own by U{-d..d} (the notebook's jitter_events, same seeds): for binary
          this is exactly the existing event-level test
d = 0..4, 5 repeats per d with seeds 1000*d + repeat (the same images for every model). Checkpoint chosen on
validation strict, held-out 2,500 test images, events counted to t = 50 as in jitter_test.
usage (from code/): python image_jitter.py --mode stroke --out /path/jitter_image_stroke_onelayer_n100.json
"""
import argparse, json, sys, time
import numpy as np
import torch
sys.argv, argv = sys.argv[:1], sys.argv[1:]
import analyse_stage2_learning as A

ap = argparse.ArgumentParser()
ap.add_argument('--mode', choices=['stroke', 'pixel'], required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--only', nargs='+', default=None, help='model names to include')
ap.add_argument('--cue', choices=['both', 'cue', 'nocue'], default='both')
ap.add_argument('--deltas', type=int, nargs='+', default=[0, 1, 2, 3, 4])
ap.add_argument('--repeats', type=int, default=5)
ap.add_argument('--n-images', type=int, default=0, help='use only the first N held-out images per class block (0 = all)')
a = ap.parse_args(argv)

ENC = {'binary': {'INPUT_ENCODING': 'binary'}, 'LIF': {'INPUT_ENCODING': 'lif_bin'}}
for r in (2, 3):
    base = {'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': r, 'GAMMA_ENC_INIT': 'onoff'}
    ENC[f'γ{r} fixed'] = dict(base, GAMMA_ENC_TRAIN=False)
    ENC[f'γ{r} learned'] = dict(base, GAMMA_ENC_TRAIN=True)
    ENC[f'γ{r} zero-sum'] = dict(base, GAMMA_ENC_TRAIN=True, ENC_ZERO_SUM='onoff')
ORDER = ['binary', 'LIF', 'γ2 fixed', 'γ3 fixed', 'γ2 learned', 'γ3 learned', 'γ2 zero-sum', 'γ3 zero-sum']
EXTRA = {'SAMPLES_PER_CLASS': 100, 'VALIDATION_PER_CLASS': 100, 'LR_SCHEDULE': 'cosine', 'EVAL_INTERVAL': 10}


def jitter_strokes(b, delta, rng):
    """b: (N, rows, cols) binary tensor. Each run of ink along the rows of a column moves as one piece."""
    if delta == 0:
        return b.clone()
    a_ = (b.detach().cpu().numpy() > 0).transpose(0, 2, 1)            # (N, cols, rows)
    n, c, rows = a_.shape
    pad = np.zeros((n, c, 1), dtype=np.int8)
    d = np.diff(np.concatenate([pad, a_.astype(np.int8), pad], axis=2), axis=2)
    st, en = np.argwhere(d == 1), np.argwhere(d == -1)                # same (n, c, row) order
    assert len(st) == len(en) and (st[:, :2] == en[:, :2]).all()
    length = en[:, 2] - st[:, 2]
    shift = rng.integers(-delta, delta + 1, size=len(st))
    new_start = np.clip(st[:, 2] + shift, 0, rows - length)
    rep = np.repeat(np.arange(len(st)), length)
    offset = np.arange(rep.size) - np.repeat(np.cumsum(length) - length, length)
    out = np.zeros((n, rows, c), dtype=np.float32)
    out[st[rep, 0], new_start[rep] + offset, st[rep, 1]] = 1.0
    return torch.from_numpy(out).to(b.device, b.dtype)


def load_jitter_events(g):
    """The notebook's jitter_events (event-level shifts) for the pixel mode."""
    import json as _j
    nb = _j.load(open(A.HERE / 'encoding_study.ipynb'))
    src = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    cell = [s for s in src if 'def jitter_events' in s][0]
    exec(cell[cell.index('def jitter_events'):cell.index('@torch.no_grad()\ndef jitter_test')], g)
    return g['jitter_events']


cues = {'both': (True, False), 'cue': (True,), 'nocue': (False,)}[a.cue]
out = {'mode': a.mode, 'deltas': a.deltas, 'repeats': a.repeats, 'events_counted_to': None, 'runs': {}}
t_start = time.time()
for cue in cues:
    for name in ORDER:
        if a.only and name not in a.only:
            continue
        if not cue and 'zero-sum' in name:
            continue                                                   # no zero-sum runs without the cue
        g = A.load_notebook(dict(ENC[name], USE_TIMING_CUE=cue, **EXTRA), 7)
        root = g['RESULTS_ROOT']
        assert 'gamma12-' in root.name and '-actL' not in root.name and '-lr0' not in root.name, root.name
        p = root / 'gamma_checkpoint.pt'
        if not p.exists():
            print('missing', root.name); continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        model = g['SpikingGammaNetwork'](); model.load_state_dict(ck['best_model_state_dict']); model.eval()
        pixels, hx, hy, _ = g['build_inputs'](g['mnist_test'], g['heldout_raw_indices'])
        if a.n_images:
            keep = torch.cat([torch.arange(k * 500, k * 500 + a.n_images) for k in range(5)])
            pixels, hx, hy = pixels[keep], hx[keep], hy[keep]
        npix, enc = g['PIXEL_INPUT_SIZE'], g['INPUT_ENCODING']
        b0 = g['binarize_pixels'](pixels)
        cue_part = hx[:, :, npix:]
        jitter_events = load_jitter_events(g) if a.mode == 'pixel' else None
        end, T = g['COMPARISON_END'], g['T']
        out['events_counted_to'] = end

        def encode(b):
            return g['lif_bin_spikes'](b) if enc == 'lif_bin' else b

        assert torch.equal(torch.cat([encode(b0), cue_part], -1), hx), 're-encoding does not reproduce the inputs'
        report = {}
        for delta in a.deltas:
            runs = []
            for rep in range(a.repeats if delta > 0 else 1):
                if a.mode == 'stroke':
                    bj = jitter_strokes(b0, delta, np.random.default_rng(1000 * delta + rep))
                else:
                    bj = jitter_events(b0, delta, torch.Generator().manual_seed(1000 * delta + rep))
                xin = encode(bj)
                with torch.no_grad():
                    res = g['run_model'](model, torch.cat([xin, cue_part], -1), return_traces=True)
                m = g['event_metrics'](g['truncate_result']({'output_events': res['output_events'],
                                                             'refractory_trace': res['output_events'],
                                                             'output_threshold': None}, end), hy)
                hidden = res['traces']['layer0_spikes'][:, :end + 1]
                if enc == 'gamma':
                    es = res['traces']['encoder_spikes']
                    n_in, n_in_all = float(es[:, :g['SEQUENCE_LENGTH']].sum((1, 2)).mean()), float(es.sum((1, 2)).mean())
                else:
                    n_in = n_in_all = float(xin.sum((1, 2)).mean())
                runs.append({'strict_rate': float(m['strict_per_sample'].float().mean()),
                             'first_spike_accuracy': float(m['first_spike_correct'].float().mean()),
                             'no_event': float(m['no_event'].float().mean()),
                             'ink_pixels_per_image': float(bj.sum((1, 2)).mean()),
                             'input_events_per_image': n_in, 'input_events_per_image_all_t': n_in_all,
                             'hidden_spikes_per_image_t50': float(hidden.sum((1, 2)).mean())})
            report[str(delta)] = {k: {'mean': float(np.mean([r[k] for r in runs])), 'std': float(np.std([r[k] for r in runs]))}
                                  for k in runs[0]}
        out['runs'][root.name] = {'model': name, 'cue': 'cue' if cue else 'nocue', 'best_step': int(ck['best_step']),
                                  'report': report}
        r0, r4 = report[str(a.deltas[0])], report[str(a.deltas[-1])]
        print(f"{'cue' if cue else 'nocue'} {name:12s} strict {r0['strict_rate']['mean']:.3f} -> {r4['strict_rate']['mean']:.3f}  "
              f"fs {r0['first_spike_accuracy']['mean']:.3f} -> {r4['first_spike_accuracy']['mean']:.3f}  "
              f"ink {r0['ink_pixels_per_image']['mean']:.1f} -> {r4['ink_pixels_per_image']['mean']:.1f}  "
              f"in {r0['input_events_per_image']['mean']:.1f} -> {r4['input_events_per_image']['mean']:.1f}  "
              f"({time.time() - t_start:.0f} s)", flush=True)
        json.dump(out, open(a.out, 'w'), indent=1)
print(a.out)

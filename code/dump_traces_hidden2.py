"""Spike rasters of the eight two-hidden-layer models (12 + 12, cue, 100/class, validation 100/class, cosine lr from 1e-3,
activity penalty as one mean over all hidden neurons) on one training image, chosen and final checkpoints.

Writes an .npz with, per model and checkpoint: input events (binary pixels, LIF spikes or encoder spikes; steps x channels),
layer-1 and layer-2 spikes (steps x 12), output events (steps x 5), plus the image and whether the model gets it strict.
usage (from code/): python dump_traces_hidden2.py --digit 0 --index 0 --out traces.npz
"""
import argparse, json, sys
import numpy as np
import torch
sys.argv, argv = sys.argv[:1], sys.argv[1:]
import analyse_stage2_learning as A

ap = argparse.ArgumentParser()
ap.add_argument('--digit', type=int, default=0)
ap.add_argument('--index', type=int, default=0, help='index among the training images of that digit')
ap.add_argument('--out', required=True)
a = ap.parse_args(argv)

ENC = {'binary': {'INPUT_ENCODING': 'binary'}, 'LIF': {'INPUT_ENCODING': 'lif_bin'}}
for r in (2, 3):
    base = {'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': r, 'GAMMA_ENC_INIT': 'onoff'}
    ENC[f'γ{r} fixed'] = dict(base, GAMMA_ENC_TRAIN=False)
    ENC[f'γ{r} learned'] = dict(base, GAMMA_ENC_TRAIN=True)
    ENC[f'γ{r} zero-sum'] = dict(base, GAMMA_ENC_TRAIN=True, ENC_ZERO_SUM='onoff')
ORDER = ['binary', 'LIF', 'γ2 fixed', 'γ3 fixed', 'γ2 learned', 'γ3 learned', 'γ2 zero-sum', 'γ3 zero-sum']
EXTRA = {'SAMPLES_PER_CLASS': 100, 'USE_TIMING_CUE': True, 'VALIDATION_PER_CLASS': 100, 'LR_SCHEDULE': 'cosine',
         'HIDDEN2_SIZE': 12, 'EVAL_INTERVAL': 10}
out, meta = {}, {}
for name in ORDER:
    g = A.load_notebook(dict(ENC[name], **EXTRA), 7)
    root = g['RESULTS_ROOT']
    assert 'gamma12+12-' in root.name and '-actL' not in root.name and '-lr0' not in root.name, root.name
    ck = torch.load(root / 'gamma_checkpoint.pt', map_location='cpu', weights_only=False)
    X, Y = g['memorization_x'], g['memorization_y']
    cls = g['DIGITS'].index(a.digit)
    idx = int(torch.nonzero(Y == cls).flatten()[a.index])
    x = X[idx:idx + 1]
    npix = g['PIXEL_INPUT_SIZE']
    meta[name] = {'run': root.name, 'best_step': int(ck['best_step']), 'image_index': idx}
    for which in ('best', 'final'):
        m = g['SpikingGammaNetwork'](); m.load_state_dict(ck[f'{which}_model_state_dict']); m.eval()
        with torch.no_grad():
            r = g['run_model'](m, x, return_traces=True)
            strict = bool(g['event_metrics'](g['run_model'](m, x), Y[idx:idx + 1])['strict_per_sample'][0])
        tr = {k: v[0].numpy() for k, v in r['traces'].items()}
        if 'encoder_spikes' in tr:                       # (steps, 28*R), column-major over roles -> role-major
            R = ENC[name]['GAMMA_ENC_ROLES']
            es = tr['encoder_spikes'].reshape(-1, 28, R)
            inp = np.concatenate([es[:, :, k] for k in range(R)], axis=1)
        else:
            inp = (x[0, :, :npix].numpy() > 0).astype(np.float32)
        key = f'{name}|{which}'
        out[key + '|in'] = inp.astype(np.uint8)
        out[key + '|l1'] = tr['layer0_spikes'].astype(np.uint8)
        out[key + '|l2'] = tr['layer1_spikes'].astype(np.uint8)
        out[key + '|out'] = tr['output_events'].astype(np.uint8)
        meta[name][f'{which}_strict'] = strict
        print(name, which, 'strict' if strict else 'not strict', 'in', int(inp.sum()), 'L1', int(tr['layer0_spikes'].sum()),
              'L2', int(tr['layer1_spikes'].sum()), 'out', {int(o): np.nonzero(tr['output_events'][:, o])[0].tolist()
                                                          for o in range(tr['output_events'].shape[1]) if tr['output_events'][:, o].any()},
              flush=True)
    out['image'] = x[0, :, :npix].numpy() if name == 'binary' else out.get('image', None)
    out['cue'] = x[0, :, npix].numpy()
out['meta'] = np.array(json.dumps({'digit': a.digit, 'index': a.index, 'T': int(g['T']), 'models': meta}))
np.savez_compressed(a.out, **{k: v for k, v in out.items() if v is not None})
print(a.out)

"""Hidden spikes before the first output spike (held-out 2,500 images).
For each image: t_out = time of the first output spike (any output). Count layer-1 spikes at t < t_out
('before') and at t <= t_out ('up to and including', the spikes that can drive the output at t_out, zero latency).
Images without any output event are reported separately (share) and excluded from the means.
usage: python hidden_before_output.py [--n 100] -> results/encoding_study/hidden_before_output_n<n>.json"""
import argparse, json, sys
import numpy as np, torch
sys.argv, argv = sys.argv[:1], sys.argv[1:]
import analyse_stage2_learning as A
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=100)
ap.add_argument('--seeds', type=int, nargs='+', default=[7]); a = ap.parse_args(argv)
ENC = {'binary': {'INPUT_ENCODING': 'binary'}, 'lif_bin': {'INPUT_ENCODING': 'lif_bin'},
       'onoff': {'INPUT_ENCODING': 'onoff'}, 'onoff_sus': {'INPUT_ENCODING': 'onoff_sus'}}
for r in (2, 3):
    ENC[f'gamma{r}-fixed'] = {'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': r, 'GAMMA_ENC_INIT': 'onoff', 'GAMMA_ENC_TRAIN': False}
    ENC[f'gamma{r}-learned'] = {'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': r, 'GAMMA_ENC_INIT': 'onoff', 'GAMMA_ENC_TRAIN': True}
out = {}
for name, ecfg in ENC.items():
    for cue in (True, False):
        for seed in a.seeds:
            cfg = dict(ecfg, SAMPLES_PER_CLASS=a.n, USE_TIMING_CUE=cue)
            if a.n >= 100:
                cfg['EVAL_INTERVAL'] = 10
            g = A.load_notebook(cfg, seed)
            path = g['RESULTS_ROOT'] / 'gamma_checkpoint.pt'
            if not path.exists():
                continue
            ck = torch.load(path, map_location='cpu', weights_only=False)
            m = g['SpikingGammaNetwork'](); m.load_state_dict(ck['final_model_state_dict']); m.eval()
            x, y = g['heldout_x'], g['heldout_y']
            hs, oe = [], []
            with torch.no_grad():
                for i in range(0, x.size(0), 500):
                    r = m(x[i:i + 500], return_traces=True)
                    hs.append(r['traces']['layer0_spikes']); oe.append(r['output_events'])
            hs, oe = torch.cat(hs), torch.cat(oe)                        # (N, steps, H), (N, steps, C)
            fired = oe.sum(2) > 0                                         # (N, steps)
            has = fired.any(1)
            t_out = torch.where(has, fired.float().argmax(1), torch.full_like(has, -1, dtype=torch.long))
            per_t = hs.sum(2)                                             # (N, steps)
            tt = torch.arange(per_t.size(1))[None]
            before = (per_t * (tt < t_out[:, None])).sum(1)[has].numpy()
            upto = (per_t * (tt <= t_out[:, None])).sum(1)[has].numpy()
            m_ = g['event_metrics']({'output_events': oe}, y)
            strict = m_['strict_per_sample']
            rec = {'no_event': float((~has).float().mean()), 'median_t_out': float(t_out[has].float().median()),
                   'before_mean': float(before.mean()), 'before_median': float(np.median(before)),
                   'upto_mean': float(upto.mean()),
                   'before_mean_strict_images': float((per_t * (tt < t_out[:, None])).sum(1)[strict].float().mean()),
                   'all_t50_mean': float(per_t[:, :51].sum(1).float().mean())}
            key = f'{name}_{"cue" if cue else "nocue"}_n{a.n}_s{seed}'
            out[key] = rec
            print(key, {k: round(v, 2) for k, v in rec.items()}, flush=True)
p = g['GAMMA_RESULTS'] / f'hidden_before_output_n{a.n}.json'
json.dump(out, open(p, 'w'), indent=1); print(p)

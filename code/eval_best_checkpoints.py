"""Held-out (2,500 test images) evaluation of the saved best-on-training checkpoint vs the final model.
usage: python eval_best_checkpoints.py [--n 100] [--seeds 7] -> results/encoding_study/best_vs_final_n<n>.json"""
import argparse, json, sys, time
import torch
sys.argv, argv = sys.argv[:1], sys.argv[1:]
import analyse_stage2_learning as A
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=100)
ap.add_argument('--seeds', type=int, nargs='+', default=[7]); a = ap.parse_args(argv)
ENC = {'binary': {'INPUT_ENCODING': 'binary'}, 'lif_bin': {'INPUT_ENCODING': 'lif_bin'}}
for r in (2, 3):
    ENC[f'gamma{r}-fixed'] = {'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': r, 'GAMMA_ENC_INIT': 'onoff', 'GAMMA_ENC_TRAIN': False}
    ENC[f'gamma{r}-learned'] = {'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': r, 'GAMMA_ENC_INIT': 'onoff', 'GAMMA_ENC_TRAIN': True}
out = {}
for name, ecfg in ENC.items():
    for cue in (True, False):
        for seed in a.seeds:
            t0 = time.time()
            cfg = dict(ecfg, SAMPLES_PER_CLASS=a.n, USE_TIMING_CUE=cue)
            if a.n >= 100:
                cfg['EVAL_INTERVAL'] = 10
            g = A.load_notebook(cfg, seed)
            p = g['RESULTS_ROOT'] / 'gamma_checkpoint.pt'
            if not p.exists():
                continue
            ck = torch.load(p, map_location='cpu', weights_only=False)
            rec = {'best_step': ck['best_step'], 'best_train_strict': ck['best_strict_rate'],
                   'final_train_strict': ck['history']['strict_rate'][-1]}
            for which in ('final', 'best'):
                m = g['SpikingGammaNetwork'](); m.load_state_dict(ck[f'{which}_model_state_dict']); m.eval()
                rec[f'{which}_heldout_strict'], rec[f'{which}_heldout_acc'] = A.strict_rate(g, m, g['heldout_x'], g['heldout_y'])
            key = f'{name}_{"cue" if cue else "nocue"}_n{a.n}_s{seed}'
            out[key] = rec
            print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()},
                  f'({time.time() - t0:.0f} s)', flush=True)
path = g['GAMMA_RESULTS'] / f'best_vs_final_n{a.n}.json'
json.dump(out, open(path, 'w'), indent=1); print(path)

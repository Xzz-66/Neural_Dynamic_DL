"""Stage-2-style mechanism analysis for the 100/class gamma runs (seed 7): encoder spike timing, early/late
encoder-spike ablation, held-out within ±1, learned filters. -> results/encoding_study/n100_learning_analysis.json"""
import json, sys
import numpy as np, torch
sys.argv = ['x']
import analyse_stage2_learning as A
out = {}
for cue in (True, False):
    for roles in (2, 3):
        for var, (init, train) in (('fixed', ('onoff', False)), ('learned', ('onoff', True))):
            cfg = {'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': roles, 'GAMMA_ENC_INIT': init,
                   'GAMMA_ENC_TRAIN': train, 'SAMPLES_PER_CLASS': 100, 'USE_TIMING_CUE': cue, 'EVAL_INTERVAL': 10}
            g = A.load_notebook(cfg, 7)
            ck = torch.load(g['RESULTS_ROOT'] / 'gamma_checkpoint.pt', map_location='cpu', weights_only=False)
            m = g['SpikingGammaNetwork'](); m.load_state_dict(ck['final_model_state_dict']); m.eval()
            x, y = g['heldout_x'], g['heldout_y']
            rec = {}
            rec['strict'], rec['acc'] = A.strict_rate(g, m, x, y)
            sp, pu = A.encoder_traces(g, m, x)
            per_t = sp.sum((0, 2)).numpy() / x.size(0)
            rec['enc_spikes_per_img'] = float(per_t.sum())
            rec['enc_share_t>=27'] = float(per_t[27:].sum() / per_t.sum())
            rec['enc_per_t'] = per_t[:51].tolist()
            late = pu.clone(); late[:, 20:] = 0
            rec['only_early_strict'], rec['only_early_acc'] = A.strict_rate(g, m, x, y, ((late > 0).float(), late))
            early = pu.clone(); early[:, :20] = 0
            rec['only_late_strict'], rec['only_late_acc'] = A.strict_rate(g, m, x, y, ((early > 0).float(), early))
            rec['filters'] = m.encoder.W.detach().numpy().tolist()
            key = f'gamma{roles}-{var}_{"cue" if cue else "nocue"}'
            out[key] = rec
            print(key, {k: round(v, 3) for k, v in rec.items() if isinstance(v, float)}, flush=True)
path = g['GAMMA_RESULTS'] / 'n100_learning_analysis.json'
json.dump(out, open(path, 'w'), indent=1); print(path)

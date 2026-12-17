"""Why does learning the SpikingGamma encoder not help? (stage 2, 10 images/class)

For each gamma run (n=10) this script measures, on the held-out set (2,500 images):
  1. held-out strict of the best training checkpoint vs the final model (over-fitting over training?)
  2. when the encoder fires: share of encoder spikes before t=20, 20-26, 27-29 and >=30
  3. ablation: encoder spikes removed for t>=20 (late) at test time -> drop in strict
  4. (fixed ON/OFF init, before training) where in time the encoder receives gradient: |dL/dy_enc(t)|,
     and how much of it falls on time steps where y_enc > 0 (only there can the filter weights change)
usage (from code/): python analyse_stage2_learning.py -> results/encoding_study/stage2_learning_analysis.json
"""
import contextlib, io, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('SPIKING_GAMMA_PROJECT_ROOT', str(HERE.parent))   # results/ and data/ live next to code/
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ['SPIKING_GAMMA_DEVICE'] = 'cpu'


def load_notebook(cfg, seed):
    os.environ['SPIKING_GAMMA_SEED'] = str(seed)
    base = {'HIDDEN_SIZE': 12, 'NUM_BUCKETS': 8, 'TRANSFER_F': 0.7, 'HIDDEN_FILTER': 'synapse',
            'OUTPUT_FILTER': 'synapse', 'ACTIVITY_PENALTY': 1e-5, 'WEIGHT_DECAY': 0.0, 'INIT_SCALE_L1': 2.0,
            'FIX_L1_BIAS_ZERO': True, 'CALIBRATE_INPUT': True, 'EVAL_HELDOUT': True, 'HELDOUT_PER_CLASS': 500}
    os.environ['SPIKING_GAMMA_OVERRIDE'] = json.dumps({**base, **cfg})
    nb = json.load(open(HERE / 'encoding_study.ipynb'))
    src = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    g = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for s in src[:6]:
            exec(s.replace('plt.show()', ''), g)
        exec("mnist_test = datasets.MNIST(DATA_ROOT, train=False, download=True)\n"
             "heldout_raw_indices = select_fixed_subset(mnist_test, HELDOUT_PER_CLASS, DATA_SEED)\n"
             "_, heldout_x, heldout_y, _ = build_inputs(mnist_test, heldout_raw_indices)\n", g)
        src10 = [s for s in src if 'def binary_inputs_with_cue' in s][0]
        i = src10.index('def binary_inputs_with_cue'); j = src10.index('def train_gamma_model')
        exec(src10[i:j], g)
    return g


import numpy as np
import torch

VARIANTS = {'fixed': ('onoff', False), 'onoffinit': ('onoff', True), 'random': ('random', True)}


def strict_rate(g, model, x, y, encoder_events=None):
    with torch.no_grad():
        outs = []
        for i in range(0, x.size(0), 500):
            ev = None if encoder_events is None else (encoder_events[0][i:i + 500], encoder_events[1][i:i + 500])
            outs.append(model(x[i:i + 500], encoder_events=ev)['output_events'])
        oe = torch.cat(outs)
    m = g['event_metrics']({'output_events': oe}, y)
    return float(m['strict_per_sample'].float().mean()), float(m['first_spike_correct'].float().mean())


def encoder_traces(g, model, x):
    with torch.no_grad():
        sp, pu = [], []
        for i in range(0, x.size(0), 500):
            tr = model(x[i:i + 500], return_traces=True)['traces']
            sp.append(tr['encoder_spikes']); pu.append(tr['encoder_pulse'])
    return torch.cat(sp), torch.cat(pu)


def init_gradient_profile(g):
    """dL/dy_enc(t) at initialisation (filters as initialised, hidden calibrated), training images."""
    torch.manual_seed(g['SEED'])
    model = g['SpikingGammaNetwork']()
    if g['INIT_SCALE_L1'] != 1.0:
        with torch.no_grad():
            (model.hidden.w if model.hidden.filter_mode == 'neuron' else model.hidden.W).mul_(g['INIT_SCALE_L1'])
    with torch.no_grad():
        model.hidden.bias.zero_()
    g['calibrate_input'](model, g['memorization_x'], g['binary_inputs_with_cue'](g['pixel_x']))
    store = []
    drive = model.encoder.drive

    def hooked(cb):
        y = drive(cb)
        if y.requires_grad:
            y.retain_grad()
        store.append(y)
        return y
    model.encoder.drive = hooked
    model.encoder.W.requires_grad_(True)
    model.train()
    model(g['memorization_x'], labels=g['memorization_y'], online_backward=True)
    gy = torch.stack([s.grad if s.grad is not None else torch.zeros_like(s) for s in store], 1)   # (N, steps, C*R)
    yv = torch.stack([s.detach() for s in store], 1)
    per_t = gy.abs().sum((0, 2)).numpy()
    active = (yv > 0).float()
    per_t_active = (gy.abs() * active).sum((0, 2)).numpy()
    R = model.encoder.roles
    gW = model.encoder.W.grad.detach().numpy()
    return {'abs_grad_per_t': per_t.tolist(), 'abs_grad_per_t_where_active': per_t_active.tolist(),
            'share_t_ge_20': float(per_t[20:].sum() / per_t.sum()),
            'share_active_t_ge_20': float(per_t_active[20:].sum() / max(per_t_active.sum(), 1e-30)),
            'share_of_grad_on_active_steps': float(per_t_active.sum() / per_t.sum()),
            'dL_dW_init': gW.tolist(),
            'active_share_per_role_t_ge_20': [float(per_t_active.reshape(1, -1).sum()) and
                                              float((gy.abs() * active)[:, 20:, r::R].sum() /
                                                    max((gy.abs() * active)[:, :, r::R].sum(), 1e-30))
                                              for r in range(R)]}


def main():
    root = None
    out = {}
    for cue in (True, False):
        for roles in (2, 3):
            for var, (init, train) in VARIANTS.items():
                for seed in (7, 8, 9):
                    cfg = {'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': roles, 'GAMMA_ENC_INIT': init,
                           'GAMMA_ENC_TRAIN': train, 'SAMPLES_PER_CLASS': 10, 'USE_TIMING_CUE': cue}
                    g = load_notebook(cfg, seed)
                    root = g['GAMMA_RESULTS']
                    ck = torch.load(g['RESULTS_ROOT'] / 'gamma_checkpoint.pt', map_location='cpu', weights_only=False)
                    x, y = g['heldout_x'], g['heldout_y']
                    rec = {}
                    final = g['SpikingGammaNetwork'](); final.load_state_dict(ck['final_model_state_dict']); final.eval()
                    best = g['SpikingGammaNetwork'](); best.load_state_dict(ck['best_model_state_dict']); best.eval()
                    rec['final_strict'], rec['final_acc'] = strict_rate(g, final, x, y)
                    rec['best_strict'], rec['best_acc'] = strict_rate(g, best, x, y)
                    rec['best_step'] = ck['best_step']
                    sp, pu = encoder_traces(g, final, x)
                    per_t = sp.sum((0, 2)).numpy() / x.size(0)
                    rec['enc_spikes_per_img'] = float(per_t.sum())
                    rec['enc_share'] = {'t<20': float(per_t[:20].sum() / per_t.sum()),
                                        '20-26': float(per_t[20:27].sum() / per_t.sum()),
                                        '27-29': float(per_t[27:30].sum() / per_t.sum()),
                                        '>=30': float(per_t[30:].sum() / per_t.sum())}
                    rec['enc_per_t'] = per_t[:51].tolist()
                    late = pu.clone(); late[:, 20:] = 0
                    rec['ablate_t>=20_strict'], rec['ablate_t>=20_acc'] = strict_rate(
                        g, final, x, y, ((late > 0).float(), late))
                    early = pu.clone(); early[:, :20] = 0
                    rec['ablate_t<20_strict'], rec['ablate_t<20_acc'] = strict_rate(
                        g, final, x, y, ((early > 0).float(), early))
                    if var != 'random' and seed == 7:
                        rec['init_gradient'] = init_gradient_profile(g)
                    key = f'gamma{roles}-{var}_{"cue" if cue else "nocue"}_s{seed}'
                    out[key] = rec
                    print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()
                                if k not in ('enc_per_t', 'init_gradient')},
                          'init grad t>=20 share' if 'init_gradient' in rec else '',
                          round(rec['init_gradient']['share_active_t_ge_20'], 3) if 'init_gradient' in rec else '',
                          flush=True)
    path = root / 'stage2_learning_analysis.json'
    json.dump(out, open(path, 'w'), indent=1)
    print(path)


if __name__ == '__main__':
    main()

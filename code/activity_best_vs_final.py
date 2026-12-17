"""Hidden and encoder activity of the best-on-training checkpoint vs the final model (held-out, 2,500 test images).

Per model (final, best), averaged over images:
  hidden: spikes/img during the input (t <= 27), up to t = 50, whole simulation (t <= 100), before the first
          output spike (images with an output event only), and the penalised term mean_{t,h} (y_h / 2 theta0)^2
  encoder (gamma only): spikes/img at t <= 27, t <= 50, t <= 100, share of encoder spikes at t >= 27, and
          mean_{t,c,r} (y_enc / 2 theta_enc)^2 (the quantity the encoder activity penalty would act on)
usage: python activity_best_vs_final.py [--n 100] [--seeds 7] -> results/encoding_study/activity_best_vs_final_n<n>.json"""
import argparse, json, sys, time
import torch
sys.argv, argv = sys.argv[:1], sys.argv[1:]
import analyse_stage2_learning as A
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=100)
ap.add_argument('--seeds', type=int, nargs='+', default=[7])
ap.add_argument('--val', type=int, default=0, help='runs with a validation set: best = checkpoint chosen on validation')
ap.add_argument('--lr-schedule', choices=['none', 'plateau', 'cosine'], default='none')
ap.add_argument('--zero-sum', action='store_true', help='add the learned encoders trained with the zero-sum rule')
ap.add_argument('--cue', choices=['both', 'cue', 'nocue'], default='both')
ap.add_argument('--only', nargs='+', default=None, help='encoding names to include (e.g. gamma3-fixed gamma3-learned-zs)')
ap.add_argument('--out', default=None, help='output json path')
ap.add_argument('--hidden2', type=int, default=0, help='runs with a second hidden layer of this size')
ap.add_argument('--lr', type=float, default=1e-3, help='starting learning rate of the runs')
ap.add_argument('--act-norm', choices=['all', 'layer'], default='all')
a = ap.parse_args(argv)
ENC = {'binary': {'INPUT_ENCODING': 'binary'}, 'lif_bin': {'INPUT_ENCODING': 'lif_bin'}}
for r in (2, 3):
    ENC[f'gamma{r}-fixed'] = {'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': r, 'GAMMA_ENC_INIT': 'onoff', 'GAMMA_ENC_TRAIN': False}
    ENC[f'gamma{r}-learned'] = {'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': r, 'GAMMA_ENC_INIT': 'onoff', 'GAMMA_ENC_TRAIN': True}
    if a.zero_sum:
        ENC[f'gamma{r}-learned-zs'] = dict(ENC[f'gamma{r}-learned'], ENC_ZERO_SUM='onoff')
if a.only:
    ENC = {k: v for k, v in ENC.items() if k in a.only}
CUES = {'both': (True, False), 'cue': (True,), 'nocue': (False,)}[a.cue]
EXTRA = {}
if a.val > 0:
    EXTRA['VALIDATION_PER_CLASS'] = a.val
if a.lr_schedule != 'none':
    EXTRA['LR_SCHEDULE'] = a.lr_schedule
if a.hidden2 > 0:
    EXTRA['HIDDEN2_SIZE'] = a.hidden2
if a.lr != 1e-3:
    EXTRA['LEARNING_RATE'] = a.lr
if a.act_norm != 'all':
    EXTRA['ACTIVITY_NORM'] = a.act_norm


def activity(g, m, x, y):
    keys = ['layer0_spikes', 'hidden_signal', 'output_events', 'encoder_spikes', 'encoder_signal', 'layer1_spikes', 'hidden2_signal']
    tr = {k: [] for k in keys}
    with torch.no_grad():
        for i in range(0, x.size(0), 500):
            r = m(x[i:i + 500], return_traces=True)['traces']
            for k in keys:
                if k in r:
                    tr[k].append(r[k])
    tr = {k: torch.cat(v) for k, v in tr.items() if v}
    hs, oe = tr['layer0_spikes'].float(), tr['output_events']
    per_t = hs.sum(2)                                              # (N, steps)
    fired = oe.sum(2) > 0
    has = fired.any(1)
    t_out = torch.where(has, fired.float().argmax(1), torch.full_like(has, 10 ** 6, dtype=torch.long))
    tt = torch.arange(per_t.size(1))[None]
    met = g['event_metrics']({'output_events': oe}, y)
    rec = {'strict': float(met['strict_per_sample'].float().mean()),
           'acc': float(met['first_spike_correct'].float().mean()),
           'hid_t27': float(per_t[:, :28].sum(1).mean()), 'hid_t50': float(per_t[:, :51].sum(1).mean()),
           'hid_t100': float(per_t.sum(1).mean()),
           'hid_before_out': float((per_t * (tt < t_out[:, None])).sum(1)[has].mean()),
           'no_output_event': float((~has).float().mean()),
           'hid_pen': float((tr['hidden_signal'] / (2.0 * g['HIDDEN_THETA0'])).pow(2).mean())}
    if 'layer1_spikes' in tr:                                    # second hidden layer
        p2 = tr['layer1_spikes'].float().sum(2)
        rec.update({'hid2_t27': float(p2[:, :28].sum(1).mean()), 'hid2_t50': float(p2[:, :51].sum(1).mean()),
                    'hid2_t100': float(p2.sum(1).mean()),
                    'hid2_before_out': float((p2 * (tt < t_out[:, None])).sum(1)[has].mean()),
                    'hid2_pen': float((tr['hidden2_signal'] / (2.0 * g['HIDDEN_THETA0'])).pow(2).mean())})
    if 'encoder_spikes' not in tr:                               # binary / LIF: the input events themselves
        xi = (x[:, :, :g['PIXEL_INPUT_SIZE']] > 0).float().sum(2)  # (N, steps)
        rec.update({'in_t27': float(xi[:, :28].sum(1).mean()), 'in_t50': float(xi[:, :51].sum(1).mean()),
                    'in_t100': float(xi.sum(1).mean())})
    if 'encoder_spikes' in tr:
        es = tr['encoder_spikes'].float().sum(2)                   # (N, steps)
        rec.update({'enc_t27': float(es[:, :28].sum(1).mean()), 'enc_t50': float(es[:, :51].sum(1).mean()),
                    'enc_t100': float(es.sum(1).mean()),
                    'enc_share_t_ge_27': float(es[:, 27:].sum() / es.sum().clamp_min(1e-12)),
                    'enc_pen': float((tr['encoder_signal'] / (2.0 * g['GAMMA_ENC_THETA0'])).pow(2).mean())})
    return rec


out = {}
for name, ecfg in ENC.items():
    for cue in CUES:
        for seed in a.seeds:
            t0 = time.time()
            cfg = dict(ecfg, SAMPLES_PER_CLASS=a.n, USE_TIMING_CUE=cue, **EXTRA)
            if a.n >= 100:
                cfg['EVAL_INTERVAL'] = 10
            g = A.load_notebook(cfg, seed)
            p = g['RESULTS_ROOT'] / 'gamma_checkpoint.pt'
            if not p.exists():
                continue
            ck = torch.load(p, map_location='cpu', weights_only=False)
            rec = {'best_step': ck['best_step']}
            for which in ('final', 'best'):
                m = g['SpikingGammaNetwork'](); m.load_state_dict(ck[f'{which}_model_state_dict']); m.eval()
                rec[which] = activity(g, m, g['heldout_x'], g['heldout_y'])
            key = f'{name}_{"cue" if cue else "nocue"}_n{a.n}_s{seed}'
            out[key] = rec
            print(key, rec['best_step'], {w: {k: round(v, 3) for k, v in rec[w].items()} for w in ('final', 'best')},
                  f'({time.time() - t0:.0f} s)', flush=True)
path = a.out or g['GAMMA_RESULTS'] / f'activity_best_vs_final_n{a.n}.json'
json.dump(out, open(path, 'w'), indent=1); print(path)

"""Pipeline figure for a trained stage-2 run: binary pixels -> SpikingGamma encoder neurons (ON/OFF[/SUS])
-> encoder buckets -> hidden SpikingGamma layer -> output.

usage (from code/):
    python fig_pipeline_gamma.py [--roles 3] [--variant fixed|onoffinit|random] [--cue | --no-cue] [--n 10]
                                 [--seed 7] [--digit 1] [--index 0]
                                 [--sched constant|plateau|cosine] [--checkpoint final|best] [--strict-only] [--out-dir DIR]
Writes results/encoding_study/figures/pipeline_gamma<R><variant>_<cue>_n<n>_s<seed>_digit<d>[_lr<sched>_<checkpoint>].png
--sched plateau/cosine loads the runs with the 100/class validation set; --checkpoint best = the checkpoint chosen on
validation strict (on training strict for constant-lr runs); --strict-only picks the index-th training image of the digit
that this model gets strict-correct.
"""
import argparse, contextlib, io, json, os
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--roles', type=int, default=3)
ap.add_argument('--variant', default='fixed', choices=['fixed', 'onoffinit', 'random'])
ap.add_argument('--cue', dest='cue', action='store_true', default=True)
ap.add_argument('--no-cue', dest='cue', action='store_false')
ap.add_argument('--n', type=int, default=10)
ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--digit', type=int, default=1)
ap.add_argument('--index', type=int, default=0)
ap.add_argument('--sched', default='constant', choices=['constant', 'plateau', 'cosine'])
ap.add_argument('--checkpoint', default='final', choices=['final', 'best'])
ap.add_argument('--strict-only', action='store_true')
ap.add_argument('--out-dir', default=None)
ap.add_argument('--zero-sum', action='store_true', help='learned encoder trained with the zero-sum rule (ENC_ZERO_SUM)')
ap.add_argument('--hidden2', type=int, default=0, help='runs with a second hidden layer of this size (cosine from 1e-3, '
                'penalty as one mean over all hidden neurons)')
a = ap.parse_args()
init, train = {'fixed': ('onoff', False), 'onoffinit': ('onoff', True), 'random': ('random', True)}[a.variant]

HERE = Path(__file__).resolve().parent
os.environ.setdefault('SPIKING_GAMMA_PROJECT_ROOT', str(HERE.parent))   # results/ and data/ live next to code/
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ['SPIKING_GAMMA_DEVICE'] = 'cpu'
os.environ['SPIKING_GAMMA_SEED'] = str(a.seed)
SCHED = {'constant': {}, 'plateau': {'VALIDATION_PER_CLASS': 100, 'LR_SCHEDULE': 'plateau', 'LR_PATIENCE': 500},
         'cosine': {'VALIDATION_PER_CLASS': 100, 'LR_SCHEDULE': 'cosine'}}[a.sched]
os.environ['SPIKING_GAMMA_OVERRIDE'] = json.dumps({**SCHED,
    'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': a.roles, 'GAMMA_ENC_INIT': init, 'GAMMA_ENC_TRAIN': train,
    'SAMPLES_PER_CLASS': a.n, 'USE_TIMING_CUE': a.cue,
    'HIDDEN_SIZE': 12, 'NUM_BUCKETS': 8, 'TRANSFER_F': 0.7, 'HIDDEN_FILTER': 'synapse', 'OUTPUT_FILTER': 'synapse',
    'ACTIVITY_PENALTY': 1e-5, 'WEIGHT_DECAY': 0.0, 'INIT_SCALE_L1': 2.0, 'FIX_L1_BIAS_ZERO': True,
    'CALIBRATE_INPUT': True, 'EVAL_HELDOUT': False, **({'ENC_ZERO_SUM': 'onoff'} if a.zero_sum else {}),
    **({'HIDDEN2_SIZE': a.hidden2} if a.hidden2 else {})})

nb = json.load(open(HERE / 'encoding_study.ipynb'))
src = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
g = {}
with contextlib.redirect_stdout(io.StringIO()):
    for s in src[:6]:
        exec(s.replace('plt.show()', ''), g)

import numpy as np
import torch
import matplotlib.pyplot as plt

ck = torch.load(g['RESULTS_ROOT'] / 'gamma_checkpoint.pt', map_location='cpu', weights_only=False)
model = g['SpikingGammaNetwork']()
model.load_state_dict(ck[f'{a.checkpoint}_model_state_dict'])
X, Y, P = g['memorization_x'], g['memorization_y'], g['pixel_x']
cls = g['DIGITS'].index(a.digit)
cand = torch.nonzero(Y == cls).flatten()
if a.strict_only:
    with torch.no_grad():
        ok = g['event_metrics'](g['run_model'](model, X), Y)['strict_per_sample'].bool()
    cand = cand[ok[cand]]
    print(f'strict-correct training images of digit {a.digit}: {len(cand)} of {int((Y == cls).sum())}')
idx = int(cand[a.index])
x = X[idx:idx + 1]
with torch.no_grad():
    r = g['run_model'](model, x, return_traces=True)
tr = {k: v[0].numpy() for k, v in r['traces'].items()}
steps = tr['layer0_spikes'].shape[0]
T, R, K = g['T'], a.roles, g['NUM_BUCKETS']
theta_out = g.get('OUTPUT_THETA0', 0.05)
W = model.encoder.W.detach().numpy()                     # (R, K) shared filters

# encoder buckets (rebuilt from the recorded pulses, same cascade as the model)
alpha = g['bucket_alphas']()
pulses = torch.tensor(tr['encoder_pulse'])               # (steps, 28*R)
b = torch.zeros(1, pulses.size(1), K)
ebsum = []
for t in range(steps):
    b = g['bucket_step'](b, pulses[t:t + 1], alpha)
    ebsum.append(b.sum(-1)[0].numpy())
ebsum = np.array(ebsum)                                  # (steps, 28*R)

binary = x[0, :, :28].numpy()                            # binary pixels (the encoder's input)
espk = tr['encoder_spikes'].reshape(steps, 28, R)        # (steps, column, role)
esig = tr['encoder_signal'].reshape(steps, 28, R)
ROLE = ['ON', 'OFF', 'SUS']
RC = ['#B5541A', '#2B6CB0', '#6B6B6B']
CUE_C, HID_C = '#D62728', '#1F5F8B'
tmax = 50

# the role's temporal filter h(t) = sum_k W_k kappa_k(t)
kap = np.zeros((40, K)); bb = np.zeros(K); al = alpha.numpy()
for t in range(40):
    p = bb.copy(); bb = al * p; bb[1:] += (1 - al[1:]) * p[:-1]; bb[0] += (t == 0); kap[t] = bb
h = kap @ W.T                                            # (40, R)

H2 = a.hidden2 > 0
if H2:
    fig = plt.figure(figsize=(15, 24))
    gs = fig.add_gridspec(9, 4, height_ratios=[1.2, 1.0, 1.3, 1.25, 1.25, 1.25, 1.1, 0.9, 0.9], hspace=0.75, wspace=0.28,
                          top=0.94)
else:
    fig = plt.figure(figsize=(15, 21))
    gs = fig.add_gridspec(8, 4, height_ratios=[1.2, 1.0, 1.3, 1.25, 1.25, 1.1, 0.9, 0.9], hspace=0.75, wspace=0.28)
ROW = {'pop': 6, 'out': 7} if H2 else {'pop': 5, 'out': 6}
vname = {'fixed': 'fixed ON/OFF filters', 'onoffinit': 'learned, initialised as ON/OFF',
         'random': 'learned, random initialisation'}[a.variant]
if a.zero_sum:
    vname += ', zero-sum rule'
fig.suptitle(f'From pixel rows to output spike: SpikingGamma encoder ({R} neurons per column, {vname}) and '
             + (f'two hidden SpikingGamma layers' if H2 else 'one hidden SpikingGamma layer')
             + f'\n(trained H={"12 + " + str(a.hidden2) if H2 else 12}, {a.n} images/class, {"cue" if a.cue else "no cue"}, seed {a.seed}; '
             f'training image {idx} (digit {a.digit}'
             + (f', strict-correct no. {a.index}' if a.strict_only else '') + ')'
             + (f'; {a.sched} learning rate, {"checkpoint chosen on validation, epoch " + str(ck["best_step"]) if a.checkpoint == "best" else "final model, epoch 10,000"}'
                if a.sched != 'constant' else '') + ')', fontsize=13)

ax = fig.add_subplot(gs[0, 0])
ax.imshow(binary, cmap='gray_r', vmin=0, vmax=1)
ax.set_title(f'(a) binarised image (digit {a.digit})', fontsize=10)
ax.set_xlabel('column i'); ax.set_ylabel('row = time t')
ax = fig.add_subplot(gs[0, 1:3])
ax.imshow(binary.T, cmap='gray_r', aspect='auto', vmin=0, vmax=1, extent=[-0.5, 27.5, 27.5, -0.5])
ax.set_xlim(-0.5, tmax + 0.5); ax.axvline(T, color=CUE_C, ls=':', lw=1.5)
ax.set_title('(a) rows fed one per time step: b_i(t) (binary pixel)', fontsize=10); ax.set_ylabel('column i')
ax = fig.add_subplot(gs[0, 3])
for rr in range(R):
    ax.bar(np.arange(K) + (rr - (R - 1) / 2) * 0.27, W[rr], width=0.27, color=RC[rr], label=ROLE[rr])
ax.axhline(0, color='k', lw=0.6); ax.set_xlabel('bucket k'); ax.set_xticks(range(K))
ax.set_title(f'(b) encoder filter weights W_r^k\n({"fixed" if not train else "after training"}, shared by all columns)',
             fontsize=9)
ax.legend(fontsize=7)

# (c) encoder on 3 ink columns
cols = sorted(np.argsort(-binary.sum(0))[:3].tolist())
ax = fig.add_subplot(gs[1, :3])
for k, c in enumerate(cols):
    off = 1.6 * k
    ax.fill_between(range(28), off, off + 0.9 * binary[:, c], step='mid', color='0.85', lw=0)
    for rr in range(R):
        s = esig[:tmax + 1, c, rr]
        ax.plot(range(tmax + 1), off + 0.9 * s / (s.max() + 1e-9), color=RC[rr], lw=1)
        st = np.nonzero(espk[:tmax + 1, c, rr])[0]
        ax.scatter(st, np.full(len(st), off + 1.05 + 0.12 * rr), marker='|', color=RC[rr], s=90, lw=2)
    ax.text(tmax + 0.8, off + 0.4, f'col {c}', fontsize=8, va='center')
ax.set_xlim(-0.5, tmax + 3); ax.set_yticks([]); ax.axvline(T, color=CUE_C, ls=':', lw=1)
ax.set_title('(c) encoder neurons on 3 ink columns: pixel b(t) (grey), drive y_r(t) = ReLU(sum_k W_r^k b^k(t)) '
             '(lines, normalised) and spikes (ticks)', fontsize=10)
ax = fig.add_subplot(gs[1, 3])
for rr in range(R):
    ax.plot(range(40), h[:, rr], color=RC[rr], lw=1.6, label=f'{ROLE[rr]} (sum {h[:, rr].sum():+.2f})')
ax.axhline(0, color='k', lw=0.6); ax.set_xlabel('lag tau'); ax.legend(fontsize=7)
ax.set_title('(c) filters h_r(tau) = sum_k W_r^k kappa_k(tau)', fontsize=9)

# (d) encoder raster
ax = fig.add_subplot(gs[2, :])
counts = []
for rr in range(R):
    ti, ci = np.nonzero(espk[:tmax + 1, :, rr])
    ax.vlines(ti, rr * 28 + ci - 0.9, rr * 28 + ci + 0.9, color=RC[rr], lw=3.5, label=f'{ROLE[rr]} ({len(ti)})')
    counts.append(len(ti))
    if rr:
        ax.axhline(rr * 28 - 0.5, color='k', lw=0.5)
cue = x[0, :, 28].numpy(); ct = np.nonzero(cue)[0]
if len(ct):
    ax.vlines(ct, R * 28 - 0.2, R * 28 + 1.2, color=CUE_C, lw=3, label='cue')
ax.set_yticks([rr * 28 + 13 for rr in range(R)] + [R * 28 + 0.5])
ax.set_yticklabels([f'{ROLE[rr]} 0-27' for rr in range(R)] + ['cue'])
ax.set_ylim(R * 28 + 2, -1); ax.set_xlim(-0.5, tmax + 0.5); ax.axvline(T, color=CUE_C, ls=':', lw=1.2)
ax.legend(fontsize=8, loc='upper right')
on, off_ = binary[1:] > binary[:-1], binary[1:] < binary[:-1]
ideal = int((binary[0] > 0).sum() + on.sum()), int(off_.sum() + (binary[-1] > 0).sum())
ax.set_title(f'(d) encoder spikes -> injected (pulse 2 theta) into the encoder buckets ({sum(counts)} spikes; ideal '
             f'ON/OFF events: {ideal[0]} ON, {ideal[1]} OFF; binary pixels: {int(binary.sum())})', fontsize=10)

# (e) encoder buckets
ax = fig.add_subplot(gs[3, :])
order = np.concatenate([np.arange(28) * R + rr for rr in range(R)])
ax.imshow(ebsum[:tmax + 1, order].T, aspect='auto', cmap='Blues', extent=[-0.5, tmax + 0.5, R * 28 - 0.5, -0.5],
          interpolation='nearest')
for rr in range(1, R):
    ax.axhline(rr * 28 - 0.5, color='k', lw=0.5)
ax.set_yticks([rr * 28 + 13 for rr in range(R)]); ax.set_yticklabels([ROLE[rr] for rr in range(R)])
ax.axvline(T, color=CUE_C, ls=':', lw=1.2)
ax.set_title('(e) encoder buckets read by the hidden layer: sum over k of b^enc,k(t) (+ cue buckets, not shown)',
             fontsize=10)

# (f) hidden
ax = fig.add_subplot(gs[4, :])
y = tr['hidden_signal'][:tmax + 1]
ax.imshow(y.T, aspect='auto', cmap='Greys', extent=[-0.5, tmax + 0.5, 11.5, -0.5], interpolation='nearest',
          vmin=0, vmax=np.percentile(y, 99.5) + 1e-9)
sp = tr['layer0_spikes'][:tmax + 1]
ti, ji = np.nonzero(sp)
ax.vlines(ti, ji - 0.42, ji + 0.42, color=HID_C, lw=3)
ax.axvline(T, color=CUE_C, ls=':', lw=1.2); ax.set_ylabel('hidden neuron j'); ax.set_yticks(range(0, 12, 2))
ax.set_title(f'(f) {"first " if H2 else ""}hidden layer: y_j = ReLU(sum W b^enc) (grey) -> sigma-delta spikes (blue, {int(sp.sum())} for '
             f't<=50: {int(sp[:T].sum())} before T, {int(sp[T].sum())} at T, {int(sp[T + 1:].sum())} after)', fontsize=10)
if H2:
    HID2_C = '#2E8B57'
    ax = fig.add_subplot(gs[5, :])
    y2 = tr['hidden2_signal'][:tmax + 1]
    ax.imshow(y2.T, aspect='auto', cmap='Greys', extent=[-0.5, tmax + 0.5, a.hidden2 - 0.5, -0.5], interpolation='nearest',
              vmin=0, vmax=np.percentile(y2, 99.5) + 1e-9)
    sp2 = tr['layer1_spikes'][:tmax + 1]
    ti, ji = np.nonzero(sp2)
    ax.vlines(ti, ji - 0.42, ji + 0.42, color=HID2_C, lw=3)
    ax.axvline(T, color=CUE_C, ls=':', lw=1.2); ax.set_ylabel('layer-2 neuron j'); ax.set_yticks(range(0, a.hidden2, 2))
    ax.set_title(f'(f2) second hidden layer: y_j = ReLU(sum W b^layer1) (grey) -> sigma-delta spikes (green, {int(sp2.sum())} for '
                 f't<=50: {int(sp2[:T].sum())} before T, {int(sp2[T].sum())} at T, {int(sp2[T + 1:].sum())} after)', fontsize=10)

ax = fig.add_subplot(gs[ROW['pop'], :])
if H2:
    ax.bar(np.arange(tmax + 1) - 0.2, sp.sum(1), color=HID_C, width=0.4, label='hidden layer 1')
    ax.bar(np.arange(tmax + 1) + 0.2, sp2.sum(1), color=HID2_C, width=0.4, label='hidden layer 2')
else:
    ax.bar(range(tmax + 1), sp.sum(1), color=HID_C, width=0.8, label='hidden')
ax.step(range(tmax + 1), espk[:tmax + 1].sum((1, 2)), where='mid', color='#B5541A', lw=1.2, label='encoder')
ax.axvline(T, color=CUE_C, ls=':', lw=1.2); ax.set_xlim(-0.5, tmax + 0.5); ax.set_ylabel('spikes / step')
ax.legend(fontsize=8)
ax.set_title(f'(g) population activity: encoder (line) and hidden (bars; {int((sp.sum(0) > 0).sum())} of 12 hidden '
             + (f'layer-1 and {int((sp2.sum(0) > 0).sum())} of {a.hidden2} layer-2 ' if H2 else '') + 'neurons active)', fontsize=10)

ax = fig.add_subplot(gs[ROW['out']:, :])
yo = tr['refractory_post'][:tmax + 1] / theta_out
oe = tr['output_events'][:tmax + 1]
pal = plt.get_cmap('tab10')
for o in range(yo.shape[1]):
    ax.plot(range(tmax + 1), yo[:, o], color=pal(o), lw=2.2 if o == cls else 1,
            label=f'output {g["DIGITS"][o]}' + (' (correct)' if o == cls else ''))
    et = np.nonzero(oe[:, o])[0]
    ax.scatter(et, yo[et, o] + 0.25, marker='v', color=pal(o), s=60, zorder=3)
ax.axvline(T, color=CUE_C, ls=':', lw=1.2); ax.set_xlim(-0.5, tmax + 0.5)
ax.set_ylabel('decoded y_hat_o / theta0'); ax.set_xlabel('time step t'); ax.legend(fontsize=8, ncol=5, loc='upper right')
ax.set_title('(h) output: sigma-delta events (triangles) and decoded estimate; target = one spike of the correct '
             'output at T=27', fontsize=10)

out = Path(a.out_dir) if a.out_dir else g['GAMMA_RESULTS'] / 'figures'
out.mkdir(parents=True, exist_ok=True)
name = (f'pipeline_gamma{R}{a.variant}{"_zs" if a.zero_sum else ""}{f"_h2x{a.hidden2}" if H2 else ""}_{"cue" if a.cue else "nocue"}_n{a.n}_s{a.seed}_digit{a.digit}'
        + (f'_lr{a.sched}_{a.checkpoint}' if a.sched != 'constant' else '') + '.png')
fig.savefig(out / name, dpi=130, bbox_inches='tight')
print(out / name)
print('output events:', {g['DIGITS'][o]: np.nonzero(oe[:, o])[0].tolist() for o in range(oe.shape[1])})
print('encoder spikes per role', counts, 'ideal ON/OFF', ideal, 'hidden', int(sp.sum()), *(['hidden2', int(sp2.sum())] if H2 else []),
      'run', g['RESULTS_ROOT'].name, 'epoch', ck['best_step'] if a.checkpoint == 'best' else 10000)

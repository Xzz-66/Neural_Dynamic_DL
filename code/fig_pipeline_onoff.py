"""Pipeline figure for a trained stage-1 encoding run: input events -> buckets -> hidden SpikingGamma layer -> output.

usage (from code/):
    python fig_pipeline_onoff.py [--encoding onoff] [--cue | --no-cue] [--n 10] [--seed 7] [--digit 1] [--index 0]
Writes results/encoding_study/figures/pipeline_<encoding>_<cue>_n<n>_s<seed>_digit<d>.png
"""
import argparse, contextlib, io, json, os
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--encoding', default='onoff')
ap.add_argument('--cue', dest='cue', action='store_true', default=True)
ap.add_argument('--no-cue', dest='cue', action='store_false')
ap.add_argument('--n', type=int, default=10)
ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--digit', type=int, default=1)
ap.add_argument('--index', type=int, default=0, help='which training image of that digit')
a = ap.parse_args()

HERE = Path(__file__).resolve().parent
os.environ.setdefault('SPIKING_GAMMA_PROJECT_ROOT', str(HERE.parent))   # results/ and data/ live next to code/
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ['SPIKING_GAMMA_DEVICE'] = 'cpu'
os.environ['SPIKING_GAMMA_SEED'] = str(a.seed)
os.environ['SPIKING_GAMMA_OVERRIDE'] = json.dumps({
    'INPUT_ENCODING': a.encoding, 'SAMPLES_PER_CLASS': a.n, 'USE_TIMING_CUE': a.cue,
    'HIDDEN_SIZE': 12, 'NUM_BUCKETS': 8, 'TRANSFER_F': 0.7, 'HIDDEN_FILTER': 'synapse', 'OUTPUT_FILTER': 'synapse',
    'ACTIVITY_PENALTY': 1e-5, 'WEIGHT_DECAY': 0.0, 'INIT_SCALE_L1': 2.0, 'FIX_L1_BIAS_ZERO': True,
    'CALIBRATE_INPUT': True, 'EVAL_HELDOUT': False})

nb = json.load(open(HERE / 'encoding_study.ipynb'))
src = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
g = {}
with contextlib.redirect_stdout(io.StringIO()):
    for s in src[:6]:                       # imports, settings, kernels, data, model, metrics
        exec(s.replace('plt.show()', ''), g)

import numpy as np
import torch
import matplotlib.pyplot as plt

ck = torch.load(g['RESULTS_ROOT'] / 'gamma_checkpoint.pt', map_location='cpu', weights_only=False)
model = g['SpikingGammaNetwork']()
model.load_state_dict(ck['final_model_state_dict'])
X, Y, P = g['memorization_x'], g['memorization_y'], g['pixel_x']
cls = g['DIGITS'].index(a.digit)
idx = int(torch.nonzero(Y == cls)[a.index])
x = X[idx:idx + 1]
with torch.no_grad():
    r = g['run_model'](model, x, return_traces=True)
tr = {k: v[0].numpy() for k, v in r['traces'].items()}
steps = tr['layer0_spikes'].shape[0]
T, C, PIX = g['T'], 28, g['PIXEL_INPUT_SIZE']
theta_out = g.get('OUTPUT_THETA0', 0.05)

# input buckets (same cascade as the model)
alpha = g['bucket_alphas']()
b = torch.zeros(1, x.size(2), g['NUM_BUCKETS'])
bsum = []
for t in range(steps):
    xt = x[:, t] if t < x.size(1) else torch.zeros_like(x[:, 0])
    b = g['bucket_step'](b, g['INPUT_PULSE'] * xt, alpha)
    bsum.append(b.sum(-1)[0].numpy())
bsum = np.array(bsum)                                    # (steps, channels)

pix = P[idx].numpy()
binary = (pix > g['BINARIZE_THRESHOLD']).astype(float)
ev = x[0, :, :PIX].numpy()                               # (28, PIX)
cue = x[0, :, PIX].numpy()
ON_C, OFF_C, CUE_C, HID_C = '#B5541A', '#2B6CB0', '#D62728', '#1F5F8B'
tmax = 50

fig = plt.figure(figsize=(15, 18.5))
gs = fig.add_gridspec(7, 4, height_ratios=[1.25, 1.0, 1.25, 1.25, 1.1, 1.0, 0.9], hspace=0.75, wspace=0.25)
enc_label = {'onoff': 'ON/OFF events', 'onoff_sus': 'ON/OFF + sustained', 'binary': 'binary pixels',
             'lif_bin': 'LIF spikes'}.get(a.encoding, a.encoding)
fig.suptitle(f'From pixel rows to output spike: {enc_label} input and one hidden SpikingGamma layer\n'
             f'(trained H=12, {a.n} images/class, {"cue" if a.cue else "no cue"}, seed {a.seed}, '
             f'layer-1 bias 0, input calibrated; training image {a.index} of digit {a.digit})', fontsize=13)

ax = fig.add_subplot(gs[0, 0])
ax.imshow(binary, cmap='gray_r', vmin=0, vmax=1)
ax.set_title(f'(a) binarised image (digit {a.digit})', fontsize=10)
ax.set_xlabel('column i'); ax.set_ylabel('row = time t')
ax = fig.add_subplot(gs[0, 1:])
ax.imshow(binary.T, cmap='gray_r', aspect='auto', vmin=0, vmax=1, extent=[-0.5, 27.5, 27.5, -0.5])
ax.set_xlim(-0.5, tmax + 0.5); ax.axvline(T, color=CUE_C, ls=':', lw=1.5)
ax.set_title('(a) rows fed one per time step: b_i(t) = 1[pixel(row t, column i) > 0.5]', fontsize=10)
ax.set_ylabel('column i')

# (b) ON/OFF rule on 3 ink columns
ink_cols = np.argsort(-binary.sum(0))
cols = sorted(ink_cols[:3].tolist())
ax = fig.add_subplot(gs[1, :])
colors = ['#1F5F8B', '#B5541A', '#2E8B57']
for k, c in enumerate(cols):
    off = 1.4 * k
    ax.step(range(28), binary[:, c] + off, where='mid', color=colors[k], lw=1.4, label=f'column {c}: b(t)')
    if a.encoding.startswith('onoff'):
        on_t = np.nonzero(ev[:, c])[0]; off_t = np.nonzero(ev[:, 28 + c])[0]
        ax.scatter(on_t, np.full(len(on_t), off + 1.15), marker='^', color=ON_C, s=40, zorder=3)
        ax.scatter(off_t, np.full(len(off_t), off + 1.15), marker='v', color=OFF_C, s=40, zorder=3)
ax.scatter([], [], marker='^', color=ON_C, label='ON = [b(t) - b(t-1)]+')
ax.scatter([], [], marker='v', color=OFF_C, label='OFF = [b(t-1) - b(t)]+')
ax.set_xlim(-0.5, tmax + 0.5); ax.set_yticks([])
ax.set_ylim(-0.3, 1.4 * 2 + 1.5)
ax.legend(fontsize=8, ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.12), frameon=False)
ax.set_title(f'(b) ON/OFF rule on 3 ink columns: an ON at the first ink row of each stroke, an OFF at the first blank '
             f'row after it (no neuron, no threshold)', fontsize=10)

# (c) input raster
ax = fig.add_subplot(gs[2, :])
if a.encoding.startswith('onoff'):
    ti, ci = np.nonzero(ev[:, :28]); ax.vlines(ti, ci - 0.9, ci + 0.9, color=ON_C, lw=4, label=f'ON ({len(ti)})')
    ti, ci = np.nonzero(ev[:, 28:56]); ax.vlines(ti, 28 + ci - 0.9, 28 + ci + 0.9, color=OFF_C, lw=4,
                                                 label=f'OFF ({len(ti)})')
    if a.encoding == 'onoff_sus':
        ti, ci = np.nonzero(ev[:, 56:]); ax.vlines(ti, 56 + ci - 0.45, 56 + ci + 0.45, color='grey', lw=1.5,
                                                   label=f'sustained ({len(ti)})')
    ax.axhline(27.5, color='k', lw=0.5)
    ax.set_yticks([0, 14, 28, 42, PIX]); ax.set_yticklabels(['ON 0', 'ON 14', 'OFF 0', 'OFF 14', 'cue'])
else:
    ti, ci = np.nonzero(ev); ax.vlines(ti, ci - 0.45, ci + 0.45, color='k', lw=4, label=f'events ({len(ti)})')
ct = np.nonzero(cue)[0]
if len(ct):
    ax.vlines(ct, PIX - 0.5, PIX + 0.5, color=CUE_C, lw=2.5, label='cue')
ax.set_ylim(PIX + 1, -1); ax.set_xlim(-0.5, tmax + 0.5)
ax.axvline(T, color=CUE_C, ls=':', lw=1.2)
ax.set_ylabel('input channel'); ax.legend(fontsize=8, loc='upper right')
ax.set_title(f'(c) input events s_i(t) -> injected into the input buckets ({int(ev.sum())} events + '
             f'{"cue at t=27" if len(ct) else "silent cue channel"}; binary input would have '
             f'{int(binary.sum())} pixel events)', fontsize=10)

# (d) input buckets
ax = fig.add_subplot(gs[3, :])
ax.imshow(bsum[:tmax + 1].T, aspect='auto', cmap='Blues', extent=[-0.5, tmax + 0.5, PIX + 0.5, -0.5],
          interpolation='nearest')
if a.encoding.startswith('onoff'):
    ax.axhline(27.5, color='k', lw=0.5)
    ax.set_yticks([0, 14, 28, 42, PIX]); ax.set_yticklabels(['ON 0', 'ON 14', 'OFF 0', 'OFF 14', 'cue'])
ax.axvline(T, color=CUE_C, ls=':', lw=1.2)
ax.set_ylabel('input channel')
ax.set_title('(d) input buckets: sum over k of b^in,k_i(t) (each event is spread over 8 delays and decays over '
             '~30 steps)', fontsize=10)

# (e) hidden layer
ax = fig.add_subplot(gs[4, :])
y = tr['hidden_signal'][:tmax + 1]
ax.imshow(y.T, aspect='auto', cmap='Greys', extent=[-0.5, tmax + 0.5, 11.5, -0.5], interpolation='nearest',
          vmin=0, vmax=np.percentile(y, 99.5) + 1e-9)
sp = tr['layer0_spikes'][:tmax + 1]
ti, ji = np.nonzero(sp)
ax.vlines(ti, ji - 0.42, ji + 0.42, color=HID_C, lw=3)
ax.axvline(T, color=CUE_C, ls=':', lw=1.2)
ax.set_ylabel('hidden neuron j'); ax.set_yticks(range(0, 12, 2))
n_pre, n_T, n_post = int(sp[:T].sum()), int(sp[T].sum()), int(sp[T + 1:].sum())
ax.set_title(f'(e) hidden layer: y_j = ReLU(sum W b^in) (grey) -> sigma-delta spikes (blue, {int(sp.sum())} spikes '
             f'for t<=50: {n_pre} before T, {n_T} at T, {n_post} after), bias fixed at 0', fontsize=10)

# (e2) hidden spike count per time step
ax = fig.add_subplot(gs[5, :])
ax.bar(range(tmax + 1), sp.sum(1), color=HID_C, width=0.8)
ax.axvline(T, color=CUE_C, ls=':', lw=1.2)
ax.set_xlim(-0.5, tmax + 0.5); ax.set_ylabel('hidden spikes / step')
active = int((sp.sum(0) > 0).sum())
ax.set_title(f'(f) hidden population activity ({active} of 12 neurons active)', fontsize=10)

# (g) output
ax = fig.add_subplot(gs[6, :])
yo = tr['refractory_post'][:tmax + 1] / theta_out
oe = tr['output_events'][:tmax + 1]
pal = plt.get_cmap('tab10')
for o in range(yo.shape[1]):
    lbl = f'output {g["DIGITS"][o]}' + (' (correct)' if o == cls else '')
    ax.plot(range(tmax + 1), yo[:, o], color=pal(o), lw=2.2 if o == cls else 1, label=lbl)
    et = np.nonzero(oe[:, o])[0]
    ax.scatter(et, yo[et, o] + 0.25, marker='v', color=pal(o), s=60, zorder=3)
ax.axvline(T, color=CUE_C, ls=':', lw=1.2)
ax.set_xlim(-0.5, tmax + 0.5); ax.set_ylabel('decoded y_hat_o / theta0'); ax.set_xlabel('time step t')
ax.legend(fontsize=8, ncol=5, loc='upper right')
first = [int(np.nonzero(oe[:, o])[0][0]) for o in range(oe.shape[1]) if oe[:, o].any()]
ax.set_title('(g) output: sigma-delta events (triangles) and decoded estimate; target = one spike of the correct '
             f'output at T=27', fontsize=10)
for axx in fig.axes[1:]:
    axx.set_xticks(range(0, tmax + 1, 5))

out = g['GAMMA_RESULTS'] / 'figures'
out.mkdir(parents=True, exist_ok=True)
name = f'pipeline_{a.encoding}_{"cue" if a.cue else "nocue"}_n{a.n}_s{a.seed}_digit{a.digit}.png'
fig.savefig(out / name, dpi=140, bbox_inches='tight')
print(out / name)
print('output events:', {g['DIGITS'][o]: np.nonzero(oe[:, o])[0].tolist() for o in range(oe.shape[1])})
print('hidden spikes', int(sp.sum()), 'input events', int(ev.sum()))

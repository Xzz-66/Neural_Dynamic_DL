"""Input-encoding study (NDDL): build encoding_study.ipynb from the SpikingGamma notebook.

usage (from code/): python patch_encoding.py [binary_row_mnist_spiking_gamma.ipynb] [encoding_study.ipynb]

What changes (everything else, incl. the loss, metrics and network, is the original notebook):
- Seed from SPIKING_GAMMA_SEED (default 7); results in <repository>/results/encoding_study; MNIST read from
  MNIST_ROOT (default: <repository>/data, downloaded by torchvision on first use).
- INPUT_ENCODING gets five new values (the old 'analog' / 'lif' still work):
    'binary'    28 ch, pixel > BINARIZE_THRESHOLD
    'lif_bin'   28 ch, one LIF per column on the binary pixels (beta LIF_BIN_BETA, theta LIF_BIN_THETA, subtract reset)
    'onoff'     56 ch, ON = [b(t) - b(t-1)]+, OFF = [b(t-1) - b(t)]+  (AuGMEnT transient units)
    'onoff_sus' 84 ch, ON, OFF and the binary pixel (AuGMEnT instantaneous unit = sustained)
    'gamma'     stage 2: GAMMA_ENC_ROLES SpikingGamma encoder neurons per column (ON, OFF[, sustained]) read the
                column's bucket cascade of the binary pixel; the hidden layer reads the encoder neurons' buckets
                through the same straight-through estimator as between all other layers.
  The cue channel always bypasses the encoder (same single pulse at t = T for every encoding).
- CALIBRATE_INPUT: after INIT_SCALE_L1, the input -> layer-1 weights of the encoder channels (not the cue) are scaled
  once so that the mean layer-1 signal y on the training images equals that of the 'binary' encoding with the same
  seed. (ReLU and zero bias make the signal linear in that scale, so one pass is exact.)
- EVAL_ONLY: skip training and load gamma_checkpoint.pt of the same run (stage 1b: held-out + jitter on the final
  model of a finished run).
- JITTER_EVAL: on the held-out set (needs EVAL_HELDOUT), every input event is shifted by U{-d..d} rows
  (d in JITTER_DELTAS, JITTER_SEEDS repetitions), clipped to rows 0..27, collisions merged; for 'onoff'/'onoff_sus'
  an OFF that lands at or before its own ON is moved to ON + 1. For 'gamma' the encoder spike trains are jittered.
  Writes jitter.json.
- The comparison cell with the LIF runs is removed.
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = sys.argv[1] if len(sys.argv) > 1 else HERE / 'binary_row_mnist_spiking_gamma.ipynb'
dst = sys.argv[2] if len(sys.argv) > 2 else HERE / 'encoding_study.ipynb'
nb = json.load(open(src))
code = [c for c in nb['cells'] if c['cell_type'] == 'code']


def sub(cell, old, new, count=1):
    s = ''.join(cell['source'])
    assert s.count(old) == count, (old[:80], s.count(old))
    cell['source'] = s.replace(old, new).splitlines(True)


def find(key):
    hits = [c for c in code if key in ''.join(c['source'])]
    assert len(hits) >= 1, key
    return hits[0]


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(True)}


def cc(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': text.splitlines(True)}


# ---------------------------------------------------------------- cell: imports / paths / seed
c = find("PROJECT_ROOT = Path(os.environ.get('SPIKING_GAMMA_PROJECT_ROOT',")
sub(c, "SEED = 7\n", "SEED = int(os.environ.get('SPIKING_GAMMA_SEED', 7))\n")
sub(c, "DEVICE = torch.device(\n",
       "DEVICE = torch.device(os.environ['SPIKING_GAMMA_DEVICE']) if os.environ.get('SPIKING_GAMMA_DEVICE') else torch.device(\n")
sub(c, "Path.cwd().parent))\nDATA_ROOT = PROJECT_ROOT / 'data'\n"
       "GAMMA_RESULTS = PROJECT_ROOT / 'results' / 'binary_row_mnist_spiking_gamma'\n",
       "Path.cwd().parent))\n"
       "DATA_ROOT = Path(os.environ.get('MNIST_ROOT', PROJECT_ROOT / 'data'))\n"
       "GAMMA_RESULTS = PROJECT_ROOT / 'results' / 'encoding_study'\n")

# ---------------------------------------------------------------- cell: settings
c = find('# ============================ SETTINGS BLOCK')
# study defaults (the queue scripts set them explicitly anyway)
for old, new in [
    ("SAMPLES_PER_CLASS = 500 ", "SAMPLES_PER_CLASS = 10  "),
    ("HIDDEN_SIZE = 24 ", "HIDDEN_SIZE = 12 "),
    ("WEIGHT_DECAY = 1e-5            # Adam", "WEIGHT_DECAY = 0.0             # Adam"),
    ("INIT_SCALE_L1 = 1.0 ", "INIT_SCALE_L1 = 2.0 "),
    ("FIX_L1_BIAS_ZERO = False ", "FIX_L1_BIAS_ZERO = True  "),
    ("NUM_BUCKETS = 15 ", "NUM_BUCKETS = 8  "),
    ("TRANSFER_F = 0.5 ", "TRANSFER_F = 0.7 "),
    ("HIDDEN_FILTER = 'neuron' ", "HIDDEN_FILTER = 'synapse'"),
    ("OUTPUT_FILTER = 'neuron' ", "OUTPUT_FILTER = 'synapse'"),
    ("EVAL_HELDOUT = True ", "EVAL_HELDOUT = False"),
]:
    sub(c, old, new)
sub(c, "INPUT_ENCODING = 'analog'      # 'analog' (pixel values) or 'lif' (one LIF neuron per pixel column)\n",
       "INPUT_ENCODING = 'binary'      # 'binary', 'lif_bin', 'onoff', 'onoff_sus', 'gamma' (old: 'analog', 'lif')\n"
       "BINARIZE_THRESHOLD = 0.5       # binary pixel = pixel > threshold (all new encodings)\n"
       "LIF_BIN_BETA = 0.9             # 'lif_bin': v <- beta v + b(t); spike if v >= theta; v -= theta\n"
       "LIF_BIN_THETA = 1.5\n"
       "GAMMA_ENC_ROLES = 3            # 'gamma': encoder neurons per column: 2 = ON, OFF; 3 = ON, OFF, sustained\n"
       "GAMMA_ENC_INIT = 'onoff'       # 'onoff': W_ON = [+a,-a,0..], W_OFF = -W_ON, W_SUS = c; 'random': N(0, V_INIT_STD)\n"
       "GAMMA_ENC_TRAIN = True         # False = fixed filters\n"
       "GAMMA_ENC_SHARED = True        # one filter per role shared by all 28 columns (False: one per column)\n"
       "GAMMA_ENC_A = 0.27             # ON/OFF filter weight a (stage 0: one spike per edge for 0.25-0.28)\n"
       "GAMMA_ENC_SUS = 0.03           # sustained filter weight per bucket\n"
       "GAMMA_ENC_THETA0 = 0.05        # encoder sigma-delta threshold (adaptive, m_f = theta0)\n"
       "CALIBRATE_INPUT = True         # match the initial mean layer-1 signal to the 'binary' encoding (same seed)\n"
       "EVAL_ONLY = False              # True: load this run's gamma_checkpoint.pt instead of training\n"
       "JITTER_EVAL = False            # held-out jitter test (needs EVAL_HELDOUT)\n"
       "JITTER_DELTAS = (0, 1, 2, 3, 4)\n"
       "JITTER_SEEDS = 5\n"
       "RESUME_INTERVAL = 250          # save the training state every N steps (0 = off); interrupted runs resume\n")
sub(c, "assert INPUT_ENCODING in ('analog', 'lif')\n",
       "assert INPUT_ENCODING in ('analog', 'lif', 'binary', 'lif_bin', 'onoff', 'onoff_sus', 'gamma')\n"
       "assert GAMMA_ENC_ROLES in (2, 3) and GAMMA_ENC_INIT in ('onoff', 'random')\n"
       "assert not (JITTER_EVAL and not EVAL_HELDOUT), 'JITTER_EVAL needs EVAL_HELDOUT'\n")
sub(c, "PIXEL_INPUT_SIZE = 28\n",
       "# Channels of the network input x (cue excluded) and of the layer-1 input (after the gamma encoder).\n"
       "PIXEL_INPUT_SIZE = {'analog': 28, 'lif': 28, 'binary': 28, 'lif_bin': 28, 'onoff': 56,\n"
       "                    'onoff_sus': 84, 'gamma': 28}[INPUT_ENCODING]\n"
       "ENCODER_CHANNELS = 28 * GAMMA_ENC_ROLES if INPUT_ENCODING == 'gamma' else PIXEL_INPUT_SIZE\n"
       "HIDDEN_INPUT_SIZE = ENCODER_CHANNELS + 1          # + cue\n")
ENC_TAG = ("(f'-enc{INPUT_ENCODING}' if INPUT_ENCODING not in ('analog', 'lif', 'gamma') else '')\n"
           "            + (f'-encgamma{GAMMA_ENC_ROLES}{GAMMA_ENC_INIT}' + ('Tr' if GAMMA_ENC_TRAIN else 'Fx')"
           " + ('' if GAMMA_ENC_SHARED else 'Col') + (f'a{GAMMA_ENC_A:g}' if GAMMA_ENC_INIT == 'onoff' else '')"
           " if INPUT_ENCODING == 'gamma' else '')\n"
           "            + ('-cal' if CALIBRATE_INPUT else '')\n")
sub(c, "            + (f'-spk{SPIKE_PENALTY_L1:g}' if SPIKE_PENALTY_L1 > 0 else ''))\n",
       "            + (f'-spk{SPIKE_PENALTY_L1:g}' if SPIKE_PENALTY_L1 > 0 else '')\n            + " + ENC_TAG + ")\n")
sub(c, "             + (f', LIF input (tau {LIF_TAU_M:g}, eta {LIF_ETA:g}, threshold {LIF_THRESHOLD:g})' if INPUT_ENCODING == 'lif' else ''))",
       "             + (f', LIF input (tau {LIF_TAU_M:g}, eta {LIF_ETA:g}, threshold {LIF_THRESHOLD:g})' if INPUT_ENCODING == 'lif' else '')\n"
       "             + (f', input encoding {INPUT_ENCODING}' if INPUT_ENCODING not in ('analog', 'lif') else '')\n"
       "             + (f' ({GAMMA_ENC_ROLES} neurons/column, init {GAMMA_ENC_INIT}, '\n"
       "                f'{\"trained\" if GAMMA_ENC_TRAIN else \"fixed\"}, {\"shared\" if GAMMA_ENC_SHARED else \"per-column\"})'\n"
       "                if INPUT_ENCODING == 'gamma' else '')\n"
       "             + (', input calibrated to binary' if CALIBRATE_INPUT else ''))")
sub(c, "    'lif_tau_m': LIF_TAU_M, 'lif_eta': LIF_ETA, 'lif_threshold': LIF_THRESHOLD,\n",
       "    'lif_tau_m': LIF_TAU_M, 'lif_eta': LIF_ETA, 'lif_threshold': LIF_THRESHOLD,\n"
       "    'binarize_threshold': BINARIZE_THRESHOLD, 'lif_bin_beta': LIF_BIN_BETA, 'lif_bin_theta': LIF_BIN_THETA,\n"
       "    'gamma_enc_roles': GAMMA_ENC_ROLES, 'gamma_enc_init': GAMMA_ENC_INIT, 'gamma_enc_train': GAMMA_ENC_TRAIN,\n"
       "    'gamma_enc_shared': GAMMA_ENC_SHARED, 'gamma_enc_a': GAMMA_ENC_A, 'gamma_enc_sus': GAMMA_ENC_SUS,\n"
       "    'gamma_enc_theta0': GAMMA_ENC_THETA0, 'calibrate_input': CALIBRATE_INPUT,\n"
       "    'pixel_input_size': PIXEL_INPUT_SIZE, 'encoder_channels': ENCODER_CHANNELS,\n")

# ---------------------------------------------------------------- cell: data
c = find("def build_inputs(dataset, raw_indices):")
sub(c, "def build_inputs(dataset, raw_indices):\n",
       "def binarize_pixels(pixels):\n"
       "    return (pixels > BINARIZE_THRESHOLD).to(pixels.dtype)\n\n\n"
       "def lif_bin_spikes(b):\n"
       "    # One LIF neuron per column on the binary pixels; b: (N, rows, 28).\n"
       "    v = b.new_zeros(b.size(0), b.size(2))\n"
       "    out = []\n"
       "    for t in range(b.size(1)):\n"
       "        v = LIF_BIN_BETA * v + b[:, t]\n"
       "        s = (v >= LIF_BIN_THETA).to(b.dtype)\n"
       "        v = v - LIF_BIN_THETA * s\n"
       "        out.append(s)\n"
       "    return torch.stack(out, dim=1)\n\n\n"
       "def on_off_events(b):\n"
       "    # ON = [b(t) - b(t-1)]+, OFF = [b(t-1) - b(t)]+ with b(-1) = 0; rows 0..27.\n"
       "    previous = torch.cat([b.new_zeros(b.size(0), 1, b.size(2)), b[:, :-1]], dim=1)\n"
       "    return torch.relu(b - previous), torch.relu(previous - b)\n\n\n"
       "def encode_pixels(pixels):\n"
       "    # (N, 28 rows, 28 columns) analog pixels -> (N, 28, PIXEL_INPUT_SIZE) network input (cue excluded).\n"
       "    if INPUT_ENCODING in ('analog', 'lif'):\n"
       "        return pixels                       # 'lif' is encoded inside the model (original code)\n"
       "    b = binarize_pixels(pixels)\n"
       "    if INPUT_ENCODING in ('binary', 'gamma'):\n"
       "        return b\n"
       "    if INPUT_ENCODING == 'lif_bin':\n"
       "        return lif_bin_spikes(b)\n"
       "    on, off = on_off_events(b)\n"
       "    if INPUT_ENCODING == 'onoff':\n"
       "        return torch.cat([on, off], dim=-1)\n"
       "    return torch.cat([on, off, b], dim=-1)  # onoff_sus\n\n\n"
       "def build_inputs(dataset, raw_indices):\n")
sub(c, "    cue = pixels.new_zeros(pixels.size(0), SEQUENCE_LENGTH, TIMING_CUE_SIZE)\n",
       "    if INPUT_ENCODING not in ('analog', 'lif'):\n"
       "        lost_off = int(binarize_pixels(pixels)[:, -1].sum().item())\n"
       "        if lost_off and INPUT_ENCODING in ('onoff', 'onoff_sus'):\n"
       "            print(f'warning: {lost_off} ink pixels in row 27; their OFF events (t = 28) are not presented')\n"
       "    encoded = encode_pixels(pixels)\n"
       "    cue = pixels.new_zeros(pixels.size(0), SEQUENCE_LENGTH, TIMING_CUE_SIZE)\n")
sub(c, "    inputs = torch.cat([pixels, cue], dim=-1)\n", "    inputs = torch.cat([encoded, cue], dim=-1)\n")
sub(c, "assert memorization_x.shape == (TOTAL_SAMPLES, SEQUENCE_LENGTH, INPUT_SIZE)\n",
       "assert memorization_x.shape == (TOTAL_SAMPLES, SEQUENCE_LENGTH, INPUT_SIZE)\n"
       "INPUT_EVENTS = {\n"
       "    'mean_per_image': float(memorization_x[:, :, :PIXEL_INPUT_SIZE].sum(dim=(1, 2)).mean()),\n"
       "    'per_class': {str(DIGITS[c]): float(memorization_x[memorization_y == c][:, :, :PIXEL_INPUT_SIZE]\n"
       "                                       .sum(dim=(1, 2)).mean()) for c in range(NUM_CLASSES)},\n"
       "}\n"
       "print(f'Input encoding {INPUT_ENCODING}: {PIXEL_INPUT_SIZE} channels, '\n"
       "      f'{INPUT_EVENTS[\"mean_per_image\"]:.1f} input events (or summed pixel values) per image '\n"
       "      + ('(gamma: binary pixels before the encoder)' if INPUT_ENCODING == 'gamma' else ''))\n")

# ---------------------------------------------------------------- cell: model
c = find("class SpikingGammaNetwork(nn.Module):")
sub(c, "def straight_through(buckets, y):\n",
       "class GammaEncoder(nn.Module):\n"
       "    # Stage 2: R SpikingGamma neurons per pixel column (roles ON, OFF[, sustained]).\n"
       "    # y_{c,r}(t) = ReLU(sum_k W_r^k b_c^k(t)), b_c = bucket cascade of the binary pixel of column c (bias 0).\n"
       "    # Sigma-delta spikes with adaptive threshold, pulses 2 theta into the neuron's own buckets.\n"
       "    def __init__(self, columns=28, roles=GAMMA_ENC_ROLES, num_buckets=NUM_BUCKETS, theta0=GAMMA_ENC_THETA0):\n"
       "        super().__init__()\n"
       "        self.columns, self.roles, self.num_buckets, self.theta0 = columns, roles, num_buckets, theta0\n"
       "        if GAMMA_ENC_INIT == 'onoff':\n"
       "            base = torch.zeros(roles, num_buckets)\n"
       "            base[0, 0], base[0, 1] = GAMMA_ENC_A, -GAMMA_ENC_A          # ON: fast minus slower\n"
       "            base[1, 0], base[1, 1] = -GAMMA_ENC_A, GAMMA_ENC_A          # OFF: slower minus fast\n"
       "            if roles == 3:\n"
       "                base[2] = GAMMA_ENC_SUS                                    # sustained: all positive\n"
       "            W = base if GAMMA_ENC_SHARED else base.expand(columns, roles, num_buckets).clone()\n"
       "        else:\n"
       "            shape = (roles, num_buckets) if GAMMA_ENC_SHARED else (columns, roles, num_buckets)\n"
       "            W = V_INIT_STD * torch.randn(shape)\n"
       "        self.W = nn.Parameter(W, requires_grad=GAMMA_ENC_TRAIN)\n\n"
       "    def drive(self, column_buckets):\n"
       "        # column_buckets: (N, columns, K) -> y: (N, columns * roles), index = column * roles + role\n"
       "        if GAMMA_ENC_SHARED:\n"
       "            x = torch.einsum('nck,rk->ncr', column_buckets, self.W)\n"
       "        else:\n"
       "            x = torch.einsum('nck,crk->ncr', column_buckets, self.W)\n"
       "        return torch.relu(x).reshape(column_buckets.size(0), -1)\n\n"
       "    def encode(self, y, own_buckets, alpha):\n"
       "        previous_estimate = own_buckets.sum(dim=-1)\n"
       "        threshold = self.theta0 + self.theta0 * previous_estimate\n"
       "        spikes = ((y.detach() - previous_estimate) > threshold).to(y.dtype)\n"
       "        return spikes, 2.0 * threshold * spikes\n\n\n"
       "def straight_through(buckets, y):\n")
sub(c, "        self.hidden = GammaLayer(INPUT_SIZE, hidden_size, num_buckets, hidden_filter, HIDDEN_THETA0)\n",
       "        self.encoder = GammaEncoder() if INPUT_ENCODING == 'gamma' else None\n"
       "        self.hidden = GammaLayer(HIDDEN_INPUT_SIZE, hidden_size, num_buckets, hidden_filter, HIDDEN_THETA0)\n")
sub(c, "                labels=None, online_backward=False, loss_norm=None):\n",
       "                labels=None, online_backward=False, loss_norm=None, encoder_events=None):\n"
       "        # encoder_events (gamma only, evaluation): (spikes, pulses), each (N, steps, ENCODER_CHANNELS), replace\n"
       "        # the encoder's own spikes (jitter test).\n")
sub(c, "        hidden_buckets = x.new_zeros(n, self.hidden_size, K)\n",
       "        hidden_buckets = x.new_zeros(n, self.hidden_size, K)\n"
       "        encoder_buckets = x.new_zeros(n, ENCODER_CHANNELS, K) if self.encoder is not None else None\n")
sub(c, "            hidden_x = self.hidden.drive(input_buckets)\n",
       "            if self.encoder is not None:\n"
       "                encoder_y = self.encoder.drive(input_buckets[:, :PIXEL_INPUT_SIZE])\n"
       "                if encoder_events is None:\n"
       "                    encoder_spikes, encoder_pulse = self.encoder.encode(encoder_y, encoder_buckets, self.alpha)\n"
       "                else:\n"
       "                    encoder_spikes, encoder_pulse = encoder_events[0][:, t], encoder_events[1][:, t]\n"
       "                encoder_buckets = bucket_step(encoder_buckets, encoder_pulse, self.alpha)\n"
       "                hidden_in = torch.cat([straight_through(encoder_buckets, encoder_y),\n"
       "                                       input_buckets[:, PIXEL_INPUT_SIZE:]], dim=1)\n"
       "            else:\n"
       "                hidden_in = input_buckets\n"
       "            hidden_x = self.hidden.drive(hidden_in)\n")
sub(c, "                traces['layer0_spikes'].append(hidden_spikes)\n",
       "                traces['layer0_spikes'].append(hidden_spikes)\n"
       "                if self.encoder is not None:\n"
       "                    traces['encoder_spikes'].append(encoder_spikes)\n"
       "                    traces['encoder_pulse'].append(encoder_pulse)\n"
       "                    traces['encoder_signal'].append(encoder_y.detach())\n")
sub(c, "def count_parameters(model):\n",
       "@torch.no_grad()\n"
       "def binary_reference_signal(x_binary_with_cue):\n"
       "    # Mean layer-1 signal y (t <= 27) of a freshly initialized 'binary' network with the same seed and\n"
       "    # INIT_SCALE_L1; x_binary_with_cue: (N, 28, 29).\n"
       "    with torch.random.fork_rng(devices=[]):\n"
       "        torch.manual_seed(SEED)\n"
       "        layer = GammaLayer(29, HIDDEN_SIZE, NUM_BUCKETS, HIDDEN_FILTER, HIDDEN_THETA0).to(x_binary_with_cue.device)\n"
       "    (layer.w if layer.filter_mode == 'neuron' else layer.W).mul_(INIT_SCALE_L1)\n"
       "    layer.bias.zero_()\n"
       "    alpha = bucket_alphas().to(x_binary_with_cue.device)\n"
       "    buckets = x_binary_with_cue.new_zeros(x_binary_with_cue.size(0), 29, NUM_BUCKETS)\n"
       "    total = 0.0\n"
       "    for t in range(SEQUENCE_LENGTH):\n"
       "        buckets = bucket_step(buckets, INPUT_PULSE * x_binary_with_cue[:, t], alpha)\n"
       "        total += float(torch.relu(layer.drive(buckets)).mean())\n"
       "    return total / SEQUENCE_LENGTH\n\n\n"
       "@torch.no_grad()\n"
       "def calibrate_input(model, x, x_binary_with_cue, iterations=2):\n"
       "    # Scale the input -> layer-1 weights of the encoder channels (cue column untouched) so that the mean\n"
       "    # layer-1 signal during the image equals the binary reference. Returns (gain, reference, before).\n"
       "    reference = binary_reference_signal(x_binary_with_cue)\n"
       "    gain, before = 1.0, None\n"
       "    for _ in range(iterations):\n"
       "        signal = run_model(model, x, return_traces=True)['traces']['hidden_signal'][:, :SEQUENCE_LENGTH].mean().item()\n"
       "        before = signal if before is None else before\n"
       "        ratio = min(reference / max(signal, 1e-12), 100.0)\n"
       "        W = model.hidden.w if model.hidden.filter_mode == 'neuron' else model.hidden.W\n"
       "        W[:, :ENCODER_CHANNELS].mul_(ratio)\n"
       "        gain *= ratio\n"
       "    return gain, reference, before\n\n\n"
       "def count_parameters(model):\n")
sub(c, "    return INPUT_SIZE * hidden + hidden", "    return HIDDEN_INPUT_SIZE * hidden + hidden")

# ---------------------------------------------------------------- cell: training (calibration, EVAL_ONLY)
c = find("def train_gamma_model():")
sub(c, "        print(f'input -> layer-1 kernel weights scaled by {INIT_SCALE_L1:g}')\n",
       "        print(f'input -> layer-1 kernel weights scaled by {INIT_SCALE_L1:g}')\n"
       "    global CALIBRATION\n"
       "    CALIBRATION = {'gain': 1.0}\n"
       "    if CALIBRATE_INPUT:\n"
       "        gain, reference, before = calibrate_input(model, memorization_x, binary_inputs_with_cue(pixel_x))\n"
       "        CALIBRATION = {'gain': gain, 'reference_signal': reference, 'signal_before': before}\n"
       "        print(f'input calibration: mean layer-1 signal {before:.4g} -> binary reference {reference:.4g} '\n"
       "              f'(encoder-channel weights x{gain:.3g})')\n")
sub(c, "def train_gamma_model():\n",
       "def binary_inputs_with_cue(pixels):\n"
       "    cue = pixels.new_zeros(pixels.size(0), SEQUENCE_LENGTH, 1)\n"
       "    if USE_TIMING_CUE:\n"
       "        cue[:, T, 0] = 1.0\n"
       "    return torch.cat([binarize_pixels(pixels), cue], dim=-1)\n\n\n"
       "def train_gamma_model():\n")
sub(c, "model, history, full_step, best_record, tail, tail_t50 = train_gamma_model()\n",
       "checkpoint_path = RESULTS_ROOT / 'gamma_checkpoint.pt'\n"
       "if EVAL_ONLY:\n"
       "    _ck = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)\n"
       "    model = SpikingGammaNetwork().to(DEVICE)\n"
       "    model.load_state_dict(_ck['final_model_state_dict'])\n"
       "    history, full_step, tail, tail_t50 = (_ck['history'], _ck['full_memorization_step'],\n"
       "                                          _ck['tail_categories'], _ck['tail_categories_t50'])\n"
       "    best_record = {'step': _ck['best_step'], 'strict_rate': _ck['best_strict_rate'],\n"
       "                   'model_state_dict': _ck['best_model_state_dict']}\n"
       "    CALIBRATION = _ck.get('calibration', {})\n"
       "    print(f'EVAL_ONLY: loaded {checkpoint_path}')\n"
       "else:\n"
       "    model, history, full_step, best_record, tail, tail_t50 = train_gamma_model()\n")
sub(c, "torch.save({\n    'config': CONFIG,\n",
       "if not EVAL_ONLY:\n  torch.save({\n    'config': CONFIG,\n    'calibration': CALIBRATION,\n    'input_events': INPUT_EVENTS,\n")
sub(c, "}, RESULTS_ROOT / 'gamma_checkpoint.pt')\nprint(f'Training time: {history[\"run_minutes\"]:.1f} min')",
       "  }, checkpoint_path)\n  print(f'Training time: {history[\"run_minutes\"]:.1f} min')")

# ---------------------------------------------------------------- training: checkpoint / resume
c = find("def train_gamma_model():")
sub(c, "    best_record = None\n    start = time.time()\n\n    for step in range(1, MAX_STEPS + 1):\n",
       "    best_record = None\n    start = time.time()\n"
       "    # Resume: every RESUME_INTERVAL steps the full training state is saved to resume.pt; an interrupted run\n"
       "    # continues from there (training is deterministic, so the result equals an uninterrupted run).\n"
       "    resume_path = RESULTS_ROOT / 'resume.pt'\n"
       "    start_step, elapsed_before = 1, 0.0\n"
       "    if RESUME_INTERVAL and resume_path.exists():\n"
       "        _r = torch.load(resume_path, map_location=DEVICE, weights_only=False)\n"
       "        model.load_state_dict(_r['model'])\n"
       "        optimizer.load_state_dict(_r['optimizer'])\n"
       "        history = defaultdict(list, _r['history'])\n"
       "        consecutive_success, full_memorization_step = _r['consecutive_success'], _r['full_memorization_step']\n"
       "        tail_categories.extend(_r['tail']); tail_categories_t50.extend(_r['tail_t50'])\n"
       "        best_score, best_record = _r['best_score'], _r['best_record']\n"
       "        CALIBRATION = _r['calibration']\n"
       "        start_step, elapsed_before = _r['step'] + 1, _r['elapsed']\n"
       "        print(f'resumed from {resume_path} at step {_r[\"step\"]}')\n\n"
       "    for step in range(start_step, MAX_STEPS + 1):\n")
sub(c, "        if consecutive_success >= SUCCESS_PATIENCE and full_memorization_step is None:\n",
       "        if RESUME_INTERVAL and step % RESUME_INTERVAL == 0 and step < MAX_STEPS:\n"
       "            torch.save({'step': step, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),\n"
       "                        'history': dict(history), 'consecutive_success': consecutive_success,\n"
       "                        'full_memorization_step': full_memorization_step,\n"
       "                        'tail': list(tail_categories), 'tail_t50': list(tail_categories_t50),\n"
       "                        'best_score': best_score, 'best_record': best_record,\n"
       "                        'elapsed': elapsed_before + time.time() - start, 'calibration': CALIBRATION},\n"
       "                       str(resume_path) + '.tmp')\n"
       "            os.replace(str(resume_path) + '.tmp', resume_path)\n\n"
       "        if consecutive_success >= SUCCESS_PATIENCE and full_memorization_step is None:\n")
sub(c, "    history['run_minutes'] = (time.time() - start) / 60\n",
       "    history['run_minutes'] = (elapsed_before + time.time() - start) / 60\n"
       "    if resume_path.exists():\n"
       "        try:\n"
       "            resume_path.unlink()\n"
       "        except OSError:\n"
       "            pass\n")

# ---------------------------------------------------------------- encoder activity penalty (2026-12-07)
# L_enc(t) = ENC_ACTIVITY_PENALTY * sum_{n,c,r} (y_enc(t) / 2 theta_enc)^2 / (N * steps * ENCODER_CHANNELS),
# the same form as the hidden activity penalty, added to the loss of every step (only for a trained encoder).
c = find('# ============================ SETTINGS BLOCK')
sub(c, "RESUME_INTERVAL = 250 ",
       "ENC_ACTIVITY_PENALTY = 0.0     # lambda_enc: + lambda_enc * mean_{n,t,c,r} (y_enc / 2 theta_enc)^2 (trained gamma encoder only)\n"
       "RESUME_INTERVAL = 250 ")
sub(c, "            + ('-cal' if CALIBRATE_INPUT else '')\n",
       "            + (f'-encact{ENC_ACTIVITY_PENALTY:g}' if INPUT_ENCODING == 'gamma' and ENC_ACTIVITY_PENALTY > 0 else '')\n"
       "            + ('-cal' if CALIBRATE_INPUT else '')\n")
sub(c, "'gamma_enc_theta0': GAMMA_ENC_THETA0, 'calibrate_input': CALIBRATE_INPUT,\n",
       "'gamma_enc_theta0': GAMMA_ENC_THETA0, 'calibrate_input': CALIBRATE_INPUT,\n"
       "    'enc_activity_penalty': ENC_ACTIVITY_PENALTY,\n")
c = find("class SpikingGammaNetwork(nn.Module):")
sub(c, "        spike_total = 0.0\n", "        spike_total = 0.0\n        enc_activity_total = 0.0\n")
sub(c, "                step_loss = curve_loss + activity_loss\n",
       "                step_loss = curve_loss + activity_loss\n"
       "                if self.encoder is not None and GAMMA_ENC_TRAIN and ENC_ACTIVITY_PENALTY > 0:\n"
       "                    enc_activity_loss = ENC_ACTIVITY_PENALTY * (encoder_y / (2.0 * GAMMA_ENC_THETA0)).pow(2).sum() \\\n"
       "                        / (n * steps * ENCODER_CHANNELS)\n"
       "                    step_loss = step_loss + enc_activity_loss\n"
       "                    enc_activity_total += float(enc_activity_loss.detach())\n")
sub(c, "            result['spike_loss'] = spike_total\n",
       "            result['spike_loss'] = spike_total\n            result['enc_activity_loss'] = enc_activity_total\n")
c = find("def train_gamma_model():")
sub(c, "        history['train_spike_loss'].append(float(result.get('spike_loss', 0.0)))\n",
       "        history['train_spike_loss'].append(float(result.get('spike_loss', 0.0)))\n"
       "        history['train_enc_activity_loss'].append(float(result.get('enc_activity_loss', 0.0)))\n")

# ---------------------------------------------------------------- summary: add encoding info
c = find("summary_path = RESULTS_ROOT / 'summary.json'")
sub(c, "summary_path = RESULTS_ROOT / 'summary.json'\n",
       "summary['encoding'] = {'input_encoding': INPUT_ENCODING, 'pixel_input_size': PIXEL_INPUT_SIZE,\n"
       "                       'encoder_channels': ENCODER_CHANNELS, 'input_events_train': INPUT_EVENTS,\n"
       "                       'calibration': CALIBRATION}\n"
       "if INPUT_ENCODING == 'gamma':\n"
       "    _tr = run_model(trained_models[MODEL_NAME], memorization_x, return_traces=True)['traces']\n"
       "    summary['encoding']['encoder_spikes_per_image_train'] = float(_tr['encoder_spikes'].sum(dim=(1, 2)).mean())\n"
       "    summary['encoding']['encoder_spikes_per_role_train'] = (\n"
       "        _tr['encoder_spikes'].reshape(_tr['encoder_spikes'].size(0), _tr['encoder_spikes'].size(1), 28, GAMMA_ENC_ROLES)\n"
       "        .sum(dim=(1, 2)).mean(0).tolist())\n"
       "    summary['encoding']['encoder_filters_final'] = trained_models[MODEL_NAME].encoder.W.detach().cpu().tolist()\n"
       "summary_name = 'summary_eval.json' if EVAL_ONLY else 'summary.json'\n"
       "summary_path = RESULTS_ROOT / summary_name\n")

# ---------------------------------------------------------------- validation set + reduce-on-plateau LR (2026-12-07)
# VALIDATION_PER_CLASS > 0: a fixed validation set from the MNIST *training* split (the last VALIDATION_PER_CLASS
# images of the same per-class shuffle that gives the training images -> disjoint from them and identical for every
# SAMPLES_PER_CLASS). Evaluated every EVAL_INTERVAL steps; the saved best checkpoint is then chosen on validation
# strict (ties: exact rate, then validation loss) instead of training strict.
# LR_SCHEDULE = 'plateau': Adam lr x LR_FACTOR when the monitored loss (validation loss if there is a validation
# set, else training loss) has not improved for LR_PATIENCE steps, floor LR_MIN.
# EVAL_CHECKPOINT ('final' | 'best'): which saved model EVAL_ONLY evaluates (held-out + jitter); with 'best' the
# final model's held-out strict / first-spike accuracy is also stored in summary_eval.json.
c = find('# ============================ SETTINGS BLOCK')
sub(c, "RESUME_INTERVAL = 250 ",
       "VALIDATION_PER_CLASS = 0       # >0: validation images/class (MNIST train split, disjoint); best checkpoint on validation strict\n"
       "LR_SCHEDULE = 'none'           # 'none' | 'plateau' (reduce on plateau of the validation loss)\n"
       "LR_FACTOR = 0.5                # plateau: lr <- lr * LR_FACTOR\n"
       "LR_PATIENCE = 500              # plateau: steps (epochs) without improvement before the lr is reduced\n"
       "LR_MIN = 1e-5                  # plateau: lower bound of the lr\n"
       "EVAL_CHECKPOINT = 'final'      # EVAL_ONLY: evaluate the 'final' or the saved 'best' model\n"
       "RESUME_INTERVAL = 250 ")
sub(c, "            + (f'-encact{ENC_ACTIVITY_PENALTY:g}' if INPUT_ENCODING == 'gamma' and ENC_ACTIVITY_PENALTY > 0 else '')\n",
       "            + (f'-encact{ENC_ACTIVITY_PENALTY:g}' if INPUT_ENCODING == 'gamma' and ENC_ACTIVITY_PENALTY > 0 else '')\n"
       "            + (f'-val{VALIDATION_PER_CLASS}' if VALIDATION_PER_CLASS > 0 else '')\n"
       "            + (f'-lrplat{LR_FACTOR:g}p{LR_PATIENCE}' if LR_SCHEDULE == 'plateau' else '')\n")
sub(c, "    'enc_activity_penalty': ENC_ACTIVITY_PENALTY,\n",
       "    'enc_activity_penalty': ENC_ACTIVITY_PENALTY,\n"
       "    'validation_per_class': VALIDATION_PER_CLASS, 'lr_schedule': LR_SCHEDULE, 'lr_factor': LR_FACTOR,\n"
       "    'lr_patience': LR_PATIENCE, 'lr_min': LR_MIN,\n")

c = find("selected_raw_indices = select_fixed_subset(mnist_train, SAMPLES_PER_CLASS, DATA_SEED)")
sub(c, "pixel_x, memorization_x, memorization_y, raw_index_per_sample = build_inputs(\n    mnist_train, selected_raw_indices\n)\n",
       "pixel_x, memorization_x, memorization_y, raw_index_per_sample = build_inputs(\n    mnist_train, selected_raw_indices\n)\n\n\n"
       "def select_validation_subset(dataset, per_class, seed, train_indices):\n"
       "    # Same per-class shuffle as select_fixed_subset (same generator, same order of digits); the validation\n"
       "    # images are the LAST per_class of it: disjoint from the training images, same set for any SAMPLES_PER_CLASS.\n"
       "    targets = torch.as_tensor(dataset.targets)\n"
       "    generator = torch.Generator().manual_seed(seed)\n"
       "    out = {}\n"
       "    for digit in DIGITS:\n"
       "        candidates = torch.nonzero(targets == digit, as_tuple=False).flatten()\n"
       "        order = torch.randperm(candidates.numel(), generator=generator)\n"
       "        train = [int(i) for i in candidates[order[:len(train_indices[str(digit)])]].tolist()]\n"
       "        assert train == train_indices[str(digit)], 'validation shuffle differs from the training shuffle'\n"
       "        out[str(digit)] = [int(i) for i in candidates[order[-int(per_class):]].tolist()]\n"
       "        assert not set(out[str(digit)]) & set(train), f'digit {digit}: validation overlaps training'\n"
       "    return out\n\n\n"
       "if VALIDATION_PER_CLASS > 0:\n"
       "    validation_raw_indices = select_validation_subset(mnist_train, VALIDATION_PER_CLASS, DATA_SEED,\n"
       "                                                      selected_raw_indices)\n"
       "    _, validation_x, validation_y, _ = build_inputs(mnist_train, validation_raw_indices)\n"
       "    print(f'Validation set (MNIST train split, disjoint from training): {tuple(validation_x.shape)}, '\n"
       "          f'class counts {torch.bincount(validation_y, minlength=NUM_CLASSES).tolist()}')\n"
       "else:\n"
       "    validation_raw_indices = None\n")

c = find("def train_gamma_model():")
sub(c, "    optimizer = make_optimizer(model)\n",
       "    optimizer = make_optimizer(model)\n"
       "    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(\n"
       "        optimizer, mode='min', factor=LR_FACTOR, patience=max(1, LR_PATIENCE // EVAL_INTERVAL), min_lr=LR_MIN)\n"
       "        if LR_SCHEDULE == 'plateau' else None)\n")
sub(c, "        CALIBRATION = _r['calibration']\n",
       "        CALIBRATION = _r['calibration']\n"
       "        if scheduler is not None and _r.get('scheduler') is not None:\n"
       "            scheduler.load_state_dict(_r['scheduler'])\n")
sub(c, "                        'elapsed': elapsed_before + time.time() - start, 'calibration': CALIBRATION},\n",
       "                        'elapsed': elapsed_before + time.time() - start, 'calibration': CALIBRATION,\n"
       "                        'scheduler': scheduler.state_dict() if scheduler is not None else None},\n")
sub(c, "        first_spike_accuracy = float(metrics['first_spike_correct'].float().mean().item())\n",
       "        first_spike_accuracy = float(metrics['first_spike_correct'].float().mean().item())\n"
       "        if VALIDATION_PER_CLASS > 0:\n"
       "            val_eval = run_model(model, validation_x)\n"
       "            val_loss = float(refractory_curve_loss(val_eval, validation_y).item())\n"
       "            val_metrics = event_metrics(val_eval, validation_y)\n"
       "            val_strict = float(val_metrics['strict_per_sample'].float().mean().item())\n"
       "            val_exact = float(val_metrics['exact_per_sample'].float().mean().item())\n"
       "            val_first_spike = float(val_metrics['first_spike_correct'].float().mean().item())\n"
       "        current_lr = float(optimizer.param_groups[0]['lr'])\n"
       "        if scheduler is not None:\n"
       "            scheduler.step(val_loss if VALIDATION_PER_CLASS > 0 else evaluation_loss)\n")
sub(c, "        score = (strict_rate, exact_rate, -evaluation_loss)\n",
       "        score = ((val_strict, val_exact, -val_loss) if VALIDATION_PER_CLASS > 0\n"
       "                 else (strict_rate, exact_rate, -evaluation_loss))\n")
sub(c, "                           'strict_rate': strict_rate, 'first_spike_accuracy': first_spike_accuracy,\n",
       "                           'strict_rate': strict_rate, 'first_spike_accuracy': first_spike_accuracy,\n"
       "                           'selected_on': 'validation' if VALIDATION_PER_CLASS > 0 else 'training',\n"
       "                           'val_strict_rate': val_strict if VALIDATION_PER_CLASS > 0 else None,\n"
       "                           'val_first_spike_accuracy': val_first_spike if VALIDATION_PER_CLASS > 0 else None,\n"
       "                           'val_loss': val_loss if VALIDATION_PER_CLASS > 0 else None, 'lr': current_lr,\n")
sub(c, "        history['train_enc_activity_loss'].append(float(result.get('enc_activity_loss', 0.0)))\n",
       "        history['train_enc_activity_loss'].append(float(result.get('enc_activity_loss', 0.0)))\n"
       "        history['lr'].append(current_lr)\n"
       "        if VALIDATION_PER_CLASS > 0:\n"
       "            history['val_loss'].append(val_loss)\n"
       "            history['val_strict_rate'].append(val_strict)\n"
       "            history['val_exact_rate'].append(val_exact)\n"
       "            history['val_first_spike_accuracy'].append(val_first_spike)\n")
sub(c, "                  f'|g|={gradient_norm:.3f}  [{elapsed / 60:.1f} min]')\n",
       "                  f'|g|={gradient_norm:.3f} lr={current_lr:.2g}'\n"
       "                  + (f' val strict={val_strict:.3f} val loss={val_loss:.5f}' if VALIDATION_PER_CLASS > 0 else '')\n"
       "                  + f'  [{elapsed / 60:.1f} min]')\n")
sub(c, "    'best_strict_rate': best_record['strict_rate'],\n",
       "    'best_strict_rate': best_record['strict_rate'],\n"
       "    'best_selected_on': best_record.get('selected_on', 'training'),\n"
       "    'best_val_strict_rate': best_record.get('val_strict_rate'),\n"
       "    'validation_raw_indices': validation_raw_indices,\n")
sub(c, "    model.load_state_dict(_ck['final_model_state_dict'])\n",
       "    assert EVAL_CHECKPOINT in ('final', 'best'), EVAL_CHECKPOINT\n"
       "    model.load_state_dict(_ck[f'{EVAL_CHECKPOINT}_model_state_dict'])\n"
       "    print(f'EVAL_ONLY: evaluating the {EVAL_CHECKPOINT} model'\n"
       "          + (f' (step {_ck[\"best_step\"]}, selected on {_ck.get(\"best_selected_on\", \"training\")})'\n"
       "             if EVAL_CHECKPOINT == 'best' else ''))\n")

c = find("summary_name = 'summary_eval.json' if EVAL_ONLY else 'summary.json'\n")
sub(c, "summary_name = 'summary_eval.json' if EVAL_ONLY else 'summary.json'\n",
       "summary['checkpoint_selection'] = {\n"
       "    'eval_checkpoint': EVAL_CHECKPOINT if EVAL_ONLY else 'final',\n"
       "    'best_step': best_records[MODEL_NAME]['step'],\n"
       "    'best_selected_on': (_ck.get('best_selected_on', 'training') if EVAL_ONLY\n"
       "                         else best_records[MODEL_NAME].get('selected_on', 'training')),\n"
       "    'best_val_strict_rate': (_ck.get('best_val_strict_rate') if EVAL_ONLY\n"
       "                             else best_records[MODEL_NAME].get('val_strict_rate')),\n"
       "    'validation_per_class': VALIDATION_PER_CLASS, 'lr_schedule': LR_SCHEDULE,\n"
       "    'lr_final': (histories[MODEL_NAME].get('lr') or [LEARNING_RATE])[-1]}\n"
       "if EVAL_ONLY and EVAL_CHECKPOINT == 'best' and EVAL_HELDOUT:\n"
       "    _final_model = SpikingGammaNetwork().to(DEVICE)\n"
       "    _final_model.load_state_dict(_ck['final_model_state_dict'])\n"
       "    _fm = event_metrics(run_model(_final_model, heldout_x), heldout_y)\n"
       "    summary['heldout_final_model'] = {\n"
       "        'strict_rate': float(_fm['strict_per_sample'].float().mean()),\n"
       "        'first_spike_accuracy': float(_fm['first_spike_correct'].float().mean())}\n"
       "    print(f\"final model (for reference): held-out strict {summary['heldout_final_model']['strict_rate']:.3f}, \"\n"
       "          f\"first-spike acc {summary['heldout_final_model']['first_spike_accuracy']:.3f}\")\n"
       "summary_name = 'summary_eval.json' if EVAL_ONLY else 'summary.json'\n")

# ---------------------------------------------------------------- cosine learning-rate schedule (2026-12-08)
# LR_SCHEDULE = 'cosine': lr follows a cosine from LEARNING_RATE (step 1) to LR_MIN (step MAX_STEPS), stepped after
# every optimizer step; same for every model (no dependence on the validation set). history['lr'] = lr used in that step.
c = find('# ============================ SETTINGS BLOCK')
sub(c, "LR_SCHEDULE = 'none'           # 'none' | 'plateau' (reduce on plateau of the validation loss)\n",
       "LR_SCHEDULE = 'none'           # 'none' | 'plateau' (reduce on plateau of the validation loss) | 'cosine'\n")
sub(c, "            + (f'-lrplat{LR_FACTOR:g}p{LR_PATIENCE}' if LR_SCHEDULE == 'plateau' else '')\n",
       "            + (f'-lrplat{LR_FACTOR:g}p{LR_PATIENCE}' if LR_SCHEDULE == 'plateau' else '')\n"
       "            + (f'-lrcos{LR_MIN:g}' if LR_SCHEDULE == 'cosine' else '')\n")
c = find("def train_gamma_model():")
sub(c, "        if LR_SCHEDULE == 'plateau' else None)\n",
       "        if LR_SCHEDULE == 'plateau' else\n"
       "        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, MAX_STEPS - 1), eta_min=LR_MIN)\n"
       "        if LR_SCHEDULE == 'cosine' else None)\n"
       "    assert LR_SCHEDULE in ('none', 'plateau', 'cosine'), LR_SCHEDULE\n")
sub(c, "        optimizer.step()\n\n",
       "        step_lr = float(optimizer.param_groups[0]['lr'])\n"
       "        optimizer.step()\n"
       "        if LR_SCHEDULE == 'cosine':\n"
       "            scheduler.step()\n\n")
sub(c, "        current_lr = float(optimizer.param_groups[0]['lr'])\n        if scheduler is not None:\n",
       "        current_lr = step_lr\n        if LR_SCHEDULE == 'plateau':\n")

# ---------------------------------------------------------------- zero-sum rule for the learned encoder (2026-12-10)
# ENC_ZERO_SUM = 'onoff': a rule on the trained gamma encoder's weights, not a loss term. After every optimizer step
# (and once before training) the ON and OFF filters are shifted so that their bucket weights sum to 0, and the SUS
# filter (3 roles) so that it keeps its starting sum K * GAMMA_ENC_SUS. All bucket kernels have the same area, so a
# zero-sum filter gives zero drive for steady ink: it can only respond to changes. The loss is unchanged.
# history['enc_sum_error'] = largest |row sum - target| after the projection of that step.
c = find('# ============================ SETTINGS BLOCK')
sub(c, "RESUME_INTERVAL = 250 ",
       "ENC_ZERO_SUM = 'none'          # 'none' | 'onoff': ON/OFF filter weights sum to 0, SUS keeps its starting sum (trained gamma encoder)\n"
       "RESUME_INTERVAL = 250 ")
sub(c, "            + (f'-encact{ENC_ACTIVITY_PENALTY:g}' if INPUT_ENCODING == 'gamma' and ENC_ACTIVITY_PENALTY > 0 else '')\n",
       "            + (f'-encact{ENC_ACTIVITY_PENALTY:g}' if INPUT_ENCODING == 'gamma' and ENC_ACTIVITY_PENALTY > 0 else '')\n"
       "            + ('-zs' if INPUT_ENCODING == 'gamma' and GAMMA_ENC_TRAIN and ENC_ZERO_SUM != 'none' else '')\n")
sub(c, "    'enc_activity_penalty': ENC_ACTIVITY_PENALTY,\n",
       "    'enc_activity_penalty': ENC_ACTIVITY_PENALTY,\n"
       "    'enc_zero_sum': ENC_ZERO_SUM,\n")
c = find("def calibrate_input(")
sub(c, "@torch.no_grad()\ndef calibrate_input(",
       "def apply_encoder_sum_rule(model):\n"
       "    # ENC_ZERO_SUM rule: shift each filter (row over the K buckets) so that its sum is on target: 0 for ON and OFF,\n"
       "    # K * GAMMA_ENC_SUS for SUS. Returns the largest remaining |sum - target| (0.0 when the rule is off).\n"
       "    assert ENC_ZERO_SUM in ('none', 'onoff'), ENC_ZERO_SUM\n"
       "    enc = getattr(model, 'encoder', None)\n"
       "    if ENC_ZERO_SUM == 'none' or enc is None or not GAMMA_ENC_TRAIN:\n"
       "        return 0.0\n"
       "    with torch.no_grad():\n"
       "        W = enc.W                                         # (roles, K), or (columns, roles, K) if not shared\n"
       "        target = torch.zeros(W.shape[-2], dtype=W.dtype, device=W.device)\n"
       "        if W.shape[-2] == 3:\n"
       "            target[2] = GAMMA_ENC_SUS * W.shape[-1]\n"
       "        W.sub_((W.sum(-1) - target).unsqueeze(-1) / W.shape[-1])\n"
       "        return float((W.sum(-1) - target).abs().max())\n"
       "\n\n"
       "@torch.no_grad()\n"
       "def calibrate_input(")
c = find("def train_gamma_model():")
sub(c, "    optimizer = make_optimizer(model)\n",
       "    enc_sum_error = apply_encoder_sum_rule(model)       # no-op for the ON/OFF start (sums already on target)\n"
       "    optimizer = make_optimizer(model)\n")
sub(c, "        optimizer.step()\n        if LR_SCHEDULE == 'cosine':\n",
       "        optimizer.step()\n"
       "        enc_sum_error = apply_encoder_sum_rule(model)\n"
       "        if LR_SCHEDULE == 'cosine':\n")
sub(c, "        history['train_enc_activity_loss'].append(float(result.get('enc_activity_loss', 0.0)))\n",
       "        history['train_enc_activity_loss'].append(float(result.get('enc_activity_loss', 0.0)))\n"
       "        history['enc_sum_error'].append(enc_sum_error)\n")

# ---------------------------------------------------------------- second hidden layer: calibrate after layer 1 (2026-12-11)
# calibrate_hidden2 matches layer 2's mean signal to layer 1's. It ran before the input -> layer-1 scaling (x INIT_SCALE_L1)
# and before the input calibration (encoder-channel weights x ~12 for gamma), so layer 1 got much stronger afterwards and
# layer 2 started saturated (~800 spikes/image in a smoke run). Run it after both. No effect on one-layer runs.
c = find("def train_gamma_model():")
sub(c, "    if model.hidden2 is not None:\n"
       "        gain = calibrate_hidden2(model, memorization_x)\n"
       "        print(f'second hidden layer: init weights scaled by {gain:.2f}')\n", "")
sub(c, "    enc_sum_error = apply_encoder_sum_rule(model)       # no-op for the ON/OFF start (sums already on target)\n",
       "    if model.hidden2 is not None:                      # after the layer-1 scaling and the input calibration\n"
       "        gain = calibrate_hidden2(model, memorization_x)\n"
       "        print(f'second hidden layer: init weights scaled by {gain:.2f}')\n"
       "    enc_sum_error = apply_encoder_sum_rule(model)       # no-op for the ON/OFF start (sums already on target)\n")

# ---------------------------------------------------------------- per-layer activity penalty, starting lr tag (2026-12-12)
# ACTIVITY_NORM = 'all' (default, as before): one mean of (y/2θ)² over all hidden neurons of both layers, so with two
# layers each layer's own mean is weighted λ/2. 'layer': mean per hidden layer, then summed, so each layer gets the full
# λ. Identical for one hidden layer. LEARNING_RATE (Adam, start of the cosine) was already a setting; a value other than
# 1e-3 now appears in the run name (-lr<value>), as does ACTIVITY_NORM = 'layer' with two layers (-actL).
c = find('# ============================ SETTINGS BLOCK')
sub(c, "RESUME_INTERVAL = 250 ",
       "ACTIVITY_NORM = 'all'          # 'all': one mean over all hidden neurons; 'layer': mean per hidden layer, summed (full λ per layer)\n"
       "RESUME_INTERVAL = 250 ")
sub(c, "            + (f'-act{ACTIVITY_PENALTY:g}' if ACTIVITY_PENALTY > 0 else '')\n",
       "            + (f'-act{ACTIVITY_PENALTY:g}' if ACTIVITY_PENALTY > 0 else '')\n"
       "            + ('-actL' if ACTIVITY_PENALTY > 0 and ACTIVITY_NORM == 'layer' and HIDDEN2_SIZE else '')\n")
sub(c, "            + (f'-lrcos{LR_MIN:g}' if LR_SCHEDULE == 'cosine' else '')\n",
       "            + (f'-lrcos{LR_MIN:g}' if LR_SCHEDULE == 'cosine' else '')\n"
       "            + (f'-lr{LEARNING_RATE:g}' if LEARNING_RATE != 1e-3 else '')\n")
sub(c, "    'enc_zero_sum': ENC_ZERO_SUM,\n",
       "    'enc_zero_sum': ENC_ZERO_SUM, 'activity_norm': ACTIVITY_NORM,\n")
# LEARNING_RATE was set after the override loop, so a batch run could not change it: move it into the settings block
sub(c, "RESUME_INTERVAL = 250 ",
       "LEARNING_RATE = 1e-3           # Adam; start of the cosine / plateau schedule\n"
       "RESUME_INTERVAL = 250 ")
c2 = find("LEARNING_RATE = 1e-3\nGRADIENT_CLIP")
sub(c2, "LEARNING_RATE = 1e-3\nGRADIENT_CLIP", "GRADIENT_CLIP")
c = find("activity_norm = n * steps * (self.hidden_size")
sub(c, "                activity_sum = (hidden_y / (2.0 * HIDDEN_THETA0)).pow(2).sum()\n"
       "                if self.hidden2 is not None:\n"
       "                    activity_sum = activity_sum + (hidden2_y / (2.0 * HIDDEN_THETA0)).pow(2).sum()\n",
       "                activity_sum = (hidden_y / (2.0 * HIDDEN_THETA0)).pow(2).sum()\n"
       "                if self.hidden2 is not None and ACTIVITY_NORM == 'layer':   # mean per layer, summed\n"
       "                    activity_sum = activity_sum * (activity_norm / (n * steps * self.hidden_size)) \\\n"
       "                        + (hidden2_y / (2.0 * HIDDEN_THETA0)).pow(2).sum() * (activity_norm / (n * steps * HIDDEN2_SIZE))\n"
       "                elif self.hidden2 is not None:\n"
       "                    activity_sum = activity_sum + (hidden2_y / (2.0 * HIDDEN_THETA0)).pow(2).sum()\n")
c = find("def train_gamma_model():")
sub(c, "    enc_sum_error = apply_encoder_sum_rule(model)       # no-op for the ON/OFF start (sums already on target)\n",
       "    assert ACTIVITY_NORM in ('all', 'layer'), ACTIVITY_NORM\n"
       "    enc_sum_error = apply_encoder_sum_rule(model)       # no-op for the ON/OFF start (sums already on target)\n")

# ---------------------------------------------------------------- drop the LIF comparison cell, add the jitter cell
nb['cells'] = [cl for cl in nb['cells']
               if not ("Comparison: gamma runs vs LIF architectures" in ''.join(cl['source'])
                       or "for path in sorted(GAMMA_RESULTS.glob('*/summary.json')):" in ''.join(cl['source']))]

JITTER = r'''# ---- Held-out jitter test (stage 1b) -----------------------------------------------------
def jitter_events(events, delta, generator, pair_channels=None):
    # events: (N, rows, C) values (0/1 spikes or pulse amplitudes) on rows 0..R-1.
    # Every event moves by U{-delta..delta} rows, clipped to [0, R-1]; events landing on the same
    # (sample, row, channel) merge. pair_channels = (on_slice, off_slice): the k-th OFF of a channel is
    # moved to (its ON + 1) if it lands at or before the k-th ON of that channel.
    if delta == 0:
        return events.clone()
    ev = events.detach().cpu()
    n, rows, C = ev.shape
    idx = torch.nonzero(ev, as_tuple=False)                      # sorted by sample, row, channel
    values = ev[idx[:, 0], idx[:, 1], idx[:, 2]]
    shift = torch.randint(-delta, delta + 1, (idx.size(0),), generator=generator)
    new_row = (idx[:, 1] + shift).clamp(0, rows - 1)
    if pair_channels is not None:
        on_sl, off_sl = pair_channels
        width = on_sl.stop - on_sl.start
        is_on = (idx[:, 2] >= on_sl.start) & (idx[:, 2] < on_sl.stop)
        is_off = (idx[:, 2] >= off_sl.start) & (idx[:, 2] < off_sl.stop)
        key_on = idx[is_on, 0] * width + (idx[is_on, 2] - on_sl.start)
        key_off = idx[is_off, 0] * width + (idx[is_off, 2] - off_sl.start)
        # order events of each (sample, column) by original time -> rank = segment number
        def rank(key, row):
            order = torch.argsort(key * rows + row)
            k_sorted = key[order]
            start = torch.ones_like(k_sorted, dtype=torch.bool)
            start[1:] = k_sorted[1:] != k_sorted[:-1]
            pos = torch.arange(k_sorted.numel())
            first = torch.cummax(torch.where(start, pos, torch.zeros_like(pos)), 0).values
            r = torch.empty_like(order)
            r[order] = pos - first
            return r
        on_rank, off_rank = rank(key_on, idx[is_on, 1]), rank(key_off, idx[is_off, 1])
        on_lookup = {}
        for k, r, t in zip(key_on.tolist(), on_rank.tolist(), new_row[is_on].tolist()):
            on_lookup[(k, r)] = t
        off_rows = new_row[is_off].clone()
        for j, (k, r) in enumerate(zip(key_off.tolist(), off_rank.tolist())):
            t_on = on_lookup.get((k, r))
            if t_on is not None and off_rows[j] <= t_on:
                off_rows[j] = min(t_on + 1, rows - 1)
        new_row[is_off] = off_rows
    out = torch.zeros_like(ev)
    out[idx[:, 0], new_row, idx[:, 2]] = values
    return out.to(events.device)


@torch.no_grad()
def jitter_test(model, x, y):
    report = {}
    pair = ((slice(0, 28), slice(28, 56)) if INPUT_ENCODING in ('onoff', 'onoff_sus') else None)
    if INPUT_ENCODING == 'gamma':
        base = run_model(model, x, return_traces=True)['traces']
        spikes = base['encoder_spikes'][:, :SEQUENCE_LENGTH]
        pulses = base['encoder_pulse'][:, :SEQUENCE_LENGTH]
        after_s, after_p = base['encoder_spikes'][:, SEQUENCE_LENGTH:], base['encoder_pulse'][:, SEQUENCE_LENGTH:]
    for delta in JITTER_DELTAS:
        runs = []
        for rep in range(JITTER_SEEDS if delta > 0 else 1):
            g = torch.Generator().manual_seed(1000 * delta + rep)
            if INPUT_ENCODING == 'gamma':
                p = jitter_events(pulses, delta, g)              # pulses carry the amplitude
                s = (p > 0).to(p.dtype)
                ev = (torch.cat([s, after_s], 1), torch.cat([p, after_p], 1))
                parts = [model(x[i:i + EVAL_CHUNK_SIZE], return_traces=True,
                               encoder_events=(ev[0][i:i + EVAL_CHUNK_SIZE], ev[1][i:i + EVAL_CHUNK_SIZE]))
                         for i in range(0, x.size(0), EVAL_CHUNK_SIZE)]
                result = {'output_events': torch.cat([q['output_events'] for q in parts]),
                          'traces': {'layer0_spikes': torch.cat([q['traces']['layer0_spikes'] for q in parts])}}
                n_input = float(s.sum(dim=(1, 2)).mean())
            else:
                xj = x.clone()
                xj[:, :, :PIXEL_INPUT_SIZE] = jitter_events(x[:, :, :PIXEL_INPUT_SIZE], delta, g, pair)
                result = run_model(model, xj, return_traces=True)
                n_input = float(xj[:, :, :PIXEL_INPUT_SIZE].sum(dim=(1, 2)).mean())
            m = event_metrics(truncate_result({'output_events': result['output_events'],
                                               'refractory_trace': result['output_events'],
                                               'output_threshold': None}, COMPARISON_END), y)
            hidden = result['traces']['layer0_spikes'][:, :COMPARISON_END + 1]
            runs.append({'strict_rate': float(m['strict_per_sample'].float().mean()),
                         'first_spike_accuracy': float(m['first_spike_correct'].float().mean()),
                         'no_event': float(m['no_event'].float().mean()),
                         'input_events_per_image': n_input,
                         'hidden_spikes_per_image_t50': float(hidden.sum(dim=(1, 2)).mean())})
        report[str(delta)] = {k: {'mean': float(np.mean([r[k] for r in runs])),
                                  'std': float(np.std([r[k] for r in runs]))} for k in runs[0]}
        r = report[str(delta)]
        print(f'jitter d={delta}: strict {r["strict_rate"]["mean"]:.3f} '
              f'first-spike acc {r["first_spike_accuracy"]["mean"]:.3f} '
              f'input events {r["input_events_per_image"]["mean"]:.1f} '
              f'hidden spikes (t<=50) {r["hidden_spikes_per_image_t50"]["mean"]:.1f}')
    return report


if JITTER_EVAL:
    jitter_report = jitter_test(trained_models[MODEL_NAME], heldout_x, heldout_y)
    with (RESULTS_ROOT / 'jitter.json').open('w') as handle:
        json.dump({'config': CONFIG, 'deltas': list(JITTER_DELTAS), 'seeds': JITTER_SEEDS,
                   'events_counted_to': COMPARISON_END, 'report': jitter_report}, handle, indent=2)
    print(f'Saved: {RESULTS_ROOT / "jitter.json"}')
else:
    print('Jitter test skipped (JITTER_EVAL = False).')
'''
nb['cells'].append(md('## Jitter test (held-out, stage 1b)\n\nEvery input event (or, for the gamma encoder, '
                      'every encoder spike) is shifted by a random integer in [-d, d] rows at test time only.'))
nb['cells'].append(cc(JITTER))
nb['cells'].insert(0, md('# Input-encoding study (NDDL)\n\nGenerated by `patch_encoding.py` from '
                         '`binary_row_mnist_spiking_gamma.ipynb`. Network, loss, metrics: unchanged. '
                         'New: `INPUT_ENCODING` (binary, lif_bin, onoff, onoff_sus, gamma), `CALIBRATE_INPUT`, '
                         '`EVAL_ONLY`, `JITTER_EVAL`. Run with `queue_encoding.sh`.'))
for cl in nb['cells']:
    if cl['cell_type'] == 'code':
        cl['outputs'], cl['execution_count'] = [], None
json.dump(nb, open(dst, 'w'), indent=1)
print('patched ->', dst)

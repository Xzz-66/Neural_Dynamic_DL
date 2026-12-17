"""Smoke test for the zero-sum encoder rule (ENC_ZERO_SUM).

usage (from code/): python smoke_zero_sum.py <name> <notebook> <zero_sum: none|onoff> [--kill-after-resume STEP]
Runs <notebook> for 30 steps (gamma3 ON/OFF init, trained, cue, 10 images/class, validation 10/class, cosine lr,
resume every 10 steps) with results under <temp folder>/zs_smoke/<name>. With --kill-after-resume the run is stopped once
resume.pt holds step STEP and then started again, so it must resume from there.
"""
import json, os, signal, subprocess, sys, tempfile, time
from pathlib import Path

name, notebook, zero_sum = sys.argv[1], sys.argv[2], sys.argv[3]
kill_at = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[4] == '--kill-after-resume' else None
root = Path(tempfile.gettempdir()) / 'zs_smoke' / name
root.mkdir(parents=True, exist_ok=True)
cfg = {'DIGITS': [0, 1, 2, 3, 4], 'HIDDEN_SIZE': 12, 'HIDDEN2_SIZE': 0, 'NUM_BUCKETS': 8, 'TRANSFER_F': 0.7,
       'HIDDEN_FILTER': 'synapse', 'OUTPUT_FILTER': 'synapse', 'ACTIVITY_PENALTY': 1e-5, 'MAX_STEPS': 30,
       'EVAL_INTERVAL': 5, 'T': 27, 'SIMULATION_END': 100, 'WEIGHT_DECAY': 0.0, 'INIT_SCALE_L1': 2.0,
       'FIX_L1_BIAS_ZERO': True, 'SPIKE_LIMIT_L1': 0, 'CALIBRATE_INPUT': True, 'DATA_SEED': 7,
       'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': 3, 'GAMMA_ENC_INIT': 'onoff', 'GAMMA_ENC_TRAIN': True,
       'USE_TIMING_CUE': True, 'SAMPLES_PER_CLASS': 10, 'VALIDATION_PER_CLASS': 10, 'LR_SCHEDULE': 'cosine',
       'RESUME_INTERVAL': 10, 'EVAL_HELDOUT': False}
if zero_sum != 'none':
    cfg['ENC_ZERO_SUM'] = zero_sum
cfg['INPUT_ENCODING'] = os.environ.get('SMOKE_ENC', 'gamma')
if int(os.environ.get('SMOKE_HIDDEN2', '0')) > 0:            # second hidden layer
    cfg['HIDDEN2_SIZE'] = int(os.environ['SMOKE_HIDDEN2'])
cfg.update(json.loads(os.environ.get('SMOKE_EXTRA', '{}')))   # e.g. {"ACTIVITY_NORM": "layer", "LEARNING_RATE": 3e-4}
env = dict(os.environ, SPIKING_GAMMA_OVERRIDE=json.dumps(cfg), SPIKING_GAMMA_SEED='7', SPIKING_GAMMA_DEVICE='cpu',
           SPIKING_GAMMA_PROJECT_ROOT=str(root), MNIST_ROOT=os.environ.get('MNIST_ROOT', str(Path(__file__).resolve().parent.parent / 'data')),
           MPLBACKEND='Agg', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
cmd = [sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', notebook,
       '--output', str(root / 'executed.ipynb'), '--ExecutePreprocessor.timeout=-1']


def start():
    return subprocess.Popen(cmd, env=env, stdout=open(root / 'log.txt', 'a'), stderr=subprocess.STDOUT,
                            start_new_session=True)


t0 = time.time()
p = start()
if kill_at is not None:
    import torch
    while p.poll() is None:
        hits = list(root.glob('results/encoding_study/*/resume.pt'))
        if hits:
            try:
                step = torch.load(hits[0], map_location='cpu', weights_only=False)['step']
            except Exception:
                step = None
            if step == kill_at:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                print(f'killed after resume.pt step {step}', flush=True)
                p = start()
                break
        time.sleep(0.5)
code = p.wait()
print(f'{name}: exit {code} in {(time.time() - t0) / 60:.1f} min', flush=True)

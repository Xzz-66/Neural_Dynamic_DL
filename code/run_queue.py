"""Run the encoding-study queue (executes encoding_study.ipynb once per run with nbconvert).

usage (from code/):
    python run_queue.py 1a  [--workers 2] [--seeds 7 8 9] [--n 1 10] [--dry-run]
    python run_queue.py 1b  ...   # held-out + jitter on the finished stage-1a runs (no training)
    python run_queue.py 2   ...   # SpikingGamma encoder runs
    python run_queue.py 2b  ...   # held-out + jitter on the finished stage-2 runs
    python run_queue.py smoke     # 1 image/class, 30 steps, every encoding once (a few minutes)
    python run_queue.py scale [--n 100] [--encodings binary lif_bin gamma3fixed ...] [--cue both]
                                  # train + held-out/jitter per run (default: 6 encodings, n=100, 3 seeds)
                                  # --enc-act 1e-5: encoder activity penalty for the trained gamma encoders
                                  # --val 100 --lr-schedule plateau: validation set (100/class from the MNIST
                                  #   train split) + reduce-on-plateau lr; held-out/jitter then use the
                                  #   checkpoint chosen on validation strict
                                  # --hidden2 12: a second hidden layer of 12 SpikingGamma neurons (run names gamma12+12)
                                  # --zero-sum: trained gamma encoders keep ON/OFF filter sums at 0 and the SUS
                                  #   sum at its start (a rule on the weights, the loss is unchanged)

Finished runs are skipped (marker 'END <tag> exit=0' in runs/queue_log.txt), so the queue can be restarted.
Executed notebooks go to runs/<tag>.ipynb, stdout/stderr to runs/logs/<tag>.log,
results to results/encoding_study/<RUN_NAME>/.
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / 'encoding_study.ipynb'
RUNS = HERE / 'runs'
LOG = RUNS / 'queue_log.txt'

COMMON = {  # identical for every run (same network, loss and training as the earlier H=12 runs)
    'DIGITS': [0, 1, 2, 3, 4], 'HIDDEN_SIZE': 12, 'HIDDEN2_SIZE': 0,
    'NUM_BUCKETS': 8, 'TRANSFER_F': 0.7, 'HIDDEN_FILTER': 'synapse', 'OUTPUT_FILTER': 'synapse',
    'ACTIVITY_PENALTY': 1e-5, 'MAX_STEPS': 10000, 'EVAL_INTERVAL': 5, 'T': 27, 'SIMULATION_END': 100,
    'WEIGHT_DECAY': 0.0, 'INIT_SCALE_L1': 2.0, 'FIX_L1_BIAS_ZERO': True, 'SPIKE_LIMIT_L1': 0,
    'CALIBRATE_INPUT': True, 'DATA_SEED': 7,
}
STAGE1_ENCODINGS = ['binary', 'lif_bin', 'onoff', 'onoff_sus']
STAGE2_VARIANTS = {  # name: (init, train)
    'fixed': ('onoff', False), 'onoffinit': ('onoff', True), 'random': ('random', True),
}


def encoding_cfg(name):
    # 'binary', 'lif_bin', 'onoff', 'onoff_sus' or 'gamma<R><variant>' (e.g. gamma3fixed, gamma2onoffinit)
    if not name.startswith('gamma'):
        return {'INPUT_ENCODING': name}
    roles, var = int(name[5]), name[6:]
    init, train = STAGE2_VARIANTS[var]
    return {'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': roles, 'GAMMA_ENC_INIT': init, 'GAMMA_ENC_TRAIN': train}


SCALE_ENCODINGS = ['binary', 'lif_bin', 'gamma2fixed', 'gamma3fixed', 'gamma2onoffinit', 'gamma3onoffinit']


def scale_specs(encodings, seeds, ns, cues, enc_act=0.0, val=0, lr_schedule='none', lr_patience=500, zero_sum=False,
                hidden2=0, act_norm='all', lr=1e-3):
    # one job = train + held-out/jitter evaluation; ordered seed -> encoding -> cue, so every seed gives a
    # complete comparison before the next seed starts
    out = []
    for n in ns:
        for seed in seeds:
            for enc in encodings:
                for cue in cues:
                    cfg = dict(COMMON, **encoding_cfg(enc), USE_TIMING_CUE=cue, SAMPLES_PER_CLASS=n)
                    if n >= 100:
                        cfg['EVAL_INTERVAL'] = 10
                    tag = f'{enc}_{"cue" if cue else "nocue"}_n{n}_s{seed}'
                    if hidden2 > 0:
                        cfg['HIDDEN2_SIZE'] = hidden2
                        tag += f'_h2x{hidden2}'
                    if enc_act > 0 and cfg.get('INPUT_ENCODING') == 'gamma' and cfg.get('GAMMA_ENC_TRAIN'):
                        cfg['ENC_ACTIVITY_PENALTY'] = enc_act
                        tag += f'_encact{enc_act:g}'
                    if zero_sum and cfg.get('INPUT_ENCODING') == 'gamma' and cfg.get('GAMMA_ENC_TRAIN'):
                        cfg['ENC_ZERO_SUM'] = 'onoff'
                        tag += '_zs'
                    if val > 0:
                        cfg['VALIDATION_PER_CLASS'] = val
                        tag += f'_val{val}'
                    if lr_schedule == 'plateau':
                        cfg.update(LR_SCHEDULE='plateau', LR_PATIENCE=lr_patience)
                        tag += f'_lrplat{lr_patience}'
                    elif lr_schedule == 'cosine':
                        cfg['LR_SCHEDULE'] = 'cosine'
                        tag += '_lrcos'
                    if lr != 1e-3:                                  # starting learning rate (Adam; start of the cosine)
                        cfg['LEARNING_RATE'] = lr
                        tag += f'_lr{lr:g}'
                    if act_norm != 'all' and hidden2 > 0:           # activity penalty: mean per hidden layer, summed
                        cfg['ACTIVITY_NORM'] = act_norm
                        tag += '_actL'
                    train = dict(cfg, EVAL_HELDOUT=False)
                    evaluate = dict(cfg, EVAL_ONLY=True, EVAL_HELDOUT=True, HELDOUT_PER_CLASS=500, JITTER_EVAL=True,
                                    EVAL_CHECKPOINT='best' if val > 0 else 'final')
                    out.append((tag, seed, [('train_' + tag, train), ('eval_' + tag, evaluate)]))
    return out


def specs(stage, seeds, ns):
    out = []
    evaluate = stage in ('1b', '2b')
    for n in ns:
        for seed in seeds:
            for cue in (True, False):
                if stage in ('1a', '1b'):
                    for enc in STAGE1_ENCODINGS:
                        out.append((f'{enc}_{"cue" if cue else "nocue"}_n{n}_s{seed}',
                                    seed, {'INPUT_ENCODING': enc, 'USE_TIMING_CUE': cue, 'SAMPLES_PER_CLASS': n}))
                else:
                    for var, (init, train) in STAGE2_VARIANTS.items():
                        for roles in (2, 3):
                            out.append((f'gamma{roles}{var}_{"cue" if cue else "nocue"}_n{n}_s{seed}', seed,
                                        {'INPUT_ENCODING': 'gamma', 'GAMMA_ENC_ROLES': roles,
                                         'GAMMA_ENC_INIT': init, 'GAMMA_ENC_TRAIN': train,
                                         'USE_TIMING_CUE': cue, 'SAMPLES_PER_CLASS': n}))
    for tag, seed, cfg in out:
        cfg.update(COMMON)
        if evaluate:
            cfg.update({'EVAL_ONLY': True, 'EVAL_HELDOUT': True, 'HELDOUT_PER_CLASS': 500, 'JITTER_EVAL': True})
        else:
            cfg.update({'EVAL_HELDOUT': False})
    prefix = {'1a': 'train', '1b': 'eval', '2': 'train', '2b': 'eval'}[stage]
    return [(f'{prefix}_{tag}', seed, cfg) for tag, seed, cfg in out]


def smoke_specs():
    out = []
    for enc in STAGE1_ENCODINGS + ['gamma']:
        cfg = dict(COMMON, INPUT_ENCODING=enc, USE_TIMING_CUE=True, SAMPLES_PER_CLASS=1, MAX_STEPS=30,
                   EVAL_HELDOUT=True, HELDOUT_PER_CLASS=20, JITTER_EVAL=True, JITTER_SEEDS=1)
        if enc == 'gamma':
            cfg.update(GAMMA_ENC_ROLES=3, GAMMA_ENC_INIT='onoff', GAMMA_ENC_TRAIN=True)
        out.append((f'smoke_{enc}', 7, cfg))
    return out


def done_tags():
    if not LOG.exists():
        return set()
    return {line.split()[2] for line in LOG.read_text().splitlines() if line.endswith('exit=0') and ' END ' in line}


def log(text):
    with LOG.open('a') as handle:
        handle.write(f'{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%S} {text}\n')


def run_pair(job, device):
    tag, seed, parts = job
    done = done_tags()
    for sub_tag, cfg in parts:
        if sub_tag in done:
            continue
        if run_one((sub_tag, seed, cfg), device) != 0:
            return 1
    return 0


def run_one(job, device):
    tag, seed, cfg = job
    env = dict(os.environ, SPIKING_GAMMA_OVERRIDE=json.dumps(cfg), SPIKING_GAMMA_SEED=str(seed),
               SPIKING_GAMMA_DEVICE=device, MPLBACKEND='Agg', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    cmd = [sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', str(NOTEBOOK),
           '--output', str(RUNS / f'{tag}.ipynb'), '--ExecutePreprocessor.timeout=-1']
    log(f'START {tag} seed={seed} {json.dumps(cfg)}')
    start = time.time()
    with (RUNS / 'logs' / f'{tag}.log').open('w') as out:
        code = subprocess.call(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, cwd=HERE)
    log(f'END {tag} exit={code}')
    print(f'{"ok  " if code == 0 else "FAIL"} {tag} ({(time.time() - start) / 60:.1f} min)', flush=True)
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['1a', '1b', '2', '2b', 'smoke', 'scale'])
    ap.add_argument('--encodings', nargs='+', default=SCALE_ENCODINGS)
    ap.add_argument('--cue', choices=['both', 'cue', 'nocue'], default='both')
    ap.add_argument('--enc-act', type=float, default=0.0, help='encoder activity penalty (trained gamma encoders)')
    ap.add_argument('--val', type=int, default=0, help='validation images per class (scale stage)')
    ap.add_argument('--hidden2', type=int, default=0, help='size of a second hidden layer (scale stage; 0 = one layer)')
    ap.add_argument('--zero-sum', action='store_true',
                    help='rule for the trained gamma encoders: ON/OFF weights sum to 0, SUS keeps its starting sum')
    ap.add_argument('--lr-schedule', choices=['none', 'plateau', 'cosine'], default='none')
    ap.add_argument('--lr-patience', type=int, default=500, help='plateau patience in epochs')
    ap.add_argument('--lr', type=float, default=1e-3, help='starting learning rate (Adam; start of the cosine)')
    ap.add_argument('--act-norm', choices=['all', 'layer'], default='all',
                    help="activity penalty with two hidden layers: one mean over all hidden neurons, or a mean per layer")
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seeds', type=int, nargs='+', default=[7, 8, 9])
    ap.add_argument('--n', type=int, nargs='+', default=[1, 10])
    ap.add_argument('--device', default='cpu', help="'cpu' (default) or 'mps'")
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    (RUNS / 'logs').mkdir(parents=True, exist_ok=True)
    if a.stage == 'scale':
        cues = {'both': (True, False), 'cue': (True,), 'nocue': (False,)}[a.cue]
        ns = a.n if a.n != [1, 10] else [100]
        jobs = scale_specs(a.encodings, a.seeds, ns, cues, a.enc_act, a.val, a.lr_schedule, a.lr_patience, a.zero_sum,
                           a.hidden2, a.act_norm, a.lr)
        finished = done_tags()
        todo = [j for j in jobs if not all(t in finished for t, _ in j[2])]
    else:
        jobs = smoke_specs() if a.stage == 'smoke' else specs(a.stage, a.seeds, a.n)
        finished = done_tags() if a.stage != 'smoke' else set()
        todo = [j for j in jobs if j[0] not in finished]
    print(f'stage {a.stage}: {len(jobs)} runs, {len(jobs) - len(todo)} already finished, {len(todo)} to run, '
          f'{a.workers} in parallel on {a.device}')
    if a.dry_run:
        for tag, seed, cfg in todo:
            print(tag, seed, json.dumps(cfg)[:160])
        return
    runner = run_pair if a.stage == 'scale' else run_one
    with ThreadPoolExecutor(a.workers) as pool:
        codes = list(pool.map(lambda j: runner(j, a.device), todo))
    print(f'done: {codes.count(0)} ok, {len(codes) - codes.count(0)} failed (see runs/logs/)')


if __name__ == '__main__':
    main()

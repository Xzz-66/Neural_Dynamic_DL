"""100/class (seed 7) analysis figure: training curves, held-out error types, per-digit accuracy, encoder timing.
usage: python fig_n100_analysis.py -> results/encoding_study/figures/n100_analysis.png"""
import json, os
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(os.environ.get('ENCODING_RESULTS', Path(__file__).resolve().parent.parent / 'results' / 'encoding_study'))


def nm(c):
    e = c['input_encoding']
    if e != 'gamma':
        return {'binary': 'binary', 'lif_bin': 'LIF'}[e]
    return f"γ{c['gamma_enc_roles']} {'fixed' if not c['gamma_enc_train'] else 'learned'}"


ORDER = ['binary', 'LIF', 'γ2 fixed', 'γ3 fixed', 'γ2 learned', 'γ3 learned']
COL = {'binary': '#888888', 'LIF': '#9467BD', 'γ2 fixed': '#2B6CB0', 'γ3 fixed': '#5B9BD5',
       'γ2 learned': '#2E8B57', 'γ3 learned': '#66BB6A'}
D = {}
for p in ROOT.glob('*_n100_*seed7/summary_eval.json'):
    s = json.loads(p.read_text()); c = s['design']['config']
    ck = torch.load(p.parent / 'gamma_checkpoint.pt', map_location='cpu', weights_only=False)
    D[(nm(c), c['use_timing_cue'])] = (s['models']['GAMMA'], ck['history'])
A = json.loads((ROOT / 'n100_learning_analysis.json').read_text())
fig, ax = plt.subplots(3, 2, figsize=(15, 14))
cats = [('strict', 'strict', '#4C9A2A'), ('off_by_one', '±1 step', '#B7D88B'), ('early_by_2plus', 'early ≥2', '#F4C542'),
        ('late_by_2plus', 'late ≥2', '#E08E0B'), ('wrong_output', 'wrong class', '#C0392B'),
        ('missing_event', 'no event', '#7F8C8D'), ('extra_events', 'extra events', '#34495E')]
for j, cue in enumerate((True, False)):
    a = ax[0, j]
    for n in ORDER:
        m, h = D[(n, cue)]
        st = np.array(h['strict_rate']); k = 20
        sm = np.convolve(st, np.ones(k) / k, mode='valid')
        a.plot(np.array(h['step'])[k - 1:], sm, color=COL[n], lw=1.5, label=n)
    a.set_ylim(0, 1.02); a.set_xlabel('optimizer step'); a.set_ylabel('training strict (moving mean, 200 steps)')
    a.set_title(f'(a) training, {"cue" if cue else "no cue"} (100 images/class, seed 7)', fontsize=10)
    a.legend(fontsize=8, ncol=2); a.grid(alpha=0.2)
    a = ax[1, j]
    bottom = np.zeros(len(ORDER))
    for key, lab, col in cats:
        v = np.array([D[(n, cue)][0]['first_spike_accuracy_heldout']['error_breakdown'][key] for n in ORDER])
        a.bar(range(len(ORDER)), v, bottom=bottom, color=col, label=lab, width=0.7)
        bottom += v
    acc = [D[(n, cue)][0]['first_spike_accuracy_heldout']['all']['accuracy'] for n in ORDER]
    a.scatter(range(len(ORDER)), acc, marker='D', color='k', zorder=3, s=25, label='first-spike acc')
    a.set_xticks(range(len(ORDER))); a.set_xticklabels(ORDER, fontsize=8)
    a.set_ylabel('share of held-out images'); a.set_ylim(0, 1)
    a.set_title(f'(b) held-out outcome per image, {"cue" if cue else "no cue"}', fontsize=10)
    a.legend(fontsize=7, ncol=4, loc='lower right')
    a = ax[2, j]
    for n in ORDER:
        pc = D[(n, cue)][0]['first_spike_accuracy_heldout']['per_class']
        a.plot(range(5), [pc[str(d)]['accuracy'] for d in range(5)], marker='o', color=COL[n], label=n, lw=1.4)
    ins = a.inset_axes([0.58, 0.07, 0.4, 0.38])
    for key, n in (('gamma3-fixed', 'γ3 fixed'), ('gamma3-learned', 'γ3 learned')):
        v = A[f'{key}_{"cue" if cue else "nocue"}']['enc_per_t']
        ins.plot(v, color=COL[n], lw=1.3, label=f'{n}: {sum(v):.0f}/img')
    ins.axvline(27, color='#D62728', ls=':', lw=1); ins.set_title('encoder spikes / step (held-out)', fontsize=7)
    ins.tick_params(labelsize=6); ins.legend(fontsize=6)
    a.set_xticks(range(5)); a.set_xlabel('digit'); a.set_ylabel('held-out first-spike acc'); a.set_ylim(0.3, 1)
    a.set_title(f'(c) per digit, {"cue" if cue else "no cue"} (inset: when γ3 encoders fire)', fontsize=10)
    a.legend(fontsize=7, ncol=3, loc='upper left'); a.grid(alpha=0.2)
fig.suptitle('100 images/class, seed 7: training, held-out error types, per-digit accuracy', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
out = ROOT / 'figures' / 'n100_analysis.png'
fig.savefig(out, dpi=130); print(out)

# Neural_Dynamic_DL

Code and result summaries for my project in the course Neural Dynamics and Deep Learning (University of Amsterdam, 2026), supervised by Sander Bohté:

**Encoding changes: how much does an ON/OFF encoder give a SpikingGamma network?**

## Question

How do ON/OFF event encodings influence the classification accuracy, the efficiency (number of spikes) and the timing-jitter robustness of a small SpikingGamma network?

## Setup

- **Task:** row-sequential MNIST, digits 0–4, binarised (pixel > 0.5). Image row `t` is the input at time step `t`, so there are 28 time steps and 28 input channels.
- **Network:** encoder → 12 hidden → 5 output SpikingGamma neurons (K = 8 buckets, F = 0.7), plus a timing cue (one pulse at T = 27) into the hidden layer.
- **Target:** one spike of the correct output at T = 27 and no other output spike. The loss is the squared error between each output's trace and the trace that this target spike would leave. It is the same for every encoder.
- **Training:** 10,000 full-batch epochs with Adam; in the final runs 100 training images per class, a cosine learning rate (1e-3 → 1e-5) and 100 validation images per class to choose the checkpoint. Evaluation on 2,500 held-out test images.
- **Measures:** *strict accuracy* (the correct output fires exactly once, at T, and no other output fires), *first-spike accuracy* (the first output spike is the correct class), encoder events and hidden spikes per image.

### Encoders (`INPUT_ENCODING`)

| value | channels | what the network receives |
|---|---|---|
| `binary` | 28 | one event per ink pixel |
| `lif_bin` | 28 | LIF spikes per column: `v <- 0.9 v + pixel`, spike at `v >= 1.5`, subtractive reset |
| `onoff` | 56 | ON where the ink starts, OFF where it ends (fixed difference rule) |
| `onoff_sus` | 84 | ON, OFF and the binary pixel itself |
| `gamma` | 28 × R | R = 2 (ON, OFF: "γ2") or 3 (plus a sustained cell: "γ3") SpikingGamma encoder neurons per column |

The `gamma` encoder comes in three versions: **fixed** ON/OFF weights, **learned** (same start, trained with the network) and **learned with the zero-sum rule** (after every update the ON and OFF weights are shifted to sum to zero, so the cells can only respond to changes).

## Main results

One hidden layer, 100 training images per class, timing cue, one seed. The jitter test moves each stroke (a vertical run of ink in one input column) by a random number of steps in [−d, d] before any encoder.

| encoder | strict | first-spike | encoder events / image | hidden spikes / image | strict at d = 4 (kept) |
|---|---|---|---|---|---|
| binary pixels | 0.74 | 0.82 | 106 | 50 | 0.45 (61%) |
| LIF | 0.75 | 0.80 | 56 | 78 | 0.45 (61%) |
| γ2 fixed | 0.81 | 0.84 | 48 | 70 | 0.54 (67%) |
| γ2 learned | 0.71 | 0.80 | 150 | 115 | 0.48 (67%) |
| γ2 zero-sum | 0.80 | 0.85 | 143 | 98 | 0.57 (72%) |
| γ3 fixed | 0.80 | 0.83 | 77 | 46 | 0.59 (73%) |
| γ3 learned | 0.80 | 0.85 | 213 | 94 | 0.63 (79%) |
| γ3 zero-sum | 0.77 | 0.83 | 89 | 48 | 0.57 (73%) |

- Fixed ON/OFF encoders are at least as accurate as binary pixels and LIF spikes, with fewer input events.
- Freely learned encoders drift away from detecting changes: they fire about three times more, and γ2 loses accuracy.
- The zero-sum rule brings γ2 back to the accuracy of the fixed encoder and makes γ3 as sparse as the fixed encoder.
- The γ3 encoders are the most robust to timing jitter.
- A second hidden layer of 12 neurons lowered accuracy for every encoder (the deeper network underfits); this is unsolved.

All numbers come from one training seed, so differences of a few points are tentative.

## Repository layout

```
code/                      notebooks and scripts (run everything from this folder)
results/encoding_study/    summary tables (.md, .csv, .json)
results/encoding_study/figures/
```

### Notebooks and experiment scripts

| file | what it does |
|---|---|
| `binary_row_mnist_spiking_gamma.ipynb` | the base SpikingGamma notebook: data, model, loss, training, evaluation |
| `patch_encoding.py` | builds `encoding_study.ipynb` from the base notebook (encoders, input calibration, validation set, learning-rate schedules, zero-sum rule, jitter test) |
| `encoding_study.ipynb` | the experiment notebook; one run per execution, settings through the environment variable `SPIKING_GAMMA_OVERRIDE` |
| `run_queue.py` | runs a set of experiments in parallel and can be restarted |
| `stage0.py`, `encoding_stats.py` | checks without training: events per image, ON/OFF reconstruction, fixed encoder against ideal events |
| `smoke_zero_sum.py` | 30-step test run, also tests stopping and resuming |

### Evaluation and tables

| file | what it does |
|---|---|
| `summarize_training.py`, `summarize_eval.py` | training and held-out tables of the early stages (1 and 10 images per class) |
| `summarize_valplateau.py` | tables of the 100-images-per-class runs with a validation set |
| `eval_best_checkpoints.py`, `activity_best_vs_final.py`, `hidden_before_output.py` | chosen checkpoint against final model (accuracy, spike counts), and hidden spikes before the first output spike |
| `analyse_stage2_learning.py`, `analyse_n100.py` | why learning the encoder does not help |
| `image_jitter.py`, `compare_image_jitter.py` | stroke-jitter test and its table |
| `compare_hidden2.py`, `check_hidden2.py`, `compare_actL.py`, `dump_traces_hidden2.py` | one against two hidden layers |

### Figures

`fig_pipeline_gamma.py` and `fig_pipeline_onoff.py` draw one image's path through the network (encoder spikes, buckets, hidden and output spikes). The other `fig_*.py` scripts draw the comparison figures in `results/encoding_study/figures/`.

## Running

```bash
pip install -r requirements.txt
cd code

python run_queue.py smoke            # every encoding once, 30 steps: checks that everything runs
python stage0.py                     # optional checks without training

# final one-layer runs (100 images per class, validation set, cosine learning rate)
python run_queue.py scale --seeds 7 --n 100 --cue cue --val 100 --lr-schedule cosine
python run_queue.py scale --seeds 7 --n 100 --cue cue --val 100 --lr-schedule cosine \
    --encodings gamma2onoffinit gamma3onoffinit --zero-sum
python summarize_valplateau.py --sched cosine

# stroke-jitter test on the trained runs
python image_jitter.py --mode stroke --out ../results/encoding_study/jitter_image_stroke_onelayer_n100.json
python compare_image_jitter.py

# second hidden layer
python run_queue.py scale --seeds 7 --n 100 --cue cue --val 100 --lr-schedule cosine --hidden2 12
```

Useful options of `run_queue.py`: `--workers 4` (runs in parallel), `--dry-run` (list what would run). A stopped queue can be restarted; finished runs are skipped. After changing the base notebook, rebuild the experiment notebook with `python patch_encoding.py`.

### Where things go

- MNIST is downloaded to `data/` on the first run. Set `MNIST_ROOT` to use an existing copy.
- Each run writes to `results/encoding_study/<run name>/`: `summary.json`, `summary_eval.json`, `jitter.json`, the checkpoint and diagnostic figures. Executed notebooks and logs go to `code/runs/`.
- `SPIKING_GAMMA_PROJECT_ROOT` moves `results/` and `data/` elsewhere; `ENCODING_RESULTS` points the table and figure scripts at another results folder.

### Not in this repository

The trained checkpoints and the per-run folders (about 900 MB) are not included. The summary tables and figures in `results/encoding_study/` were made from them. Scripts that read run folders need the runs to be trained again first.

### Run time

On one CPU core a 10,000-epoch run with 100 images per class takes about 45 to 150 minutes, depending on the encoder.

## References

- Koopman, R., Otte, S., & Bohté, S. (2026). SpikingGamma: Surrogate-gradient free and temporally precise online training of spiking neural networks with smoothed delays. arXiv:2602.01978.
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11), 2278–2324.

| cue | model | chosen epoch (val) | train strict: chosen / final | train fs-acc: chosen / final | val strict: chosen / final | val fs-acc: chosen / final | held-out strict: chosen / final | held-out fs-acc: chosen / final | constant (old): best / final | plateau held-out strict | jitter d=4 fs-acc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cue | γ2 learned zero-sum | 3,730 | 0.61 / 0.64 | 0.82 / 0.86 | 0.58 / 0.53 | 0.78 / 0.78 | **0.56** / 0.54 | 0.77 / 0.81 | – / – | – | 0.64 |
| cue | γ3 learned zero-sum | 1,850 | 0.60 / 0.63 | 0.83 / 0.83 | 0.60 / 0.54 | 0.81 / 0.75 | **0.56** / 0.55 | 0.80 / 0.76 | – / – | – | 0.63 |

Chosen = the checkpoint with the highest validation strict (the best checkpoint on validation); final = the model at epoch 10,000. Train = the 500 training images, evaluated in that epoch.
Constant (old) = constant-lr runs of 2026-12-04 (no validation set): best = checkpoint with the highest training strict, final = model at epoch 10,000.

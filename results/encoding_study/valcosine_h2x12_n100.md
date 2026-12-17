| cue | model | chosen epoch (val) | train strict: chosen / final | train fs-acc: chosen / final | val strict: chosen / final | val fs-acc: chosen / final | held-out strict: chosen / final | held-out fs-acc: chosen / final | constant (old): best / final | plateau held-out strict | jitter d=4 fs-acc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cue | binary | 450 | 0.59 / 0.47 | 0.77 / 0.78 | 0.56 / 0.35 | 0.72 / 0.71 | **0.54** / 0.39 | 0.72 / 0.72 | – / – | – | 0.43 |
| cue | LIF | 3,580 | 0.60 / 0.46 | 0.77 / 0.68 | 0.59 / 0.38 | 0.68 / 0.60 | **0.53** / 0.40 | 0.70 / 0.60 | – / – | – | 0.49 |
| cue | γ2 fixed | 7,690 | 0.85 / 0.82 | 0.89 / 0.86 | 0.75 / 0.68 | 0.81 / 0.72 | **0.75** / 0.72 | 0.80 / 0.78 | – / – | – | 0.54 |
| cue | γ3 fixed | 5,260 | 0.81 / 0.85 | 0.92 / 0.90 | 0.77 / 0.76 | 0.85 / 0.83 | **0.74** / 0.76 | 0.84 / 0.82 | – / – | – | 0.66 |
| cue | γ2 learned | 6,070 | 0.51 / 0.47 | 0.79 / 0.78 | 0.49 / 0.39 | 0.73 / 0.71 | **0.43** / 0.37 | 0.73 / 0.71 | – / – | – | 0.60 |
| cue | γ3 learned | 750 | 0.65 / 0.33 | 0.80 / 0.69 | 0.62 / 0.26 | 0.74 / 0.63 | **0.59** / 0.28 | 0.76 / 0.67 | – / – | – | 0.55 |
| cue | γ2 learned zero-sum | 5,080 | 0.69 / 0.70 | 0.83 / 0.83 | 0.63 / 0.55 | 0.76 / 0.70 | **0.59** / 0.61 | 0.75 / 0.75 | – / – | – | 0.64 |
| cue | γ3 learned zero-sum | 3,410 | 0.69 / 0.64 | 0.81 / 0.82 | 0.68 / 0.56 | 0.79 / 0.73 | **0.63** / 0.60 | 0.79 / 0.77 | – / – | – | 0.69 |

Chosen = the checkpoint with the highest validation strict (the best checkpoint on validation); final = the model at epoch 10,000. Train = the 500 training images, evaluated in that epoch.
Constant (old) = constant-lr runs of 2026-12-04 (no validation set): best = checkpoint with the highest training strict, final = model at epoch 10,000.

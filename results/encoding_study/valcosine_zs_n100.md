| cue | model | chosen epoch (val) | train strict: chosen / final | train fs-acc: chosen / final | val strict: chosen / final | val fs-acc: chosen / final | held-out strict: chosen / final | held-out fs-acc: chosen / final | constant (old): best / final | plateau held-out strict | jitter d=4 fs-acc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cue | γ2 fixed | 4,630 | 0.94 / 0.95 | 0.97 / 0.96 | 0.81 / 0.79 | 0.83 / 0.82 | **0.81** / 0.81 | 0.84 / 0.85 | 0.83 / 0.84 | 0.70 | 0.62 |
| cue | γ3 fixed | 7,140 | 0.99 / 0.99 | 0.99 / 0.99 | 0.79 / 0.77 | 0.82 / 0.80 | **0.80** / 0.80 | 0.83 / 0.84 | 0.82 / 0.82 | 0.78 | 0.66 |
| cue | γ2 learned | 6,110 | 0.84 / 0.87 | 0.90 / 0.91 | 0.74 / 0.71 | 0.79 / 0.78 | **0.71** / 0.74 | 0.80 / 0.80 | 0.77 / 0.69 | 0.76 | 0.54 |
| cue | γ3 learned | 3,630 | 0.91 / 0.89 | 0.95 / 0.94 | 0.82 / 0.70 | 0.87 / 0.78 | **0.80** / 0.74 | 0.85 / 0.82 | 0.83 / 0.76 | 0.82 | 0.70 |
| cue | γ2 learned zero-sum | 4,640 | 0.91 / 0.96 | 0.95 / 0.98 | 0.80 / 0.78 | 0.83 / 0.81 | **0.80** / 0.80 | 0.85 / 0.84 | – / – | – | 0.65 |
| cue | γ3 learned zero-sum | 1,030 | 0.86 / 0.88 | 0.90 / 0.95 | 0.80 / 0.70 | 0.83 / 0.77 | **0.77** / 0.73 | 0.83 / 0.83 | – / – | – | 0.67 |
| no | γ2 fixed | 6,580 | 0.35 / 0.34 | 0.79 / 0.75 | 0.30 / 0.24 | 0.68 / 0.66 | **0.27** / 0.27 | 0.71 / 0.67 | 0.26 / 0.24 | 0.25 | 0.48 |
| no | γ3 fixed | 3,650 | 0.39 / 0.41 | 0.84 / 0.86 | 0.34 / 0.29 | 0.76 / 0.71 | **0.31** / 0.30 | 0.79 / 0.74 | 0.31 / 0.32 | 0.31 | 0.54 |
| no | γ2 learned | 5,250 | 0.56 / 0.53 | 0.90 / 0.94 | 0.45 / 0.32 | 0.80 / 0.77 | **0.42** / 0.37 | 0.81 / 0.82 | 0.40 / 0.28 | 0.40 | 0.64 |
| no | γ3 learned | 3,370 | 0.59 / 0.63 | 0.92 / 0.95 | 0.44 / 0.34 | 0.79 / 0.77 | **0.40** / 0.39 | 0.81 / 0.80 | 0.38 / 0.38 | 0.39 | 0.65 |

Chosen = the checkpoint with the highest validation strict (the best checkpoint on validation); final = the model at epoch 10,000. Train = the 500 training images, evaluated in that epoch.
Constant (old) = constant-lr runs of 2026-12-04 (no validation set): best = checkpoint with the highest training strict, final = model at epoch 10,000.

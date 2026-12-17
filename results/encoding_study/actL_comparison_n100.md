| model | version | chosen epoch | val strict: chosen / final | training strict: chosen / final | held-out strict: chosen / final | held-out fs-acc: chosen / final | jitter d=4 fs-acc | encoder events | hidden spikes t≤50, chosen (L1 / L2) |
|---|---|---|---|---|---|---|---|---|---|
| γ2 zero-sum | 1 layer | 4,640 | 0.80 / 0.78 | 0.91 / 0.96 | **0.80** / 0.80 | 0.85 / 0.84 | 0.65 | 143 | 98 |
| γ2 zero-sum | 2 layers | 5,080 | 0.63 / 0.55 | 0.69 / 0.70 | **0.59** / 0.61 | 0.75 / 0.75 | 0.64 | 358 | 288 / 258 |
| γ2 zero-sum | 2 layers, per-layer penalty, lr 3e-4 | 3,730 | 0.58 / 0.53 | 0.61 / 0.64 | **0.56** / 0.54 | 0.77 / 0.81 | 0.64 | 141 | 126 / 126 |
| γ3 zero-sum | 1 layer | 1,030 | 0.80 / 0.70 | 0.86 / 0.88 | **0.77** / 0.73 | 0.83 / 0.83 | 0.67 | 89 | 48 |
| γ3 zero-sum | 2 layers | 3,410 | 0.68 / 0.56 | 0.69 / 0.64 | **0.63** / 0.60 | 0.79 / 0.77 | 0.69 | 403 | 266 / 238 |
| γ3 zero-sum | 2 layers, per-layer penalty, lr 3e-4 | 1,850 | 0.60 / 0.54 | 0.60 / 0.63 | **0.56** / 0.55 | 0.80 / 0.76 | 0.63 | 145 | 93 / 91 |

| model | version | end of training: task loss / activity penalty | final model: mean (y/2θ)² L1 / L2 | hidden spikes t≤50, final (L1 / L2) | non-strict train images / evaluation | flipping / never strict | gradient norm (end) |
|---|---|---|---|---|---|---|---|
| γ2 zero-sum | 1 layer | 3.1e-04 / 8.4e-05 | 8.48 | 98 | 22.6 | 194 / 0 | 0.006 |
| γ2 zero-sum | 2 layers | 2.5e-03 / 3.2e-03 | 579.42 / 61.61 | 303 / 248 | 148.8 | 344 / 28 | 0.255 |
| γ2 zero-sum | 2 layers, per-layer penalty, lr 3e-4 | 2.4e-03 / 6.5e-04 | 46.50 / 19.10 | 161 / 170 | 193.1 | 393 / 33 | 0.411 |
| γ3 zero-sum | 1 layer | 7.9e-04 / 1.0e-04 | 9.98 | 105 | 58.0 | 241 / 3 | 0.015 |
| γ3 zero-sum | 2 layers | 2.8e-03 / 7.4e-03 | 1425.35 / 62.00 | 340 / 243 | 176.7 | 389 / 35 | 0.709 |
| γ3 zero-sum | 2 layers, per-layer penalty, lr 3e-4 | 2.8e-03 / 1.0e-03 | 76.23 / 28.55 | 212 / 187 | 187.2 | 385 / 27 | 0.307 |

Chosen = checkpoint with the highest validation strict (100 images/class); final = epoch 10,000. Held-out = 2,500 test images. Activity penalty: "1 layer" and "2 layers" = λ · mean over all hidden neurons (λ/2 per layer with two layers); per-layer penalty = λ · (layer-1 mean + layer-2 mean). λ = 1e-5; gradient clipped at norm 1.0 in all runs (norm shown before clipping). End of training = mean of the last 25 evaluations; stability over the last 200 evaluations (epochs 8,010–10,000).

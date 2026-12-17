| encoder | chosen epoch | held-out strict: chosen / final | held-out first-spike acc: chosen / final | jitter d=4 first-spike acc | encoder spikes/img: chosen / final | share of encoder spikes at t ≥ 27: chosen / final | hidden spikes/img (t ≤ 50): chosen / final |
|---|---|---|---|---|---|---|---|
| γ2 fixed | 4,630 | **0.81** / 0.81 | 0.84 / 0.85 | 0.62 | 48 / 48 | 0% / 0% | 70 / 81 |
| γ2 learned | 6,110 | **0.71** / 0.74 | 0.80 / 0.80 | 0.54 | 150 / 155 | 10% / 11% | 115 / 113 |
| γ2 learned zero-sum | 4,640 | **0.80** / 0.80 | 0.85 / 0.84 | 0.65 | 143 / 156 | 18% / 17% | 98 / 98 |
| γ3 fixed | 7,140 | **0.80** / 0.80 | 0.83 / 0.84 | 0.66 | 77 / 77 | 0% / 0% | 46 / 44 |
| γ3 learned | 3,630 | **0.80** / 0.74 | 0.85 / 0.82 | 0.70 | 213 / 405 | 17% / 9% | 94 / 122 |
| γ3 learned zero-sum | 1,030 | **0.77** / 0.73 | 0.83 / 0.83 | 0.67 | 89 / 260 | 27% / 25% | 48 / 105 |

100 training images/class, cue, cosine lr 1e-3 → 1e-5, validation 100/class, seed 7; held-out = 2,500 test images. Chosen = checkpoint with the highest validation strict; final = epoch 10,000. Spikes are held-out means per image over t = 0..100 (encoder) and t = 0..50 (hidden). Zero-sum = ON/OFF filter weights held at sum 0 (SUS at its starting sum 0.24) after every update.

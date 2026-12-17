| cue | encoder | strict: d=0 → d=4 (kept) | first-spike acc: d=0 → d=4 (kept) | no output event: d=0 → d=4 | input events/img: d=0 → d=4 | hidden spikes/img (t≤50): d=0 → d=4 |
|---|---|---|---|---|---|---|
| cue | binary | 0.74 → 0.49 (67%) | 0.82 → 0.63 (77%) | 6% → 21% | 106 → 87 | 50 → 39 |
| cue | LIF | 0.75 → 0.49 (65%) | 0.80 → 0.59 (74%) | 8% → 18% | 56 → 51 | 78 → 73 |
| cue | γ2 fixed | 0.81 → 0.56 (69%) | 0.84 → 0.62 (73%) | 8% → 23% | 48 → 48 | 70 → 71 |
| cue | γ3 fixed | 0.80 → 0.62 (77%) | 0.83 → 0.66 (79%) | 6% → 16% | 77 → 76 | 46 → 45 |
| cue | γ2 learned | 0.71 → 0.47 (66%) | 0.80 → 0.54 (68%) | 9% → 19% | 138 → 117 | 115 → 105 |
| cue | γ3 learned | 0.80 → 0.65 (82%) | 0.85 → 0.70 (82%) | 6% → 15% | 184 → 165 | 94 → 88 |
| cue | γ2 zero-sum | 0.80 → 0.59 (74%) | 0.85 → 0.65 (77%) | 7% → 22% | 122 → 107 | 98 → 93 |
| cue | γ3 zero-sum | 0.77 → 0.61 (79%) | 0.83 → 0.67 (80%) | 8% → 18% | 69 → 68 | 48 → 47 |
| no cue | binary | 0.38 → 0.14 (36%) | 0.80 → 0.64 (80%) | 9% → 12% | 106 → 87 | 130 → 119 |
| no cue | LIF | 0.38 → 0.12 (31%) | 0.78 → 0.49 (63%) | 11% → 30% | 56 → 51 | 134 → 129 |
| no cue | γ2 fixed | 0.27 → 0.06 (23%) | 0.71 → 0.48 (67%) | 14% → 30% | 48 → 48 | 181 → 196 |
| no cue | γ3 fixed | 0.31 → 0.07 (24%) | 0.79 → 0.54 (68%) | 8% → 21% | 77 → 76 | 143 → 149 |
| no cue | γ2 learned | 0.42 → 0.08 (20%) | 0.81 → 0.64 (78%) | 7% → 21% | 238 → 191 | 200 → 190 |
| no cue | γ3 learned | 0.40 → 0.14 (35%) | 0.81 → 0.65 (80%) | 9% → 14% | 311 → 253 | 183 → 172 |

One hidden layer (12), 100 training images/class, seed 7, cosine lr 1e-3 → 1e-5, checkpoint chosen on validation strict. Held-out 2,500 test images; each input event moved by U{−d..d} steps, 5 repeats per d (sd ≤ 0.012), events counted to t = 50. Shifted events: binary = pixels, LIF = LIF spikes, γ = encoder spikes (pulse sizes kept); the cue is never shifted. No zero-sum runs without the cue.

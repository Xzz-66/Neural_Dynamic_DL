| cue | encoder | strict: d=0 → d=4 (kept) | first-spike acc: d=0 → d=4 (kept) | no output event: d=0 → d=4 | input events/img: d=0 → d=4 | hidden spikes/img (t≤50): d=0 → d=4 |
|---|---|---|---|---|---|---|
| cue | binary | 0.74 → 0.45 (61%) | 0.82 → 0.62 (76%) | 6% → 19% | 106 → 104 | 50 → 46 |
| cue | LIF | 0.75 → 0.45 (61%) | 0.80 → 0.56 (69%) | 8% → 19% | 56 → 55 | 78 → 77 |
| cue | γ2 fixed | 0.81 → 0.54 (67%) | 0.84 → 0.59 (70%) | 8% → 25% | 48 → 45 | 70 → 69 |
| cue | γ3 fixed | 0.80 → 0.59 (73%) | 0.83 → 0.63 (76%) | 6% → 20% | 77 → 73 | 46 → 44 |
| cue | γ2 learned | 0.71 → 0.48 (67%) | 0.80 → 0.56 (71%) | 9% → 15% | 138 → 136 | 115 → 115 |
| cue | γ3 learned | 0.80 → 0.63 (79%) | 0.85 → 0.68 (80%) | 6% → 13% | 184 → 180 | 94 → 93 |
| cue | γ2 zero-sum | 0.80 → 0.57 (72%) | 0.85 → 0.63 (74%) | 7% → 20% | 122 → 121 | 98 → 99 |
| cue | γ3 zero-sum | 0.77 → 0.57 (73%) | 0.83 → 0.63 (76%) | 8% → 20% | 69 → 67 | 48 → 47 |
| no cue | binary | 0.38 → 0.11 (29%) | 0.80 → 0.60 (75%) | 9% → 14% | 106 → 104 | 130 → 132 |
| no cue | LIF | 0.38 → 0.11 (28%) | 0.78 → 0.49 (63%) | 11% → 29% | 56 → 55 | 134 → 136 |
| no cue | γ2 fixed | 0.27 → 0.08 (29%) | 0.71 → 0.47 (66%) | 14% → 30% | 48 → 45 | 181 → 192 |
| no cue | γ3 fixed | 0.31 → 0.08 (28%) | 0.79 → 0.52 (65%) | 8% → 22% | 77 → 73 | 143 → 147 |
| no cue | γ2 learned | 0.42 → 0.13 (29%) | 0.81 → 0.60 (74%) | 7% → 15% | 238 → 232 | 200 → 203 |
| no cue | γ3 learned | 0.40 → 0.14 (34%) | 0.81 → 0.61 (75%) | 9% → 16% | 311 → 305 | 183 → 184 |

Strict accuracy at every d, with the cue:

| encoder | d = 0 | d = 1 | d = 2 | d = 3 | d = 4 |
|---|---|---|---|---|---|
| binary | 0.737 | 0.704 | 0.636 | 0.548 | 0.452 |
| LIF | 0.746 | 0.706 | 0.632 | 0.542 | 0.453 |
| γ2 fixed | 0.807 | 0.771 | 0.701 | 0.613 | 0.538 |
| γ3 fixed | 0.802 | 0.780 | 0.730 | 0.666 | 0.588 |
| γ2 learned | 0.714 | 0.680 | 0.608 | 0.532 | 0.475 |
| γ3 learned | 0.796 | 0.794 | 0.754 | 0.693 | 0.626 |
| γ2 zero-sum | 0.797 | 0.784 | 0.731 | 0.656 | 0.573 |
| γ3 zero-sum | 0.772 | 0.745 | 0.688 | 0.626 | 0.565 |

One hidden layer (12), 100 training images/class, seed 7, cosine lr 1e-3 → 1e-5, checkpoint chosen on validation strict. Held-out 2,500 test images. Stroke jitter of the binarised image, before every encoder: each vertical run of ink in a column moves as one piece by U{−d..d} rows, keeping its length; 5 repeats per d (sd ≤ 0.013), events counted to t = 50. Each encoder then processes the jittered image (binary: as is; LIF: LIF spikes; γ: the model's encoder); the cue is never shifted. Input events: binary = ink pixels, LIF = LIF spikes, γ = encoder spikes in rows 0–27. No zero-sum runs without the cue.

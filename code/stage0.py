"""Stage 0 checks for the input-encoding study (no training, ~30 s). usage: python stage0.py

Encoders on row-sequential MNIST, digits 0-4, time axis t = 0..28 (row r -> t = r, plus t = 28).
"""
import gzip, os, sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoding_stats import binarize, lif_spikes, lost_segments

D = os.environ.get("MNIST_RAW", str(Path(__file__).resolve().parent.parent / "data" / "MNIST" / "raw")) + "/"
OUT = Path(__file__).resolve().parent.parent / "results" / "encoding_study"
T = 29  # t = 0..28


def load(prefix):
    with gzip.open(D + f"{prefix}-images-idx3-ubyte.gz") as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(D + f"{prefix}-labels-idx1-ubyte.gz") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    return X, y


def pick(X, y, n, digits=(0, 1, 2, 3, 4), seed=7):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.where(y == d)[0], n, replace=False) for d in digits])
    return X[idx], y[idx]


# ---------------- encoders, all returning (N, T=29, channels) ----------------
def enc_binary(b):
    return np.concatenate([b, np.zeros((len(b), 1, 28), np.uint8)], 1)


def enc_lif(b):
    return np.concatenate([lif_spikes(b), np.zeros((len(b), 1, 28), np.uint8)], 1)


def enc_onoff(b):
    pad = np.concatenate([np.zeros((len(b), 1, 28), np.int8), b.astype(np.int8),
                          np.zeros((len(b), 1, 28), np.int8)], 1)
    d = np.diff(pad, axis=1)                     # (N, 29, 28)
    return np.concatenate([(d == 1), (d == -1)], 2).astype(np.uint8)


def enc_onoff_sus(b):
    return np.concatenate([enc_onoff(b), enc_binary(b)], 2)


ENC = {"binary": enc_binary, "LIF": enc_lif, "ON/OFF": enc_onoff, "ON/OFF+sus": enc_onoff_sus}


# ---------------- jitter ----------------
def jitter(ev, d, rng, onoff_pairs=False):
    """Shift every event by U{-d..d}, clip to [0, T-1], merge collisions.
    onoff_pairs: channels 0..27 are ON, 28..55 OFF (in segment order); an OFF that lands at
    or before its own ON is moved to ON+1."""
    N, TT, C = ev.shape
    out = np.zeros_like(ev)
    for n in range(N):
        for c in range(C if not onoff_pairs else 28):
            if not onoff_pairs:
                ts = np.where(ev[n, :, c])[0]
                ts = np.clip(ts + rng.integers(-d, d + 1, len(ts)), 0, TT - 1)
                out[n, ts, c] = 1
            else:
                on = np.where(ev[n, :, c])[0]; off = np.where(ev[n, :, 28 + c])[0]
                on_j = np.clip(on + rng.integers(-d, d + 1, len(on)), 0, TT - 1)
                off_j = np.clip(off + rng.integers(-d, d + 1, len(off)), 0, TT - 1)
                off_j = np.where(off_j <= on_j, np.minimum(on_j + 1, TT - 1), off_j)
                out[n, on_j, c] = 1; out[n, off_j, 28 + c] = 1
        if onoff_pairs and C > 56:   # sustained channels jittered as binary pixels
            for c in range(56, C):
                ts = np.where(ev[n, :, c])[0]
                ts = np.clip(ts + rng.integers(-d, d + 1, len(ts)), 0, TT - 1)
                out[n, ts, c] = 1
    return out


# ---------------- fixed SpikingGamma ON/OFF encoder, vectorised over columns ----------------
K, F = 8, 0.7
alpha = np.linspace(0.1, 0.9, K) ** F


def gamma_encoder(b, W, th0=0.05):
    """b: (N, 28, 28) binary; runs t = 0..28. Returns spikes (N, 29, 28)."""
    x = enc_binary(b).astype(float)              # (N, 29, 28)
    N = len(b)
    B = np.zeros((N, 28, K)); own = np.zeros((N, 28, K)); yhat = np.zeros((N, 28))
    S = np.zeros((N, T, 28), np.uint8)
    for t in range(T):
        p = B.copy()
        B[..., 0] = alpha[0] * p[..., 0] + x[:, t]
        B[..., 1:] = alpha[1:] * p[..., 1:] + (1 - alpha[1:]) * p[..., :-1]
        y = np.maximum(0, B @ W)
        th = th0 + th0 * yhat
        s = (y - yhat) > th
        q = own.copy()
        own[..., 0] = alpha[0] * q[..., 0] + 2 * th * s
        own[..., 1:] = alpha[1:] * q[..., 1:] + (1 - alpha[1:]) * q[..., :-1]
        yhat = own.sum(-1)
        S[:, t] = s
    return S


def main():
    Xtr, ytr = load("train"); Xte, yte = load("t10k")
    sets = {}
    for n in (1, 10):
        sets[f"train n={n}/class"] = pick(Xtr, ytr, n)
    m = ytr < 5
    sets["all train 0-4"] = (Xtr[m], ytr[m])
    sets["held-out 2,500"] = pick(Xte, yte, 500)
    R = {}

    # 1. events per image
    print("== 1. Input events per image (mean ± sd) ==")
    hdr = f"{'set':18s}" + "".join(f"{k:>16s}" for k in ENC) + f"{'segments':>12s}{'LIF lost seg':>14s}"
    print(hdr)
    for name, (X, y) in sets.items():
        b = binarize(X)
        row = f"{name:18s}"
        R[name] = {}
        for k, f in ENC.items():
            e = f(b).sum((1, 2))
            row += f"{e.mean():9.1f} ± {e.std():4.1f}"
            R[name][k] = float(e.mean())
        seg = enc_onoff(b)[:, :, :28].sum((1, 2))
        lost = lost_segments(b, lif_spikes(b))
        row += f"{seg.mean():12.1f}{100 * lost:13.1f}%"
        R[name]["segments"] = float(seg.mean()); R[name]["LIF_lost"] = float(lost)
        print(row)

    # per digit, training n=10
    X, y = sets["train n=10/class"]; b = binarize(X)
    print("\nPer digit (train n=10/class):")
    for d in range(5):
        bd = b[y == d]
        print(f"  digit {d}: " + "  ".join(f"{k} {f(bd).sum((1, 2)).mean():6.1f}" for k, f in ENC.items()))

    # 2. lossless check
    print("\n== 2. ON/OFF reconstruction (all train 0-4) ==")
    X, y = sets["all train 0-4"]; b = binarize(X)
    oo = enc_onoff(b).astype(int)
    rec = np.cumsum(oo[:, :, :28] - oo[:, :, 28:], axis=1)[:, :28]
    ok = (rec == b).all((1, 2))
    print(f"  exact reconstruction: {ok.sum()}/{len(ok)} images")
    R["reconstruction_exact"] = f"{ok.sum()}/{len(ok)}"
    ink_last = b[:, 27].any(1).mean()
    print(f"  images with ink in row 27 (need t=28 for OFF): {100 * ink_last:.2f}%")

    # 3. jitter
    print("\n== 3. Jitter: events kept after merging (held-out 2,500, 1 seed) ==")
    X, y = sets["held-out 2,500"]; b = binarize(X)
    rng = np.random.default_rng(0)
    print(f"{'d':>3s}" + "".join(f"{k:>14s}" for k in ENC) + f"{'OFF fixes':>12s}")
    R["jitter_events"] = {}
    for d in range(5):
        row = f"{d:3d}"; R["jitter_events"][d] = {}
        for k, f in ENC.items():
            ev = f(b)
            j = jitter(ev, d, rng, onoff_pairs=k.startswith("ON/OFF"))
            frac = j.sum() / ev.sum()
            row += f"{100 * frac:13.1f}%"
            R["jitter_events"][d][k] = float(frac)
        # count OFF-before-ON fixes
        print(row)
    # sanity: ON always precedes its OFF after jitter (per channel order)
    j = jitter(enc_onoff(b[:200]), 4, rng, onoff_pairs=True)
    bad = 0
    for n in range(200):
        for c in range(28):
            on = np.where(j[n, :, c])[0]; off = np.where(j[n, :, 28 + c])[0]
            if len(on) and len(off) and off.min() <= on.min():
                bad += 1
    print(f"  channels whose first OFF is at/before first ON after d=4 jitter: {bad}/{200 * 28}")

    # 4. fixed SpikingGamma ON/OFF encoder vs ideal events
    print("\n== 4. Fixed SpikingGamma encoder (K=8, F=0.7, th0=0.05) vs ideal ON/OFF events ==")
    X, y = sets["held-out 2,500"]; b = binarize(X)
    ideal = enc_onoff(b)
    R["gamma"] = {}
    for a in (0.25, 0.26, 0.27, 0.28):
        Won = np.zeros(K); Won[0], Won[1] = a, -a
        son = gamma_encoder(b, Won); soff = gamma_encoder(b, -Won)
        res = {}
        for nm, s, ide in (("ON", son, ideal[:, :, :28]), ("OFF", soff, ideal[:, :, 28:])):
            col_exact = (s == ide).all(1).mean()
            img_exact = (s == ide).all((1, 2)).mean()
            miss = ((ide == 1) & (s == 0)).sum() / ide.sum()
            extra = ((ide == 0) & (s == 1)).sum() / ide.sum()
            res[nm] = (col_exact, img_exact, miss, extra)
        R["gamma"][a] = {k: [float(v) for v in vv] for k, vv in res.items()}
        print(f"  a={a:.2f}  " + "   ".join(
            f"{nm}: columns exact {100*c:5.1f}%, images exact {100*i:5.1f}%, missed {100*m:4.1f}%, extra {100*e:4.1f}%"
            for nm, (c, i, m, e) in res.items()))

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(R, open(OUT / "stage0_results.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()

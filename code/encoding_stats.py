"""Input-event statistics for the three row-sequential MNIST encodings.

Usage (images: uint8 or float array of shape (N, 28, 28), rows = time steps):
    stats = encoding_stats(images, beta=0.9, theta=1.5)
"""
import numpy as np


def binarize(images, thresh=0.5):
    x = images.astype(np.float32)
    if x.max() > 1:
        x /= 255.0
    return (x > thresh).astype(np.uint8)          # (N, T=28 rows, C=28 columns)


def on_off_events(b):
    """ON at the first ink row of a segment, OFF at the first background row after it.
    Returns arrays of shape (N, T+1, C): one extra step so a segment ending at row 27 gets OFF at t=28."""
    N, T, C = b.shape
    pad = np.concatenate([np.zeros((N, 1, C), np.int8), b.astype(np.int8),
                          np.zeros((N, 1, C), np.int8)], axis=1)
    d = np.diff(pad, axis=1)                      # (N, T+1, C)
    return (d == 1).astype(np.uint8), (d == -1).astype(np.uint8)


def lif_spikes(b, beta=0.9, theta=1.5, reset="subtract"):
    """Fixed LIF encoder per column: u[t] = beta*u[t-1] + x[t]; spike if u >= theta."""
    N, T, C = b.shape
    u = np.zeros((N, C), np.float32)
    s = np.zeros((N, T, C), np.uint8)
    for t in range(T):
        u = beta * u + b[:, t, :]
        fire = u >= theta
        s[:, t, :] = fire
        u = np.where(fire, u - theta if reset == "subtract" else 0.0, u)
    return s


def segments(b):
    on, _ = on_off_events(b)
    return on.sum(axis=(1, 2))                    # ink segments per image


def lost_segments(b, s):
    """Fraction of ink segments during which the LIF channel never spikes."""
    lost = total = 0
    for img, spk in zip(b, s):
        for c in range(img.shape[1]):
            col, sc = img[:, c], spk[:, c]
            t = 0
            while t < len(col):
                if col[t]:
                    start = t
                    while t < len(col) and col[t]:
                        t += 1
                    total += 1
                    lost += sc[start:t].sum() == 0   # spikes during the segment only
                else:
                    t += 1
    return lost / max(total, 1)


def encoding_stats(images, beta=0.9, theta=1.5, thresh=0.5):
    b = binarize(images, thresh)
    on, off = on_off_events(b)
    s = lif_spikes(b, beta, theta)
    return {
        "binary_events_mean": b.sum(axis=(1, 2)).mean(),
        "onoff_events_mean": (on.sum(axis=(1, 2)) + off.sum(axis=(1, 2))).mean(),
        "lif_spikes_mean": s.sum(axis=(1, 2)).mean(),
        "segments_mean": segments(b).mean(),
        "lif_lost_segment_fraction": lost_segments(b, s),
        "min_rows_to_fire": int(np.argmax(np.cumsum(beta ** np.arange(28)) >= theta) + 1)
        if (beta ** np.arange(28)).sum() >= theta else None,
    }

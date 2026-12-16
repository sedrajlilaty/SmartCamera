import numpy as np


def evaluate_thresholds(genuine, impostor, thresholds):
    """Evaluate held-out similarity scores; never read enrollment files."""
    g, i, t = (np.asarray(x, dtype=float) for x in (genuine, impostor, thresholds))
    if any(x.ndim != 1 or not x.size or not np.isfinite(x).all() for x in (g, i, t)):
        raise ValueError("Expected nonempty finite one-dimensional arrays")
    if any(np.any(np.abs(x) > 1) for x in (g, i, t)):
        raise ValueError("Cosine scores must be within [-1, 1]")
    return [{"threshold": float(k), "far": float(np.mean(i >= k)), "frr": float(np.mean(g < k)), "tar": float(np.mean(g >= k))} for k in t]


def approximate_eer(rows):
    row = min(rows, key=lambda r: abs(r["far"] - r["frr"]))
    return row["threshold"], (row["far"] + row["frr"]) / 2


def evaluate_identity_grid(genuine_best, genuine_margin, impostor_best, impostor_margin, thresholds, margins):
    """Genuine trials must have the correct identity ranked first; wrong winners use a negative margin."""
    g, gm, i, im, ts, ms = (np.asarray(x, dtype=float) for x in (genuine_best, genuine_margin, impostor_best, impostor_margin, thresholds, margins))
    if any(x.ndim != 1 or not x.size or not np.isfinite(x).all() for x in (g, gm, i, im, ts, ms)):
        raise ValueError("Expected finite nonempty vectors")
    if g.shape != gm.shape or i.shape != im.shape or any(np.any(np.abs(x) > 1) for x in (g, i)) or any(np.any(np.abs(x) > 2) for x in (gm, im)) or any(np.any((x < 0) | (x > 1)) for x in (ts, ms)):
        raise ValueError("Invalid score or grid dimensions")
    return [{"threshold": float(t), "margin": float(m),
             "far": float(np.mean((i >= t) & (im >= m) & (im > 0))),
             "frr": float(np.mean(~((g >= t) & (gm >= m) & (gm > 0))))}
            for t in ts for m in ms]

"""From the logits to the drawn token. Same order as Ollama:
repetition penalty -> top-k -> temperature and softmax -> top-p -> min-p -> draw.
"""
from __future__ import annotations

import numpy as np


def apply_filters(logit, c, recent=()):
    """Returns the final probabilities (zero = discarded token)."""
    x = np.array(logit, np.float64)
    r = c.get("rep", 1) or 1
    if r != 1 and len(recent):
        i = np.unique(np.asarray(recent, int))
        x[i] = np.where(x[i] > 0, x[i] / r, x[i] * r)
    order = np.argsort(-x, kind="stable")
    t = c.get("temp", 1)
    p = np.zeros_like(x)
    if t <= 0:  # temperature 0: always the most likely
        p[order[0]] = 1
        return p
    k = int(c.get("top_k", 0))
    chosen = order[:k] if 0 < k < len(x) else order
    s = x[chosen] / t
    s = np.exp(s - s[0])
    s /= s.sum()
    top_p = c.get("top_p", 1)
    if top_p < 1:  # keep the top ones until their sum reaches top_p
        n = int(np.searchsorted(np.cumsum(s), top_p)) + 1
        chosen, s = chosen[:n], s[:n]
    keep = s >= c.get("min_p", 0) * s[0]
    chosen, s = chosen[keep], s[keep]
    p[chosen] = s / s.sum()
    return p


def draw(p, rng) -> int:
    nonzero = np.flatnonzero(p)
    return int(rng.choice(nonzero, p=p[nonzero] / p[nonzero].sum()))

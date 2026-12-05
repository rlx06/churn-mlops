"""Is model B really better than model A, or was it luck? A paired bootstrap answers.

A gap of 0.01 ROC AUC on 600 customers can easily be luck. The bootstrap re-draws the
customers many times (with replacement) and recomputes the difference each time. The SAME
customers are used for both models ("paired"), so only the models differ. If the 95 %
interval of the difference contains 0, the data cannot tell the two models apart.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import roc_auc_score


def paired_bootstrap(
    y: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float] = roc_auc_score,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Difference metric(B) - metric(A), its 95 % interval and P(B better).

    Positive differences mean B is better.
    """
    # np.asarray: index by position (a pandas Series would index by label).
    y, proba_a, proba_b = np.asarray(y), np.asarray(proba_a), np.asarray(proba_b)
    rng = np.random.default_rng(seed)  # seeded: the same decision on every run
    n = len(y)
    diffs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)  # n customers drawn with replacement, same for A and B
        if y[idx].min() == y[idx].max():
            continue  # only one class in this draw: ROC AUC is undefined
        diffs.append(metric(y[idx], proba_b[idx]) - metric(y[idx], proba_a[idx]))
    diffs = np.array(diffs)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "difference": round(float(metric(y, proba_b) - metric(y, proba_a)), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "prob_b_better": round(float((diffs > 0).mean()), 3),
    }

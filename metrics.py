"""Score a three-class classifier and test a class 2 decision rule."""
import numpy as np
from sklearn.metrics import log_loss

GRID = np.arange(5, 51) / 100


def validate(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or not len(y) or not np.isin(y, [0, 1, 2]).all():
        raise ValueError("Expected a nonempty vector of labels in {0, 1, 2}")
    if p.shape != (len(y), 3) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected one row of three valid probabilities per label")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("Probabilities must sum to one")
    return y.astype(int), p / p.sum(axis=1, keepdims=True)


def decide(p, cutoff=None):
    """Give class 2 priority above or at the boundary, else retain plain argmax."""
    pred = p.argmax(axis=1)
    if cutoff is not None:
        if not 0 <= cutoff <= 1:
            raise ValueError("Cutoff outside [0, 1]")
        pred[p[:, 2] >= cutoff] = 2
    return pred


def matrix(y, pred):
    # Rows are true classes and columns are predicted classes.
    return np.bincount(3 * y + pred, minlength=9).reshape(3, 3)


def scores(cm):
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    hits = int(cm[2, 2])
    missed, false = int(support[2] - hits), int(predicted[2] - hits)
    # Set zero-denominator scores to zero and keep all three classes in macro F1.
    f1 = 2 * np.diag(cm) / np.maximum(support + predicted, 1)
    return dict(accuracy=float(np.trace(cm) / cm.sum()), macro_f1=float(f1.mean()),
                precision_2=float(hits / max(predicted[2], 1)),
                recall_2=float(hits / max(support[2], 1)),
                hits=hits, missed=missed, false_alarms=false, cost=5 * missed + false)


def evaluate(y, p, pred=None):
    y, p = validate(y, p)
    if pred is None:
        pred = decide(p)
    pred = np.asarray(pred)
    if pred.shape != y.shape or not np.isin(pred, [0, 1, 2]).all():
        raise ValueError("Invalid prediction vector")
    return {**scores(matrix(y, pred.astype(int))), "log_loss": float(log_loss(y, p, labels=[0, 1, 2]))}


def select_cutoff(y, p):
    """Compare argmax and 46 overrides on inner out-of-fold predictions only."""
    y, p = validate(y, p)
    rows = [{"cutoff": t, **scores(matrix(y, decide(p, t)))} for t in [None, *GRID]]
    # Prefer the simpler rule on an exact tie. Otherwise choose a tested middle cutoff.
    rank = lambda r: (r["macro_f1"], r["recall_2"])
    best = max(map(rank, rows))
    tied = [r for r in rows if rank(r) == best]
    winner = tied[0] if tied[0]["cutoff"] is None else tied[(len(tied) - 1) // 2]
    return winner["cutoff"], rows


def paired_intervals(y, plain, tuned, seed=42, draws=2000):
    """Conditional paired bootstrap. Keep the observed number of each class fixed."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == k) for k in range(3)]
    if not all(map(len, groups)):
        raise ValueError("Each class needs at least one observation")
    names = ["macro_f1", "recall_2", "precision_2", "cost"]
    def differences(index):
        a, b = [scores(matrix(y[index], pred[index])) for pred in (plain, tuned)]
        return [b[k] - a[k] for k in names]
    observed = differences(np.arange(len(y)))
    estimates = []
    for _ in range(draws):
        index = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        estimates.append(differences(index))
    lo, hi = np.percentile(estimates, [2.5, 97.5], axis=0)
    return [{"metric": k, "change": v, "low": l, "high": h}
            for k, v, l, h in zip(names, observed, lo, hi)]

"""Offline evaluation metrics for the classifier and the decision policy."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

from .config import LABELS
from .policy import Policy, decide


def per_label_metrics(Y: np.ndarray, S: np.ndarray, threshold: float = 0.5) -> dict:
    out = {}
    for j, label in enumerate(LABELS):
        y, s = Y[:, j], S[:, j]
        pred = (s >= threshold).astype(int)
        out[label] = {
            "support": int(y.sum()),
            "average_precision": round(float(average_precision_score(y, s)), 4) if y.sum() else None,
            "f1@0.5": round(float(f1_score(y, pred, zero_division=0)), 4),
        }
    return out


def macro_f1(Y: np.ndarray, S: np.ndarray, threshold: float = 0.5) -> float:
    return round(float(f1_score(Y, (S >= threshold).astype(int), average="macro", zero_division=0)), 4)


def pr_curves(Y: np.ndarray, S: np.ndarray) -> dict:
    curves = {}
    for j, label in enumerate(LABELS):
        p, r, _ = precision_recall_curve(Y[:, j], S[:, j])
        curves[label] = (p, r)
    return curves


def decision_metrics(Y: np.ndarray, S: np.ndarray, policy: Policy) -> dict:
    """Operational metrics for the three-way policy on a labeled set."""
    decisions = [decide({l: float(S[i, j]) for j, l in enumerate(LABELS)}, policy).decision
                 for i in range(len(S))]
    decisions = np.array(decisions)
    violating = Y.sum(axis=1) > 0
    n = len(decisions)
    removed = decisions == "auto_remove"
    approved = decisions == "auto_approve"
    review = decisions == "human_review"
    return {
        "n": int(n),
        "auto_approve_pct": round(100 * float(approved.mean()), 2),
        "human_review_pct": round(100 * float(review.mean()), 2),
        "auto_remove_pct": round(100 * float(removed.mean()), 2),
        "auto_handled_pct": round(100 * float((approved | removed).mean()), 2),
        # share of auto-removed posts that were actually fine
        "false_removal_rate_pct": round(100 * float((removed & ~violating).sum() / max(removed.sum(), 1)), 2),
        # share of auto-approved posts that actually violated policy
        "missed_violation_rate_pct": round(100 * float((approved & violating).sum() / max(approved.sum(), 1)), 2),
        # share of all violating posts that got caught (review or remove)
        "violation_catch_rate_pct": round(100 * float(((removed | review) & violating).sum() / max(violating.sum(), 1)), 2),
        "decisions": decisions.tolist(),
    }


def recall_on_subset(Y: np.ndarray, S: np.ndarray, mask: np.ndarray, threshold: float = 0.5) -> float:
    """Micro recall over all positive labels in the masked rows."""
    Ym, Sm = Y[mask], S[mask]
    pos = Ym == 1
    if pos.sum() == 0:
        return float("nan")
    return round(float(((Sm >= threshold) & pos).sum() / pos.sum()), 4)

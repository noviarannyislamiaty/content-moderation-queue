"""Threshold tuning per label and the three-way moderation decision."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .config import AUTO_REMOVE_ALLOWED, LABELS, SEVERITY, PolicyTargets


@dataclass
class LabelThresholds:
    review: float
    remove: float  # math.inf means "never auto-remove"


@dataclass
class Policy:
    thresholds: dict[str, LabelThresholds]
    targets: PolicyTargets = field(default_factory=PolicyTargets)

    def to_dict(self) -> dict:
        return {
            l: {"review": round(t.review, 4),
                "remove": None if math.isinf(t.remove) else round(t.remove, 4)}
            for l, t in self.thresholds.items()
        }


def remove_threshold(y: np.ndarray, s: np.ndarray, target_precision: float,
                     min_support: int = 5) -> float:
    """Smallest score threshold t whose precision (share of true positives among
    posts with score >= t) is at least ``target_precision``, counting only
    thresholds that select at least ``min_support`` posts. Returns inf if none."""
    order = np.argsort(-s)
    s_sorted, y_sorted = s[order], y[order]
    tp = np.cumsum(y_sorted)
    k = np.arange(1, len(s) + 1)
    precision = tp / k
    best = math.inf
    for i in range(len(s)):
        if i + 1 < len(s) and s_sorted[i + 1] == s_sorted[i]:
            continue  # only evaluate at distinct thresholds (ties stay together)
        if k[i] >= min_support and precision[i] >= target_precision:
            best = float(s_sorted[i])
    return best


def review_threshold(y: np.ndarray, s: np.ndarray, target_recall: float) -> float:
    """Largest threshold whose recall is >= target_recall."""
    pos = np.sort(s[y == 1])[::-1]
    if len(pos) == 0:
        return 0.5
    k = max(1, math.ceil(target_recall * len(pos)))
    return float(pos[k - 1])


def tune_policy(Y: np.ndarray, S: np.ndarray, targets: PolicyTargets | None = None) -> Policy:
    targets = targets or PolicyTargets()
    out: dict[str, LabelThresholds] = {}
    for j, label in enumerate(LABELS):
        y, s = Y[:, j], S[:, j]
        rem = math.inf
        if AUTO_REMOVE_ALLOWED[label]:
            rem = remove_threshold(y, s, targets.precision_for(label), targets.min_support)
        rev = min(max(review_threshold(y, s, targets.review_recall), targets.review_floor), rem)
        out[label] = LabelThresholds(review=rev, remove=rem)
    return Policy(out, targets)


@dataclass
class Decision:
    decision: str
    flagged_labels: list[str]
    remove_labels: list[str]
    priority: float


def decide(scores: dict[str, float], policy: Policy) -> Decision:
    flagged = [l for l in LABELS if scores[l] >= policy.thresholds[l].review]
    remove = [l for l in LABELS if scores[l] >= policy.thresholds[l].remove]
    if remove:
        decision = "auto_remove"
    elif flagged:
        decision = "human_review"
    else:
        decision = "auto_approve"
    priority = max((SEVERITY[l] * scores[l] for l in flagged), default=0.0)
    return Decision(decision, flagged, remove, round(float(priority), 4))

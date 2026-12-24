"""Policy configuration: labels, severities and tuning targets.

Everything here is for a fictional community marketplace forum ("Tradeloft").
"""
from __future__ import annotations

from dataclasses import dataclass, field

LABELS: list[str] = [
    "spam",
    "scam",
    "harassment",
    "offplatform_payment",
    "self_promotion",
]

POLICY_NAMES: dict[str, str] = {
    "spam": "Spam & junk links",
    "scam": "Scams & account phishing",
    "harassment": "Harassment & personal insults",
    "offplatform_payment": "Off-platform payment requests",
    "self_promotion": "Unsolicited self-promotion",
}

# Higher severity = reviewed first in the queue.
SEVERITY: dict[str, int] = {
    "spam": 2,
    "scam": 3,
    "harassment": 3,
    "offplatform_payment": 2,
    "self_promotion": 1,
}

# Low-severity labels are never removed automatically; a human decides.
AUTO_REMOVE_ALLOWED: dict[str, bool] = {
    "spam": True,
    "scam": True,
    "harassment": True,
    "offplatform_payment": True,
    "self_promotion": False,
}


@dataclass
class PolicyTargets:
    """Targets used when tuning thresholds on the validation split."""

    remove_precision: float = 0.98  # auto-remove only when this precise
    review_recall: float = 0.90  # send to review enough to catch this share
    min_support: int = 5  # minimum predicted positives for a remove threshold
    # never route to review below this calibrated score: on a small or noisy validation
    # set the recall target can otherwise chase mislabeled positives down to ~0
    review_floor: float = 0.2
    per_label_remove_precision: dict[str, float] = field(default_factory=dict)

    def precision_for(self, label: str) -> float:
        return self.per_label_remove_precision.get(label, self.remove_precision)


DECISIONS = ("auto_approve", "human_review", "auto_remove")

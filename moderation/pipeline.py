"""End-to-end moderator: normalize -> model -> rules floor -> policy decision -> explanation."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .config import LABELS, PolicyTargets
from .data import generate_posts, split_rows
from .explain import Explainer, OfflineExplainer
from .model import MultiLabelModel, labels_matrix
from .normalize import normalize
from .policy import Policy, decide, tune_policy
from .rules import apply_rules


def apply_rule_floors(texts: list[str], S: np.ndarray) -> tuple[np.ndarray, list]:
    S = S.copy()
    all_rules = []
    for i, t in enumerate(texts):
        rr = apply_rules(normalize(t).text)
        for label, floor in rr.floors.items():
            j = LABELS.index(label)
            S[i, j] = max(S[i, j], floor)
        all_rules.append(rr)
    return S, all_rules


class Moderator:
    def __init__(self, model: MultiLabelModel, policy: Policy, use_rules: bool = True,
                 explainer: Explainer | None = None):
        self.model = model
        self.policy = policy
        self.use_rules = use_rules
        self.explainer = explainer or OfflineExplainer()

    def score(self, texts: list[str]) -> np.ndarray:
        S = self.model.predict_proba(texts)
        if self.use_rules:
            S, _ = apply_rule_floors(texts, S)
        return S

    def moderate(self, text: str, explain: bool = True) -> dict:
        norm = normalize(text)
        S = self.model.predict_proba([text])
        rules = apply_rules(norm.text)
        scores = {l: float(S[0, j]) for j, l in enumerate(LABELS)}
        if self.use_rules:
            for label, floor in rules.floors.items():
                scores[label] = max(scores[label], floor)
        d = decide(scores, self.policy)
        result = {
            "decision": d.decision,
            "flagged_labels": d.flagged_labels,
            "remove_labels": d.remove_labels,
            "priority": d.priority,
            "scores": {k: round(v, 4) for k, v in scores.items()},
            "thresholds": self.policy.to_dict(),
            "rule_hits": rules.hits,
            "normalized_text": norm.text,
            "transforms": norm.transforms,
        }
        if explain:
            result["explanation"] = self.explainer.explain(text, result)
            result["explainer_mode"] = self.explainer.mode
        return result

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "policy": self.policy, "use_rules": self.use_rules}, path)
        return path

    @classmethod
    def load(cls, path: str | Path, explainer: Explainer | None = None) -> "Moderator":
        blob = joblib.load(path)
        return cls(blob["model"], blob["policy"], blob["use_rules"], explainer)


def train_moderator(rows: list[dict] | None = None, seed: int = 7,
                    targets: PolicyTargets | None = None, use_rules: bool = True,
                    use_normalization: bool = True):
    """Train on the train split, tune thresholds on validation. Returns (moderator, splits)."""
    rows = rows if rows is not None else generate_posts(seed=seed)
    train, val, test = split_rows(rows, seed=seed)
    model = MultiLabelModel(use_normalization=use_normalization).fit(
        [r["text"] for r in train], labels_matrix(train))
    val_texts = [r["text"] for r in val]
    S_val = model.predict_proba(val_texts)
    if use_rules:
        S_val, _ = apply_rule_floors(val_texts, S_val)
    policy = tune_policy(labels_matrix(val), S_val, targets)
    return Moderator(model, policy, use_rules), (train, val, test)


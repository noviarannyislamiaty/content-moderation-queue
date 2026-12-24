import math
import re

import numpy as np

from moderation.config import AUTO_REMOVE_ALLOWED, LABELS, PolicyTargets
from moderation.data import generate_posts, obfuscate, read_csv, split_rows, write_csv
from moderation.normalize import normalize_text
from moderation.policy import (LabelThresholds, Policy, decide, remove_threshold,
                               review_threshold, tune_policy)


def test_generation_is_deterministic():
    assert generate_posts(n=50, seed=1) == generate_posts(n=50, seed=1)


def test_all_labels_present_and_safe_majority(rows):
    for lab in LABELS:
        assert sum(r[lab] for r in rows) > 20
    safe = sum(1 for r in rows if not any(r[l] for l in LABELS))
    assert safe / len(rows) > 0.4


def test_multilabel_rows_exist(rows):
    assert any(sum(r[l] for l in LABELS) >= 2 for r in rows)


def test_no_real_looking_urls(rows):
    for r in rows:
        for dom in re.findall(r"[a-z0-9-]+\.(com|net|org|io)\b", r["text"].lower()):
            raise AssertionError(f"non-.example domain in {r['text']}")


def test_csv_roundtrip(tmp_path):
    rows = generate_posts(n=30, seed=2)
    p = write_csv(rows, tmp_path / "x.csv")
    back = read_csv(p)
    assert [b["text"] for b in back] == [r["text"] for r in rows]
    assert back[0]["spam"] in (0, 1)


def test_split_sizes_and_disjoint(rows):
    tr, va, te = split_rows(rows, seed=1)
    assert len(tr) + len(va) + len(te) == len(rows)
    ids = [r["post_id"] for r in tr + va + te]
    assert len(set(ids)) == len(rows)


def test_obfuscate_then_normalize_recovers_words():
    import random
    rng = random.Random(0)
    original = "click here for free money"
    recovered = 0
    for _ in range(50):
        if "free money" in normalize_text(obfuscate(original, rng)):
            recovered += 1
    assert recovered >= 35


def test_remove_threshold_meets_precision():
    y = np.array([1] * 20 + [0] * 20)
    s = np.r_[np.linspace(0.8, 1.0, 20), np.linspace(0.0, 0.85, 20)]
    t = remove_threshold(y, s, 0.95, min_support=5)
    sel = s >= t
    assert y[sel].mean() >= 0.95 and sel.sum() >= 5


def test_remove_threshold_inf_when_unreachable():
    y = np.array([1, 0] * 10)
    s = np.linspace(0, 1, 20)
    assert math.isinf(remove_threshold(y, s, 0.99))


def test_review_threshold_meets_recall():
    y = np.array([1] * 10 + [0] * 10)
    s = np.r_[np.linspace(0.1, 1.0, 10), np.zeros(10)]
    t = review_threshold(y, s, 0.9)
    assert (s[y == 1] >= t).mean() >= 0.9


def test_tune_policy_respects_auto_remove_allowed():
    rng = np.random.default_rng(0)
    Y = rng.integers(0, 2, size=(300, len(LABELS)))
    S = np.clip(Y * 0.8 + rng.random((300, len(LABELS))) * 0.2, 0, 1)
    pol = tune_policy(Y, S, PolicyTargets())
    for lab in LABELS:
        t = pol.thresholds[lab]
        assert t.review <= t.remove
        if not AUTO_REMOVE_ALLOWED[lab]:
            assert math.isinf(t.remove)


def _policy(review=0.5, remove=0.9):
    return Policy({l: LabelThresholds(review, remove) for l in LABELS})


def test_decide_three_way():
    base = {l: 0.1 for l in LABELS}
    assert decide(base, _policy()).decision == "auto_approve"
    assert decide({**base, "spam": 0.6}, _policy()).decision == "human_review"
    d = decide({**base, "scam": 0.95}, _policy())
    assert d.decision == "auto_remove" and d.remove_labels == ["scam"]


def test_priority_uses_severity():
    base = {l: 0.1 for l in LABELS}
    low = decide({**base, "self_promotion": 0.7}, _policy())
    high = decide({**base, "scam": 0.7}, _policy())
    assert high.priority > low.priority


def test_review_floor_applied():
    y = np.array([1] * 9 + [1] + [0] * 10)  # one "mislabeled" positive with score ~0
    s = np.r_[np.full(9, 0.9), [0.01], np.full(10, 0.05)]
    Y = np.tile(y[:, None], (1, len(LABELS)))
    S = np.tile(s[:, None], (1, len(LABELS)))
    pol = tune_policy(Y, S, PolicyTargets(review_recall=0.95, review_floor=0.2))
    assert all(pol.thresholds[l].review >= 0.2 for l in LABELS)

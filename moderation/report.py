"""Run the full offline demo and collect every number reported in the README."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import LABELS
from .data import generate_posts, write_csv
from .metrics import decision_metrics, macro_f1, per_label_metrics, pr_curves, recall_on_subset
from .model import MultiLabelModel, labels_matrix
from .pipeline import apply_rule_floors, train_moderator
from .config import PolicyTargets
from .policy import decide, tune_policy
from .queue_sim import QueueConfig, capacity_sweep, simulate_queue

ROOT = Path(__file__).resolve().parent.parent


def run_demo(n_posts: int = 4000, seed: int = 7, out_dir: Path | None = None,
             moderator_counts=range(2, 11), queue_cfg: QueueConfig | None = None) -> dict:
    out_dir = Path(out_dir) if out_dir else ROOT
    rows = generate_posts(n=n_posts, seed=seed)
    write_csv(rows, out_dir / "data" / "posts.csv")
    moderator, (train, val, test) = train_moderator(rows, seed=seed)
    moderator.save(out_dir / "artifacts" / "moderator.joblib")

    texts = [r["text"] for r in test]
    Y = labels_matrix(test)
    S_model = moderator.model.predict_proba(texts)
    S, _ = apply_rule_floors(texts, S_model)

    dm = decision_metrics(Y, S, moderator.policy)
    decisions = dm.pop("decisions")
    priorities = [decide({l: float(S[i, j]) for j, l in enumerate(LABELS)}, moderator.policy).priority
                  for i in range(len(S))]
    violating = (Y.sum(axis=1) > 0).tolist()

    # ablation: normalization on/off, measured on obfuscated test posts
    obf = np.array([r["obfuscated"] == 1 for r in test])
    raw_model = MultiLabelModel(use_normalization=False).fit(
        [r["text"] for r in train], labels_matrix(train))
    S_raw = raw_model.predict_proba(texts)
    ablation = {
        "obfuscated_test_posts": int(obf.sum()),
        "recall_obfuscated_no_normalization": recall_on_subset(Y, S_raw, obf),
        "recall_obfuscated_with_normalization": recall_on_subset(Y, S_model, obf),
        "recall_obfuscated_with_normalization_and_rules": recall_on_subset(Y, S, obf),
        "macro_f1_no_normalization": macro_f1(Y, S_raw),
    }

    # policy sweep: how the precision / recall targets move work between humans and automation
    val_texts = [r["text"] for r in val]
    S_val, _ = apply_rule_floors(val_texts, moderator.model.predict_proba(val_texts))
    policy_sweep = []
    for rp in (0.97, 0.98, 0.99):
        for rr in (0.90, 0.95):
            pol = tune_policy(labels_matrix(val), S_val, PolicyTargets(remove_precision=rp, review_recall=rr))
            m = decision_metrics(Y, S, pol)
            m.pop("decisions")
            policy_sweep.append({"remove_precision_target": rp, "review_recall_target": rr,
                                 **{k: m[k] for k in ("auto_handled_pct", "human_review_pct",
                                                      "false_removal_rate_pct", "violation_catch_rate_pct")}})

    cfg = queue_cfg or QueueConfig()
    q = simulate_queue(decisions, priorities, violating, cfg)
    sweep = capacity_sweep(decisions, priorities, violating, list(moderator_counts), cfg)

    results = {
        "dataset": {"posts": len(rows), "train": len(train), "val": len(val), "test": len(test),
                    "label_counts": {l: int(sum(r[l] for r in rows)) for l in LABELS},
                    "safe_posts": int(sum(1 for r in rows if not any(r[l] for l in LABELS))),
                    "obfuscated_posts": int(sum(r["obfuscated"] for r in rows))},
        "classifier": {"macro_f1@0.5_model_only": macro_f1(Y, S_model),
                       "macro_f1@0.5_model_plus_rules": macro_f1(Y, S),
                       "per_label": per_label_metrics(Y, S)},
        "policy_thresholds": moderator.policy.to_dict(),
        "policy_targets": {"remove_precision": moderator.policy.targets.remove_precision,
                           "review_recall": moderator.policy.targets.review_recall},
        "decisions_test": dm,
        "ablation": ablation,
        "policy_sweep": policy_sweep,
        "queue": q.summary(),
        "queue_hourly_backlog": q.hourly_backlog,
        "capacity_sweep": [{"moderators": r.config.moderators, "sla_breach_pct": r.sla_breach_pct,
                            "backlog_end": r.backlog_end, "wait_p90_min": r.wait_minutes_p90,
                            "utilization_pct": r.reviewer_utilization_pct} for r in sweep],
    }
    _curves = pr_curves(Y, S)
    results["_pr_curves"] = {l: {"precision": p.tolist(), "recall": r.tolist()} for l, (p, r) in _curves.items()}
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)
    public = {k: v for k, v in results.items() if not k.startswith("_")}
    (out_dir / "docs" / "results.json").write_text(json.dumps(public, indent=2))
    return results

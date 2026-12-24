"""Command line interface.

    python3 -m moderation.cli generate --n 4000 --out data/posts.csv
    python3 -m moderation.cli train --data data/posts.csv
    python3 -m moderation.cli moderate "Text me at 555-0142 and we skip the site fees"
    python3 -m moderation.cli simulate --moderators 4 --volume 20000
    python3 -m moderation.cli demo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import LABELS
from .data import generate_posts, read_csv, split_rows, write_csv
from .explain import get_explainer
from .metrics import decision_metrics, macro_f1
from .model import labels_matrix
from .pipeline import Moderator, apply_rule_floors, train_moderator
from .policy import decide
from .queue_sim import QueueConfig, simulate_queue

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = ROOT / "artifacts" / "moderator.joblib"


def _load(path: Path) -> Moderator:
    if not path.exists():
        sys.exit(f"No model at {path}. Run: python3 -m moderation.cli train")
    return Moderator.load(path)


def cmd_generate(a) -> None:
    rows = generate_posts(n=a.n, seed=a.seed)
    print(f"wrote {len(rows)} posts to {write_csv(rows, a.out)}")


def cmd_train(a) -> None:
    rows = read_csv(a.data) if a.data and Path(a.data).exists() else generate_posts(seed=a.seed)
    moderator, (_, _, test) = train_moderator(rows, seed=a.seed)
    moderator.save(a.model)
    texts = [r["text"] for r in test]
    Y = labels_matrix(test)
    S = moderator.score(texts)
    dm = decision_metrics(Y, S, moderator.policy)
    dm.pop("decisions")
    print(json.dumps({"saved": str(a.model), "test_macro_f1@0.5": macro_f1(Y, S),
                      "thresholds": moderator.policy.to_dict(), "test_decisions": dm}, indent=2))


def cmd_moderate(a) -> None:
    moderator = _load(Path(a.model))
    moderator.explainer = get_explainer(a.llm)
    result = moderator.moderate(a.text)
    result.pop("thresholds", None)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_simulate(a) -> None:
    moderator = _load(Path(a.model))
    rows = read_csv(a.data) if a.data and Path(a.data).exists() else generate_posts(seed=a.data_seed)
    rows = split_rows(rows, seed=a.data_seed)[2]  # held-out test split only
    texts = [r["text"] for r in rows]
    Y = labels_matrix(rows)
    S, _ = apply_rule_floors(texts, moderator.model.predict_proba(texts))
    ds = [decide({l: float(S[i, j]) for j, l in enumerate(LABELS)}, moderator.policy) for i in range(len(S))]
    cfg = QueueConfig(daily_volume=a.volume, moderators=a.moderators,
                      items_per_hour=a.rate, sla_hours=a.sla, seed=a.seed)
    res = simulate_queue([d.decision for d in ds], [d.priority for d in ds],
                         (Y.sum(axis=1) > 0).tolist(), cfg)
    print(json.dumps(res.summary(), indent=2))


def cmd_demo(a) -> None:
    from .report import run_demo

    res = run_demo(out_dir=ROOT)
    public = {k: v for k, v in res.items() if not k.startswith("_") and k != "queue_hourly_backlog"}
    print(json.dumps(public, indent=2))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="moderation", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write synthetic labeled posts")
    g.add_argument("--n", type=int, default=4000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", default=str(ROOT / "data" / "posts.csv"))
    g.set_defaults(func=cmd_generate)

    t = sub.add_parser("train", help="train classifier and tune thresholds")
    t.add_argument("--data", default=str(ROOT / "data" / "posts.csv"))
    t.add_argument("--model", default=str(ARTIFACT))
    t.add_argument("--seed", type=int, default=7)
    t.set_defaults(func=cmd_train)

    m = sub.add_parser("moderate", help="moderate one post")
    m.add_argument("text")
    m.add_argument("--model", default=str(ARTIFACT))
    m.add_argument("--llm", choices=["offline", "anthropic"], default=None,
                   help="explanation mode (default: offline, or MODERATION_LLM_MODE)")
    m.set_defaults(func=cmd_moderate)

    s = sub.add_parser("simulate", help="simulate one day of the human review queue")
    s.add_argument("--data", default=str(ROOT / "data" / "posts.csv"))
    s.add_argument("--model", default=str(ARTIFACT))
    s.add_argument("--volume", type=int, default=20000)
    s.add_argument("--moderators", type=int, default=6)
    s.add_argument("--rate", type=float, default=30.0, help="items per moderator per hour")
    s.add_argument("--sla", type=float, default=4.0, help="SLA in hours")
    s.add_argument("--seed", type=int, default=11, help="queue simulation seed")
    s.add_argument("--data-seed", type=int, default=7, help="seed used to split the data")
    s.set_defaults(func=cmd_simulate)

    d = sub.add_parser("demo", help="run the full offline demo and write docs/results.json")
    d.set_defaults(func=cmd_demo)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()

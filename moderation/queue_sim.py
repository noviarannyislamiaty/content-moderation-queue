"""Human review queue simulation with moderator capacity, SLA and appeals sampling.

The simulation is a simple minute-by-minute discrete model:
* posts arrive uniformly at random over ``horizon_hours``;
* items routed to ``human_review`` enter a priority queue (severity x score, then FIFO);
* ``moderators`` each clear ``items_per_hour`` items, working the whole horizon;
* reviewers are right with probability ``reviewer_accuracy``;
* a share of auto-removed authors appeal; appeals of wrongly removed posts are overturned.
All randomness is seeded, so results are reproducible.
"""
from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field

import numpy as np


@dataclass
class QueueConfig:
    daily_volume: int = 20000
    horizon_hours: float = 24.0
    moderators: int = 6
    items_per_hour: float = 30.0  # per moderator (about 2 minutes per item)
    sla_hours: float = 4.0
    reviewer_accuracy: float = 0.97
    appeal_rate_wrong: float = 0.6  # authors of wrongly removed posts who appeal
    appeal_rate_right: float = 0.1  # authors of correctly removed posts who appeal
    seed: int = 11


@dataclass
class QueueResult:
    config: QueueConfig
    total_posts: int
    routed: dict[str, int]
    reviewed: int
    backlog_end: int
    wait_minutes_median: float
    wait_minutes_p90: float
    sla_breach_pct: float
    reviews_per_moderator: float
    reviewer_utilization_pct: float
    reviewer_errors: int
    appeals: int
    appeals_overturned: int
    appeal_overturn_pct: float
    true_false_removals: int
    false_removal_rate_pct: float
    hourly_backlog: list[int] = field(default_factory=list)

    def summary(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("config", "hourly_backlog")}
        d["moderators"] = self.config.moderators
        d["sla_hours"] = self.config.sla_hours
        d["daily_volume"] = self.config.daily_volume
        return d


def simulate_queue(decisions: list[str], priorities: list[float], violating: list[bool],
                   cfg: QueueConfig | None = None) -> QueueResult:
    """Simulate one day by resampling labeled decisions up to ``cfg.daily_volume`` posts."""
    cfg = cfg or QueueConfig()
    rng = random.Random(cfg.seed)
    n_src = len(decisions)
    picks = [rng.randrange(n_src) for _ in range(cfg.daily_volume)]
    horizon_min = int(cfg.horizon_hours * 60)
    arrivals = sorted((rng.uniform(0, horizon_min), i) for i in picks)

    routed = {"auto_approve": 0, "human_review": 0, "auto_remove": 0}
    by_minute: dict[int, list[int]] = {}
    removed_items: list[int] = []
    for t, i in arrivals:
        routed[decisions[i]] += 1
        if decisions[i] == "human_review":
            by_minute.setdefault(int(t), []).append(i)
        elif decisions[i] == "auto_remove":
            removed_items.append(i)

    heap: list[tuple[float, int, int, int]] = []  # (-priority, arrival_min, seq, src_idx)
    seq = 0
    capacity_per_min = cfg.moderators * cfg.items_per_hour / 60.0
    budget = 0.0
    waits: list[float] = []
    errors = 0
    hourly_backlog: list[int] = []
    for minute in range(horizon_min):
        for i in by_minute.get(minute, []):
            heapq.heappush(heap, (-priorities[i], minute, seq, i))
            seq += 1
        budget += capacity_per_min
        while budget >= 1.0 and heap:
            _, arr, _, i = heapq.heappop(heap)
            waits.append(minute - arr)
            if rng.random() > cfg.reviewer_accuracy:
                errors += 1
            budget -= 1.0
        if not heap:
            budget = min(budget, 1.0)  # idle capacity is not banked
        if minute % 60 == 59:
            hourly_backlog.append(len(heap))

    sla_min = cfg.sla_hours * 60
    breached = sum(w > sla_min for w in waits)
    # items still waiting at end of day that are already past SLA
    breached += sum(1 for (_, arr, _, _) in heap if horizon_min - arr > sla_min)
    total_review = routed["human_review"]

    appeals = overturned = true_false = 0
    for i in removed_items:
        wrong = not violating[i]
        true_false += int(wrong)
        if rng.random() < (cfg.appeal_rate_wrong if wrong else cfg.appeal_rate_right):
            appeals += 1
            overturned += int(wrong)

    reviewed = len(waits)
    capacity_total = cfg.moderators * cfg.items_per_hour * cfg.horizon_hours
    return QueueResult(
        config=cfg,
        total_posts=cfg.daily_volume,
        routed=routed,
        reviewed=reviewed,
        backlog_end=len(heap),
        wait_minutes_median=round(float(np.median(waits)), 1) if waits else 0.0,
        wait_minutes_p90=round(float(np.percentile(waits, 90)), 1) if waits else 0.0,
        sla_breach_pct=round(100 * breached / max(total_review, 1), 2),
        reviews_per_moderator=round(reviewed / max(cfg.moderators, 1), 1),
        reviewer_utilization_pct=round(100 * reviewed / max(capacity_total, 1), 1),
        reviewer_errors=errors,
        appeals=appeals,
        appeals_overturned=overturned,
        appeal_overturn_pct=round(100 * overturned / max(appeals, 1), 2),
        true_false_removals=true_false,
        false_removal_rate_pct=round(100 * true_false / max(len(removed_items), 1), 2),
        hourly_backlog=hourly_backlog,
    )


def capacity_sweep(decisions, priorities, violating, moderator_counts, base: QueueConfig | None = None):
    base = base or QueueConfig()
    out = []
    for m in moderator_counts:
        cfg = QueueConfig(**{**base.__dict__, "moderators": m})
        out.append(simulate_queue(decisions, priorities, violating, cfg))
    return out

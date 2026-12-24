"""Deterministic rules layer: URL reputation lists and high-precision patterns.

All domains are invented and use the reserved ``.example`` TLD.
Rules only ever *raise* a label score to a floor; they never lower a model score.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# domain -> label it is known for
URL_BLOCKLIST: dict[str, str] = {
    "freeprize-claim.example": "scam",
    "verify-account-help.example": "scam",
    "secure-login-check.example": "scam",
    "crypto-double.example": "scam",
    "quickcash-now.example": "spam",
    "megadeals-hub.example": "spam",
    "clickwin-today.example": "spam",
    "bonus-rewardz.example": "spam",
}

URL_ALLOWLIST: set[str] = {
    "tradeloft.example",
    "help.tradeloft.example",
    "status.tradeloft.example",
}

BLOCKLIST_FLOOR = 0.97
PATTERN_FLOOR = 0.90

URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?((?:[a-z0-9-]+\.)+example)(?:/[^\s]*)?", re.IGNORECASE
)

# Narrow, high-precision patterns (applied to normalized text).
PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "scam": [
        ("asks_for_credentials",
         re.compile(r"\b(send|tell|give) (me|us) your (password|login|pin|card number)\b")),
        ("verify_card_link",
         re.compile(r"\bverify your (card|bank|account) (details|info|information) (at|on|via)\b")),
    ],
    "offplatform_payment": [
        ("skip_site_fees", re.compile(r"\b(skip|avoid|dodge) the (site|platform|checkout) fees?\b")),
        ("pay_outside_site", re.compile(r"\bpay (me )?(outside|off) (the )?(site|platform|checkout)\b")),
    ],
}


@dataclass
class RuleResult:
    floors: dict[str, float] = field(default_factory=dict)
    hits: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)


def extract_domains(text: str) -> list[str]:
    return [m.group(1).lower() for m in URL_RE.finditer(text)]


def _registrable(domain: str) -> str:
    parts = domain.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else domain


def apply_rules(normalized_text: str) -> RuleResult:
    result = RuleResult()
    for domain in extract_domains(normalized_text):
        result.domains.append(domain)
        if domain in URL_ALLOWLIST or _registrable(domain) in URL_ALLOWLIST:
            result.hits.append(f"allowlisted_domain:{domain}")
            continue
        label = URL_BLOCKLIST.get(domain) or URL_BLOCKLIST.get(_registrable(domain))
        if label:
            result.hits.append(f"blocklisted_domain:{domain}->{label}")
            result.floors[label] = max(result.floors.get(label, 0.0), BLOCKLIST_FLOOR)
    for label, patterns in PATTERNS.items():
        for name, pat in patterns:
            if pat.search(normalized_text):
                result.hits.append(f"pattern:{label}:{name}")
                result.floors[label] = max(result.floors.get(label, 0.0), PATTERN_FLOOR)
                break
    return result

"""Policy explanations: deterministic offline mode (default) + optional Anthropic adapter.

Offline mode needs no network and no API key and is what tests and the demo use.
The Anthropic adapter is only used when explicitly selected
(``MODERATION_LLM_MODE=anthropic``) and the ``anthropic`` package is installed.
"""
from __future__ import annotations

import os
import re
from typing import Any, Protocol

from .config import POLICY_NAMES

KEY_PHRASES: dict[str, list[str]] = {
    "spam": ["free money", "click here", "limited offer", "hot deals", "huge discount",
             "earn", "free gift cards", "won't believe"],
    "scam": ["password", "verify your card", "overpay", "deposit", "card number",
             "customs fee", "account suspended", "double your crypto", "login details"],
    "harassment": ["idiot", "loser", "clueless", "pathetic", "clown", "moron", "dumb",
                   "shut up", "useless", "go away"],
    "offplatform_payment": ["bank transfer", "gift card", "outside the site", "off the site",
                            "outside the platform", "site fees", "text me", "personal account",
                            "email me", "chat app", "crypto"],
    "self_promotion": ["follow my", "my shop", "referral code", "subscribe", "my channel",
                       "my podcast", "my page", "my own store", "dm me"],
}


class Explainer(Protocol):
    mode: str

    def explain(self, text: str, result: dict) -> str: ...


def matched_phrases(normalized_text: str, label: str) -> list[str]:
    return [p for p in KEY_PHRASES.get(label, []) if re.search(r"\b" + re.escape(p), normalized_text)]


class OfflineExplainer:
    """Template-based explanation. Same input -> same output."""

    mode = "offline"

    def explain(self, text: str, result: dict) -> str:
        decision = result["decision"]
        scores = result["scores"]
        thresholds = result.get("thresholds", {})
        flagged = result.get("flagged_labels", [])
        norm = result.get("normalized_text", text.lower())
        if decision == "auto_approve":
            top = max(scores, key=scores.get)
            return (f"Approved automatically: no policy score reached its review threshold "
                    f"(highest was {POLICY_NAMES[top]} at {scores[top]:.2f}).")
        verb = "Removed automatically" if decision == "auto_remove" else "Sent to human review"
        parts = []
        for label in flagged:
            t = thresholds.get(label, {})
            limit = t.get("remove") if decision == "auto_remove" and t.get("remove") else t.get("review")
            bit = f"{POLICY_NAMES[label]} (score {scores[label]:.2f}"
            bit += f", threshold {limit:.2f})" if limit is not None else ")"
            phrases = matched_phrases(norm, label)
            if phrases:
                bit += " — signals: " + ", ".join(f"'{p}'" for p in phrases[:3])
            parts.append(bit)
        msg = f"{verb} under: " + "; ".join(parts) + "."
        rule_hits = [h for h in result.get("rule_hits", []) if not h.startswith("allowlisted")]
        if rule_hits:
            msg += " Rule matches: " + ", ".join(h.split("->")[0].split(":", 1)[1] for h in rule_hits[:3]) + "."
        if result.get("transforms"):
            msg += " Obfuscation undone: " + ", ".join(result["transforms"]) + "."
        if decision == "auto_remove":
            msg += " The author can appeal this decision."
        return msg


SYSTEM_PROMPT = (
    "You write short, neutral moderation notices for a community marketplace forum. "
    "Explain which policy the post may break and why, in 2-3 sentences, addressed to the "
    "post author. Do not repeat insults. Do not invent policies beyond those given."
)


class AnthropicExplainer:
    """Calls Claude for a friendlier policy explanation; falls back to offline text."""

    mode = "anthropic"

    def __init__(self, model: str = "claude-opus-5-5", client: Any | None = None,
                 max_tokens: int = 1024):
        self.model = model
        self.max_tokens = max_tokens
        self._client = client
        self._fallback = OfflineExplainer()

    def _get_client(self):
        if self._client is None:
            import anthropic  # optional dependency, imported lazily

            self._client = anthropic.Anthropic()
        return self._client

    def build_request(self, text: str, result: dict) -> dict:
        draft = self._fallback.explain(text, result)
        user = (
            f"Post:\n<post>{text}</post>\n\n"
            f"Decision: {result['decision']}\n"
            f"Flagged policies: {', '.join(POLICY_NAMES[l] for l in result.get('flagged_labels', [])) or 'none'}\n"
            f"Rule-based draft notice: {draft}\n\nRewrite the notice for the author."
        )
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user}],
            "output_config": {"effort": "low"},
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }

    def explain(self, text: str, result: dict) -> str:
        request = self.build_request(text, result)
        try:
            response = self._get_client().beta.messages.create(**request)
        except Exception:  # network/auth/SDK problems -> deterministic text
            return self._fallback.explain(text, result)
        if getattr(response, "stop_reason", None) == "refusal":
            return self._fallback.explain(text, result)
        texts = [b.text for b in getattr(response, "content", []) if getattr(b, "type", "") == "text"]
        return " ".join(texts).strip() or self._fallback.explain(text, result)


def get_explainer(mode: str | None = None) -> Explainer:
    mode = (mode or os.environ.get("MODERATION_LLM_MODE", "offline")).lower()
    if mode == "anthropic":
        return AnthropicExplainer()
    return OfflineExplainer()

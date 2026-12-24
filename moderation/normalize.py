"""Obfuscation normalization ("fr33 m0ney" -> "free money")."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
BRACKET_DOT = re.compile(r"\s*[\[\(\{]\s*(?:dot|\.)\s*[\]\)\}]\s*", re.IGNORECASE)
WORD_DOT = re.compile(r"(?<=[a-z0-9]) dot (?=[a-z0-9-]+\b)")
SPACED_LETTERS = re.compile(r"(?<![\w$@])((?:[a-z0-9$@] ){2,}[a-z0-9$@])(?![\w$@])")
REPEATS = re.compile(r"(\D)\1{2,}")  # digits are left alone (phone numbers, prices)
MULTISPACE = re.compile(r"\s+")
EMAIL_OR_URL = re.compile(r"(@[a-z0-9-]+\.[a-z]|https?://|www\.|\.[a-z]{2,}/?$)")
UNIT_TOKEN = re.compile(r"^\d+(?:[a-z]{1,3})$")  # 24h, 10am, 2nd, 5k

LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}


@dataclass
class NormalizationResult:
    text: str
    transforms: list[str] = field(default_factory=list)


def _deleet_token(token: str) -> str:
    core = token.strip(".,!?;:'\"()[]")
    if not core or EMAIL_OR_URL.search(core) or UNIT_TOKEN.match(core):
        return token
    letters = sum(c.isalpha() for c in core)
    leet = sum(c in LEET for c in core)
    if letters < 2 or leet == 0 or leet > len(core) / 2:
        return token
    # leading $ is a price ("$50"), not leet
    if core.startswith("$") and core[1:].replace(".", "").isdigit():
        return token
    return token.replace(core, "".join(LEET.get(c, c) for c in core))


def normalize(text: str) -> NormalizationResult:
    """Undo common evasion tricks while keeping the text readable."""
    transforms: list[str] = []
    out = unicodedata.normalize("NFKC", text)
    if out != text:
        transforms.append("unicode_nfkc")
    stripped = ZERO_WIDTH.sub("", out)
    if stripped != out:
        transforms.append("zero_width_removed")
    out = stripped.lower()

    new = BRACKET_DOT.sub(".", out)
    new = WORD_DOT.sub(".", new)
    if new != out:
        transforms.append("dot_obfuscation")
    out = new

    new = SPACED_LETTERS.sub(lambda m: m.group(1).replace(" ", ""), out)
    if new != out:
        transforms.append("spaced_letters_joined")
    out = new

    tokens = out.split(" ")
    deleeted = [_deleet_token(t) for t in tokens]
    if deleeted != tokens:
        transforms.append("leetspeak_decoded")
    out = " ".join(deleeted)

    new = REPEATS.sub(r"\1\1", out)
    if new != out:
        transforms.append("repeated_chars_collapsed")
    out = MULTISPACE.sub(" ", new).strip()
    return NormalizationResult(out, transforms)


def normalize_text(text: str) -> str:
    return normalize(text).text

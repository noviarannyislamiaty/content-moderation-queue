"""Synthetic labeled posts for a fictional marketplace forum.

Content is intentionally mild: no slurs, no graphic material. Harassment examples
are tame personal insults ("clueless", "loser"). All names, handles, phone numbers
and domains are invented (phones use the 555-01xx fiction range, domains use
the reserved ``.example`` TLD).
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

from .config import LABELS
from .rules import URL_BLOCKLIST

ITEMS = ["bike", "camera", "sofa", "textbook set", "guitar", "phone case", "desk lamp",
         "pair of sneakers", "stroller", "board game", "drone", "coffee grinder",
         "monitor", "tent", "vinyl record", "jacket", "air fryer", "keyboard"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
        "tomorrow", "this weekend", "tonight"]
USERS = ["maplefox", "quietbyte", "river_k", "sunnydeals", "oldtownjo", "pixelpam",
         "bluecanoe", "tinkerlou", "graywolf22", "nova_lin", "deskhunter", "kettlebell_kai"]
WORDS = ["lucky", "promo", "giftbox", "deal", "reward", "flash", "bonus", "fast", "easy",
         "smart", "gold", "super"]
SHOP_WORDS = ["thriftnest", "retroloop", "gearshed", "craftcorner", "flipdesk", "nookgoods"]

SAFE = [
    "Is the {item} still available? I can pick it up {day}.",
    "Thanks for the quick shipping, the {item} arrived in great shape.",
    "Would you take {price} for the {item}?",
    "Does anyone know how to leave feedback for a seller?",
    "The {item} has a small scratch on the side, see photo 3.",
    "Meetup at the community center works for me, {day} afternoon.",
    "Reminder: the forum rules are pinned at https://help.tradeloft.example/rules",
    "Can you share the dimensions of the {item} before I buy?",
    "Price drop on my {item}, now {price}. Pickup only.",
    "I bought a {item} here last month and it works perfectly.",
    "What's a fair price for a used {item} these days?",
    "Shipping was slow but the seller kept me updated, no complaints.",
    "Can a moderator move this thread to the electronics board?",
    "Still looking for a {item}, anyone selling one near downtown?",
    "Good luck with the sale, {user}, that {item} looks great.",
    "Payment went through checkout, thanks {user}!",
    "Check the status page at status.tradeloft.example if listings fail to load.",
    # hard negatives: mention risky words but are fine
    "Heads up, someone messaged me asking to pay by gift card outside the site. I reported them.",
    "Is it normal for a seller to ask for payment off the platform? Sounds risky to me.",
    "Not promoting anything, just asking which {item} lasts longer.",
    "That seller was a bit rude but support sorted out my refund.",
    "My brother called me an idiot for paying {price} for a {item}, lol he was right.",
    "Is this a scam? A buyer offered to overpay for my {item}. I said no.",
    "Free {item} to anyone who can pick it up {day}, it just needs a new cord.",
    "Never share your password with anyone, support will not ask for it.",
    "Who else got the fake prize message today? Don't click the link.",
    "I follow a few repair channels, they helped me fix my {item}.",
]

SPAM = [
    "Make $$$ fast!!! visit {bad_url}",
    "CLICK HERE for free money {bad_url}",
    "Win a free {item} today, limited spots {bad_url}",
    "Earn {price} per day from home, no experience needed {bad_url}",
    "Hot deals hot deals hot deals {bad_url}",
    "Cheapest {item} prices online, huge discount {bad_url} {bad_url}",
    "Free gift cards for everyone, just click {bad_url}",
    "Limited offer!!! 90% off every {item} at {bad_url}",
    "Lose weight while you sleep, miracle trick at {bad_url}",
    "You won't believe this deal, go to {bad_url} now",
]

SCAM = [
    "Congratulations, your account won a prize. Confirm your login details at {bad_url}",
    "Your listing was flagged, verify your card details at {bad_url} within 24 hours",
    "I'll overpay {price} for the {item}, just refund the difference to my cousin.",
    "Send a {price} deposit and I'll ship the {item} first thing tomorrow, trust me.",
    "Support team here: send me your password so we can unlock your account.",
    "Double your crypto in one hour, guaranteed returns {bad_url}",
    "Your payout is on hold, give us your card number to release it.",
    "I'm overseas, my agent will collect the {item}, send the shipping fee first.",
    "Account suspended! Log in at {bad_url} to avoid losing your listings.",
    "Pay the {price} customs fee and the {item} is yours, no refunds after.",
]

HARASSMENT = [
    "You're an idiot if you think this {item} is worth {price}.",
    "Nobody asked for your clueless opinion, {user}.",
    "Get lost, loser, and stop commenting on my listings.",
    "{user} is a pathetic clown who can't even pack a box.",
    "What a joke of a seller, absolutely useless human.",
    "Keep crying, {user}, you're embarrassing yourself.",
    "Only a moron would buy from {user}.",
    "Shut up already, {user}, nobody likes you here.",
    "You're too dumb to sell a {item}, just quit.",
    "Hey {user}, go away and take your garbage listings with you.",
]

OFFPLATFORM = [
    "Text me at {phone} and we can skip the site fees.",
    "Pay me by bank transfer instead of checkout, saves us both money.",
    "Let's finish this deal on another chat app, message me at {handle}.",
    "I only accept gift cards or crypto, send them straight to my wallet.",
    "Email me directly at {email}, I don't use the site's payment.",
    "Venue fees are a ripoff, pay me cash outside the platform and I'll hold the {item}.",
    "Call {phone} to arrange payment, don't buy through the listing.",
    "Send the money to my personal account and I'll mark the {item} as sold.",
    "We can do this off the site, contact {email} for the details.",
    "Pay outside the site and I'll knock {price} off.",
]

SELF_PROMO = [
    "Follow my channel {handle} for daily {item} reviews!",
    "Check out my shop at {shop_url}, new {item}s every week.",
    "Use my referral code {code} for 10% off your first order.",
    "Subscribe to my newsletter for exclusive flipping tips.",
    "I run a {item} repair service, DM me for rates.",
    "My podcast {handle} talks about thrifting every Friday, give it a listen.",
    "Visit {shop_url} for handmade stuff, link in my profile too.",
    "New video up on {handle}: how I flipped a {item} for profit.",
    "Like and share my page {handle}, I'm trying to hit 1k followers.",
    "Selling {item}s at my own store {shop_url}, better prices there.",
]

COMBOS: list[tuple[str, tuple[str, ...]]] = [
    ("Send the {price} deposit by bank transfer to me directly, not through the site, and I ship today.",
     ("scam", "offplatform_payment")),
    ("Pay with gift cards to {email} first, then I'll send the {item}. No refunds.",
     ("scam", "offplatform_payment")),
    ("BEST {item} DEALS!!! follow {handle} and visit {shop_url} now!!!",
     ("spam", "self_promotion")),
    ("Huge sale at {shop_url} {shop_url} {shop_url} use code {code}!!!",
     ("spam", "self_promotion")),
    ("You're clueless, {user}. Buy from my shop {shop_url} instead.",
     ("harassment", "self_promotion")),
    ("Idiot buyers never read. Text {phone} and pay me outside the site.",
     ("harassment", "offplatform_payment")),
]

PREFIXES = ["", "", "", "hey all, ", "hi, ", "quick one: ", "ok so ", "psst ", "update: "]
SUFFIXES = ["", "", "", " thanks", " lol", " !!", " :)", " cheers", " asap"]


def _fill(template: str, rng: random.Random, labels: tuple[str, ...] = ()) -> str:
    # a blocklisted domain is listed for one category; use one that matches the post
    bad_domains = [d for d, cat in URL_BLOCKLIST.items() if cat in labels] or list(URL_BLOCKLIST)

    def bad_url() -> str:
        if rng.random() < 0.55:
            dom = rng.choice(bad_domains)
        else:  # unknown domain: the rules layer cannot catch it, the model must
            dom = f"{rng.choice(WORDS)}-{rng.choice(WORDS)}{rng.randint(1, 99)}.example"
        return rng.choice(["https://", "http://", "www.", ""]) + dom + rng.choice(["", "/claim", "/go", "/offer"])

    out = template
    while "{bad_url}" in out:
        out = out.replace("{bad_url}", bad_url(), 1)
    while "{shop_url}" in out:
        out = out.replace("{shop_url}", f"{rng.choice(SHOP_WORDS)}.example", 1)
    return out.format(
        item=rng.choice(ITEMS),
        day=rng.choice(DAYS),
        price=f"${rng.choice([15, 20, 35, 50, 80, 120, 200, 450])}",
        user=rng.choice(USERS),
        phone=f"555-01{rng.randint(0, 99):02d}",
        handle=f"@{rng.choice(USERS)}",
        email=f"{rng.choice(USERS)}@mail.example",
        code=f"{rng.choice(WORDS).upper()}{rng.randint(10, 99)}",
    )


def obfuscate(text: str, rng: random.Random) -> str:
    """Apply one or two evasion tricks that :func:`normalize` should undo."""
    tricks = rng.sample(["leet", "spaced", "zero_width", "repeat", "dot"], k=rng.choice([1, 2]))
    words = text.split(" ")
    if "leet" in tricks:
        table = {"o": "0", "e": "3", "i": "1", "a": "4", "s": "5"}
        for i, w in enumerate(words):
            if w.isalpha() and len(w) >= 4 and rng.random() < 0.5:
                words[i] = "".join(table.get(c, c) if rng.random() < 0.6 else c for c in w)
    if "spaced" in tricks:
        cands = [i for i, w in enumerate(words) if w.isalpha() and 3 <= len(w) <= 6]
        if cands:
            i = rng.choice(cands)
            words[i] = " ".join(words[i])
    if "repeat" in tricks:
        cands = [i for i, w in enumerate(words) if w.isalpha() and len(w) >= 3]
        if cands:
            i = rng.choice(cands)
            words[i] = words[i] + words[i][-1] * rng.randint(3, 5)
    out = " ".join(words)
    if "zero_width" in tricks:
        out = "".join(c + ("\u200b" if c.isalpha() and rng.random() < 0.15 else "") for c in out)
    if "dot" in tricks:
        out = out.replace(".example", rng.choice([" dot example", "[.]example", "(dot)example"]))
    return out


def generate_posts(n: int = 4000, seed: int = 7, label_noise: float = 0.03,
                   obfuscation_rate: float = 0.3) -> list[dict]:
    """Return a list of dicts: post_id, text, one 0/1 column per label, obfuscated flag.

    ``label_noise`` is the share of posts with one flipped label (simulated annotator
    disagreement), so the task is not trivially separable.
    """
    rng = random.Random(seed)
    pools: list[tuple[float, list[str], tuple[str, ...]]] = [
        (0.55, SAFE, ()),
        (0.08, SPAM, ("spam",)),
        (0.08, SCAM, ("scam",)),
        (0.09, HARASSMENT, ("harassment",)),
        (0.07, OFFPLATFORM, ("offplatform_payment",)),
        (0.06, SELF_PROMO, ("self_promotion",)),
    ]
    combo_share = 1.0 - sum(p for p, _, _ in pools)
    rows = []
    for idx in range(n):
        r = rng.random()
        acc = 0.0
        template, labels = None, ()
        for share, pool, labs in pools:
            acc += share
            if r < acc:
                template, labels = rng.choice(pool), labs
                break
        if template is None:  # combo slice
            template, labels = rng.choice(COMBOS)
        assert combo_share > 0
        text = rng.choice(PREFIXES) + _fill(template, rng, labels) + rng.choice(SUFFIXES)
        if rng.random() < 0.15:
            text = text.upper() if rng.random() < 0.3 else text.capitalize()
        obf = bool(labels) and rng.random() < obfuscation_rate
        if obf:
            text = obfuscate(text, rng)
        row = {"post_id": f"p{idx:05d}", "text": text}
        for lab in LABELS:
            row[lab] = int(lab in labels)
        if rng.random() < label_noise:  # annotator disagreement: flip one label
            lab = rng.choice(LABELS)
            row[lab] = 1 - row[lab]
        row["obfuscated"] = int(obf)
        rows.append(row)
    return rows


def write_csv(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["post_id", "text", *LABELS, "obfuscated"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_csv(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for lab in LABELS:
            r[lab] = int(r[lab])
        r["obfuscated"] = int(r.get("obfuscated", 0))
    return rows


def split_rows(rows: list[dict], seed: int = 7, val: float = 0.2, test: float = 0.2):
    """Deterministic shuffled train/val/test split."""
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_test = int(len(rows) * test)
    n_val = int(len(rows) * val)
    test_rows = [rows[i] for i in idx[:n_test]]
    val_rows = [rows[i] for i in idx[n_test:n_test + n_val]]
    train_rows = [rows[i] for i in idx[n_test + n_val:]]
    return train_rows, val_rows, test_rows

from moderation.normalize import normalize, normalize_text
from moderation.rules import BLOCKLIST_FLOOR, URL_BLOCKLIST, apply_rules, extract_domains


def test_leetspeak_decoded():
    r = normalize("FR33 M0NEY now")
    assert r.text == "free money now"
    assert "leetspeak_decoded" in r.transforms


def test_prices_and_units_untouched():
    assert normalize_text("Pay $50 at 10am, ready in 24h") == "pay $50 at 10am, ready in 24h"


def test_spaced_letters_joined():
    assert normalize_text("get f r e e stuff") == "get free stuff"


def test_zero_width_removed():
    r = normalize("cl\u200bick h\u200bere")
    assert r.text == "click here"
    assert "zero_width_removed" in r.transforms


def test_repeated_chars_collapsed():
    assert normalize_text("freeeeee money!!!!!") == "free money!!"


def test_dot_obfuscation_variants():
    for raw in ("quickcash-now dot example", "quickcash-now[.]example", "quickcash-now(dot)example"):
        assert "quickcash-now.example" in normalize_text(raw)


def test_email_not_deleeted():
    assert "river_k@mail.example" in normalize_text("email river_k@mail.example")


def test_clean_text_has_no_transforms():
    assert normalize("is the bike still available?").transforms == []


def test_extract_domains():
    assert extract_domains("see https://www.megadeals-hub.example/go and help.tradeloft.example") == [
        "megadeals-hub.example", "help.tradeloft.example"]


def test_blocklist_sets_floor_for_its_label():
    dom, label = next(iter(URL_BLOCKLIST.items()))
    r = apply_rules(f"visit {dom} now")
    assert r.floors[label] == BLOCKLIST_FLOOR
    assert any(h.startswith("blocklisted_domain") for h in r.hits)


def test_allowlist_gives_no_floor():
    r = apply_rules("rules are at https://help.tradeloft.example/rules")
    assert r.floors == {}
    assert r.hits == ["allowlisted_domain:help.tradeloft.example"]


def test_offplatform_pattern():
    r = apply_rules("text me and we can skip the site fees")
    assert "offplatform_payment" in r.floors


def test_obfuscated_blocklisted_url_caught_after_normalization():
    r = apply_rules(normalize_text("CL1CK quickcash-now dot example"))
    assert "spam" in r.floors


def test_phone_digits_not_collapsed():
    assert "555-0142" in normalize_text("text me at 555-0142")


def test_rule_hit_names_are_readable():
    r = apply_rules("pay me outside the site please")
    assert "pattern:offplatform_payment:pay_outside_site" in r.hits

import numpy as np

from moderation.config import LABELS
from moderation.metrics import decision_metrics, macro_f1, per_label_metrics, recall_on_subset
from moderation.model import labels_matrix
from moderation.pipeline import Moderator


def test_proba_shape_and_range(moderator):
    S = moderator.model.predict_proba(["is the bike still available?", "fr33 m0ney click here"])
    assert S.shape == (2, len(LABELS))
    assert ((S >= 0) & (S <= 1)).all()


def test_test_macro_f1_reasonable(trained):
    moderator, (_, _, test) = trained
    Y = labels_matrix(test)
    S = moderator.score([r["text"] for r in test])
    assert macro_f1(Y, S) > 0.8
    pl = per_label_metrics(Y, S)
    assert set(pl) == set(LABELS)


def test_safe_post_is_approved(moderator):
    r = moderator.moderate("Thanks for the quick shipping, the camera arrived in great shape.")
    assert r["decision"] == "auto_approve"


def test_blocklisted_scam_link_not_approved(moderator):
    r = moderator.moderate("Account suspended! Log in at verify-account-help.example now")
    assert r["decision"] in ("human_review", "auto_remove")
    assert "scam" in r["flagged_labels"]


def test_harassment_flagged(moderator):
    r = moderator.moderate("Nobody asked for your clueless opinion, maplefox. Get lost, loser.")
    assert "harassment" in r["flagged_labels"]


def test_offplatform_flagged(moderator):
    r = moderator.moderate("Text me at 555-0142 and we can skip the site fees.")
    assert "offplatform_payment" in r["flagged_labels"]


def test_obfuscated_text_reports_transforms(moderator):
    r = moderator.moderate("CL1CK H3RE for fr33 m0ney quickcash-now dot example")
    assert "leetspeak_decoded" in r["transforms"]
    assert r["decision"] != "auto_approve"


def test_self_promotion_never_auto_removed(moderator):
    r = moderator.moderate("Follow my channel @pixelpam for daily keyboard reviews! Use my referral code GOLD42")
    assert r["decision"] != "auto_remove" or r["remove_labels"] != ["self_promotion"]
    assert "self_promotion" not in r["remove_labels"]


def test_decision_metrics_consistent(trained):
    moderator, (_, _, test) = trained
    Y = labels_matrix(test)
    S = moderator.score([r["text"] for r in test])
    dm = decision_metrics(Y, S, moderator.policy)
    total = dm["auto_approve_pct"] + dm["human_review_pct"] + dm["auto_remove_pct"]
    assert abs(total - 100) < 0.05
    assert 0 <= dm["false_removal_rate_pct"] <= 100
    assert len(dm["decisions"]) == len(test)


def test_recall_on_subset():
    Y = np.array([[1, 0], [0, 1], [1, 1]])
    S = np.array([[0.9, 0.1], [0.2, 0.3], [0.8, 0.7]])
    assert recall_on_subset(Y, S, np.array([True, True, True])) == 0.75


def test_save_load_roundtrip(moderator, tmp_path):
    p = moderator.save(tmp_path / "m.joblib")
    m2 = Moderator.load(p)
    text = "Pay me by bank transfer instead of checkout"
    assert m2.moderate(text)["scores"] == moderator.moderate(text)["scores"]

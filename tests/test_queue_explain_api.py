from types import SimpleNamespace

from fastapi.testclient import TestClient

from moderation.api import create_app
from moderation.cli import main as cli_main
from moderation.explain import AnthropicExplainer, OfflineExplainer, get_explainer
from moderation.queue_sim import QueueConfig, capacity_sweep, simulate_queue


def _toy():
    decisions = ["auto_approve"] * 50 + ["human_review"] * 40 + ["auto_remove"] * 10
    priorities = [0.0] * 50 + [1.0 + (i % 3) for i in range(40)] + [3.0] * 10
    violating = [False] * 50 + [True] * 40 + [True] * 8 + [False] * 2
    return decisions, priorities, violating


def test_queue_is_deterministic():
    d, p, v = _toy()
    a = simulate_queue(d, p, v, QueueConfig(daily_volume=2000))
    b = simulate_queue(d, p, v, QueueConfig(daily_volume=2000))
    assert a.summary() == b.summary()


def test_queue_conservation():
    d, p, v = _toy()
    r = simulate_queue(d, p, v, QueueConfig(daily_volume=3000, moderators=1, items_per_hour=20))
    assert r.reviewed + r.backlog_end == r.routed["human_review"]
    assert sum(r.routed.values()) == 3000
    assert r.reviewed <= 1 * 20 * 24 + 1


def test_more_moderators_never_worse():
    d, p, v = _toy()
    sweep = capacity_sweep(d, p, v, [1, 2, 4, 8], QueueConfig(daily_volume=4000, items_per_hour=20))
    breaches = [s.sla_breach_pct for s in sweep]
    assert breaches == sorted(breaches, reverse=True)
    assert sweep[-1].backlog_end == 0


def test_appeals_only_overturn_wrong_removals():
    d, p, v = _toy()
    r = simulate_queue(d, p, v, QueueConfig(daily_volume=5000))
    assert r.appeals_overturned <= r.true_false_removals
    assert r.appeals >= r.appeals_overturned


def test_offline_explainer_deterministic(moderator):
    text = "Text me at 555-0142 and we can skip the site fees."
    r = moderator.moderate(text, explain=False)
    e = OfflineExplainer()
    assert e.explain(text, r) == e.explain(text, r)
    assert "Off-platform payment" in e.explain(text, r)


def test_default_explainer_is_offline(monkeypatch):
    monkeypatch.delenv("MODERATION_LLM_MODE", raising=False)
    assert get_explainer().mode == "offline"


class _FakeMessages:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response, error, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def _fake_client(messages):
    return SimpleNamespace(beta=SimpleNamespace(messages=messages))


def test_anthropic_adapter_uses_response_text(moderator):
    resp = SimpleNamespace(stop_reason="end_turn",
                           content=[SimpleNamespace(type="text", text="Your post asks for payment off the site.")])
    msgs = _fake_client_msgs = _FakeMessages(response=resp)
    ex = AnthropicExplainer(client=_fake_client(msgs))
    r = moderator.moderate("Pay me by bank transfer instead of checkout", explain=False)
    assert ex.explain("Pay me by bank transfer instead of checkout", r) == "Your post asks for payment off the site."
    call = _fake_client_msgs.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["fallbacks"] == "default"
    assert "<post>" in call["messages"][0]["content"]


def test_anthropic_adapter_falls_back_on_error_and_refusal(moderator):
    text = "Pay me by bank transfer instead of checkout"
    r = moderator.moderate(text, explain=False)
    offline = OfflineExplainer().explain(text, r)
    err = AnthropicExplainer(client=_fake_client(_FakeMessages(error=RuntimeError("no network"))))
    assert err.explain(text, r) == offline
    refused = AnthropicExplainer(client=_fake_client(_FakeMessages(
        response=SimpleNamespace(stop_reason="refusal", content=[]))))
    assert refused.explain(text, r) == offline


def test_api_moderate_and_health(moderator):
    client = TestClient(create_app(moderator))
    assert client.get("/health").json() == {"status": "ok"}
    res = client.post("/moderate", json={"text": "Is the guitar still available? I can pick it up Friday."})
    assert res.status_code == 200
    body = res.json()
    assert body["decision"] == "auto_approve"
    assert body["explainer_mode"] == "offline"
    assert set(body["scores"]) == {"spam", "scam", "harassment", "offplatform_payment", "self_promotion"}


def test_api_rejects_empty_text(moderator):
    client = TestClient(create_app(moderator))
    assert client.post("/moderate", json={"text": ""}).status_code == 422
    assert client.post("/moderate", json={"text": "   "}).status_code == 422


def test_api_policy_endpoint(moderator):
    client = TestClient(create_app(moderator))
    pol = client.get("/policy").json()
    assert pol["self_promotion"]["remove"] is None


def test_cli_generate_and_moderate(tmp_path, moderator, capsys):
    out = tmp_path / "p.csv"
    cli_main(["generate", "--n", "25", "--out", str(out)])
    assert out.exists()
    model_path = moderator.save(tmp_path / "m.joblib")
    cli_main(["moderate", "fr33 m0ney at quickcash-now dot example", "--model", str(model_path)])
    printed = capsys.readouterr().out
    assert '"decision"' in printed and '"explainer_mode": "offline"' in printed

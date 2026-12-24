"""FastAPI service: POST /moderate, GET /health, GET /policy.

Run:  uvicorn moderation.api:app --port 8000
The model is loaded from artifacts/moderator.joblib, or trained on synthetic
data at startup if that file does not exist (takes a few seconds).
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .explain import get_explainer
from .pipeline import Moderator, train_moderator

DEFAULT_ARTIFACT = Path(__file__).resolve().parent.parent / "artifacts" / "moderator.joblib"


class ModerateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    explain: bool = True


class ModerateResponse(BaseModel):
    decision: str
    flagged_labels: list[str]
    remove_labels: list[str]
    priority: float
    scores: dict[str, float]
    rule_hits: list[str]
    normalized_text: str
    transforms: list[str]
    explanation: str | None = None
    explainer_mode: str | None = None


def load_or_train(path: Path = DEFAULT_ARTIFACT) -> Moderator:
    if path.exists():
        return Moderator.load(path)
    moderator, _ = train_moderator()
    moderator.save(path)
    return moderator


def create_app(moderator: Moderator | None = None) -> FastAPI:
    app = FastAPI(title="Content Moderation Classifier + Review Queue", version="1.0.0")
    state: dict = {"moderator": moderator}

    def get() -> Moderator:
        if state["moderator"] is None:
            path = Path(os.environ.get("MODERATION_ARTIFACT", DEFAULT_ARTIFACT))
            state["moderator"] = load_or_train(path)
            state["moderator"].explainer = get_explainer()
        return state["moderator"]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/policy")
    def policy() -> dict:
        return get().policy.to_dict()

    @app.post("/moderate", response_model=ModerateResponse)
    def moderate(req: ModerateRequest) -> dict:
        if not req.text.strip():
            raise HTTPException(status_code=422, detail="text is empty")
        result = get().moderate(req.text, explain=req.explain)
        result.pop("thresholds", None)
        return result

    return app


app = create_app()

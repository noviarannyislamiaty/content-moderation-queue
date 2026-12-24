"""Multi-label classifier: TF-IDF word + char n-grams -> sigmoid-calibrated linear SVM per label."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import FeatureUnion

from .config import LABELS
from .normalize import normalize_text


def _identity(text: str) -> str:
    return text


class MultiLabelModel:
    """One sigmoid-calibrated linear SVM per label on a shared TF-IDF space."""

    def __init__(self, use_normalization: bool = True, C: float = 0.5, cv: int = 3,
                 seed: int = 0):
        self.use_normalization = use_normalization
        self.C = C
        self.cv = cv
        self.seed = seed
        self.labels = list(LABELS)
        self.vectorizer: FeatureUnion | None = None
        self.models: dict[str, CalibratedClassifierCV] = {}

    def _prep(self, texts: list[str]) -> list[str]:
        if self.use_normalization:
            return [normalize_text(t) for t in texts]
        return [t.lower() for t in texts]

    def fit(self, texts: list[str], Y: np.ndarray) -> "MultiLabelModel":
        Y = np.asarray(Y)
        self.vectorizer = FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                     sublinear_tf=True, token_pattern=r"(?u)\b\w[\w'.-]*\b")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                     sublinear_tf=True, max_features=40000)),
        ])
        X = self.vectorizer.fit_transform(self._prep(texts))
        for j, label in enumerate(self.labels):
            y = Y[:, j]
            base = LinearSVC(C=self.C, class_weight="balanced", max_iter=5000,
                             random_state=self.seed)
            clf = CalibratedClassifierCV(base, method="sigmoid", cv=self.cv)
            clf.fit(X, y)
            self.models[label] = clf
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if self.vectorizer is None:
            raise RuntimeError("model is not fitted")
        X = self.vectorizer.transform(self._prep(texts))
        return np.column_stack([self.models[l].predict_proba(X)[:, 1] for l in self.labels])

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> "MultiLabelModel":
        return joblib.load(path)


def labels_matrix(rows: list[dict]) -> np.ndarray:
    return np.array([[int(r[l]) for l in LABELS] for r in rows])

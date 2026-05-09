"""
Sentiment classifier — training and evaluation.

Uses a TF-IDF vectoriser + Logistic Regression baseline (no external DL
dependencies required). The architecture is intentionally modular: swap
`build_model()` for a transformer fine-tune if needed.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from preprocessor import TextSample, LABEL_NAMES

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Minimal TF-IDF + Logistic Regression (no sklearn dependency)
# ---------------------------------------------------------------------------
# We implement a lightweight version from scratch so the project has no
# heavy dependencies and the logic is fully transparent for interviews.

import math


class TFIDFVectoriser:
    """Bag-of-words TF-IDF vectoriser built from scratch."""

    def __init__(self, max_features: int = 2000, min_df: int = 1):
        self.max_features = max_features
        self.min_df = min_df
        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}

    def fit(self, token_lists: list[list[str]]) -> "TFIDFVectoriser":
        n_docs = len(token_lists)
        df: Counter = Counter()
        for tokens in token_lists:
            df.update(set(tokens))

        # Filter by min_df, then rank by df
        filtered = {w: c for w, c in df.items() if c >= self.min_df}
        top_words = sorted(filtered, key=lambda w: filtered[w], reverse=True)[
            : self.max_features
        ]
        self.vocab = {w: i for i, w in enumerate(top_words)}
        self.idf = {
            w: math.log((n_docs + 1) / (filtered[w] + 1)) + 1
            for w in top_words
        }
        return self

    def transform(self, token_lists: list[list[str]]) -> list[list[float]]:
        vectors = []
        for tokens in token_lists:
            tf: Counter = Counter(tokens)
            total = len(tokens) or 1
            vec = [0.0] * len(self.vocab)
            for word, idx in self.vocab.items():
                if word in tf:
                    tfidf = (tf[word] / total) * self.idf.get(word, 1.0)
                    vec[idx] = tfidf
            vectors.append(vec)
        return vectors

    def fit_transform(self, token_lists: list[list[str]]) -> list[list[float]]:
        return self.fit(token_lists).transform(token_lists)


class LogisticRegression:
    """
    Multi-class logistic regression using one-vs-rest, trained with gradient descent.
    Supports 3-class sentiment (negative=0, neutral=1, positive=2).
    """

    def __init__(self, lr: float = 0.1, n_epochs: int = 100, lambda_reg: float = 0.01):
        self.lr = lr
        self.n_epochs = n_epochs
        self.lambda_reg = lambda_reg
        self.weights: list[list[float]] = []
        self.biases: list[float] = []
        self.n_classes = 0

    @staticmethod
    def _sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-500, min(500, z))))

    def _dot(self, w: list[float], x: list[float]) -> float:
        return sum(wi * xi for wi, xi in zip(w, x))

    def fit(
        self, X: list[list[float]], y: list[int], n_classes: int = 3
    ) -> "LogisticRegression":
        self.n_classes = n_classes
        n_features = len(X[0]) if X else 0

        # Initialise weights to zero
        self.weights = [[0.0] * n_features for _ in range(n_classes)]
        self.biases = [0.0] * n_classes

        for _ in range(self.n_epochs):
            for k in range(n_classes):
                # Binary labels for class k (one-vs-rest)
                y_k = [1 if yi == k else 0 for yi in y]
                for i, (xi, yi_k) in enumerate(zip(X, y_k)):
                    z = self._dot(self.weights[k], xi) + self.biases[k]
                    pred = self._sigmoid(z)
                    error = pred - yi_k
                    # Gradient update with L2 regularisation
                    for j in range(n_features):
                        self.weights[k][j] -= self.lr * (
                            error * xi[j] + self.lambda_reg * self.weights[k][j]
                        )
                    self.biases[k] -= self.lr * error

        return self

    def predict_proba(self, X: list[list[float]]) -> list[list[float]]:
        proba = []
        for xi in X:
            scores = [
                self._sigmoid(self._dot(self.weights[k], xi) + self.biases[k])
                for k in range(self.n_classes)
            ]
            total = sum(scores) or 1.0
            proba.append([s / total for s in scores])
        return proba

    def predict(self, X: list[list[float]]) -> list[int]:
        return [proba.index(max(proba)) for proba in self.predict_proba(X)]


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

@dataclass
class EvaluationReport:
    accuracy: float
    per_class_precision: dict[str, float]
    per_class_recall: dict[str, float]
    per_class_f1: dict[str, float]
    macro_f1: float
    confusion_matrix: dict[str, dict[str, int]]
    n_samples: int
    class_support: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"\nEvaluation Report ({self.n_samples} samples)",
            f"  Accuracy  : {self.accuracy:.2%}",
            f"  Macro F1  : {self.macro_f1:.2%}",
            "",
            f"  {'Class':<12} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>9}",
            f"  {'-'*50}",
        ]
        for label in sorted(self.per_class_precision):
            lines.append(
                f"  {label:<12} "
                f"{self.per_class_precision[label]:>10.2%} "
                f"{self.per_class_recall[label]:>8.2%} "
                f"{self.per_class_f1[label]:>8.2%} "
                f"{self.class_support.get(label, 0):>9}"
            )
        return "\n".join(lines)


def compute_metrics(
    y_true: list[int], y_pred: list[int], n_classes: int = 3
) -> EvaluationReport:
    # Accuracy
    accuracy = sum(yt == yp for yt, yp in zip(y_true, y_pred)) / len(y_true)

    # Per-class TP / FP / FN
    tp = [0] * n_classes
    fp = [0] * n_classes
    fn = [0] * n_classes
    confusion: dict[str, dict[str, int]] = {
        LABEL_NAMES[k]: {LABEL_NAMES[j]: 0 for j in range(n_classes)}
        for k in range(n_classes)
    }

    for yt, yp in zip(y_true, y_pred):
        confusion[LABEL_NAMES[yt]][LABEL_NAMES[yp]] += 1
        if yt == yp:
            tp[yt] += 1
        else:
            fp[yp] += 1
            fn[yt] += 1

    support = Counter(y_true)
    precision, recall, f1 = {}, {}, {}
    for k in range(n_classes):
        name = LABEL_NAMES[k]
        p = tp[k] / (tp[k] + fp[k]) if (tp[k] + fp[k]) > 0 else 0.0
        r = tp[k] / (tp[k] + fn[k]) if (tp[k] + fn[k]) > 0 else 0.0
        precision[name] = round(p, 4)
        recall[name] = round(r, 4)
        f1[name] = round(2 * p * r / (p + r) if (p + r) > 0 else 0.0, 4)

    macro_f1 = round(sum(f1.values()) / n_classes, 4)

    return EvaluationReport(
        accuracy=round(accuracy, 4),
        per_class_precision=precision,
        per_class_recall=recall,
        per_class_f1=f1,
        macro_f1=macro_f1,
        confusion_matrix=confusion,
        n_samples=len(y_true),
        class_support={LABEL_NAMES[k]: support[k] for k in range(n_classes)},
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class SentimentPipeline:
    """
    End-to-end sentiment analysis pipeline.

    Usage
    -----
    pipeline = SentimentPipeline()
    pipeline.train(train_samples)
    report = pipeline.evaluate(test_samples)
    label = pipeline.predict_one("This product is amazing!")
    """

    def __init__(self, max_features: int = 2000, lr: float = 0.1, n_epochs: int = 50):
        self.vectoriser = TFIDFVectoriser(max_features=max_features)
        self.model = LogisticRegression(lr=lr, n_epochs=n_epochs)
        self._fitted = False

    def train(self, samples: list[TextSample]) -> None:
        token_lists = [s.tokens or [] for s in samples]
        labels = [s.label_id for s in samples]
        X = self.vectoriser.fit_transform(token_lists)
        self.model.fit(X, labels)
        self._fitted = True
        logger.info("Model trained on %d samples, vocab size %d", len(samples), len(self.vectoriser.vocab))

    def evaluate(self, samples: list[TextSample]) -> EvaluationReport:
        assert self._fitted, "Call train() before evaluate()"
        X = self.vectoriser.transform([s.tokens or [] for s in samples])
        y_pred = self.model.predict(X)
        y_true = [s.label_id for s in samples]
        return compute_metrics(y_true, y_pred)

    def predict_one(self, tokens: list[str]) -> tuple[str, float]:
        """Return (label, confidence) for a single tokenised text."""
        assert self._fitted, "Call train() before predict_one()"
        X = self.vectoriser.transform([tokens])
        proba = self.model.predict_proba(X)[0]
        pred_id = proba.index(max(proba))
        return LABEL_NAMES[pred_id], round(max(proba), 4)

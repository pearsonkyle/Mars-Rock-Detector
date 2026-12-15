"""Patch classifier for rock shadows."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import __version__
from .features import shadow_features, window_size
from .gate import LinearGate


@dataclass
class RockClassifier:
    """Gradient-boosted classifier on z-scored patches plus shadow features.

    The estimator is held by composition so it can be swapped without
    changing the inference code.
    """

    threshold: float = 0.5
    random_state: int = 0
    estimator: HistGradientBoostingClassifier = field(default=None)  # type: ignore[assignment]
    window: int = 0
    gate_recall: float = 0.99
    gate: LinearGate | None = None
    version: str = __version__

    def __post_init__(self) -> None:
        if self.estimator is None:
            self.estimator = HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.08,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                class_weight="balanced",
                early_stopping=True,
                validation_fraction=0.15,
                random_state=self.random_state,
            )

    def fit(self, patches: np.ndarray, labels: np.ndarray) -> RockClassifier:
        """Fit on flattened square patches and binary labels (1 = rock)."""
        patches = np.asarray(patches, dtype=np.float32)
        labels = np.asarray(labels).astype(int)
        if len(patches) != len(labels):
            raise ValueError("patches and labels differ in length")
        if set(np.unique(labels)) - {0, 1}:
            raise ValueError("labels must be 0 or 1")
        self.window = window_size(patches.shape[1])
        self.estimator.fit(shadow_features(patches), labels)
        self.gate = LinearGate.fit(patches, labels, recall=self.gate_recall, random_state=self.random_state)
        return self

    def predict_proba(self, patches: np.ndarray) -> np.ndarray:
        """Return the probability that each patch is centred on a rock."""
        patches = np.asarray(patches, dtype=np.float32)
        if patches.shape[1] != self.window**2:
            raise ValueError(f"expected {self.window**2} pixels per patch, got {patches.shape[1]}")
        if len(patches) == 0:
            return np.zeros(0, dtype=np.float32)
        return self.estimator.predict_proba(shadow_features(patches))[:, 1].astype(np.float32)

    def predict(self, patches: np.ndarray) -> np.ndarray:
        """Return a boolean rock prediction for each patch."""
        return self.predict_proba(patches) >= self.threshold

    def save(self, path: str | Path) -> None:
        """Write the classifier to ``path`` with joblib."""
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> RockClassifier:
        """Load a classifier written by :meth:`save`."""
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"{path} does not contain a RockClassifier")
        return obj

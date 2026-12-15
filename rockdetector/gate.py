"""Cheap first stage of the detector cascade.

A logistic regression on z-scored windows is linear in the pixels, so its
score for every pixel of an image is one correlation plus two box filters.
Pixels that fail it, or whose darkest central pixel is not clearly darker
than the window mean, are never sent to the slower second stage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import correlate, minimum_filter, uniform_filter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from .features import EPS, window_size, zscore_patches


@dataclass
class LinearGate:
    """Recall-tuned linear prefilter with a dark-centre test."""

    weights: np.ndarray
    intercept: float
    score_threshold: float
    min_z: float = -1.0
    centre: int = 5

    @classmethod
    def fit(
        cls,
        patches: np.ndarray,
        labels: np.ndarray,
        recall: float = 0.99,
        min_z: float = -1.0,
        centre: int = 5,
        random_state: int = 0,
    ) -> LinearGate:
        """Fit on flattened patches and set the score threshold for ``recall``."""
        if not 0.0 < recall < 1.0:
            raise ValueError("recall must be between 0 and 1")
        ws = window_size(np.asarray(patches).shape[1])
        z = zscore_patches(patches)
        labels = np.asarray(labels).astype(int)
        model = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=random_state)
        model.set_params(**_regularisation(model, 10.0))
        cv_scores = cross_val_predict(model, z, labels, cv=5, method="decision_function")
        model.fit(z, labels)
        threshold = float(np.quantile(cv_scores[labels == 1], 1.0 - recall))
        return cls(
            weights=model.coef_[0].reshape(ws, ws).astype(np.float32),
            intercept=float(model.intercept_[0]),
            score_threshold=threshold,
            min_z=min_z,
            centre=centre,
        )

    @property
    def window(self) -> int:
        return int(self.weights.shape[0])

    def score_image(self, image: np.ndarray) -> np.ndarray:
        """Logistic-regression decision value for the window at every pixel."""
        img = np.asarray(image, dtype=np.float32)
        mean, std = local_mean_std(img, self.window)
        corr = correlate(img, self.weights, mode="reflect")
        return (corr - mean * self.weights.sum()) / (std + EPS) + self.intercept

    def candidates(self, image: np.ndarray) -> np.ndarray:
        """Boolean map of pixels worth sending to the second stage."""
        img = np.asarray(image, dtype=np.float32)
        mean, std = local_mean_std(img, self.window)
        corr = correlate(img, self.weights, mode="reflect")
        score = (corr - mean * self.weights.sum()) / (std + EPS) + self.intercept
        dark = (minimum_filter(img, self.centre, mode="reflect") - mean) / (std + EPS)
        return (score >= self.score_threshold) & (dark < self.min_z)


def local_mean_std(image: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and population standard deviation in a ``size`` x ``size`` box."""
    img = np.asarray(image, dtype=np.float64)
    mean = uniform_filter(img, size, mode="reflect")
    sq = uniform_filter(img * img, size, mode="reflect")
    std = np.sqrt(np.maximum(sq - mean * mean, 0.0))
    return mean.astype(np.float32), std.astype(np.float32)


def _regularisation(model: LogisticRegression, strength: float) -> dict[str, float]:
    """Return the keyword that sets L2 strength on this scikit-learn version."""
    params = model.get_params()
    if "alpha" in params:
        return {"alpha": strength}
    return {"C": 1.0 / strength}

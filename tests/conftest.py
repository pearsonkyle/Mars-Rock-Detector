import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _patch(rng: np.random.Generator, rock: bool, ws: int = 11) -> np.ndarray:
    p = 150 + rng.normal(0, 4, (ws, ws))
    if rock:
        r, c = rng.integers(ws // 2 - 1, ws // 2 + 2, 2)
        p[r - 1 : r + 2, c : c + 3] -= 60
        p[r - 1 : r + 2, c - 1] += 25
    return p.ravel()


@pytest.fixture(scope="session")
def toy_patches() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    labels = np.r_[np.ones(300), np.zeros(600)].astype(int)
    patches = np.array([_patch(rng, bool(y)) for y in labels], dtype=np.float32)
    return patches, labels


@pytest.fixture(scope="session")
def toy_model(toy_patches):
    from rockdetector.classifier import RockClassifier

    patches, labels = toy_patches
    return RockClassifier(random_state=0).fit(patches, labels)


@pytest.fixture()
def toy_scene() -> tuple[np.ndarray, list[tuple[int, int]]]:
    """A 300x300 noisy scene with 3x3 dark shadows at known positions."""
    rng = np.random.default_rng(1)
    img = 150 + rng.normal(0, 4, (300, 300))
    rocks = [(40, 40), (40, 127), (128, 128), (200, 255), (255, 60), (127, 200)]
    for r, c in rocks:
        img[r - 1 : r + 2, c - 1 : c + 2] -= 60
        img[r - 1 : r + 2, c - 2] += 25
    return img.astype(np.float32), rocks

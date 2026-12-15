import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from rockdetector.classifier import RockClassifier


def test_classifier_separates_toy_data(toy_model, toy_patches):
    patches, labels = toy_patches
    assert roc_auc_score(labels, toy_model.predict_proba(patches)) > 0.95


def test_gate_keeps_most_rocks(toy_model, toy_patches):
    patches, labels = toy_patches
    z = toy_model.gate
    assert z is not None
    scores = []
    for p in patches[labels == 1][:100]:
        img = p.reshape(11, 11)
        scores.append(z.candidates(img)[5, 5] or z.candidates(img).any())
    assert np.mean(scores) > 0.9


def test_gate_matches_patchwise_logistic(toy_model):
    from numpy.lib.stride_tricks import sliding_window_view

    from rockdetector.features import zscore_patches

    rng = np.random.default_rng(3)
    img = (150 + rng.normal(0, 5, (40, 40))).astype(np.float32)
    gate = toy_model.gate
    score = gate.score_image(img)
    patches = sliding_window_view(img, (11, 11)).reshape(-1, 121)
    direct = zscore_patches(patches) @ gate.weights.ravel() + gate.intercept
    assert np.allclose(score[5:-5, 5:-5].ravel(), direct, atol=1e-2)


def test_save_load_roundtrip(tmp_path, toy_model, toy_patches):
    patches, _ = toy_patches
    path = tmp_path / "m.joblib"
    toy_model.save(path)
    loaded = RockClassifier.load(path)
    assert np.allclose(loaded.predict_proba(patches[:20]), toy_model.predict_proba(patches[:20]))


def test_seeded_training_is_deterministic(toy_patches):
    patches, labels = toy_patches
    a = RockClassifier(random_state=5).fit(patches, labels).predict_proba(patches[:30])
    b = RockClassifier(random_state=5).fit(patches, labels).predict_proba(patches[:30])
    assert np.array_equal(a, b)


def test_rejects_bad_input(toy_model):
    with pytest.raises(ValueError):
        RockClassifier().fit(np.zeros((4, 121)), np.array([0, 1, 2, 0]))
    with pytest.raises(ValueError):
        toy_model.predict_proba(np.zeros((3, 100)))

import json

import numpy as np

from rockdetector.export import export_model, predict_from_export
from rockdetector.features import shadow_features


def test_export_round_trips_probabilities(toy_model, toy_patches) -> None:
    doc = export_model(toy_model)
    doc = json.loads(json.dumps(doc))  # must survive JSON
    x, _ = toy_patches
    got = predict_from_export(doc, shadow_features(x.astype(np.float32)))
    want = toy_model.predict_proba(x)
    np.testing.assert_allclose(got, want, atol=1e-5)


def test_export_carries_gate_and_metadata(toy_model) -> None:
    doc = export_model(toy_model)
    assert doc["window"] == toy_model.window
    assert doc["threshold"] == toy_model.threshold
    assert len(doc["gate"]["weights"]) == toy_model.window**2
    assert doc["format"] == "rockdetector-trees/1"
    keys = {"feature", "threshold", "left", "right", "value", "leaf", "missing_left"}
    assert all(set(t) >= keys for t in doc["trees"])


def test_handles_nan_features(toy_model, toy_patches) -> None:
    doc = export_model(toy_model)
    x, _ = toy_patches
    f = shadow_features(x[:20].astype(np.float32))
    f[:, 3] = np.nan
    np.testing.assert_allclose(
        predict_from_export(doc, f), toy_model.estimator.predict_proba(f)[:, 1], atol=1e-5
    )


def test_cli_export(tmp_path, toy_model) -> None:
    from rockdetector.cli import main

    model = tmp_path / "m.joblib"
    toy_model.save(model)
    out = tmp_path / "web" / "model.json"
    main(["export", "--model", str(model), "-o", str(out)])
    assert json.loads(out.read_text())["format"] == "rockdetector-trees/1"

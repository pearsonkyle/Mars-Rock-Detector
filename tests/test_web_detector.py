"""The browser detector (web/detector.js) gives the same rocks as the Python pipeline."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rockdetector.classifier import RockClassifier
from rockdetector.export import write_export
from rockdetector.labels import ImageGeometry
from rockdetector.pipeline import find_rocks

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
MODEL = ROOT / "models" / "rock_hgb.joblib"
CASES = {
    "PSP_001410_2210": ImageGeometry(0.2504, 49.26, 167.32),
    "ESP_046707_2220": ImageGeometry(0.2504, 62.43, 149.22),
}

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not MODEL.exists(), reason="needs node and the model"
)


def run_js(img: np.ndarray, model_json: Path, geometry: ImageGeometry, tmp: Path) -> pd.DataFrame:
    f32 = tmp / "img.f32"
    img.astype(np.float32).tofile(f32)
    geo = tmp / "geo.json"
    geo.write_text(
        json.dumps(
            {
                "scale_m": geometry.scale_m,
                "incidence_deg": geometry.incidence_deg,
                "sub_solar_azimuth_deg": geometry.sub_solar_azimuth_deg,
            }
        )
    )
    out = tmp / "rocks.json"
    h, w = img.shape
    subprocess.run(
        [
            "node",
            str(ROOT / "tests" / "web_runner.mjs"),
            str(f32),
            str(w),
            str(h),
            str(model_json),
            str(geo),
            str(out),
        ],
        check=True,
        timeout=600,
    )
    return pd.DataFrame(json.loads(out.read_text()))


@pytest.fixture(scope="module")
def model_json(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("model") / "model.json"
    write_export(MODEL, path)
    return path


@pytest.mark.parametrize("scene", sorted(CASES))
def test_browser_detector_matches_python(scene: str, model_json: Path, tmp_path: Path) -> None:
    img = np.load(FIXTURES / f"{scene}_crop320.npy").astype(np.float32)
    img[:40, :60] = 0  # a nodata corner, as at a HiRISE image edge
    geometry = CASES[scene]
    py = find_rocks(img, RockClassifier.load(MODEL), geometry, tile=4096)
    js = run_js(img, model_json, geometry, tmp_path)
    assert len(py) > 20
    # Matched by centroid: float32 rounding may flip a pixel or two right at a threshold, nothing more.
    key = lambda df: set(zip(df["row"].round(3), df["col"].round(3)))  # noqa: E731
    same = key(py) & key(js)
    assert len(same) >= 0.98 * max(len(py), len(js))
    merged = py.round({"row": 3, "col": 3}).merge(
        js.round({"row": 3, "col": 3}), on=["row", "col"], suffixes=("_py", "_js")
    )
    for col in ("diameter_m", "height_m", "area_px"):
        np.testing.assert_allclose(merged[f"{col}_py"], merged[f"{col}_js"], rtol=1e-6)
    np.testing.assert_allclose(merged["prob_py"], merged["prob_js"], atol=1e-4)

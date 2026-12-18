import math

import numpy as np
import pytest

from rockdetector.labels import ImageGeometry
from rockdetector.pipeline import find_rocks
from rockdetector.shadows import ShadowParams, measure_shadows


def test_find_rocks_recovers_planted_rocks(toy_model, toy_scene):
    img, rocks = toy_scene
    geo = ImageGeometry(scale_m=0.25, incidence_deg=45.0, sub_solar_azimuth_deg=180.0)
    df = find_rocks(img, toy_model, geo, ShadowParams(background_size=21, max_area_px=200), tile=128)
    found = 0
    for r, c in rocks:
        d = np.hypot(df["row"] - r, df["col"] - c)
        found += int((d < 3).any())
    assert found == len(rocks)
    assert len(df) <= len(rocks) + 1


def test_find_rocks_is_tile_independent(toy_model, toy_scene):
    img, _ = toy_scene
    geo = ImageGeometry(scale_m=0.25, incidence_deg=45.0, sub_solar_azimuth_deg=180.0)
    params = ShadowParams(background_size=21, max_area_px=200)
    a = find_rocks(img, toy_model, geo, params, tile=1024).sort_values(["row", "col"]).reset_index(drop=True)
    b = find_rocks(img, toy_model, geo, params, tile=64).sort_values(["row", "col"]).reset_index(drop=True)
    assert len(a) == len(b)
    assert np.allclose(a[["row", "col", "area_px"]], b[["row", "col", "area_px"]])


def test_measure_uses_sun_direction():
    labels = np.zeros((20, 20), dtype=int)
    labels[5:7, 4:12] = 1  # shadow 8 px long in +col, 2 px wide
    ids = np.array([1])
    z = np.full(labels.shape, -3.0)
    prob = np.ones(labels.shape)
    # sun at 180 deg (to the left) casts shadows toward +col
    geo = ImageGeometry(scale_m=0.5, incidence_deg=45.0, sub_solar_azimuth_deg=180.0)
    df = measure_shadows(labels, ids, z, prob, geo)
    assert df.loc[0, "length_px"] == pytest.approx(8)
    assert df.loc[0, "width_px"] == pytest.approx(2)
    assert df.loc[0, "diameter_m"] == pytest.approx(1.0)
    assert df.loc[0, "height_m"] == pytest.approx(8 * 0.5 / math.tan(math.radians(45)))


def test_measure_without_sun_gives_nan_height():
    labels = np.zeros((10, 10), dtype=int)
    labels[2:5, 2:5] = 1
    df = measure_shadows(
        labels, np.array([1]), np.full((10, 10), -3.0), np.ones((10, 10)), ImageGeometry(0.25)
    )
    assert np.isnan(df.loc[0, "height_m"])
    assert df.loc[0, "area_m2"] == pytest.approx(9 * 0.0625)


def test_support_restriction_does_not_change_result(toy_model, toy_scene):
    from rockdetector.inference import probability_tile
    from rockdetector.shadows import classifier_support, segment_shadows, shadow_zscore

    img, _ = toy_scene
    params = ShadowParams(background_size=21, max_area_px=200)
    z = shadow_zscore(img, params)
    full = probability_tile(img, toy_model)
    limited = probability_tile(img, toy_model, where=classifier_support(z, params))
    la, ia, _ = segment_shadows(img, full, params, z=z)
    lb, ib, _ = segment_shadows(img, limited, params, z=z)
    assert np.array_equal(np.isin(la, ia), np.isin(lb, ib))


def test_elongation_separates_streaks_from_blobs():
    from rockdetector.shadows import elongation

    labels = np.zeros((40, 40), dtype=int)
    labels[5:8, 5:8] = 1
    labels[10:30, 20:22] = 2
    e = elongation(labels, np.array([1, 2]))
    assert e[0] == pytest.approx(1.0, abs=0.01)
    assert e[1] > 5


def test_parallel_matches_serial(tmp_path, toy_model, toy_scene):
    img, _ = toy_scene
    path = tmp_path / "scene.npy"
    np.save(path, img)
    mm = np.load(path, mmap_mode="r")
    geo = ImageGeometry(scale_m=0.25, incidence_deg=45.0, sub_solar_azimuth_deg=180.0)
    params = ShadowParams(background_size=21, max_area_px=200)
    a = find_rocks(mm, toy_model, geo, params, tile=96).sort_values(["row", "col"]).reset_index(drop=True)
    mask = np.zeros(img.shape, np.uint8)
    b = find_rocks(mm, toy_model, geo, params, tile=96, workers=2, shadow_mask=mask)
    b = b.sort_values(["row", "col"]).reset_index(drop=True)
    assert len(a) == len(b) and np.allclose(a[["row", "col"]], b[["row", "col"]])
    assert mask.max() == 255

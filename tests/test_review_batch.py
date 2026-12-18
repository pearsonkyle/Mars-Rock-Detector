"""Review-batch selection: new candidates only, stratified by why they are worth a look."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from review_batch import SMALL_D_M, already_seen, pick_reviews, pick_small  # noqa: E402


def _rocks(n: int, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row": rng.uniform(200, 9800, n),
            "col": rng.uniform(200, 9800, n),
            "prob": rng.uniform(0.5, 1.0, n),
            "diameter_m": rng.uniform(0.6, 3.0, n),
            "pmax": rng.uniform(0.9, 1.0, n),
            "edge_w": rng.uniform(0, 4, n),
            "contrast": rng.uniform(0.05, 0.6, n),
            "level": rng.choice([1, 2], n),
            "region": rng.choice(["brain_coral", "outside"], n),
        }
    )


def test_already_seen_matches_within_radius_only():
    seen = {"S": np.array([[100.0, 100.0], [500.0, 500.0]])}
    df = pd.DataFrame({"row": [102.0, 300.0, 499.0], "col": [101.0, 300.0, 503.0]})
    assert already_seen(df, "S", seen, radius_px=4).tolist() == [True, False, True]
    assert not already_seen(df, "other", seen).any()


def test_pick_reviews_skips_seen_and_tags_reasons():
    rng = np.random.default_rng(0)
    df = _rocks(3000, rng)
    seen = {"S": df[["row", "col"]].to_numpy()[:1000]}
    out = pick_reviews(df, "S", seen, rng, n_threshold=6, n_big=3, n_random=5)
    assert set(out.reason) <= {"near threshold", "big rock", "random check"}
    assert (out.reason == "near threshold").sum() == 6
    assert (out.reason == "random check").sum() == 5
    assert out[out.reason == "near threshold"].prob.max() < 0.7
    assert (out[out.reason == "big rock"].diameter_m >= 1.5).all()
    assert not already_seen(out, "S", seen).any()
    assert not out.duplicated(["row", "col"]).any()


def test_pick_reviews_balances_inside_and_outside():
    rng = np.random.default_rng(1)
    out = pick_reviews(_rocks(3000, rng), "S", {}, rng, n_threshold=6, n_big=0, n_random=0)
    assert (out.region == "brain_coral").sum() == 3


def test_write_sprite_places_each_chip(tmp_path):
    import cv2
    from review_batch import CHIP, write_sprite

    cands = [{"_chip": np.full((CHIP, CHIP), v, np.uint8)} for v in (10, 20, 30)]
    name = write_sprite(cands, tmp_path / "s.png")
    sheet = cv2.imread(str(tmp_path / name), cv2.IMREAD_GRAYSCALE)
    assert sheet.shape == (2 * CHIP, 2 * CHIP)
    for c, v in zip(cands, (10, 20, 30), strict=True):
        assert "_chip" not in c
        assert sheet[c["sprite_y"] + 5, c["sprite_x"] + 5] == v


def test_pick_small_keeps_small_unseen_rocks_and_tags_reasons():
    rng = np.random.default_rng(2)
    df = _rocks(4000, rng)
    seen = {"S": df[["row", "col"]].to_numpy()[:1500]}
    out = pick_small(df, "S", seen, rng, n_threshold=6, n_faint=4, n_random=4)
    assert set(out.reason) == {"small, near threshold", "small, faint", "small, random check"}
    assert (out.diameter_m < SMALL_D_M).all() and (out.diameter_m >= 0.75).all()
    assert (out[out.reason == "small, near threshold"].prob < 0.7).all()
    assert len(out) == 14
    assert not already_seen(out, "S", seen).any()
    assert not out.duplicated(["row", "col"]).any()


def test_pick_small_faint_rocks_have_the_lowest_contrast():
    rng = np.random.default_rng(3)
    df = _rocks(4000, rng)
    out = pick_small(df, "S", {}, rng, n_threshold=0, n_faint=4, n_random=0)
    small = df[(df.diameter_m < SMALL_D_M) & (df.diameter_m >= 0.75)]
    assert out.contrast.max() <= small.contrast.quantile(0.1) + 1e-9

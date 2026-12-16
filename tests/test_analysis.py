import numpy as np
import pandas as pd
import pytest
from affine import Affine

from rockdetector import analysis


def test_terrain_maps_remove_plane():
    yy, xx = np.mgrid[0:200, 0:200].astype(float)
    dem = 0.1 * xx + 0.05 * yy + 1000
    dem[100, 100] += 2.0
    maps = analysis.terrain_maps(dem, Affine(1, 0, 0, 0, -1, 0), box_m=21)
    assert maps.relative_elevation[100, 100] == pytest.approx(2.0, abs=0.05)
    assert abs(maps.relative_elevation[50, 50]) < 1e-6
    expected = np.degrees(np.arctan(np.hypot(0.1, 0.05)))
    assert maps.slope_deg[60, 60] == pytest.approx(expected, abs=0.01)


def test_terrain_maps_plane_fit_near_gaps_and_edges():
    # a 2 degree plane at Martian elevations with a hole in it: every valid cell must read 2 degrees
    # and zero relative elevation, including boxes that lose up to a tenth of their cells
    yy, xx = np.mgrid[0:300, 0:300].astype(float)
    dem = -4000.0 + np.tan(np.radians(2.0)) * xx + 0.01 * yy
    dem[150:160, 100:110] = np.nan
    maps = analysis.terrain_maps(dem, Affine(1, 0, 0, 0, -1, 0), box_m=51)
    expected = np.degrees(np.arctan(np.hypot(np.tan(np.radians(2.0)), 0.01)))
    ok = np.isfinite(maps.slope_deg)
    assert ok.sum() > 0.5 * dem.size
    np.testing.assert_allclose(maps.slope_deg[ok], expected, atol=1e-3)
    np.testing.assert_allclose(maps.relative_elevation[ok], 0.0, atol=1e-3)


def test_terrain_maps_blocks_match_one_pass():
    rng = np.random.default_rng(3)
    dem = np.cumsum(rng.normal(0, 0.05, (230, 90)), axis=0) - 4000.0
    dem[100:104, 10:14] = np.nan
    whole = analysis.terrain_maps(dem, Affine(1, 0, 0, 0, -1, 0), box_m=21, block_rows=10_000)
    parts = analysis.terrain_maps(dem, Affine(1, 0, 0, 0, -1, 0), box_m=21, block_rows=17)
    np.testing.assert_allclose(parts.slope_deg, whole.slope_deg, atol=1e-4, equal_nan=True)
    np.testing.assert_allclose(parts.relative_elevation, whole.relative_elevation, atol=1e-4, equal_nan=True)


def test_sample_terrain_uses_georeferencing():
    rel = np.arange(100, dtype=np.float32).reshape(10, 10)
    maps = analysis.TerrainMaps(rel, rel * 0, Affine(1, 0, 0, 0, -1, 0), 1.0)
    image_tf = Affine(0.25, 0, 2.0, 0, -0.25, -3.0)  # image offset by (2, -3) m
    r, _ = analysis.sample_terrain(maps, image_tf, np.array([0.0]), np.array([0.0]))
    assert r[0] == rel[3, 2]


def test_cfa_and_golombek_fit_recover_k():
    rng = np.random.default_rng(0)
    grid = np.linspace(1.5, 4, 11)
    k_true = 0.08
    cfa = analysis.golombek_cfa(grid, k_true) * np.exp(rng.normal(0, 0.01, len(grid)))
    assert analysis.fit_golombek_k(grid, cfa) == pytest.approx(k_true, rel=0.05)


def test_cumulative_fractional_area():
    d = np.array([1.0, 2.0])
    cfa = analysis.cumulative_fractional_area(d, 100.0, np.array([0.5, 1.5, 3.0]))
    assert cfa[0] == pytest.approx(np.pi * (1 + 4) / 4 / 100)
    assert cfa[1] == pytest.approx(np.pi * 4 / 4 / 100)
    assert cfa[2] == 0


def test_region_assignment_and_areas():
    brain = np.array([[1, 0], [0, 0]], dtype=np.uint8)
    image = np.ones((100, 100), dtype=np.uint8)
    areas = analysis.valid_area_by_region(image, brain, scale_m=1.0, chunk=30)
    assert areas["brain_coral"] == pytest.approx(2500 / 1e6)
    assert areas["outside"] == pytest.approx(7500 / 1e6)
    inside = analysis.mask_at(brain, image.shape, np.array([10.0, 80.0]), np.array([10.0, 10.0]))
    assert list(inside) == [1, 0]


def test_elevation_enrichment_flat_when_rocks_follow_terrain():
    rng = np.random.default_rng(1)
    rel = rng.normal(0, 1, (300, 300)).astype(np.float32)
    maps = analysis.TerrainMaps(rel, rel * 0, Affine(1, 0, 0, 0, -1, 0), 1.0)
    grid = np.ones(rel.shape, dtype=np.int8)
    idx = rng.choice(rel.size, 20000, replace=False)
    rocks = pd.DataFrame({"region": "brain_coral", "diameter_m": 2.0, "rel_elev_m": rel.ravel()[idx]})
    out = analysis.elevation_enrichment(rocks, maps, grid, np.linspace(-2, 2, 9))
    dens = out[out.region == "brain_coral"]["density_per_km2"].to_numpy()
    assert np.nanstd(dens) / np.nanmean(dens) < 0.1


def test_size_frequency_table_cumulative():
    rocks = pd.DataFrame({"region": "outside", "diameter_m": [0.8, 1.0, 1.2, 2.0, 3.1]})
    t = analysis.size_frequency_table(
        rocks, {"outside": 2.0}, min_diameter_m=1.0, step_m=1.0, max_diameter_m=4.0
    )
    assert list(t["n"]) == [2, 1, 1]
    assert list(t["cum_n_per_km2"]) == [2.0, 1.0, 0.5]


def test_slope_enrichment_finds_rocks_on_steep_ground():
    rng = np.random.default_rng(2)
    slope = rng.uniform(0, 20, (300, 300)).astype(np.float32)
    maps = analysis.TerrainMaps(slope * 0, slope, Affine(1, 0, 0, 0, -1, 0), 1.0)
    grid = np.zeros(slope.shape, dtype=np.int8)
    steep = slope.ravel()[slope.ravel() > 10]
    rocks = pd.DataFrame({"region": "outside", "diameter_m": 2.0, "slope_deg": rng.choice(steep, 5000)})
    out = analysis.slope_enrichment(rocks, maps, grid, np.arange(0, 21, 5))
    o = out[out.region == "outside"].set_index("bin_lo_deg")
    assert o.loc[0, "density_per_km2"] == 0
    assert o.loc[15, "density_per_km2"] > 0
    assert {"bin_hi_deg", "terrain_km2", "n_rocks"} <= set(out.columns)


def test_elevation_enrichment_keeps_metre_columns():
    rel = np.zeros((10, 10), dtype=np.float32)
    maps = analysis.TerrainMaps(rel, rel, Affine(1, 0, 0, 0, -1, 0), 1.0)
    rocks = pd.DataFrame({"region": ["brain_coral"], "diameter_m": [2.0], "rel_elev_m": [0.0]})
    out = analysis.elevation_enrichment(rocks, maps, np.ones((10, 10), np.int8), np.array([-1.0, 1.0]))
    assert {"bin_lo_m", "bin_hi_m", "rock_median_rel_m"} <= set(out.columns)


def test_terrain_maps_local_slope_of_a_plane():
    yy, xx = np.mgrid[0:200, 0:200]
    dem = 0.1 * xx.astype(float)
    maps = analysis.terrain_maps(dem, Affine(1, 0, 0, 0, -1, 0), box_m=21)
    inner = maps.local_slope_deg[20:-20, 20:-20]
    assert np.allclose(inner, np.degrees(np.arctan(0.1)), atol=0.01)


def test_slope_enrichment_can_use_local_slope():
    s = np.full((20, 20), 5.0, dtype=np.float32)
    maps = analysis.TerrainMaps(s * 0, s * 0, Affine(1, 0, 0, 0, -1, 0), 1.0, local_slope_deg=s)
    rocks = pd.DataFrame({"region": ["outside"], "diameter_m": [2.0], "local_slope_deg": [5.0]})
    out = analysis.slope_enrichment(
        rocks, maps, np.zeros((20, 20), np.int8), np.array([0.0, 4, 6]), local=True
    )
    assert out[(out.region == "outside") & (out.bin_lo_deg == 4)].n_rocks.iloc[0] == 1


def test_local_relief_of_a_ridge_train():
    xx = np.arange(400, dtype=float)
    z = np.tile(0.75 * np.sin(2 * np.pi * xx / 20), (60, 1))
    relief = analysis.local_relief(z, res=1.0, window_m=21)
    assert np.nanmedian(relief) == pytest.approx(1.5, abs=0.02)


def test_local_relief_is_nan_next_to_gaps():
    z = np.zeros((50, 50))
    z[25, 25] = np.nan
    relief = analysis.local_relief(z, res=1.0, window_m=5)
    assert np.isnan(relief[25, 27]) and relief[10, 10] == 0


def test_share_of_area_at_most():
    slope = np.array([[1.0, 2.0], [4.0, np.nan]])
    grid = np.array([[1, 1], [1, 0]], dtype=np.int8)
    assert analysis.share_at_most(slope, grid, 1, 3.0) == pytest.approx(2 / 3)


def test_terrain_region_grid_codes_and_chunking_agree():
    dem = np.zeros((40, 30), dtype=np.float32)
    dem[0, 0] = np.nan
    maps = analysis.terrain_maps(dem, Affine(2.0, 0, 0, 0, -2.0, 0), box_m=6)
    # image at 0.5 m covers the DEM's left two thirds; brain coral is its top half
    image_tf, image_shape = Affine(0.5, 0, 0, 0, -0.5, 0), (160, 80)
    brain = np.zeros((4, 2), dtype=np.uint8)
    brain[:2] = 1
    valid = np.ones((16, 8), dtype=np.uint8)
    valid[-1] = 0
    whole = analysis.terrain_region_grid(maps, image_tf, image_shape, brain, valid, chunk=1000)
    parts = analysis.terrain_region_grid(maps, image_tf, image_shape, brain, valid, chunk=7)
    np.testing.assert_array_equal(whole, parts)
    assert whole[5, 5] == 1 and whole[30, 5] == 0
    assert whole[5, 25] == -1  # outside the image
    assert whole[39, 5] == -1  # image no-data
    assert whole[0, 0] == -1  # DEM gap

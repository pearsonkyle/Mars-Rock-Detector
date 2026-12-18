import numpy as np
import pytest

from rockdetector.inference import detect_image, iter_tiles


@pytest.mark.parametrize("shape,tile,halo", [((100, 70), 32, 5), ((64, 64), 64, 11), ((5, 300), 16, 3)])
def test_tiles_cover_image_exactly_once(shape, tile, halo):
    count = np.zeros(shape, dtype=int)
    for t in iter_tiles(shape, tile, halo):
        count[t.core] += 1
        rs, cs = t.padded
        assert rs.start >= 0 and cs.start >= 0
        assert rs.stop <= shape[0] and cs.stop <= shape[1]
    assert (count == 1).all()


def test_probability_map_has_no_seams(toy_model):
    rng = np.random.default_rng(4)
    img = (150 + rng.normal(0, 4, (200, 200))).astype(np.float32)
    for r, c in [(64, 64), (63, 128), (100, 127)]:
        img[r - 1 : r + 2, c - 1 : c + 2] -= 60
    whole = detect_image(img, toy_model, tile=512)
    tiled = detect_image(img, toy_model, tile=64)
    assert np.array_equal(whole, tiled)


def test_nodata_border_is_zero(toy_model):
    img = np.full((60, 60), 150, dtype=np.float32)
    img[:, :20] = 0
    prob = detect_image(img, toy_model, tile=32)
    assert prob[:, :20].max() == 0

import pytest

from rockdetector.labels import ImageGeometry, label_float, parse_pds3_label

ORTHO = """PDS_VERSION_ID = PDS3
OBJECT = IMAGE_MAP_PROJECTION
    /* comment = ignored */
    MAP_SCALE                    = 0.25043325463479 <METERS/PIXEL>
    NORTH_AZIMUTH = 270.0 <DEG>
END_OBJECT = IMAGE_MAP_PROJECTION
"""
RDR = """    MAP_SCALE = 0.25 <METERS/PIXEL>
    INCIDENCE_ANGLE   = 49.260774 <DEG>
    SUB_SOLAR_AZIMUTH = 167.321421 <DEG>
"""


def test_parse_values_and_units():
    lab = parse_pds3_label(ORTHO)
    assert label_float(lab, "MAP_SCALE") == pytest.approx(0.25043325463479)
    assert label_float(lab, "MISSING") is None


def test_geometry_from_labels(tmp_path):
    (tmp_path / "o.LBL").write_text(ORTHO)
    (tmp_path / "r.LBL").write_text(RDR)
    g = ImageGeometry.from_labels(tmp_path / "o.LBL", tmp_path / "r.LBL")
    assert g.scale_m == pytest.approx(0.2504, abs=1e-4)
    assert g.incidence_deg == pytest.approx(49.26, abs=1e-2)
    d_row, d_col = g.shadow_direction
    # sun to the west-south-west, so shadows fall to the east (+col)
    assert d_col > 0.9 and d_row < 0


def test_geometry_without_sun(tmp_path):
    (tmp_path / "o.LBL").write_text(ORTHO)
    g = ImageGeometry.from_labels(tmp_path / "o.LBL")
    assert not g.has_sun


def test_geometry_validates():
    with pytest.raises(ValueError):
        ImageGeometry(scale_m=0)
    with pytest.raises(ValueError):
        ImageGeometry(scale_m=0.25, incidence_deg=95)

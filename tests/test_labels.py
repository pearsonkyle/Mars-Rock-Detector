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


def test_equirectangular_round_trip_and_cross_product() -> None:
    from rockdetector.labels import EquirectProjection

    ortho = EquirectProjection(
        radius_m=3387887.658234,
        center_lat_deg=40.0,
        center_lon_deg=15.52,
        scale_m=0.25048807551563,
        line_offset=9483637.5,
        sample_offset=13843.5,
    )
    rdr = EquirectProjection(
        radius_m=3387887.658234,
        center_lat_deg=40.0,
        center_lon_deg=180.0,
        scale_m=0.25,
        line_offset=9502692.5,
        sample_offset=29815854.5,
    )
    lat, lon = ortho.latlon(30000.0, 14000.0)
    line, sample = ortho.pixel(lat, lon)
    assert abs(line - 30000.0) < 1e-6 and abs(sample - 14000.0) < 1e-6
    assert 39.5 < lat < 40.5 and 15 < lon < 16
    # the same ground point lands inside the RDR, which spans 61,919 lines and 30,612 samples
    r_line, r_sample = rdr.pixel(lat, lon)
    assert 0 <= r_line < 61919 and 0 <= r_sample < 30612


def test_equirectangular_from_label_text() -> None:
    from rockdetector.labels import EquirectProjection

    text = """
    A_AXIS_RADIUS                = 3387.887658234 <KM>
    CENTER_LATITUDE              = 40.0 <DEG>
    CENTER_LONGITUDE             = 15.52 <DEG>
    MAP_SCALE                    = 0.25 <METERS/PIXEL>
    LINE_PROJECTION_OFFSET       = 100.5 <PIXEL>
    SAMPLE_PROJECTION_OFFSET     = 200.5 <PIXEL>
    """
    p = EquirectProjection.from_label_text(text)
    assert abs(p.radius_m - 3387887.658234) < 1e-6 and p.scale_m == 0.25 and p.sample_offset == 200.5

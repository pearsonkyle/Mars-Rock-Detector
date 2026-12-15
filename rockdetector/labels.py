"""Read pixel scale and sun geometry from HiRISE PDS3 labels."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

_KEY = re.compile(r"^\s*([A-Z0-9_:^]+)\s*=\s*(.+?)\s*$")
_NUMBER = re.compile(r"^([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*(?:<[^>]*>)?$")


def parse_pds3_label(text: str) -> dict[str, str]:
    """Return ``KEY = value`` pairs of a PDS3 label (first occurrence wins).

    Comments and continuation lines are ignored; units in angle brackets
    stay in the value and are stripped by :func:`label_float`.
    """
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = re.sub(r"/\*.*?\*/", "", line)
        m = _KEY.match(line)
        if m and m.group(1) not in out:
            out[m.group(1)] = m.group(2).strip().strip('"')
    return out


def label_float(label: dict[str, str], key: str) -> float | None:
    """Return a numeric label value without its unit, or ``None``."""
    raw = label.get(key)
    if raw is None:
        return None
    m = _NUMBER.match(raw)
    return float(m.group(1)) if m else None


@dataclass(frozen=True)
class ImageGeometry:
    """Pixel scale and illumination of a map-projected image.

    ``sub_solar_azimuth_deg`` follows the HiRISE convention: degrees
    clockwise from the image's +x axis (3 o'clock) to the direction of
    the sun, with rows increasing downward. Shadows point the other way.
    """

    scale_m: float
    incidence_deg: float | None = None
    sub_solar_azimuth_deg: float | None = None

    def __post_init__(self) -> None:
        if not self.scale_m > 0:
            raise ValueError("scale_m must be positive")
        if self.incidence_deg is not None and not 0 < self.incidence_deg < 90:
            raise ValueError("incidence_deg must be between 0 and 90")

    @property
    def has_sun(self) -> bool:
        return self.incidence_deg is not None and self.sub_solar_azimuth_deg is not None

    @property
    def shadow_direction(self) -> tuple[float, float]:
        """Unit vector (d_row, d_col) along which shadows are cast."""
        if self.sub_solar_azimuth_deg is None:
            raise ValueError("sun azimuth is unknown")
        a = math.radians(self.sub_solar_azimuth_deg + 180.0)
        return math.sin(a), math.cos(a)

    @classmethod
    def from_labels(cls, image_label: str | Path, sun_label: str | Path | None = None) -> ImageGeometry:
        """Build geometry from an image label and, optionally, an RDR label.

        HiRISE ORTHO labels carry ``MAP_SCALE`` but no sun angles; the RDR
        label of the same observation (``*_RED.LBL``) carries
        ``INCIDENCE_ANGLE`` and ``SUB_SOLAR_AZIMUTH``.
        """
        img = parse_pds3_label(Path(image_label).read_text(errors="replace"))
        scale = label_float(img, "MAP_SCALE")
        if scale is None:
            raise ValueError(f"MAP_SCALE not found in {image_label}")
        sun = img
        if sun_label is not None:
            sun = parse_pds3_label(Path(sun_label).read_text(errors="replace"))
        return cls(
            scale_m=scale,
            incidence_deg=label_float(sun, "INCIDENCE_ANGLE"),
            sub_solar_azimuth_deg=label_float(sun, "SUB_SOLAR_AZIMUTH"),
        )

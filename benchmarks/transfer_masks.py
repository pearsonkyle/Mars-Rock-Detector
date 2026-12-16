"""Move brain coral masks from the RDR image grid to the DTM ORTHO grid.

The brain coral classifier masks (Mars-Brain-Coral-Network, site/public/data/masks)
are on each observation's RDR grid; the rock survey runs on the ORTHO image of a
DTM, which has its own projection centre, scale and extent. Each ORTHO mask cell
is mapped to latitude and longitude with the ORTHO label and back to the RDR grid
with the RDR label.

    python benchmarks/transfer_masks.py --rdr-mask masks/ESP_061075_2195.png \
        --rdr-label scenes/ESP_061075_2195/ESP_061075_2195_RED.LBL \
        --ortho-label scenes/ESP_061075_2195/ESP_061075_2195_RED_A_01_ORTHO.LBL \
        --out images/ESP_061075_2195_RED_A_01_ORTHO_classifier_mask.png

``--check`` compares the result with an existing ORTHO mask and prints the agreement.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rockdetector.analysis import mask_at  # noqa: E402
from rockdetector.labels import EquirectProjection, label_float, parse_pds3_label  # noqa: E402

CELL_PX = 512


def image_shape(label_text: str) -> tuple[int, int]:
    lab = parse_pds3_label(label_text)
    lines = label_float(lab, "LINE_LAST_PIXEL") or label_float(lab, "LINES")
    samples = label_float(lab, "SAMPLE_LAST_PIXEL") or label_float(lab, "LINE_SAMPLES")
    return int(lines), int(samples)


def register(
    browse: np.ndarray, ortho: np.ndarray, rdr_label: str, ortho_label: str, ortho_step: int = 1
) -> dict:
    """Offset (RDR pixels) between where the labels place the ORTHO in the RDR and where it really is.

    RDR products are located from spacecraft pointing alone, DTM orthoimages are
    controlled, and the two can disagree by a kilometre or more. The ORTHO is
    shrunk to the RDR browse image's pixel size and its central part found in the
    browse image by normalised cross-correlation. ``ortho`` may already be decimated
    by ``ortho_step`` (for example a reduced-resolution JPEG2000 read).
    """
    rp, op = EquirectProjection.from_label_text(rdr_label), EquirectProjection.from_label_text(ortho_label)
    rdr_shape = image_shape(rdr_label)
    br = browse.astype(np.float32)
    fb = rdr_shape[1] / br.shape[1]  # RDR pixels per browse pixel
    k = op.scale_m / (rp.scale_m * fb)  # browse pixels per ORTHO pixel
    step = max(1, int(round(1 / k / 2 / ortho_step)))
    small = np.asarray(ortho[::step, ::step]).astype(np.float32)
    full_h, full_w = ortho.shape[0] * ortho_step, ortho.shape[1] * ortho_step
    thumb = cv2.resize(small, (int(full_w * k), int(full_h * k)), interpolation=cv2.INTER_AREA)
    h, w = thumb.shape
    r0, c0 = int(0.25 * h), int(0.2 * w)
    tpl = thumb[r0 : int(0.75 * h), c0 : int(0.8 * w)]
    res = cv2.matchTemplate(br, tpl, cv2.TM_CCOEFF_NORMED)
    _, peak, _, loc = cv2.minMaxLoc(res)
    lat, lon = op.latlon(r0 / k, c0 / k)
    geo_line, geo_sample = rp.pixel(lat, lon)
    return {
        "d_line": float(loc[1] * fb - geo_line),
        "d_sample": float(loc[0] * fb - geo_sample),
        "d_line_m": float((loc[1] * fb - geo_line) * rp.scale_m),
        "d_sample_m": float((loc[0] * fb - geo_sample) * rp.scale_m),
        "correlation": float(peak),
    }


def transfer(
    rdr_mask: np.ndarray,
    rdr_label: str,
    ortho_label: str,
    cell_px: int = CELL_PX,
    offset: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """ORTHO-grid mask (one value per ``cell_px`` block) from an RDR-grid mask.

    ``offset`` (lines, samples) is added to the label-derived RDR position, from :func:`register`.
    """
    rdr_p = EquirectProjection.from_label_text(rdr_label)
    ortho_p = EquirectProjection.from_label_text(ortho_label)
    rdr_shape = image_shape(rdr_label)
    o_lines, o_samples = image_shape(ortho_label)
    h, w = -(-o_lines // cell_px), -(-o_samples // cell_px)
    rr, cc = np.mgrid[0:h, 0:w]
    line = (rr + 0.5) * o_lines / h
    sample = (cc + 0.5) * o_samples / w
    lat, lon = ortho_p.latlon(line, sample)
    r_line, r_sample = rdr_p.pixel(lat, lon)
    r_line, r_sample = r_line + offset[0], r_sample + offset[1]
    inside = (r_line >= 0) & (r_line < rdr_shape[0]) & (r_sample >= 0) & (r_sample < rdr_shape[1])
    out = np.zeros((h, w), dtype=np.uint8)
    out[inside] = (mask_at(rdr_mask, rdr_shape, r_line[inside], r_sample[inside]) > 0).astype(np.uint8) * 255
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rdr-mask", required=True)
    ap.add_argument("--rdr-label", required=True)
    ap.add_argument("--ortho-label", required=True)
    ap.add_argument("--rdr-browse", help="the RDR browse JPEG, to register the two images")
    ap.add_argument("--ortho-npy", help="the ORTHO image as .npy (memory-mapped), to register the two images")
    ap.add_argument("--ortho-jp2", help="the ORTHO JPEG2000, read at 1/8 resolution, instead of --ortho-npy")
    ap.add_argument(
        "--allow-unregistered",
        action="store_true",
        help="if registration fails, fall back to label geometry alone instead of stopping",
    )
    ap.add_argument("--out")
    ap.add_argument("--check", help="an existing ORTHO-grid mask to compare with")
    args = ap.parse_args()
    rdr_mask = cv2.imread(args.rdr_mask, cv2.IMREAD_GRAYSCALE)
    rdr_label = Path(args.rdr_label).read_text(errors="replace")
    ortho_label = Path(args.ortho_label).read_text(errors="replace")
    offset = (0.0, 0.0)
    if args.rdr_browse and (args.ortho_npy or args.ortho_jp2):
        if args.ortho_jp2:
            import glymur

            ortho, ortho_step = glymur.Jp2k(args.ortho_jp2)[::8, ::8], 8
        else:
            ortho, ortho_step = np.load(args.ortho_npy, mmap_mode="r"), 1
        reg = register(
            cv2.imread(args.rdr_browse, cv2.IMREAD_GRAYSCALE),
            ortho,
            rdr_label,
            ortho_label,
            ortho_step=ortho_step,
        )
        dl, ds, r = reg["d_line_m"], reg["d_sample_m"], reg["correlation"]
        print(f"registration: {dl:.0f} m in lines, {ds:.0f} m in samples, r = {r:.2f}")
        if reg["correlation"] >= 0.5:
            offset = (reg["d_line"], reg["d_sample"])
        elif args.allow_unregistered:
            print("registration failed (correlation below 0.5); using label geometry alone")
        else:
            raise SystemExit("registration failed (correlation below 0.5); check the images")
    out = transfer(rdr_mask, rdr_label, ortho_label, offset=offset)
    if args.out:
        cv2.imwrite(args.out, out)
    print(f"brain coral share of the ORTHO: {(out > 0).mean():.3f}")
    if args.check:
        ref = cv2.imread(args.check, cv2.IMREAD_GRAYSCALE) > 0
        ref = (
            cv2.resize(ref.astype(np.uint8), (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)
            > 0
        )
        a = out > 0
        iou = np.sum(a & ref) / max(np.sum(a | ref), 1)
        print(f"agreement {np.mean(a == ref):.3f}, IoU {iou:.3f}, reference share {ref.mean():.3f}")


if __name__ == "__main__":
    main()

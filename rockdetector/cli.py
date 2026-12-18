"""Command line interface: ``python -m rockdetector {train,detect,analyze,export}``."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2**40))


def _read_training(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    if "label" not in df.columns:
        raise ValueError("training CSV needs a 'label' column")
    labels = df["label"].to_numpy().astype(int)
    patches = df.drop(columns="label").to_numpy(dtype=np.float32)
    return patches, labels


def cmd_train(args: argparse.Namespace) -> None:
    from .classifier import RockClassifier

    patches, labels = _read_training(args.train)
    if args.labels:
        from .training import labelled_patches, parse_label_csv

        if not args.candidates:
            raise SystemExit("--labels needs --candidates (the sampler's candidates.npz)")
        with np.load(args.candidates) as cand:
            extra_x, extra_y = labelled_patches(cand["ids"], cand["patches"], parse_label_csv(args.labels))
        patches = np.vstack([patches, extra_x.astype(np.float32)])
        labels = np.concatenate([labels, extra_y])
        print(f"Added {len(extra_y)} hand-labelled candidates ({extra_y.sum()} rocks)")
    model = RockClassifier(random_state=args.seed, threshold=args.threshold).fit(patches, labels)
    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model)
    print(f"Trained on {len(labels)} patches ({labels.sum()} rocks); saved {args.model}")


def _read_image(path: str, threads: int) -> np.ndarray:
    if path.lower().endswith(".npy"):
        return np.load(path, mmap_mode="r")
    import glymur

    glymur.set_option("lib.num_threads", threads)
    return glymur.Jp2k(path)[:]


def cmd_detect(args: argparse.Namespace) -> None:
    import cv2

    from .classifier import RockClassifier
    from .labels import ImageGeometry
    from .pipeline import (
        MULTISCALE_LEVELS,
        PYRAMID_LEVELS,
        find_rocks,
        find_rocks_multiscale,
        find_rocks_pyramid,
    )
    from .shadows import ShadowParams

    model = RockClassifier.load(args.model)
    image_label = args.label or str(Path(args.image).with_suffix(".LBL"))
    geometry = ImageGeometry.from_labels(image_label, args.sun_label)
    if not geometry.has_sun:
        print("Warning: no sun angles found; heights will be NaN. Pass --sun-label <RDR .LBL>.")
    params = ShadowParams(prob_threshold=args.threshold, peak_sigma=args.peak_sigma)
    t0 = time.time()
    image = _read_image(args.image, args.threads)
    t_read = time.time() - t0
    out = Path(args.outdir) / Path(args.image).stem
    out.mkdir(parents=True, exist_ok=True)
    mask = np.zeros(image.shape, dtype=np.uint8)
    t0 = time.time()
    detect = {"single": find_rocks, "multi": find_rocks_multiscale, "pyramid": find_rocks_pyramid}[
        args.scales
    ]
    levels = {"single": [1], "multi": list(MULTISCALE_LEVELS), "pyramid": list(PYRAMID_LEVELS)}[args.scales]
    rocks = detect(
        image, model, geometry, params, tile=args.tile, shadow_mask=mask, progress=True, workers=args.workers
    )
    t_detect = time.time() - t0
    rocks.to_csv(out / "rocks.csv", index=False)
    cv2.imwrite(str(out / "shadow_mask.png"), mask)
    meta = {
        "image": args.image,
        "model_version": model.version,
        "scale_m": geometry.scale_m,
        "incidence_deg": geometry.incidence_deg,
        "sub_solar_azimuth_deg": geometry.sub_solar_azimuth_deg,
        "params": params.__dict__,
        "scales": args.scales,
        "pyramid_levels": levels,
        "n_rocks": len(rocks),
        "seconds_read": round(t_read, 1),
        "seconds_detect": round(t_detect, 1),
        "pixels_per_second": round(image.size / max(t_detect, 1e-9)),
    }
    (out / "detect_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def cmd_analyze(args: argparse.Namespace) -> None:
    import cv2
    import rasterio

    from . import analysis
    from .labels import ImageGeometry
    from .plots import plot_elevation_enrichment, plot_size_frequency

    rocks = pd.read_csv(args.rocks)
    geometry = ImageGeometry.from_labels(args.label)
    brain = cv2.imread(args.brain_mask, cv2.IMREAD_GRAYSCALE)
    if brain is None:
        raise FileNotFoundError(args.brain_mask)
    brain = (brain > 0).astype(np.uint8)
    with rasterio.open(args.georef or args.image) as src:
        image_transform = src.transform
        shape = src.shape
    image = _read_image(args.image, args.threads)
    valid_small = cv2.resize(
        (np.asarray(image[::8, ::8]) != 0).astype(np.uint8),
        (brain.shape[1] * 8, brain.shape[0] * 8),
        interpolation=cv2.INTER_NEAREST,
    )
    areas = analysis.valid_area_by_region(image, brain, geometry.scale_m)
    del image
    rocks["region"] = np.where(
        analysis.mask_at(brain, shape, rocks["row"].to_numpy(), rocks["col"].to_numpy()) > 0,
        "brain_coral",
        "outside",
    )
    with rasterio.open(args.dem) as dem_src:
        dem = dem_src.read(1)
        maps = analysis.terrain_maps(dem, dem_src.transform, box_m=args.box_m, nodata=dem_src.nodata)
    rocks["rel_elev_m"], rocks["slope_deg"] = analysis.sample_terrain(
        maps, image_transform, rocks["row"].to_numpy(), rocks["col"].to_numpy()
    )
    rocks["local_slope_deg"] = analysis.sample_grid(
        maps.local_slope_deg,
        maps.transform,
        image_transform,
        rocks["row"].to_numpy(),
        rocks["col"].to_numpy(),
    )
    grid = analysis.terrain_region_grid(maps, image_transform, shape, brain, valid_small)
    min_d = args.min_diameter if args.min_diameter is not None else args.min_px * geometry.scale_m
    print(f"Counting rocks at least {min_d:.2f} m across ({min_d / geometry.scale_m:.1f} px)")
    summary = analysis.region_summary(rocks, areas, min_diameter_m=min_d)
    bins = np.linspace(-args.max_rel, args.max_rel, 21)
    enrich = analysis.elevation_enrichment(rocks, maps, grid, bins, min_diameter_m=min_d)
    slope_bins = np.arange(0, 31, 1.0)
    slope_plane = analysis.slope_enrichment(rocks, maps, grid, slope_bins, min_diameter_m=min_d)
    slope_local = analysis.slope_enrichment(rocks, maps, grid, slope_bins, min_diameter_m=min_d, local=True)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rocks.to_csv(out / "rocks_with_terrain.csv", index=False)
    summary.to_csv(out / "region_summary.csv", index=False)
    enrich.to_csv(out / "elevation_enrichment.csv", index=False)
    slope_plane.to_csv(out / "slope_enrichment.csv", index=False)
    slope_local.to_csv(out / "local_slope_enrichment.csv", index=False)
    sfd = analysis.size_frequency_table(rocks, areas, min_diameter_m=min_d)
    sfd.to_csv(out / "size_frequency.csv", index=False)
    plot_size_frequency(sfd, out / "size_frequency.png")
    plot_elevation_enrichment(enrich, out / "elevation_enrichment.png")
    print(summary.to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rockdetector", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train and save a classifier")
    t.add_argument("--train", nargs="+", default=["training/training_data_121.csv"])
    t.add_argument("--model", default="models/rock_hgb.joblib")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--threshold", type=float, default=0.5)
    t.add_argument("--labels", help="CSV from the labelling page (scene,row,col,label)")
    t.add_argument("--candidates", help="candidates.npz written by benchmarks/sample_labels.py")
    t.set_defaults(func=cmd_train)

    x = sub.add_parser("export", help="write a trained classifier as JSON for the browser demo")
    x.add_argument("--model", default="models/rock_hgb.joblib")
    x.add_argument("-o", "--output", default="web/model.json")
    x.set_defaults(func=cmd_export)

    d = sub.add_parser("detect", help="find and measure rocks in an image")
    d.add_argument("-i", "--image", required=True, help="JPEG2000 ORTHO image (or .npy)")
    d.add_argument("--label", help="image PDS label (default: image path with .LBL)")
    d.add_argument("--sun-label", help="RDR label with INCIDENCE_ANGLE and SUB_SOLAR_AZIMUTH")
    d.add_argument("--model", default="models/rock_hgb.joblib")
    d.add_argument("-o", "--outdir", default="output/")
    d.add_argument("--threshold", type=float, default=0.5)
    d.add_argument("--peak-sigma", type=float, default=2.0)
    d.add_argument("--tile", type=int, default=2048)
    d.add_argument("-th", "--threads", type=int, default=4)
    d.add_argument("-w", "--workers", type=int, default=os.cpu_count() or 1, help="parallel tile processes")
    d.add_argument(
        "--scales",
        choices=("multi", "single", "pyramid"),
        default="multi",
        help="multi (default): full and half resolution, big rocks confirmed at full resolution, up to 3 m; "
        "single: full resolution only (v1.2 behaviour); pyramid: experimental, unconfirmed quarter "
        "resolution too, which takes trough shading for boulders",
    )
    d.set_defaults(func=cmd_detect)

    a = sub.add_parser("analyze", help="compare rocks inside and outside brain coral against a DEM")
    a.add_argument("--rocks", required=True)
    a.add_argument("-i", "--image", required=True)
    a.add_argument("--label", required=True)
    a.add_argument("--georef", help="raster to read georeferencing from (default: --image)")
    a.add_argument("--dem", required=True)
    a.add_argument("-b", "--brain-mask", required=True)
    a.add_argument("-o", "--outdir", required=True)
    a.add_argument("--box-m", type=float, default=100.0)
    a.add_argument("--max-rel", type=float, default=3.0)
    a.add_argument(
        "--min-px", type=float, default=3.0, help="smallest rock counted, in pixels of shadow width"
    )
    a.add_argument("--min-diameter", type=float, default=None, help="override --min-px with a size in metres")
    a.add_argument("-th", "--threads", type=int, default=4)
    a.set_defaults(func=cmd_analyze)
    return p


def cmd_export(args: argparse.Namespace) -> None:
    from .export import write_export

    doc = write_export(args.model, args.output)
    size = Path(args.output).stat().st_size
    print(f"Exported {len(doc['trees'])} trees ({size / 1e6:.2f} MB) to {args.output}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

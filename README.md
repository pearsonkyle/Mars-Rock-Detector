# Automatic Rock Detection and Mapping from HiRISE Imagery

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Chat_Assistant-yellow)](https://hf.co/chat/assistant/67060a7bc5e1bc78b6870519)

 - Development of an automated algorithm for boulder size measurement on Mars using HiRISE/MRO data
- Creation of interactive application to generate training data efficiently
- Optimization of classification algorithm with the generated data
- Combining digital elevation models with results for correlations between rock size and elevation
- Understanding geological history through analysis of Martian surface features, such as periglacial terrains
- Inferring landscape shaping mechanisms (e.g., freeze-thaw cycles, ice sublimation, and ice flow) using spatial distribution of rocks

![](output/Mars10_Poster.png)
![](output/gradient_distribution_comparison.png)

## Installation

1. `conda create -n rock python=3.9`
2. `conda activate rock`
3. `conda install -c conda-forge netCDF4`
4. `conda install numpy scipy matplotlib pandas`
5. `conda install scikit-learn scikit-image opencv`
6. `pip install glymur tqdm rasterio`
7. `unzip training.zip`

## Faster detector (v1.1, `rockdetector` package)

The `rockdetector` package replaces `eval_rock.py` and the shadow-area sizing in `mask2density.py`/`mask2dem.py`. It is about 11x faster than the random-forest ensemble on the same hardware (600k vs 53k pixels per second on 4 cores; a full 1.2-gigapixel ORTHO in about 30 minutes instead of about 5 hours), fixes the tile-seam gaps in the old masks, and reports rock diameter and height from the sun geometry instead of shadow area.

```
pip install -e ".[dev]"
unzip training.zip

# 1. train once and save the model (seeded, so it is reproducible)
python benchmarks/train_all.py --training training/ --out models/rock_hgb.joblib   # every labelled set, with held-out checks

# 2. find and measure rocks; the RDR label supplies incidence and sun azimuth
python -m rockdetector detect -i images/PSP_001410_2210_RED_A_01_ORTHO.JP2 \
    --label images/PSP_001410_2210_RED_A_01_ORTHO.LBL --sun-label images/PSP_001410_2210_RED.LBL

# 3. compare rocks inside and outside the brain coral mask against the DEM
python -m rockdetector analyze --rocks output/PSP_001410_2210_RED_A_01_ORTHO/rocks.csv \
    -i images/PSP_001410_2210_RED_A_01_ORTHO.JP2 --label images/PSP_001410_2210_RED_A_01_ORTHO.LBL \
    --dem images/DTEEC_002175_2210_001410_2210_A01.IMG \
    -b images/PSP_001410_2210_RED_A_01_ORTHO_classifier_mask.png -o output/PSP_001410_2210_RED_A_01_ORTHO/analysis
```

The RDR label is at `https://hirise-pds.lpl.arizona.edu/PDS/RDR/<PSP|ESP>/ORB_xxxx00_xxxx99/<OBS>/<OBS>_RED.LBL`, and the ORTHO label sits next to the JP2 in the DTM folder.

How it works:

1. **Classifier.** Gradient-boosted trees on z-scored 11x11 windows plus eight shadow features (darkest pixel, lower decile, central darkness, gradients, offset of the darkest pixel). All features are independent of image gain and offset, so 10-bit RDR training patches transfer to 8-bit ORTHO products.
2. **Cascade.** A logistic regression on the same windows is linear in the pixels, so it runs over the whole image as one correlation. Together with a local-darkness test it decides where the trees need to run. The trees also run only near dark groups that could become shadows, which gives exactly the same shadows as running everywhere.
3. **Seam-free tiling.** Tiles overlap by a halo wide enough for every filter and the largest shadow. Each shadow is kept by the tile that holds its centroid, so tiled and untiled runs give identical results (see `tests/test_tiling.py` and `tests/test_shadows.py`).
4. **Shadows.** A shadow is a connected group of pixels more than 1 local standard deviation (15 px box) darker than its surroundings, within 2 px of a detection, with its darkest pixel more than 2 deviations below the mean (`--peak-sigma`). Groups longer than 2.5 times their width (trough shading, not rocks) are dropped.
5. **Size.** Width across the sun direction is the diameter. Length along it, divided by tan(incidence), is the height. Pixel scale comes from each image's own `MAP_SCALE` rather than a fixed 0.3 m, and `analyze` counts rocks down to 3 px (`--min-px`, about 0.75 m at 0.25 m per pixel).
6. **One model for every size, up to 3 m (v1.3).** The 11 px window sees all of a shadow up to about 7 px across (1.75 m at 0.25 m per pixel). Bigger shadows are found by running the same classifier on a half-resolution copy of the image, where a big rock looks like a small one at full resolution. Brain coral trough shading also looks like a shadow at half resolution, so every detection of 1.5 m or more, from either pass, must be confirmed at full resolution: either the classifier fires strongly on it (peak probability ≥ 0.99) and most of its dark pixels touch a detection (≥ 85%), or its edge is sharp (it darkens within 2.6 px, where shading fades over several). Only confirmed big rocks replace the full-resolution fragments of their shadow, and rocks over 3 m are dropped. `detect --scales single` gives the v1.2 detector; the browser detector is single-scale.
7. **Terrain.** Rock positions are mapped to the DEM through both rasters' georeferencing. Relative elevation is the elevation minus a least-squares plane fitted in a 100 m box, computed for the whole DEM with box filters. Rock density is then reported per km² of terrain in each relative-elevation bin, inside and outside the brain coral mask, so the shape of the terrain itself cancels out.

Outputs of `detect`: `rocks.csv` (one row per rock: position, shadow size, contrast, diameter, height), `shadow_mask.png`, and `detect_meta.json` (geometry, parameters, timing). Outputs of `analyze`: `region_summary.csv` (density, median size, rocks per km² at 1 m and 2 m for each region), `size_frequency.csv` (cumulative and per-bin rocks per km²), `elevation_enrichment.csv`, `size_frequency.png` and `elevation_enrichment.png`.

### All brain coral scenes

`benchmarks/catalog.json` lists the ten Mensae scenes, `benchmarks/extra_catalog.json` three more brain coral sites in Arcadia, Amazonis and Mamers Valles, and `benchmarks/control_catalog.json` four scenes at the same latitudes with no brain coral. `benchmarks/run_scenes.py` takes that catalog of HiRISE PDS URLs (ORTHO JP2 and label, RDR label, DTM) and the folder they were downloaded to, then runs `detect` and `analyze` (100 m and 20 m planes) for each scene, skipping finished steps. `detect -w N` spreads tiles across N processes with the same output as one process.

```
benchmarks/download_scenes.sh benchmarks/catalog.json scenes/   # about 5.5 GB
python benchmarks/run_scenes.py --catalog benchmarks/catalog.json --data scenes/ --out runs/
# three more brain coral sites: masks moved from the classifier's RDR grid, then the same run
python benchmarks/transfer_masks.py --rdr-mask masks/ESP_061075_2195.png \
    --rdr-label scenes/ESP_061075_2195/ESP_061075_2195_RED.LBL \
    --ortho-label scenes/ESP_061075_2195/ESP_061075_2195_RED_A_01_ORTHO.LBL \
    --rdr-browse browse/ESP_061075_2195.browse.jpg \
    --ortho-jp2 scenes/ESP_061075_2195/ESP_061075_2195_RED_A_01_ORTHO.JP2 --allow-unregistered \
    --out images/ESP_061075_2195_RED_A_01_ORTHO_classifier_mask.png
python benchmarks/run_scenes.py --catalog benchmarks/extra_catalog.json --data scenes/ --out runs/
# control scenes with no brain coral (masks are empty)
python benchmarks/run_scenes.py --catalog benchmarks/control_catalog.json --data controls/ \
    --masks control_masks/ --out control_runs/
# terrain-matched ratios, tile bootstrap, per-site tests and the control null
python benchmarks/control_regions.py --runs runs/ control_runs/ --tiles tiles/ \
    --out benchmarks/results/control_regions.json --export rock-survey/
python benchmarks/report_page/build.py --runs runs/ --training training/ --out site/ \
    --old-sorting benchmarks/data/old_rock_sorting_per_image.csv \
    --controls rock-survey/region_metrics.json
```

### More training data

`benchmarks/sample_labels.py` draws rock candidates from every scene in three classifier-score bands (likely not, unsure, likely rock), and writes their 11x11 patches (`candidates.npz`) and 33x33 sprite sheets for `benchmarks/label_page/`. Labels from that page (CSV of scene, row, col, label) are added to training with:

```
python -m rockdetector train --labels rock_labels.csv --candidates labelling/candidates.npz
```

### Browser export

`python -m rockdetector export -o web/model.json` writes the classifier, gate and shadow settings as plain JSON (about 130 KB gzipped) for an in-browser demo. `rockdetector.export.predict_from_export` is the reference evaluator; it matches `predict_proba` exactly on the held-out patches.

### Results on the 13 brain coral scenes

Rocks at least 3 px (about 0.75 m) across, per km², with each image's own scale and sun angle; detector v1.3 (multiscale, rocks up to 3 m). 8.6 million rocks over 316 km² of brain coral and 378 km² of surrounding terrain; 5 hours of detection for all 13 images on 4 cores (v1.2 took 3).

| Scene | Brain coral rocks/km² | Outside rocks/km² | Ratio | Ridge ÷ trough, brain coral | Ridge ÷ trough, outside |
| --- | --- | --- | --- | --- | --- |
| ESP_016287_2205 | 20,207 | 27,325 | 0.74 | 1.69 | 1.04 |
| ESP_028531_2205 | 5,826 | 14,411 | 0.40 | 0.70 | 0.87 |
| ESP_033165_2195 | 9,735 | 8,740 | 1.11 | 1.23 | 0.97 |
| ESP_033653_2225 | 14,272 | 26,013 | 0.55 | 1.62 | 1.09 |
| ESP_035862_2195 | 4,666 | 10,787 | 0.43 | 1.01 | 0.84 |
| ESP_035928_2195 | 4,553 | 9,839 | 0.46 | 0.95 | 0.81 |
| ESP_046707_2220 | 5,557 | 11,079 | 0.50 | 2.03 | 0.74 |
| ESP_055146_2220 | 4,959 | 10,288 | 0.48 | 1.90 | 0.74 |
| ESP_062730_2210 | 9,715 | 19,731 | 0.49 | 0.91 | 1.05 |
| PSP_001410_2210 | 14,084 | 23,484 | 0.60 | 1.75 | 1.06 |
| ESP_035651_2210 (Amazonis) | 5,500 | 7,374 | 0.75 | 0.59 | 0.99 |
| ESP_036884_2175 (Mamers Valles) | 3,266 | 7,109 | 0.46 | 1.61 | 1.08 |
| ESP_061075_2195 (Arcadia) | 6,237 | 7,922 | 0.79 | 0.52 | 0.55 |

- **Fewer rocks in brain coral** in 12 of 13 scenes: 10,417 against 14,196 per km² overall (ratio 0.73). ESP_033165 is the exception.
- **It is the brain coral, not the slope it sits on.** Matching outside density to brain coral's own mix of 100 m slope and local slope, brain coral holds 0.74× the rocks ≥ 1 m that the ground around it would (95% interval 0.64–0.87 across 11 independent sites; stereo pairs count once). 10 of 11 sites are below 1 (sign test p = 0.012; t-test on log ratios p = 0.002). Fake brain coral strips on 4 control scenes with no brain coral average 0.87–1.13 over 11 fake sites; a mean as low as 0.74 came up in fewer than 1 in 1,000 draws. Per-site intervals resample 1 km tiles. See `benchmarks/control_regions.py` and `benchmarks/results/control_regions.json`.
- **Much of the deficit may be detection.** Identical synthetic rocks planted in 10 crops inside and 10 outside brain coral per scene (`rockdetector/injection.py`, `benchmarks/injection_recovery.py`, run with the v1.3 survey detector) come back 0.82× as often inside (1–1.5 m, 95% 0.67–1.02 across sites; from 0.53 to 1.55 by site), and less often the bigger they are (0.87× at 1 m, 0.81× at 1.5 m, 0.63× at 2 m, 0.55× at 3 m): brain coral's rough surface hides shadows. Dividing it out, brain coral holds **0.90× the rocks ≥ 1 m** of slope-matched ground (95% 0.77–1.06, t-test p = 0.18, 6 of 11 sites below 1), so a deficit beyond detection is not established. Without the unvetted Amazonis scene, 0.90× (0.76–1.08). With the v1.2 detector the same test gave 0.83× (0.70–0.97); v1.3 checks big rocks more strictly, and that check is harder to pass on rough ground. At ≥ 2 m the uncorrected matched ratio is 0.62× (0.49–0.78), close to the 0.55–0.63× recovery ratio there, so the big-rock deficit is mostly detection too.
- **Ridges hold more rocks than troughs inside brain coral** in 8 of the 10 Mensae scenes, more strongly than outside, but not at two of the three new sites (Amazonis and Arcadia, ridge ÷ trough 0.63 and 0.57), so the ridge preference is not general. Ridge ÷ trough is rock density on ground more than 0.9 m above the local 100 m plane divided by density more than 0.9 m below it, so terrain shape cancels out. ESP_028531 and ESP_062730 show no ridge preference, the same sites the frost heave study flagged.
- **Repeat images agree.** ESP_035862/ESP_035928 and ESP_046707/ESP_055146 are the same sites under different sun angles; their densities differ by 3 to 5%.
- **Cross-check with the old outputs.** The share of brain coral rocks above the local plane matches the frost heave study's old-detector numbers within 4 points in 8 of 10 scenes (6 and 9 points in the other two) (`benchmarks/data/old_rock_sorting_per_image.csv`).
- **Observational limit: only boulders.** HiRISE at 0.25 m/px resolves rocks of about 1 m (4 px) and up. Planted 0.75 m rocks are measured as about 1.0 m and planted 1 m rocks as about 1.2 m, so sizes near the limit pile up around 1 m, and synthetic rocks of 0.75 to 1.5 m are found only 25 to 40% of the time (median over scenes, `benchmarks/results/injection_recovery.json`). Absolute densities are therefore lower limits; only inside ÷ outside comparisons that carry the same correction are meaningful. Frost sorting moves mostly gravel and cobbles (centimetres to decimetres), far below the pixel size, so these results test only the boulder fraction: a missing signal here says nothing about smaller stones. Golombek-style models describe smaller rocks on the plains and are not fitted here.

Per-scene tables and plots are in `output/<scene>_RED_A_01_ORTHO/rockdetector_v1/`, and `output/rockdetector_v1_region_summary_all_scenes.csv` combines them.

### Results on PSP_001410_2210 (first scene, rocks of 1.5 m and more)

![](figures/rock_layers_brain_coral_edge.png)

| Region | Area (km²) | Rocks ≥ 1.5 m | Rocks per km² | Median diameter (m) |
| --- | --- | --- | --- | --- |
| Brain coral | 22.3 | 133,259 | 5,969 | 1.72 |
| Outside | 37.9 | 367,516 | 9,707 | 1.72 |

Brain coral holds about 40% fewer rocks per km² than the terrain around it, with the same median size. Inside the brain coral, ground more than 0.9 m below the local 100 m plane holds about 56% of the rock density found near the plane; outside, the same lows hold about 93%.

![](figures/elevation_enrichment.png)
![](figures/size_frequency.png)

Old versus new on four 1024x1024 crops (two inside, two outside the brain coral), each detector retrained three times on a different random 90% of the labels:

![](figures/old_vs_new_validation.png)

The new detector finds the same rocks after retraining as often as the old one (97%), is unaffected by a change of image gain and offset (100% vs 93%), and keeps about 1,650 rocks per crop where the old one flags about 4,400 blobs. 98% of the new rocks are also in the old output. No full-scene ground truth exists yet, so these are agreement measures, not precision and recall. Outputs are in `output/PSP_001410_2210_RED_A_01_ORTHO/rockdetector_v1/`, and `benchmarks/report_page/` builds the interactive report.

Caveats: rocks wider than about 3 m are not measured (15 px background box); shadow width likely inflates diameters at 1 to 2 m, so absolute rock cover and the fitted Golombek k (about 20%) run high; the 1 m DEM smooths the smallest brain coral ridges.

`benchmarks/compare_models.py` compares the old ensemble with the new classifier on the labelled patches. Run the tests with `pytest tests/ -v` and lint with `ruff check rockdetector tests`.

### Try it in the browser

`web/index.html` is a standalone page (no build step, no server code) that runs the detector on two example HiRISE crops or on your own PNG or JPEG, entirely in the browser. Serve the repository with any static server (`python -m http.server`, then open `http://localhost:8000/web/`), or turn on GitHub Pages for the repository; the root `index.html` forwards to it.

- Drag to pan, scroll to zoom, raise the probability threshold, and download the rocks as CSV.
- **Label mode**: click a detection to mark it rock, not a rock or unsure (or hover and press <kbd>R</kbd>, <kbd>N</kbd>, <kbd>U</kbd>); shift-click to mark a rock the detector missed. **Least sure next** jumps to the unlabelled detection the model is least certain about.
- Labels stay in the browser until you download them. Each label carries its 11 × 11 pixel window, so `python benchmarks/train_all.py --training training/ --out model.joblib --demo-labels rock_labels.json` adds them as a held-out set and to the final model without needing the image. The file format is checked by `rockdetector.training.demo_label_patches` and `tests/test_demo_labels.py`.

### Which preprocessing and which classifier?

`benchmarks/preprocess_compare.py` trains every combination with one labelled set held out and scores it on that set, for each of the four sets in turn (PSP_001410 training and test CSVs, ESP_016287 RDR patches, 184 big-rock candidates from 13 scenes). Speed is the classifier step alone on one CPU core. `benchmarks/plot_classifier_curves.py` draws the ROC, precision-recall and calibration curves of the model in use.

![ROC, precision-recall and calibration curves](benchmarks/results/classifier_curves.png)

| Preprocessing | Model | AUC, mean of sets | AP, mean of sets | AUC, pooled | Windows per s |
| --- | --- | --- | --- | --- | --- |
| Z-scored + 8 shadow features (in use) | Gradient-boosted trees (in use) | 0.946 | 0.841 | 0.951 | 28k |
| Z-scored + 8 shadow features | Smaller boosted trees (60 × 15 leaves) | 0.947 | 0.839 | 0.947 | 73k |
| Z-scored + 8 shadow features | LightGBM | 0.944 | 0.828 | 0.949 | 132k |
| Shadow features + 5 gradient features | Gradient-boosted trees | 0.944 | 0.839 | 0.952 | 27k |
| Z-scored + 8 shadow features | Random forest | 0.936 | 0.809 | 0.948 | 39k |
| Z-scored + 8 shadow features | Logistic regression | 0.919 | 0.807 | 0.949 | 223k |
| Min-max scaled window | Gradient-boosted trees | 0.929 | 0.814 | 0.939 | 27k |
| Z-scored window | Gradient-boosted trees | 0.924 | 0.803 | 0.939 | 28k |
| Rank-scaled window | Gradient-boosted trees | 0.892 | 0.745 | 0.928 | 27k |
| Raw pixels | Gradient-boosted trees | 0.849 | 0.663 | 0.885 | 21k |

All 17 rows are in `benchmarks/results/preprocess_compare.json` and on the site's Methods tab. What this shows:

- Scaling each window matters most (raw pixels 0.849, z-scored 0.924); the 8 shadow features add the rest (0.946). Blurring, rank scaling and extra gradient features do not help.
- The tree models are within 0.01 AUC of each other. A smaller boosted model matches the one in use at 2.6× the speed, and LightGBM at 4.7×, so a switch is a speed choice, not an accuracy one. The model in use stays until a full-scene comparison shows the same rocks.
- The weakest set is the big-rock candidates (AUC 0.855, AP 0.49 against a 10% base rate): these are hard cases chosen near the decision boundary, which is why big rocks also go through the full-resolution confirmation.
- Calibration is fair (ECE 0.05) but low probabilities are under-confident: windows scored 0.1 to 0.3 are rocks 30 to 50% of the time.

#### The original scaling and window size

The first classifier (`trainer.py` on `main`) scaled each window as `(x - mean) / (1 + std)`; the extra 1 DN keeps faint, noisy windows small. `benchmarks/window_compare.py` cuts the 19 px PSP_001410 labels (`training_data_361.csv`, `testing_data_361.csv`, 4,462 windows) down to 7–19 px and scores each scaling by 5-fold cross-validation and on the test CSV; results in `benchmarks/results/window_compare.json`. Faint windows are the third with the least spread; small shadows are the third of rocks with the fewest dark pixels.

| Scaling (boosted trees, 5-fold CV) | Window | AUC | Recall at 90% precision | AUC, faint windows | AUC, small shadows |
| --- | --- | --- | --- | --- | --- |
| Z-scored | 11 px | 0.970 | 0.819 | 0.985 | 0.981 |
| Original `(x - mean) / (1 + std)` | 11 px | 0.973 | 0.852 | 0.988 | 0.981 |
| Z-scored + 8 shadow features (in use) | 11 px | 0.975 | 0.856 | 0.990 | 0.984 |
| Original + 8 shadow features | 11 px | 0.977 | 0.875 | 0.990 | 0.985 |
| Original + 8 shadow features | 9 px | **0.978** | **0.884** | **0.991** | **0.986** |

- The original scaling does keep more of the faint signal than a plain z-score, and 9 px windows beat 11 px; larger windows do no better at any scaling.
- Held out by labelled set (`preprocess_compare.py`, rows added to its JSON), the gain disappears: original + shadow features at 9 px scores mean AUC 0.946 (pooled 0.956) against 0.946 (0.951) for the setting in use. The original scaling alone falls to 0.794 on the big-rock set, which is from 8-bit ORTHO images; 1 DN is a bigger share of an 8-bit window's spread than of a 10-bit one, so the scaling depends on the product.
- The setting in use stays for now. Original + shadow features at 9 px (also 2.8× faster) is the candidate, to be decided on the new small-rock labels from the survey's own 8-bit images (Label tab, "Small rocks"; `benchmarks/review_batch.py --focus small`).

## Website: Explore, Analyze, Label, Methods

`python benchmarks/report_page/build.py --runs runs/ --training training/ --out site/` builds a static site in the style of Exoplanet Science Lab:

- **Explore**: the 13-scene survey (plus 4 control scenes), scene by scene, with maps, size-frequency and terrain charts.
- **Analyze**: run the detector on your own PNG or JPEG in the browser. Nothing is uploaded; `web/detector.js` is a port of `find_rocks` tested against it.
- **Label**: whole-tile labelling with the detector's rocks drawn, for precision and completeness by size.
- **Methods**: how the detector works, training data, learning curve, validation, repeatability, limits, the draft's observables, references and the commands to reproduce everything.

## Validation of each component (v1.4)

Every step has a check that anyone can rerun. Unit tests run with `pytest tests/ -v`; the benchmark scripts write the numbers below.

| Component | Check | Result | Where |
| --- | --- | --- | --- |
| Classifier | Each labelled set held out, model trained on the rest (3 seeds) | PSP_001410 test CSV: AUC 0.976, F1 0.906; ESP_016287 RDR patches: AUC 0.999, F1 0.907; PSP_001410 training CSV: AUC 0.953, F1 0.823 | `benchmarks/train_all.py`, `benchmarks/results/train_all.json` |
| Classifier vs old ensemble | Same held-out patches | AUC 0.979 vs 0.972, F1 0.896 vs 0.870 (test CSV) | `benchmarks/compare_models.py` |
| Stability | Retrained on random 90% subsets; image gain changed | 97% same rocks (old 97%); 100% same rocks after a brightness change (old 93%) | `benchmarks/validate_scene.py` |
| v1.1 vs v1.0 model | Rocks of 3 px and more on six scenes' map crops | 94.6% of v1.1 rocks are in v1.0, counts within 1.2% | `benchmarks/results/train_all.json` |
| Linear gate | Threshold set for 99% recall of labelled rocks; trees run only where they can change the result | Same shadows with and without the gate's support mask | `tests/test_shadows.py` |
| Tiling and workers | Tiled, untiled and multi-process runs on synthetic scenes | Identical rock tables | `tests/test_tiling.py`, `tests/test_shadows.py` |
| Sizes from labels | MAP_SCALE, incidence and azimuth parsed from PDS3 labels | Unit tests on label parsing and shadow direction | `tests/test_labels.py` |
| Repeat imaging | Same sites imaged twice under different sun (ESP_035862/035928, ESP_046707/055146) | Densities agree within 3 to 5% | `output/rockdetector_v1_region_summary_all_scenes.csv` |
| DTM placement | Georeferenced sampling and plane removal on synthetic DEMs | Plane removed to 1e-6 m; slope of a known plane within 0.01° | `tests/test_analysis.py` |
| Terrain enrichment | Rocks that follow the terrain give a flat density profile | Profile flat within 10% | `tests/test_analysis.py` |
| Cross-check with earlier outputs | Share of brain coral rocks above the local plane vs the old pipeline's outputs | Within 4 points in 8 of 10 scenes | `benchmarks/data/old_rock_sorting_per_image.csv` |
| Mask transfer | Classifier masks moved from the RDR grid to the ORTHO grid, registered on the RDR browse image, against hand-made ORTHO masks | IoU 0.64–0.87 on 5 scenes; RDR pointing offsets up to 1.4 km found and removed | `benchmarks/transfer_masks.py`, `tests/test_labels.py` |
| Terrain matching | Outside density per slope bin applied to brain coral ground, on synthetic regions with equal density per bin; tile bootstrap on a planted 0.7 | Matched ratio 1 where the raw ratio is under 0.5; the bootstrap interval covers 0.7 | `rockdetector/controls.py`, `tests/test_controls.py` |
| Injection recovery | Synthetic rocks (lit half, shaded half and cast shadow, blurred like the camera, darkness from each scene's real rocks) planted inside and outside brain coral | Recovered and sized right on a real crop (unit test); inside ÷ outside recovery 0.82 across sites with the v1.3 detector (0.89 with v1.2), falling to 0.55 at 3 m | `rockdetector/injection.py`, `tests/test_injection.py`, `benchmarks/results/injection_recovery.json` |
| Big-rock confirmation | 208 hand-labelled candidates of 1.5 m and up from 13 brain coral scenes (18 rock, 166 not, 24 unsure); planted rocks of 1–3 m on 8 scenes | Half-resolution candidates: 7 of 8 rocks and 8 of 57 non-rocks pass (thresholds set on these labels, so in-sample). Full-resolution detections of 1.5 m and up: 7 of 9 rocks and 20 of 35 non-rocks pass. Planted 2–3 m rocks found 1.5–2.5× as often as v1.2 (still 10–32%) and measured 1.8–2.3 m instead of ~1.3 m; 97–98% of rocks under 1.5 m kept | `rockdetector/confirm.py`, `tests/test_confirm.py`, `benchmarks/big_rock_labels.py`, `benchmarks/results/big_rock_labels.json` |
| Null from control scenes | Fake brain coral strips (48% of a scene) on 4 scenes with no brain coral | Average of 11 fake sites within 0.87–1.13 (95%) | `benchmarks/control_regions.py` |
| Browser export | JSON model evaluated by the reference evaluator | Identical probabilities on the held-out patches | `tests/test_export.py` |
| Preprocessing and model choice | 8 preprocessing options and 7 classifiers, each labelled set held out in turn | In use: mean held-out AUC 0.946, pooled 0.951; raw pixels 0.849; smaller trees equal at 2.6× the speed | `benchmarks/preprocess_compare.py`, `benchmarks/results/preprocess_compare.json` |
| Browser labelling | Patches cut in the browser load in Python; wrong formats rejected; full run in a headless browser | Tests pass; labels from the page train directly | `web/labels.js`, `tests/test_demo_labels.py` |
| Browser detector | `web/detector.js` under Node on two real HiRISE crops with a no-data corner, against the Python pipeline | Identical rocks (201 of 201, 24 of 24), same sizes and probabilities | `tests/test_web_detector.py` |
| Does more data help | Held-out average precision against training-set size, each set held out | Levels off after about 2,000 windows | `benchmarks/learning_curve.py`, `benchmarks/results/learning_curve.json` |
| Repeat imaging, rock by rock | Rocks matched within 1 m between two images of the same ground (two pairs, both ways) | Found again: 36–49% at 0.75–1 m, 59–65% at 1–1.5 m, 72–75% at 1.5–2.5 m; diameters at 1–2.5 m repeat within ~15% (middle half), above 2.5 m a re-imaged rock measures ~0.8× | `benchmarks/repeat_pairs.py`, `benchmarks/results/repeat_pairs.json` |
| Whole-tile scoring | Precision and completeness by size from exhaustively labelled tiles | Unit tests on synthetic labels; real tiles are being labelled on the site's Label tab | `rockdetector/tiles.py`, `tests/test_tiles.py`, `benchmarks/score_tiles.py` |

Not yet validated: there is no full-scene ground truth, so completeness by size is known only as the lower limit from repeat imaging. The site's Label tab collects whole labelled tiles (120 tiles of 48 m, cut by `benchmarks/label_tiles.py` from all ten scenes, half inside brain coral) to measure it; `benchmarks/score_tiles.py` scores them and cuts training windows from them.

### Audit findings (v1.1)

- The shadow geometry is right: height = shadow length × scale / tan(incidence), with incidence from the zenith; shadows point away from the sub-solar azimuth.
- The patch classifier is not the weak link: held-out average precision levels off after about 2,000 labelled windows, so more windows of the same kind will not help much.
- Completeness at small sizes is: below 1 m fewer than half the rocks found in one image are found in a second image of the same ground. Counts below 1 m are lower limits, and their scene totals are stable only because misses and false shadows balance.
- The main result does not rest on the small rocks: the inside ÷ outside density ratio is below 1 in 12 of 13 scenes at ≥ 0.75 m, ≥ 1 m and ≥ 2 m.
- Sizes above 2.5 m are rough (shadows merge or split between images), and almost all labelled windows come from two images (49° and 43° sun); only the 184 big-rock candidates come from all 13 scenes. The 289-candidate review batch on the Label tab and whole tiles from all ten scenes address both. Rock heights depend on the sun angle (height ÷ diameter is 0.5 at 62° incidence and 1.2 at 42°), so heights are compared only within a scene.

## Observables for the sorted-stone-circle draft

`benchmarks/draft_observables.py` measures four predictions from the draft's Table 2 on all 13 brain coral scenes with the v1.3 detector
(11 independent DTMs: ESP_035862/035928 and ESP_046707/055146 share a DTM). Results are in
`benchmarks/results/draft_observables.json`; checks are in `tests/test_analysis.py`
(`local_relief` on a synthetic ridge train, gaps give NaN, `share_at_most`). `benchmarks/height_by_position.py` adds a burial test.

| Observable | Result | Check / caveat |
| --- | --- | --- |
| Rock size on ridges vs troughs (ridge/trough = more than 0.9 m above/below the 100 m plane) | Inside brain coral, troughs hold 0.61× the ridge density for 0.75–1.25 m rocks, 0.67× for 1.25–1.5 m and 0.58× for 1.5–3 m (pooled counts over pooled areas); outside, 1.00–1.04×. Per DTM site, dividing by the same ratio outside: 0.70× (0.75–1.25 m, 8 of 11 sites below 1, t-test on logs p = 0.03) and 0.72× (1.5–3 m, 7 of 11, p = 0.09). Large ÷ small 1.04 (4 of 11 below 1, p = 0.37). | No size-selective signal: troughs lose rocks of every size alike, which is not what frost sorting predicts. Planted rocks (`benchmarks/injection_by_position.py`, 1–2 m, 13 scenes) are found 0.88× as often in brain coral troughs as on its ridges relative to outside (0.68–1.13), so part of the trough deficit is detection: corrected, 0.79× (0.62–1.01, 9 of 11 sites below 1, p = 0.06). Rock height ÷ width (1–2 m rocks, under 10° slope) is 4.5% lower in brain coral troughs than on ridges and 2% lower outside, too small to mean half-buried rocks. Rocks below 0.75 m (3 px) cannot be tested, and the detection correction rests on synthetic rocks. No trend of the brain coral deficit with latitude: Spearman 0.15 (p = 0.67) across the 11 survey sites at 37–42°N. Two more sites at 43.4 and 43.7°N (`benchmarks/north_catalog.json`, classifier masks flagged but not vetted), compared on a lighter slope-only match (`benchmarks/latitude_trend.py`, r = 0.93 with the full method in logs), give 0.84 and 0.90 against 0.43–1.20 (geometric mean 0.65) for the survey sites. That is weaker than average, but two sites are not a trend (Spearman over 13 sites 0.13, p = 0.67). No brain coral with a DTM was found farther north or south. |
| Share of brain coral with slope ≤ 3° | Area-weighted over 11 DTMs: 89% at a 100 m baseline (outside 54%), 68% at 30 m (47%), 22% at 10 m (29%), 13% at the DTM posting (18%). 9 of 11 DTMs are ≥ 50% at 30 and 100 m; ESP_046707 (18% at 30 m) sits on a regional slope and ESP_036884 is 30%. | The ≤ 3° claim holds at ≥ 30 m baselines; below that the ridges' own flanks dominate. Slope is a least-squares plane per box. |
| Ridge height, base to crest | Max−min of the DTM within 21 m after removing a 30 m plane: brain coral median 1.8–3.4 m per scene (p10–p90 1.0–4.6 m); outside 1.1–2.3 m. Excess over outside: 0.2–2.3 m. | The outside value is a floor from DTM noise and ordinary roughness. 1 m DTMs smooth narrow ridges, so open-cell ridges (~5 m wide) are underestimated. Consistent with 0.2–2 m (Pearson et al. 2024) at the low end and 2–6 m closed-cell ridges (Meyer et al. 2022) at the high end. Meyer et al. fit sine profiles on the same ESP_033165 DTM and found 0.6–1 m for most ridge types and 3–6 m for the largest; a max−min window reads higher than a fitted amplitude. |
| Rock density on closed- vs open-cell brain coral | **Not measured.** Our masks do not separate cell types. | Next step: classify cells from the DTM by ridge height and spacing (closed: 2–6 m tall, 10–20 m wide; open: 0.5–1 m, ~5 m) and validate on hand-labelled areas before comparing densities. |

## References

- Golombek, M. P., et al. (2008). Size-frequency distributions of rocks on the northern plains of Mars with special reference to Phoenix landing surfaces. *J. Geophys. Res.* 113, E00A09. [doi:10.1029/2007JE003065](https://doi.org/10.1029/2007JE003065). Shadow-based rock diameter and height from HiRISE.
- Kirk, R. L., et al. (2008). Ultrahigh resolution topographic mapping of Mars with MRO HiRISE stereo images. *J. Geophys. Res.* 113, E00A24. [doi:10.1029/2007JE003000](https://doi.org/10.1029/2007JE003000). The DTMs used here.
- Levy, J. S., Head, J. W., & Marchant, D. R. (2009). Concentric crater fill in Utopia Planitia: History and interaction between glacial "brain terrain" and periglacial mantle processes. *Icarus* 202, 462–476. [doi:10.1016/j.icarus.2009.02.018](https://doi.org/10.1016/j.icarus.2009.02.018).
- McEwen, A. S., et al. (2007). Mars Reconnaissance Orbiter's High Resolution Imaging Science Experiment (HiRISE). *J. Geophys. Res.* 112, E05S02. [doi:10.1029/2005JE002605](https://doi.org/10.1029/2005JE002605).
- Morgan, A. M., et al. (2025). Crater retention timescales of brain coral terrain record past climatic change on Mars. *Planet. Sci. J.* [doi:10.3847/PSJ/adf1aa](https://doi.org/10.3847/psj/adf1aa).
- Meyer, G. S., Zheng, W., & Pritchard, M. E. (2022). Geomorphological and topographic characteristics of brain terrain in the Ismenius Lacus quadrangle, Mars. *53rd LPSC*, abstract 1737. [PDF](https://www.hou.usra.edu/meetings/lpsc2022/pdf/1737.pdf). Closed-cell ridges 2–6 m, open-cell 0.5–1 m.
- Noe Dobrea, E. Z., et al. (2007). Patterned ground as an alternative explanation for the formation of brain coral textures in the mid latitudes of Mars. *7th Int. Conf. on Mars*, abstract 3358. [PDF](https://www.lpi.usra.edu/meetings/7thmars2007/pdf/3358.pdf). Notes that the texture fades where slopes steepen.
- Pearson, K. A., et al. (2024). Mapping "brain terrain" regions on Mars using deep learning. *Planet. Sci. J.* 5, 167. [doi:10.3847/PSJ/ad5673](https://doi.org/10.3847/PSJ/ad5673). Source of the brain coral masks.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *J. Mach. Learn. Res.* 12, 2825–2830. Gradient-boosted trees and logistic regression used here.

## Evaluation (original pipeline)

To find/segment rocks in your image use the script below

`python eval_rock.py -i images/PSP_001410_2210_RED_A_01_ORTHO.JP2`

![](figures/RandomForest_100_91_whiten_prediction.png)

Use the `--plot` flag on the `eval_rock.py` script to plot results while evaluating. The script can take up to 24 hours on some images and will save a mask of the predicted rock shadows that are used for the analysis below. No fine-tune or parameter tuning is necessary, the algorithm is trained on a variety of images and is robust to different lighting conditions and surface types. The algorithm is also parallelized and can take advantage of multiple cores on your machine.

```
usage: eval_rock.py [-h] [-i IMAGE] [-r RES] [-th THREADS] [-tr TRAIN] [-te TEST] [-o OUTDIR] [-p]

optional arguments:
  -h, --help            show this help message and exit
  -i IMAGE, --image IMAGE
                        Choose a JPEG2000 image to decode
  -r RES, --res RES     Resolution level to decode (0 is highest resolution)
  -th THREADS, --threads THREADS
                        number of threads for reading in JP2000 image
  -tr TRAIN, --train TRAIN
                        training data for rocks
  -te TEST, --test TEST
                        testing data for rocks
  -o OUTDIR, --outdir OUTDIR
                        Directory to save output images
  -p, --plot            plot results
```

## Density estimate

After evaluating an image the output mask can be used to estimate a rock size distribution. The `mask2density.py` script takes a mask of the rock shadows and calculates the rock size distribution. If you provide the script with a mask it can separate the rock size distribution into different regions of the image.

![](output/PSP_001410_2210_RED_A_01_ORTHO/cdf_rock_density.png)

The data shown above is the same however the bottom plotis in a log scale and shows how the two regions converge at the largest rock sizes. 

```
usage: mask2density.py [-h] [-i IMAGE] [-o OUTDIR] [-th THREADS]

optional arguments:
  -h, --help            show this help message and exit
  -i IMAGE, --image IMAGE
                        Choose a JPEG2000 image to decode
  -o OUTDIR, --outdir OUTDIR
                        Directory to save outputs
  -th THREADS, --threads THREADS
                        number of threads for reading in JP2000 image
```

## DEM Analysis

The rock shadow segments are used to calculate the rock size distribution using a formalism similar to https://agupubs.onlinelibrary.wiley.com/doi/epdf/10.1029/2007JE003065 and https://agupubs.onlinelibrary.wiley.com/doi/epdf/10.1029/2021EA001959 . The `mask2dem.py` script takes a mask of the rock shadows and calculates the rock size distribution. If the corresponding DEM is provided, the script will also correlate the positions to elevation. 

```
python mask2dem.py 
--mask images/PSP_001410_2210_RED_A_01_ORTHO/mask.png 
--dem images/DTEEC_002175_2210_001410_2210_A01.IMG
```

![](output/PSP_001410_2210_RED_A_01_ORTHO/rock_7735_8325.png)

Brain coral is a terrain on Mars that has a similar appearance to a sorted stone circle on Earth. The rock size distribution can be used to infer the geological history of the terrain. For example, the rock size distribution can be used to infer the history of ice and mechanisms that have shaped the landscape e.g. freeze-thaw cycles, ice sublimation, and ice flow. Brain coral masks can be integrated with our analysis and are generated from https://github.com/pearsonkyle/Mars-Brain-Coral-Network

![](images/PSP_001410_2210_RED_A_01_ORTHO_classifier_mask.png)

That mask is low resolution which is from the classifier algorithm in that repo however full-resolution masks are also available. 

![](output/PSP_001410_2210_RED_A_01_ORTHO/elevation_distribution.png)

~1.5 million rocks go into estimating those distributions. They're computed from many tiles that look like such:

![](output/PSP_001410_2210_RED_A_01_ORTHO/cdf_gradient_distribution.png)

## Make new training data

The `label_maker.py` script is used to create/add training data. It takes a JPEG2000 image as input and then you can use the mouse to label regions of the image as either rocks or not rocks. The script will then save the image patches in a directory called `patches` in the current directory. The patches are saved as 11x11 images. The script will organize them based on the source images and class label. The class directory will contain the training samples along with pickle files storing the positions and image data, separately. This is useful for later when you want to train different models using the curated samples.

![](figures/overview.png)

`python label_maker.py -i images/PSP_001410_2210_RED_A_01_ORTHO.JP2`

### Keyboard Commands:
  - `n`: next tile in big image
  - `d` : delete last sample
  - `c`: change class
  - `t`: train model
  - `p`: predict rocks in image
  - `i`: clear patches
  - `left click`: create training sample


The label making script is set up to distinguish things that are and are not rocks. You can switch between the two classes by pressing the “c” button. Then a label will appear in the bottom right plot based on which class you are currently labelling. Rocks are green and the background is orange. After making a few hundred labels in each class, you can train a classifier by pressing the “t” button and then look at the terminal to see its accuracy. Afterwards, if you want to visualize some predictions, press the “p” button. A bunch of red squares should pop up. In some cases rocks are only visible in the bottom right plot when you mouse over the region but not the main image due to how it is scaled. The rock algorithm sees something similar to the bottom right plot. The classifier is a random forest algorithm from scikit learn.

```
usage: label_maker.py [-h] [-ws WINDOW] [-os OUTSIZE] [-o OUTDIR] [-n NAME] [-i IMAGE] [-r RES] [-t THREADS] [-re]

optional arguments:
  -h, --help            show this help message and exit
  -ws WINDOW, --window WINDOW
                        size of window to search
  -os OUTSIZE, --outsize OUTSIZE
                        size of output window
  -o OUTDIR, --outdir OUTDIR
                        Directory to save output images
  -n NAME, --name NAME  Name of output images
  -i IMAGE, --image IMAGE
                        Choose a JPEG2000 image to decode
  -r RES, --res RES     Resolution level to decode (0 is highest resolution)
  -t THREADS, --threads THREADS
                        number of threads for background class
  -re, --reset          delete existing labels4
```

After some images are labelled we can export the samples to a CSV file and later compile it into a single file which we can easily share and use for training. To create a CSV file run the `make_csv.py` script. The script will create a CSV file in the current directory with the name `samples.csv`. The CSV file will contain the image path, class label, and position of the sample. The script will also create a directory called `patches` which will contain the training samples. The patches are saved as 11x11 images. The script will organize them based on the source images and class label. The class directory will contain the training samples along with pickle files storing the positions and image data, separately. This is useful for later when you want to train different models using the curated samples.

`python make_csv.py -i images/PSP_001410_2210_RED_A_01_ORTHO.JP2 -ws 11`

Make sure to run this script on each image you labelled. Afterwards, combine all of the available CSV files into a single one for training.

`python combine_csv.py`


## Image labels

To download the data used in our study, navigate to the `images/` folder and run the download script or download the data manually from the HiRISE website:

https://www.uahirise.org/PDS/DTM/ESP/ORB_037200_037299/ESP_037262_1845_ESP_036761_1845/ESP_037262_1845_RED_A_01_ORTHO.JP2
https://www.uahirise.org/PDS/DTM/ESP/ORB_037200_037299/ESP_037262_1845_ESP_036761_1845/DTEEC_037262_1845_036761_1845_U01.IMG
https://www.uahirise.org/PDS/DTM/PSP/ORB_002100_002199/PSP_002175_2210_PSP_001410_2210/PSP_001410_2210_RED_A_01_ORTHO.JP2
https://www.uahirise.org/PDS/DTM/PSP/ORB_002100_002199/PSP_002175_2210_PSP_001410_2210/DTEEC_002175_2210_001410_2210_A01.IMG

https://hirise.lpl.arizona.edu/dtm/ESP_037262_1845
https://hirise.lpl.arizona.edu/dtm/PSP_001410_2210


## Training

![](figures/rock_roc.png)

After collecting a bunch of training samples we train an ensemble of 10 random forests using 4598 images (11x11) and evaluated on 302 images (102 rock, 200 background). The ROC plot can be reproduced running `trainer.py`.


## Reproducing Results
1. `conda create -n rock python=3.9`
2. `conda activate rock`
3. `conda install numpy scipy matplotlib pandas`
4. `conda install scikit-learn scikit-image opencv`
5. `pip install glymur tqdm`
6. `cd images`
7. `chmod +x batch_download.sh`
8. `./batch_download.sh`
9. `cd ..`
10. `python label_maker.py -i images/PSP_001410_2210_RED_A_01_ORTHO.JP2`
11. `python make_csv.py -i images/PSP_001410_2210_RED_A_01_ORTHO.JP2 -ws 11`
12. `python label_maker.py -i images/ESP_037262_1845_RED_A_01_ORTHO.JP2`
13. `python make_csv.py -i images/ESP_037262_1845_RED_A_01_ORTHO.JP2 -ws 11`
14. `python combine_csv.py -ws 11`
15. `python trainer.py -ws 11`
16. `python eval.py -i images/PSP_001410_2210_RED_A_01_ORTHO.JP2`
17. `python eval.py -i images/ESP_037262_1845_RED_A_01_ORTHO.JP2`
18. `python mask2density.py -i images/PSP_001410_2210_RED_A_01_ORTHO.JP2`
19. `python mask2density.py -i images/ESP_037262_1845_RED_A_01_ORTHO.JP2`


## re-training on different window sizes
1. `python make_csv.py -i images/PSP_001410_2210_RED_A_01_ORTHO.JP2 -ws 19`
2. `python make_csv.py -i images/ESP_037262_1845_RED_A_01_ORTHO.JP2 -ws 19`
3. `python combine_csv.py -ws 19`
4. `python trainer.py -ws 19`


# License

Copyright 2023, by the California Institute of Technology. ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged. Any commercial use must be negotiated with the Office of Technology Transfer at the California Institute of Technology.
 
This software may be subject to U.S. export control laws. By accepting this software, the user agrees to comply with all applicable U.S. export laws and regulations. User has the responsibility to obtain export licenses, or other export authority as may be required before exporting such information to foreign countries or providing access to foreign persons.


# Acknowledgments

The research described in this publication was carried out in part at the Jet Propulsion Laboratory, California Institute of Technology, under a contract with the National Aeronautics and Space Administration. This research has made use of the High Resolution Imaging Science Experiment on the Mars Reconnaissance Orbiter, under contract with the National Aeronautics and Space Administration. We acknowledge funding support from the National Aeronautics and Space Administration (NASA) Mars Data Analysis Program (MDAP) Grant Number NNH19ZDA001N.

## Paper Abstract

We developed an automated rock detection algorithm using a random forest (Breiman, 2001) ensemble classifier consisting of 10 individual models trained through k-fold cross-validation on approximately 4,000 manually labeled boulders in HiRISE imagery. The ensemble approach improves robustness and accuracy by combining multiple independent predictions, reducing overfitting and handling noise in the input data more effectively than single classifiers. Each model processes 11x11 pixel windows of standardized pixel values which limits the maximum detectable boulder size to approximately 3-6m depending on image resolution. To reduce false positives and influence from bad pixels we limit a minimum detection size of 3 pixels corresponding to ~1-1.5 meter. The standardization of pixel values acts as an automated contrast adjustment, eliminating the need for manual tuning and improving performance over previous techniques (Banfield 2011, Golembeck 2012, 2021). We employ a sliding window approach across the full image to generate a complete segmentation map for all boulders, which is then integrated with brain coral terrain masks generated through convolutional neural networks (Pearson et al., 2024) to enable comparative analysis of rock distributions.

After generating the initial segmentation map, we isolate individual boulders and analyze their shadow characteristics along with local elevation context. The extent of each boulder's shadow is measured and combined with the solar incidence angle from the image metadata to compute approximate boulder dimensions. To analyze the relationship between rock placement and local topography, we compute relative elevation by fitting and subtracting a plane from 100x100 m² regions surrounding each detected boulder. This local detrending removes bias from regional slopes and allows us to focus on boulder positions relative to immediate topographic features like ridges and depressions. Our analysis is performed using orthorectified images and HiRISE-derived digital elevation models (DEMs) to ensure precise spatial alignment. The combination of ensemble classification, automated shadow analysis, terrain masks, and detrended topographic data allows us to quantify rock densities and local elevation distributions across brain coral terrain systematically. We analyzed 10 different images measuring rock concentrations and elevation distributions both within brain coral terrain and in adjacent control regions outside the terrain masks, enabling robust testing of competing formation hypotheses through direct comparison of rock populations inside and outside these distinctive landforms


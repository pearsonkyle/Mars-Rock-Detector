"""Build data and images for the interactive report page."""
import os, sys, json, base64, io
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2**40)
sys.path.insert(0, '/home/user/Mars-Rock-Detector')
import numpy as np, pandas as pd, cv2, rasterio
from PIL import Image
from skimage import measure
from rockdetector import analysis
from rockdetector.labels import ImageGeometry

D = '/home/user/data'
img = np.load(f'{D}/psp1410.npy', mmap_mode='r')
H, W = img.shape
brain = (cv2.imread('/home/user/Mars-Rock-Detector/images/PSP_001410_2210_RED_A_01_ORTHO_classifier_mask.png', 0) > 0).astype(np.uint8)
geo = ImageGeometry.from_labels(f'{D}/PSP_001410_2210_RED_A_01_ORTHO.LBL', f'{D}/PSP_001410_2210_RED.LBL')
rocks = pd.read_csv(f'{D}/analysis/rocks_with_terrain.csv')
with rasterio.open(f'{D}/PSP_001410_2210_RED_A_01_ORTHO.JP2') as s: itf = s.transform
with rasterio.open(f'{D}/DTEEC_002175_2210_001410_2210_A01.IMG') as s:
    dem = s.read(1).astype(np.float64); dtf = s.transform
dem[dem < -1e6] = np.nan
maps = analysis.terrain_maps(dem, dtf, box_m=100)

def b64(im, fmt='JPEG', q=82):
    buf = io.BytesIO(); im.save(buf, fmt, quality=q) if fmt == 'JPEG' else im.save(buf, fmt, optimize=False)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()

def diverging(v, lim):
    # lows -> deep blue, zero -> pale, highs -> orange-red
    t = np.clip((v + lim) / (2 * lim), 0, 1)
    stops = np.array([[24, 66, 140], [86, 150, 200], [240, 238, 230], [240, 150, 60], [180, 40, 20]], float)
    x = t * (len(stops) - 1); i = np.clip(np.floor(x).astype(int), 0, len(stops) - 2); f = (x - i)[..., None]
    rgb = stops[i] * (1 - f) + stops[i + 1] * f
    a = np.where(np.isfinite(v), 255, 0)
    return np.dstack([rgb, a]).astype(np.uint8)

out = {}
# ---------- overview ----------
step = 48  # image px per overview px (12 m)
small = np.asarray(img[::step, ::step]).astype(np.float32)
valid_small = small > 0
oh, ow = small.shape
# hillshade on DEM resampled to overview grid
rr, cc = np.mgrid[0:oh, 0:ow]
xs, ys = itf @ (cc * step + step / 2, rr * step + step / 2)
dc, dr = ~dtf @ (xs, ys)
dr = np.clip(dr.astype(int), 0, dem.shape[0] - 1); dc = np.clip(dc.astype(int), 0, dem.shape[1] - 1)
from scipy import ndimage
dem_s = ndimage.gaussian_filter(np.nan_to_num(dem, nan=np.nanmean(dem)), 2)
gy, gx = np.gradient(dem_s)
az, alt = np.radians(315), np.radians(40)
slope = np.arctan(np.hypot(gx, gy)); aspect = np.arctan2(-gx, gy)
hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
hs_o = hs[dr, dc]
elev_o = dem[dr, dc]
# rock density per overview cell (rocks >= 1.5 m) smoothed to 100 m
big = rocks[rocks.diameter_m >= 1.5]
cnt = np.zeros((oh, ow)); np.add.at(cnt, (np.clip((big.row // step).astype(int), 0, oh - 1), np.clip((big.col // step).astype(int), 0, ow - 1)), 1)
cell_km2 = (step * geo.scale_m) ** 2 / 1e6
k = 9
num = ndimage.uniform_filter(cnt, k); den = ndimage.uniform_filter(valid_small.astype(float), k)
dens = np.where(den > 0.5, num / np.maximum(den, 1e-9) / cell_km2, np.nan)
dens[~valid_small] = np.nan
# colour: elevation-tinted hillshade
e = (elev_o - np.nanpercentile(elev_o, 2)) / (np.nanpercentile(elev_o, 98) - np.nanpercentile(elev_o, 2))
e = np.clip(np.nan_to_num(e), 0, 1)
base_lo, base_hi = np.array([70, 52, 44]), np.array([226, 200, 168])
tint = base_lo * (1 - e[..., None]) + base_hi * e[..., None]
shade = np.clip(0.55 + 0.6 * (hs_o[..., None] - 0.5), 0.2, 1.2)
relief = np.clip(tint * shade, 0, 255)
relief[~valid_small] = 0
out['ov_w'], out['ov_h'] = int(ow), int(oh)
out['ov_relief'] = b64(Image.fromarray(np.dstack([relief, np.where(valid_small, 255, 0)]).astype(np.uint8), 'RGBA'), 'PNG')
out['ov_photo'] = b64(Image.fromarray(np.clip(small, 0, 255).astype(np.uint8)), 'JPEG')
lo, hi = np.nanpercentile(dens, 5), np.nanpercentile(dens, 98)
t = np.clip((dens - lo) / (hi - lo), 0, 1)
heat_stops = np.array([[255, 245, 200], [253, 190, 90], [235, 100, 40], [170, 20, 40], [80, 0, 60]], float)
x = np.nan_to_num(t) * (len(heat_stops) - 1); i = np.clip(np.floor(x).astype(int), 0, 3); f = (x - i)[..., None]
heat = heat_stops[i] * (1 - f) + heat_stops[i + 1] * f
alpha = np.where(np.isfinite(dens), 190, 0)
out['ov_heat'] = b64(Image.fromarray(np.dstack([heat, alpha]).astype(np.uint8), 'RGBA'), 'PNG')
out['heat_range'] = [float(lo), float(hi)]
# brain coral outline in overview coords
bm = analysis.resample_mask(brain, (oh, ow)).astype(float)
bm[~valid_small] = 0
paths = []
for cpts in measure.find_contours(np.pad(bm, 1), 0.5):
    if len(cpts) < 8: continue
    paths.append('M' + 'L'.join(f'{p[1]-1:.1f},{p[0]-1:.1f}' for p in cpts[::2]) + 'Z')
out['ov_brain'] = paths
out['ov_m_per_px'] = step * geo.scale_m

# ---------- hero crop straddling the boundary ----------
C = 1024
best = None
mh, mw = brain.shape
for r in range(0, H - C, 256):
    for c in range(0, W - C, 256):
        cells = brain[r * mh // H:(r + C) * mh // H + 1, c * mw // W:(c + C) * mw // W + 1]
        frac = cells.mean()
        if 0.4 < frac < 0.6:
            sub = img[r:r + C:16, c:c + C:16]
            if (np.asarray(sub) == 0).any(): continue
            n = ((rocks.row >= r) & (rocks.row < r + C) & (rocks.col >= c) & (rocks.col < c + C)).sum()
            if best is None or n > best[0]: best = (n, r, c)
_, R0, C0 = best
R0, C0 = 16384, 13824  # fixed so the old-detector overlay matches
crop = np.asarray(img[R0:R0 + C, C0:C0 + C]).astype(np.float32)
lo_, hi_ = np.percentile(crop, [0.5, 99.5])
cimg = np.clip((crop - lo_) / (hi_ - lo_) * 255, 0, 255).astype(np.uint8)
out['hero_photo'] = b64(Image.fromarray(cimg), 'JPEG', 80)
out['hero'] = dict(row=int(R0), col=int(C0), size=C, m_per_px=geo.scale_m)
# relative elevation + slope on hero footprint at 2 m display px
g = C // 4
rr, cc = np.mgrid[0:g, 0:g]
xs, ys = itf @ (C0 + cc * 4 + 2, R0 + rr * 4 + 2)
dc, dr = ~dtf @ (xs, ys)
dr = np.clip(np.floor(dr).astype(int), 0, dem.shape[0] - 1); dc = np.clip(np.floor(dc).astype(int), 0, dem.shape[1] - 1)
rel = maps.relative_elevation[dr, dc]; slp = maps.slope_deg[dr, dc]
out['hero_rel'] = b64(Image.fromarray(diverging(rel, 2.0), 'RGBA'), 'PNG')
sl = np.clip(np.nan_to_num(slp) / 8, 0, 1)
slope_rgb = np.dstack([40 + 200 * sl, 30 + 120 * sl, 90 - 60 * sl, np.full(sl.shape, 255)]).astype(np.uint8)
out['hero_slope'] = b64(Image.fromarray(slope_rgb, 'RGBA'), 'PNG')
bmc = analysis.resample_mask(brain, (H // 64 + 1, W // 64 + 1))
hb = np.array([[analysis.mask_at(brain, (H, W), np.array([R0 + y]), np.array([C0 + x]))[0] for x in range(0, C, 8)] for y in range(0, C, 8)], float)
out['hero_brain'] = ['M' + 'L'.join(f'{p[1]*8:.0f},{p[0]*8:.0f}' for p in cp) for cp in measure.find_contours(hb, 0.5) if len(cp) > 3]
sel = rocks[(rocks.row >= R0) & (rocks.row < R0 + C) & (rocks.col >= C0) & (rocks.col < C0 + C)]
out['hero_rocks'] = [[round(r.col - C0, 1), round(r.row - R0, 1), round(r.diameter_m, 2), round(float(r.rel_elev_m), 2) if np.isfinite(r.rel_elev_m) else None, 1 if r.region == 'brain_coral' else 0] for r in sel.itertuples()]
old = json.load(open(f'{D}/hero_old.json')) if os.path.exists(f'{D}/hero_old.json') else []
out['hero_old'] = old

# ---------- charts ----------
summ = pd.read_csv(f'{D}/analysis/region_summary.csv')
enr = pd.read_csv(f'{D}/analysis/elevation_enrichment.csv')
out['summary'] = summ.to_dict('records')
out['enrich'] = enr.to_dict('records')
out['enrich20'] = pd.read_csv(f'{D}/analysis_20m/elevation_enrichment.csv').to_dict('records')
out['patch'] = json.load(open(f'{D}/patch_bench.json')) if os.path.exists(f'{D}/patch_bench.json') else []
grid = np.linspace(1.0, 6.0, 26)
fitg = np.linspace(1.5, 4.0, 11)
areas = dict(zip(summ.region, summ.area_km2))
sfd = {}
for region in ('brain_coral', 'outside'):
    d = rocks.loc[rocks.region == region, 'diameter_m'].to_numpy()
    cfa = analysis.cumulative_fractional_area(d, areas[region] * 1e6, grid)
    kk = analysis.fit_golombek_k(fitg, analysis.cumulative_fractional_area(d, areas[region] * 1e6, fitg))
    sfd[region] = dict(d=grid.tolist(), cfa=cfa.tolist(), k=kk, model=analysis.golombek_cfa(grid, kk).tolist(),
                       ncum=[float((d >= x).sum() / areas[region]) for x in grid])
out['sfd'] = sfd
# slope relation
out['slope_bins'] = []
for region in ('brain_coral', 'outside'):
    s = rocks.loc[(rocks.region == region) & (rocks.diameter_m >= 1.5), 'slope_deg'].dropna()
    h_, e_ = np.histogram(s, np.arange(0, 21, 2))
    out['slope_bins'].append(dict(region=region, edges=e_.tolist(), frac=(h_ / max(h_.sum(), 1)).tolist()))
val = json.load(open(f'{D}/validation.json')) if os.path.exists(f'{D}/validation.json') else []
out['validation'] = val
out['meta'] = json.load(open(f'{D}/out_new/psp1410/detect_meta.json'))
out['n_rocks'] = int(len(rocks)); out['n_rocks_15'] = int((rocks.diameter_m >= 1.5).sum())
def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, np.integer): return int(o)
    return o
out = clean(out)
json.dump(out, open('/home/user/page/data.json', 'w'))
html = open('/home/user/page/template.html').read().replace('/*DATA*/null', json.dumps(out, allow_nan=False).replace('</', '<\\/'))
open('/home/user/page/index.html', 'w').write(html)
print('hero', R0, C0, len(sel), 'rocks; sizes', {k: len(v) if isinstance(v, str) else '' for k, v in out.items() if isinstance(v, str)})

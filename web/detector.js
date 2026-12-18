// Rock detector for the browser: a line-by-line port of rockdetector.pipeline.find_rocks for one tile.
//
// Runs in a page, a Web Worker or Node, with no dependencies. The model file is web/model.json, written by
// `python -m rockdetector export`. tests/test_web_detector.py runs this file under Node on real HiRISE crops
// and compares its rock table with the Python pipeline.
//
// Boundary conventions follow the Python code exactly, because they decide which pixels are rocks at the
// image edge:
//   scipy.ndimage filters, mode "reflect":  d c b a | a b c d | d c b a   (edge pixel repeated)
//   numpy.pad, mode "reflect":              d c b | a b c d | c b a       (edge pixel not repeated)
//   binary_dilation default structure: the 4-connected cross; label(): 8-connected.

const EPS = 1e-3;

/** Index into [0, n) under scipy's "reflect" (half-sample symmetric) boundary. */
export function reflectScipy(i, n) {
  if (n === 1) return 0;
  const p = 2 * n;
  i %= p;
  if (i < 0) i += p;
  return i < n ? i : p - 1 - i;
}

/** Index into [0, n) under numpy.pad "reflect" (whole-sample symmetric) boundary. */
export function reflectNumpy(i, n) {
  if (n === 1) return 0;
  const p = 2 * (n - 1);
  i %= p;
  if (i < 0) i += p;
  return i < n ? i : p - i;
}

/** Box mean of a float image (float64 sums), scipy.ndimage.uniform_filter with mode "reflect". */
export function boxMean(img, w, h, size) {
  const r = size >> 1;
  const off = size - 1 - r; // scipy centres an odd box; for odd sizes off === r
  const tmp = new Float64Array(w * h);
  const out = new Float64Array(w * h);
  const line = new Float64Array(Math.max(w, h) + 2 * size);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let i = -r; i < w + off; i++) line[i + r] = img[row + reflectScipy(i, w)];
    let s = 0;
    for (let k = 0; k < size; k++) s += line[k];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = s / size;
      s += line[x + size] - line[x];
    }
  }
  for (let x = 0; x < w; x++) {
    for (let i = -r; i < h + off; i++) line[i + r] = tmp[reflectScipy(i, h) * w + x];
    let s = 0;
    for (let k = 0; k < size; k++) s += line[k];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = s / size;
      s += line[y + size] - line[y];
    }
  }
  return out;
}

/** Local mean and population standard deviation in a size x size box (float32 results). */
export function localMeanStd(img, w, h, size) {
  const sq = new Float64Array(w * h);
  for (let i = 0; i < sq.length; i++) sq[i] = img[i] * img[i];
  const m = boxMean(img, w, h, size);
  const s = boxMean(sq, w, h, size);
  const mean = new Float32Array(w * h);
  const std = new Float32Array(w * h);
  for (let i = 0; i < m.length; i++) {
    mean[i] = m[i];
    std[i] = Math.sqrt(Math.max(s[i] - m[i] * m[i], 0));
  }
  return { mean, std };
}

/** Square minimum filter, mode "reflect". */
export function minFilter(img, w, h, size) {
  const r = size >> 1;
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = Infinity;
      for (let k = -r; k <= r; k++) m = Math.min(m, img[y * w + reflectScipy(x + k, w)]);
      tmp[y * w + x] = m;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = Infinity;
      for (let k = -r; k <= r; k++) m = Math.min(m, tmp[reflectScipy(y + k, h) * w + x]);
      out[y * w + x] = m;
    }
  }
  return out;
}

/** 8-connected component labels of a boolean mask; returns {labels, n}. */
export function label8(mask, w, h) {
  const labels = new Int32Array(w * h);
  const stack = new Int32Array(w * h);
  let n = 0;
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || labels[start]) continue;
    n++;
    let top = 0;
    stack[top++] = start;
    labels[start] = n;
    while (top) {
      const p = stack[--top];
      const py = (p / w) | 0;
      const px = p - py * w;
      for (let dy = -1; dy <= 1; dy++) {
        const y = py + dy;
        if (y < 0 || y >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const x = px + dx;
          if (x < 0 || x >= w) continue;
          const q = y * w + x;
          if (mask[q] && !labels[q]) {
            labels[q] = n;
            stack[top++] = q;
          }
        }
      }
    }
  }
  return { labels, n };
}

/** Binary dilation with the 4-connected cross, repeated `iterations` times (pixels outside count as 0). */
export function dilateCross(mask, w, h, iterations) {
  let cur = mask;
  for (let it = 0; it < iterations; it++) {
    const next = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        next[i] =
          cur[i] || (x > 0 && cur[i - 1]) || (x < w - 1 && cur[i + 1]) || (y > 0 && cur[i - w]) || (y < h - 1 && cur[i + w])
            ? 1
            : 0;
      }
    }
    cur = next;
  }
  return cur;
}

/** Brightness in local standard deviations from the local mean (rockdetector.shadows.shadow_zscore). */
export function shadowZ(img, w, h, params) {
  const { mean, std } = localMeanStd(img, w, h, params.background_size);
  const z = new Float32Array(w * h);
  for (let i = 0; i < z.length; i++) z[i] = (img[i] - mean[i]) / (std[i] + EPS);
  return z;
}

function componentStats(labels, n, z) {
  const area = new Int32Array(n + 1);
  const zmin = new Float32Array(n + 1).fill(Infinity);
  for (let i = 0; i < labels.length; i++) {
    const l = labels[i];
    if (!l) continue;
    area[l]++;
    if (z[i] < zmin[l]) zmin[l] = z[i];
  }
  return { area, zmin };
}

/** Pixels where the classifier can change the result (rockdetector.shadows.classifier_support). */
export function classifierSupport(z, w, h, params, nodataMask) {
  const dark = new Uint8Array(w * h);
  for (let i = 0; i < dark.length; i++) dark[i] = z[i] < -params.pixel_sigma && !(nodataMask && nodataMask[i]) ? 1 : 0;
  const { labels, n } = label8(dark, w, h);
  const { area, zmin } = componentStats(labels, n, z);
  const support = new Uint8Array(w * h);
  for (let i = 0; i < support.length; i++) {
    const l = labels[i];
    if (l && area[l] >= params.min_area_px && zmin[l] < -params.peak_sigma) support[i] = 1;
  }
  return params.grow_px > 0 ? dilateCross(support, w, h, params.grow_px) : support;
}

/** Gate candidates (rockdetector.gate.LinearGate.candidates). */
export function gateCandidates(img, w, h, gate, ws) {
  const { mean, std } = localMeanStd(img, w, h, ws);
  const half = ws >> 1;
  const wsum = gate.weights.reduce((a, b) => a + b, 0);
  const dark = minFilter(img, w, h, gate.centre);
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if ((dark[i] - mean[i]) / (std[i] + EPS) >= gate.min_z) continue;
      let corr = 0;
      for (let ky = 0; ky < ws; ky++) {
        const row = reflectScipy(y + ky - half, h) * w;
        for (let kx = 0; kx < ws; kx++) corr += img[row + reflectScipy(x + kx - half, w)] * gate.weights[ky * ws + kx];
      }
      const score = (corr - mean[i] * wsum) / (std[i] + EPS) + gate.intercept;
      if (score >= gate.score_threshold) out[i] = 1;
    }
  }
  return out;
}

/** Shadow features of one ws x ws patch (rockdetector.features.shadow_features), written into `out`. */
export function patchFeatures(patch, ws, out) {
  const n = ws * ws;
  let s = 0;
  for (let i = 0; i < n; i++) s += patch[i];
  const mean = Math.fround(s / n);
  let v = 0;
  for (let i = 0; i < n; i++) {
    const d = patch[i] - mean;
    v += d * d;
  }
  const std = Math.fround(Math.sqrt(v / n));
  let zmin = Infinity;
  let arg = 0;
  for (let i = 0; i < n; i++) {
    const z = Math.fround((patch[i] - mean) / (std + EPS));
    out[i] = z;
    if (z < zmin) {
      zmin = z;
      arg = i;
    }
  }
  const sorted = Float32Array.from(out.subarray(0, n)).sort();
  const pos = 0.1 * (n - 1);
  const k = Math.floor(pos);
  const decile = pos === k ? sorted[k] : sorted[k] + (pos - k) * (sorted[k + 1] - sorted[k]);
  const half = ws >> 1;
  const lo = Math.max(half - 2, 0);
  const hi = Math.min(half + 3, ws);
  let cs = 0;
  let cmin = Infinity;
  for (let y = lo; y < hi; y++) {
    for (let x = lo; x < hi; x++) {
      cs += out[y * ws + x];
      cmin = Math.min(cmin, out[y * ws + x]);
    }
  }
  let gx = 0;
  let gy = 0;
  for (let y = 0; y < ws; y++) {
    for (let x = 0; x < ws; x++) {
      const at = (yy, xx) => out[yy * ws + xx];
      const dx = x === 0 ? at(y, 1) - at(y, 0) : x === ws - 1 ? at(y, x) - at(y, x - 1) : (at(y, x + 1) - at(y, x - 1)) / 2;
      const dy = y === 0 ? at(1, x) - at(0, x) : y === ws - 1 ? at(y, x) - at(y - 1, x) : (at(y + 1, x) - at(y - 1, x)) / 2;
      gx += Math.abs(dx);
      gy += Math.abs(dy);
    }
  }
  const ay = Math.floor(arg / ws);
  out[n] = zmin;
  out[n + 1] = decile;
  out[n + 2] = cs / ((hi - lo) * (hi - lo));
  out[n + 3] = cmin;
  out[n + 4] = gx / n;
  out[n + 5] = gy / n;
  out[n + 6] = (arg % ws) - half;
  out[n + 7] = ay - half;
  return out;
}

/** Rock probability for one feature row (rockdetector.export.predict_from_export). */
export function treeProbability(model, f) {
  let raw = model.baseline;
  for (const t of model.trees) {
    let node = 0;
    while (!t.leaf[node]) {
      const v = f[t.feature[node]];
      const left = Number.isNaN(v) ? t.missing_left[node] : v <= t.threshold[node];
      node = left ? t.left[node] : t.right[node];
    }
    raw += t.value[node];
  }
  return 1 / (1 + Math.exp(-raw));
}

/** Probability map for the pixels in `where` (rockdetector.inference.probability_tile). */
export function probabilityMap(img, w, h, model, where, nodata, onProgress) {
  const ws = model.window;
  const half = ws >> 1;
  const prob = new Float32Array(w * h);
  const cand = model.gate ? gateCandidates(img, w, h, model.gate, ws) : new Uint8Array(w * h).fill(1);
  // A window that touches nodata in the numpy-reflect-padded image gets probability 0.
  let nodataNear = null;
  if (nodata !== null && nodata !== undefined) {
    const pw = w + 2 * half;
    const ph = h + 2 * half;
    const big = new Float32Array(pw * ph);
    for (let y = 0; y < ph; y++) {
      for (let x = 0; x < pw; x++) big[y * pw + x] = img[reflectNumpy(y - half, h) * w + reflectNumpy(x - half, w)];
    }
    const mf = minFilter(big, pw, ph, ws);
    nodataNear = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) nodataNear[y * w + x] = mf[(y + half) * pw + x + half] === nodata || img[y * w + x] === nodata ? 1 : 0;
    }
  }
  const patch = new Float32Array(ws * ws);
  const feats = new Float32Array(ws * ws + 8);
  for (let y = 0; y < h; y++) {
    if (onProgress && y % 64 === 0) onProgress(y / h);
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!cand[i] || (where && !where[i]) || (nodataNear && nodataNear[i])) continue;
      for (let ky = 0; ky < ws; ky++) {
        const row = reflectNumpy(y + ky - half, h) * w;
        for (let kx = 0; kx < ws; kx++) patch[ky * ws + kx] = img[row + reflectNumpy(x + kx - half, w)];
      }
      prob[i] = treeProbability(model, patchFeatures(patch, ws, feats));
    }
  }
  return prob;
}

/** Ratio of major to minor axis of a set of pixel coordinates (rockdetector.shadows.elongation). */
function elongation(rr, cc) {
  const n = rr.length;
  let mr = 0;
  let mc = 0;
  for (let k = 0; k < n; k++) {
    mr += rr[k];
    mc += cc[k];
  }
  mr /= n;
  mc /= n;
  let srr = 0;
  let scc = 0;
  let src = 0;
  for (let k = 0; k < n; k++) {
    srr += rr[k] * rr[k];
    scc += cc[k] * cc[k];
    src += rr[k] * cc[k];
  }
  srr = srr / n - mr * mr + 1 / 12;
  scc = scc / n - mc * mc + 1 / 12;
  src = src / n - mr * mc;
  const tr = srr + scc;
  const det = Math.sqrt(Math.max(((srr - scc) * (srr - scc)) / 4 + src * src, 0));
  return Math.sqrt((tr / 2 + det) / Math.max(tr / 2 - det, 1e-9));
}

/**
 * Find and measure every rock shadow in a greyscale image.
 *
 * @param {Float32Array} img  brightness, row-major, length w*h
 * @param {object} model      parsed web/model.json
 * @param {{scale_m:number, incidence_deg?:number, sub_solar_azimuth_deg?:number}} geometry
 * @param {{nodata?:number|null, onProgress?:(f:number)=>void}} [opts]
 * @returns {{rocks: object[], shadowMask: Uint8Array}}
 */
export function findRocks(img, w, h, model, geometry, opts = {}) {
  const params = model.shadow_params;
  const nodata = opts.nodata === undefined ? 0 : opts.nodata;
  const progress = opts.onProgress || (() => {});
  const z = shadowZ(img, w, h, params);
  progress(0.1);
  let nodataMask = null;
  if (nodata !== null) {
    nodataMask = new Uint8Array(w * h);
    for (let i = 0; i < img.length; i++) nodataMask[i] = img[i] === nodata ? 1 : 0;
  }
  const support = classifierSupport(z, w, h, params, nodataMask);
  progress(0.2);
  const prob = probabilityMap(img, w, h, model, support, nodata, (f) => progress(0.2 + 0.7 * f));
  progress(0.9);
  let detect = new Uint8Array(w * h);
  for (let i = 0; i < detect.length; i++) detect[i] = prob[i] >= params.prob_threshold ? 1 : 0;
  if (params.grow_px > 0) detect = dilateCross(detect, w, h, params.grow_px);
  const dark = new Uint8Array(w * h);
  for (let i = 0; i < dark.length; i++) dark[i] = z[i] < -params.pixel_sigma && detect[i] && !(nodataMask && nodataMask[i]) ? 1 : 0;
  const { labels, n } = label8(dark, w, h);
  const pix = Array.from({ length: n + 1 }, () => []);
  for (let i = 0; i < labels.length; i++) if (labels[i]) pix[labels[i]].push(i);
  const hasSun = geometry.incidence_deg != null && geometry.sub_solar_azimuth_deg != null;
  const a = hasSun ? ((geometry.sub_solar_azimuth_deg + 180) * Math.PI) / 180 : 0;
  const dRow = hasSun ? Math.sin(a) : 0;
  const dCol = hasSun ? Math.cos(a) : 1;
  const s = geometry.scale_m;
  const tanI = hasSun ? Math.tan((geometry.incidence_deg * Math.PI) / 180) : NaN;
  const rocks = [];
  const shadowMask = new Uint8Array(w * h);
  for (let l = 1; l <= n; l++) {
    const p = pix[l];
    if (p.length < params.min_area_px || p.length > params.max_area_px) continue;
    let zmin = Infinity;
    for (const i of p) zmin = Math.min(zmin, z[i]);
    if (!(zmin < -params.peak_sigma)) continue;
    const rr = p.map((i) => Math.floor(i / w));
    const cc = p.map((i, k) => i - rr[k] * w);
    if (params.max_elongation && elongation(rr, cc) > params.max_elongation) continue;
    let aMin = Infinity;
    let aMax = -Infinity;
    let cMin = Infinity;
    let cMax = -Infinity;
    let pmax = 0;
    let sr = 0;
    let sc = 0;
    for (let k = 0; k < p.length; k++) {
      const along = rr[k] * dRow + cc[k] * dCol;
      const across = -rr[k] * dCol + cc[k] * dRow;
      aMin = Math.min(aMin, along);
      aMax = Math.max(aMax, along);
      cMin = Math.min(cMin, across);
      cMax = Math.max(cMax, across);
      pmax = Math.max(pmax, prob[p[k]]);
      sr += rr[k];
      sc += cc[k];
      shadowMask[p[k]] = 1;
    }
    const width = cMax - cMin + 1;
    const length = aMax - aMin + 1;
    rocks.push({
      row: sr / p.length,
      col: sc / p.length,
      area_px: p.length,
      width_px: width,
      length_px: length,
      contrast: zmin,
      prob: pmax,
      diameter_m: width * s,
      height_m: hasSun ? (length * s) / tanI : NaN,
      area_m2: p.length * s * s,
    });
  }
  progress(1);
  return { rocks, shadowMask };
}

/** Pixel scale and sun angles from PDS3 label text (rockdetector.labels.ImageGeometry.from_labels). */
export function parsePds3(text) {
  const out = {};
  for (let line of text.split(/\r?\n/)) {
    line = line.replace(/\/\*.*?\*\//g, '');
    const m = /^\s*([A-Z0-9_:^]+)\s*=\s*(.+?)\s*$/.exec(line);
    if (m && !(m[1] in out)) out[m[1]] = m[2].trim().replace(/^"|"$/g, '');
  }
  const num = (k) => {
    const m = /^([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*(?:<[^>]*>)?$/.exec(out[k] || '');
    return m ? parseFloat(m[1]) : null;
  };
  return { scale_m: num('MAP_SCALE'), incidence_deg: num('INCIDENCE_ANGLE'), sub_solar_azimuth_deg: num('SUB_SOLAR_AZIMUTH') };
}

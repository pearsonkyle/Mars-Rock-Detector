// Analyze tab: run the rock detector on the reader's own image, entirely in the browser.
import { parsePds3 } from './detector.js';

const $ = (id) => document.getElementById(id);
const MAX_SIDE = 4096;
const EXAMPLES = {
  'a-ex1': 'examples/PSP_001410_2210.json',
  'a-ex2': 'examples/ESP_046707_2220.json',
};

let model = null;
let image = null; // {grey: Float32Array, w, h, rgba: ImageData, name}
let result = null; // {rocks, shadowMask}
let view = 'rocks';
let zoom = 1;

async function loadModel() {
  if (!model) model = await (await fetch('model.json')).json();
  return model;
}

function setStatus(t) {
  $('a-status').textContent = t;
}

/** Greyscale brightness of an RGBA image (the mean of R, G and B; HiRISE RED products are already grey). */
function toGrey(data) {
  const n = data.width * data.height;
  const g = new Float32Array(n);
  const d = data.data;
  for (let i = 0; i < n; i++) g[i] = Math.round((d[4 * i] + d[4 * i + 1] + d[4 * i + 2]) / 3);
  return g;
}

async function loadBitmap(blob, name) {
  const bmp = await createImageBitmap(blob);
  if (bmp.width > MAX_SIDE || bmp.height > MAX_SIDE) {
    setStatus(`This image is ${bmp.width} × ${bmp.height}; crop it to at most ${MAX_SIDE} pixels a side first.`);
    return;
  }
  const c = new OffscreenCanvas(bmp.width, bmp.height);
  const ctx = c.getContext('2d');
  ctx.drawImage(bmp, 0, 0);
  const rgba = ctx.getImageData(0, 0, bmp.width, bmp.height);
  image = { grey: toGrey(rgba), w: bmp.width, h: bmp.height, rgba, name };
  result = null;
  $('a-results').hidden = true;
  $('a-run').disabled = false;
  $('a-map').hidden = false;
  $('a-viewctl').hidden = false;
  setStatus(`${name}: ${bmp.width} × ${bmp.height} pixels. Set the pixel scale, then Find rocks.`);
  draw();
}

function geometry() {
  const num = (id) => {
    const v = parseFloat($(id).value);
    return Number.isFinite(v) ? v : null;
  };
  const scale = num('a-scale');
  if (!(scale > 0.05 && scale < 5)) return { error: 'Enter the pixel scale in metres (HiRISE is 0.25 to 1).' };
  const inc = num('a-inc');
  const az = num('a-az');
  if (inc !== null && !(inc > 0 && inc < 90)) return { error: 'Incidence must be between 0 and 90°.' };
  return { scale_m: scale, incidence_deg: inc, sub_solar_azimuth_deg: inc === null ? null : az };
}

function runInWorker(payload, onProgress) {
  return new Promise((resolve, reject) => {
    let w;
    try {
      w = new Worker(new URL('./analyze-worker.js', import.meta.url), { type: 'module' });
    } catch (e) {
      reject(e);
      return;
    }
    w.onmessage = (e) => {
      if (e.data.progress !== undefined) onProgress(e.data.progress);
      else {
        w.terminate();
        if (e.data.error) reject(new Error(e.data.error));
        else resolve(e.data);
      }
    };
    w.onerror = (e) => {
      w.terminate();
      reject(e);
    };
    w.postMessage(payload, [payload.grey.buffer]);
  });
}

async function run() {
  const geo = geometry();
  if (geo.error) {
    setStatus(geo.error);
    return;
  }
  $('a-run').disabled = true;
  setStatus('Loading the model…');
  const m = await loadModel();
  const t0 = performance.now();
  const grey = image.grey.slice();
  const onProgress = (f) => setStatus(`Finding rocks… ${Math.round(f * 100)}%`);
  try {
    result = await runInWorker({ grey, w: image.w, h: image.h, model: m, geometry: geo }, onProgress);
  } catch (e) {
    // Some hosts block module workers; run on the page instead (the tab freezes while it works).
    const { findRocks } = await import('./detector.js');
    result = findRocks(image.grey, image.w, image.h, m, geo, { nodata: 0 });
  }
  const secs = (performance.now() - t0) / 1000;
  setStatus(`Done in ${secs.toFixed(1)} s.`);
  $('a-run').disabled = false;
  summarise(geo);
  draw();
}

function summarise(geo) {
  const s = geo.scale_m;
  const minD = 3 * s;
  const valid = image.grey.reduce((a, v) => a + (v !== 0), 0);
  const km2 = (valid * s * s) / 1e6;
  const counted = result.rocks.filter((r) => r.diameter_m >= minD - 1e-9);
  const ds = counted.map((r) => r.diameter_m).sort((a, b) => a - b);
  const med = ds.length ? ds[Math.floor(ds.length / 2)] : NaN;
  const n1 = ds.filter((d) => d >= 1).length;
  const n2 = ds.filter((d) => d >= 2).length;
  const f = (v, d = 0) => (Number.isFinite(v) ? v.toLocaleString('en-US', { maximumFractionDigits: d, minimumFractionDigits: d }) : '–');
  const items = [
    ['Rocks ≥ 3 px', f(counted.length)],
    ['Counting limit', `${f(minD, 2)} m`],
    ['Area imaged', `${f(km2, 3)} km²`],
    ['Rocks per km²', f(counted.length / km2)],
    ['≥ 1 m per km²', f(n1 / km2)],
    ['≥ 2 m per km²', f(n2 / km2)],
    ['Median diameter', `${f(med, 2)} m`],
    ['Heights', geo.incidence_deg ? 'from shadow length' : 'need incidence'],
  ];
  const kv = $('a-kv');
  kv.replaceChildren(
    ...items.map(([k, v]) => {
      const d = document.createElement('div');
      const sp = document.createElement('span');
      sp.textContent = k;
      const b = document.createElement('b');
      b.textContent = v;
      d.append(sp, b);
      return d;
    }),
  );
  $('a-results').hidden = false;
  $('a-key').hidden = false;
  drawSfd(ds, km2, minD);
}

function drawSfd(ds, km2, minD) {
  const svg = $('a-sfd');
  const W = svg.clientWidth || 400;
  const H = svg.clientHeight || 240;
  const m = { l: 58, r: 10, t: 10, b: 40 };
  const pts = [];
  for (let d = minD; d <= 6; d *= 1.15) {
    const n = ds.length - lowerBound(ds, d);
    if (n > 0) pts.push([d, n / km2, Math.sqrt(n) / km2]);
  }
  const ns = 'http://www.w3.org/2000/svg';
  svg.replaceChildren();
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  if (pts.length < 2) return;
  const lx = (v) => Math.log10(v);
  const x0 = lx(minD * 0.95);
  const x1 = lx(6);
  const ys = pts.map((p) => p[1]);
  const y0 = Math.floor(lx(Math.min(...ys)));
  const y1 = Math.ceil(lx(Math.max(...ys)));
  const X = (v) => m.l + ((lx(v) - x0) / (x1 - x0)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - ((lx(v) - y0) / (y1 - y0 || 1)) * (H - m.t - m.b);
  const el = (tag, attrs, text) => {
    const e = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    svg.append(e);
    return e;
  };
  for (let e = y0; e <= y1; e++) {
    el('line', { x1: m.l, x2: W - m.r, y1: Y(10 ** e), y2: Y(10 ** e), class: 'ax' });
    el('text', { x: m.l - 6, y: Y(10 ** e) + 4, 'text-anchor': 'end' }, `1e${e}`);
  }
  for (const d of [0.75, 1, 1.5, 2, 3, 4, 6]) {
    if (d < minD * 0.95) continue;
    el('text', { x: X(d), y: H - m.b + 16, 'text-anchor': 'middle' }, String(d));
  }
  el('text', { x: (m.l + W - m.r) / 2, y: H - 6, 'text-anchor': 'middle' }, 'Diameter D (m)');
  for (const [d, n, e] of pts) el('line', { x1: X(d), x2: X(d), y1: Y(Math.max(n - e, n / 10)), y2: Y(n + e), stroke: 'var(--mute)' });
  el('polyline', { points: pts.map(([d, n]) => `${X(d)},${Y(n)}`).join(' '), fill: 'none', stroke: 'var(--out)', 'stroke-width': 2 });
}

function lowerBound(a, v) {
  let lo = 0;
  let hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (a[mid] < v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function draw() {
  if (!image) return;
  const cv = $('a-canvas');
  const k = zoom === 1 ? 1 : zoom;
  cv.width = image.w;
  cv.height = image.h;
  cv.style.width = zoom === 1 ? '100%' : `${image.w * k}px`;
  const ctx = cv.getContext('2d');
  ctx.putImageData(image.rgba, 0, 0);
  if (!result || view === 'none') return;
  const s = parseFloat($('a-scale').value) || 0.25;
  if (view === 'shadow') {
    const over = ctx.getImageData(0, 0, image.w, image.h);
    for (let i = 0; i < result.shadowMask.length; i++) {
      if (!result.shadowMask[i]) continue;
      over.data[4 * i] = 95;
      over.data[4 * i + 1] = 212;
      over.data[4 * i + 2] = 255;
    }
    ctx.putImageData(over, 0, 0);
    return;
  }
  if (view === 'dens') {
    const cell = Math.max(16, Math.round(32 / s)); // about 32 m
    const gw = Math.ceil(image.w / cell);
    const gh = Math.ceil(image.h / cell);
    const n = new Float32Array(gw * gh);
    for (const r of result.rocks) if (r.diameter_m >= 3 * s - 1e-9) n[Math.floor(r.row / cell) * gw + Math.floor(r.col / cell)]++;
    const max = Math.max(1, ...n);
    for (let y = 0; y < gh; y++) {
      for (let x = 0; x < gw; x++) {
        const v = n[y * gw + x] / max;
        ctx.fillStyle = `rgba(255,${Math.round(197 - 120 * v)},${Math.round(107 - 80 * v)},${0.15 + 0.6 * v})`;
        ctx.fillRect(x * cell, y * cell, cell, cell);
      }
    }
    return;
  }
  ctx.lineWidth = Math.max(1, image.w / 900);
  for (const r of result.rocks) {
    const counted = r.diameter_m >= 3 * s - 1e-9;
    ctx.strokeStyle = counted ? '#5fd4ff' : '#55607a';
    ctx.beginPath();
    ctx.arc(r.col + 0.5, r.row + 0.5, Math.max(1.5, r.width_px / 2 + 0.5), 0, 2 * Math.PI);
    ctx.stroke();
  }
}

function csv() {
  if (!result) return;
  const cols = ['row', 'col', 'diameter_m', 'height_m', 'area_m2', 'width_px', 'length_px', 'contrast', 'prob'];
  const lines = [cols.join(',')];
  for (const r of result.rocks) lines.push(cols.map((c) => (Number.isFinite(r[c]) ? +r[c].toFixed(4) : '')).join(','));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\n') + '\n'], { type: 'text/csv' }));
  a.download = `${(image.name || 'image').replace(/\.[^.]+$/, '')}_rocks.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export function initAnalyze() {
  const drop = $('a-drop');
  $('a-pick').onclick = (e) => {
    e.stopPropagation();
    $('a-file').click();
  };
  drop.onclick = () => $('a-file').click();
  drop.onkeydown = (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      $('a-file').click();
    }
  };
  $('a-file').onchange = (e) => {
    const f = e.target.files[0];
    if (f) loadBitmap(f, f.name).catch(() => setStatus('Could not read that image.'));
  };
  drop.ondragover = (e) => {
    e.preventDefault();
    drop.classList.add('over');
  };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove('over');
    const f = e.dataTransfer.files[0];
    if (f) loadBitmap(f, f.name).catch(() => setStatus('Could not read that image.'));
  };
  for (const [id, url] of Object.entries(EXAMPLES)) {
    $(id).onclick = async () => {
      setStatus('Loading the example…');
      try {
        const meta = await (await fetch(url)).json();
        $('a-scale').value = meta.scale_m;
        $('a-inc').value = meta.incidence_deg;
        $('a-az').value = meta.sub_solar_azimuth_deg;
        const blob = await (await fetch(meta.image)).blob();
        await loadBitmap(blob, meta.name);
      } catch (e) {
        setStatus('Could not load the example.');
      }
    };
  }
  $('a-parse').onclick = () => {
    const g = parsePds3($('a-lbl').value);
    const found = [];
    if (g.scale_m) {
      $('a-scale').value = g.scale_m;
      found.push('scale');
    }
    if (g.incidence_deg) {
      $('a-inc').value = g.incidence_deg;
      found.push('incidence');
    }
    if (g.sub_solar_azimuth_deg !== null) {
      $('a-az').value = g.sub_solar_azimuth_deg;
      found.push('azimuth');
    }
    $('a-parse-msg').textContent = found.length ? `Read ${found.join(', ')}.` : 'No MAP_SCALE, INCIDENCE_ANGLE or SUB_SOLAR_AZIMUTH found.';
  };
  $('a-run').onclick = () => run().catch((e) => {
    setStatus(`The detector stopped: ${e.message || e}`);
    $('a-run').disabled = false;
  });
  $('a-csv').onclick = csv;
  const views = { 'a-v-rocks': 'rocks', 'a-v-shadow': 'shadow', 'a-v-dens': 'dens', 'a-v-none': 'none' };
  for (const [id, v] of Object.entries(views)) {
    $(id).onclick = () => {
      view = v;
      for (const k of Object.keys(views)) $(k).setAttribute('aria-pressed', String(k === id));
      draw();
    };
  }
  const zooms = { 'a-z1': 1, 'a-z2': 2, 'a-z4': 4 };
  for (const [id, z] of Object.entries(zooms)) {
    $(id).onclick = () => {
      zoom = z;
      for (const k of Object.keys(zooms)) $(k).setAttribute('aria-pressed', String(k === id));
      draw();
    };
  }
}

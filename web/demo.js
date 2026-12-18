// Standalone demo: run the detector on an example or your own image, view the rocks and label them.
// All user-supplied text is written with textContent; nothing is sent anywhere.
import { parsePds3 } from './detector.js';
import { buildExport, cycleLabel, extractPatch, labelSummary, parseImport } from './labels.js';

const $ = (id) => document.getElementById(id);
const EXAMPLES = ['PSP_001410_2210', 'ESP_046707_2220'];
const MAX_SIDE = 4096;
const WINDOW = 11;
const STORE = 'rockdemo:';

let model = null;
let image = null; // {name, w, h, grey, bitmap}
let rocks = [];
let items = {}; // id -> label item for the current image
let view = { s: 1, x: 0, y: 0 };
let labelMode = false;
let hover = null;
let threshold = 0.5;

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const setStatus = (t) => { $('status').textContent = t; };

// ---------- storage ----------
function loadItems(name) {
  try {
    return JSON.parse(localStorage.getItem(STORE + name) || '{}');
  } catch {
    return {};
  }
}
function saveItems() {
  if (!image) return;
  try {
    localStorage.setItem(STORE + image.name, JSON.stringify(items));
  } catch {
    setStatus('This browser would not store more labels; download them to keep them.');
  }
  updateLabelStats();
}
function allImages() {
  const out = [];
  for (let i = 0; i < localStorage.length; i++) {
    const k = localStorage.key(i);
    if (!k.startsWith(STORE)) continue;
    const name = k.slice(STORE.length);
    let its = {};
    try { its = JSON.parse(localStorage.getItem(k)); } catch { continue; }
    let scale = null;
    try { scale = JSON.parse(localStorage.getItem(`${STORE}meta:${name}`) || 'null'); } catch { /* ignore */ }
    if (!name.startsWith('meta:')) out.push({ name, scale_m: scale, items: its });
  }
  return out;
}

// ---------- image loading ----------
function toGrey(rgba) {
  const n = rgba.width * rgba.height;
  const g = new Uint8Array(n);
  const d = rgba.data;
  for (let i = 0; i < n; i++) g[i] = Math.round((d[4 * i] + d[4 * i + 1] + d[4 * i + 2]) / 3);
  return g;
}

async function setImage(blob, name) {
  const bitmap = await createImageBitmap(blob);
  if (bitmap.width > MAX_SIDE || bitmap.height > MAX_SIDE) {
    setStatus(`This image is ${bitmap.width} × ${bitmap.height}; crop it to at most ${MAX_SIDE} pixels a side.`);
    return false;
  }
  const c = document.createElement('canvas');
  c.width = bitmap.width;
  c.height = bitmap.height;
  const ctx = c.getContext('2d');
  ctx.drawImage(bitmap, 0, 0);
  image = { name, w: c.width, h: c.height, grey: toGrey(ctx.getImageData(0, 0, c.width, c.height)), bitmap };
  rocks = [];
  items = loadItems(name);
  hover = null;
  $('run').disabled = false;
  $('csv').disabled = true;
  $('next').disabled = true;
  $('n-rocks').textContent = '–';
  $('t-run').textContent = '–';
  fit();
  updateLabelStats();
  return true;
}

async function loadExample(key) {
  const meta = await (await fetch(`examples/${key}.json`)).json();
  const blob = await (await fetch(`examples/${meta.image}`)).blob();
  $('scale').value = meta.scale_m.toFixed(4);
  $('inc').value = meta.incidence_deg.toFixed(2);
  $('az').value = meta.sub_solar_azimuth_deg.toFixed(2);
  if (await setImage(blob, key)) {
    setStatus(`${meta.name}. Finding rocks…`);
    await run();
  }
}

function geometry() {
  const num = (id) => {
    const v = parseFloat($(id).value);
    return Number.isFinite(v) ? v : null;
  };
  const scale = num('scale');
  if (!(scale > 0.05 && scale < 5)) return { error: 'Enter the pixel scale in metres (HiRISE is 0.25 to 1).' };
  const inc = num('inc');
  const az = num('az');
  if (inc !== null && !(inc > 0 && inc < 90)) return { error: 'Incidence must be between 0 and 90°.' };
  if (az !== null && !(az >= 0 && az <= 360)) return { error: 'Sun azimuth must be between 0 and 360°.' };
  return { scale_m: scale, incidence_deg: inc, sub_solar_azimuth_deg: inc === null ? null : az };
}

// ---------- detection ----------
function run() {
  const geo = geometry();
  if (geo.error) {
    setStatus(geo.error);
    return Promise.resolve();
  }
  $('run').disabled = true;
  $('prog').hidden = false;
  $('prog').value = 0;
  const t0 = performance.now();
  return new Promise((resolve) => {
    const worker = new Worker('worker.js', { type: 'module' });
    worker.onmessage = (e) => {
      if (e.data.progress != null) {
        $('prog').value = e.data.progress;
        return;
      }
      worker.terminate();
      $('prog').hidden = true;
      $('run').disabled = false;
      if (e.data.error) {
        setStatus(`The detector stopped: ${e.data.error}`);
      } else {
        rocks = e.data.rocks.map((r, i) => ({ ...r, id: `d${Math.round(r.row)}_${Math.round(r.col)}_${i}` }));
        image.scale_m = geo.scale_m;
        try { localStorage.setItem(`${STORE}meta:${image.name}`, JSON.stringify(geo.scale_m)); } catch { /* full */ }
        $('t-run').textContent = ((performance.now() - t0) / 1000).toFixed(1);
        $('csv').disabled = false;
        $('next').disabled = false;
        setStatus(`${image.w} × ${image.h} pixels at ${geo.scale_m.toFixed(3)} m. ${rocks.length} shadows scored.`);
        refresh();
      }
      resolve();
    };
    worker.onerror = (e) => {
      worker.terminate();
      $('prog').hidden = true;
      $('run').disabled = false;
      setStatus(`The detector could not start: ${e.message}`);
      resolve();
    };
    worker.postMessage({ grey: image.grey, w: image.w, h: image.h, model, geometry: geo });
  });
}

const shown = () => rocks.filter((r) => r.prob >= threshold);

// ---------- drawing ----------
function fit() {
  const c = $('view');
  const r = c.getBoundingClientRect();
  if (!image) return;
  view.s = Math.min(r.width / image.w, r.height / image.h);
  view.x = (r.width - image.w * view.s) / 2;
  view.y = (r.height - image.h * view.s) / 2;
  draw();
}

function draw() {
  const c = $('view');
  const dpr = window.devicePixelRatio || 1;
  const r = c.getBoundingClientRect();
  if (c.width !== Math.round(r.width * dpr) || c.height !== Math.round(r.height * dpr)) {
    c.width = Math.round(r.width * dpr);
    c.height = Math.round(r.height * dpr);
  }
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, r.width, r.height);
  if (!image) return;
  ctx.imageSmoothingEnabled = view.s < 2;
  ctx.drawImage(image.bitmap, view.x, view.y, image.w * view.s, image.h * view.s);
  const col = { det: css('--det'), rock: css('--rock'), not: css('--not'), unsure: css('--unsure'), added: css('--added') };
  const radius = (d) => Math.max(5, ((d || 1) / (image.scale_m || 0.25) / 2) * view.s + 3);
  const X = (cc) => view.x + (cc + 0.5) * view.s;
  const Y = (rr) => view.y + (rr + 0.5) * view.s;
  ctx.lineWidth = 2;
  for (const rk of shown()) {
    const it = items[rk.id];
    const x = X(rk.col);
    const y = Y(rk.row);
    const rad = radius(rk.diameter_m);
    ctx.setLineDash(it?.label === 'unsure' ? [3, 3] : []);
    ctx.strokeStyle = it ? col[{ rock: 'rock', not_rock: 'not', unsure: 'unsure' }[it.label]] : col.det;
    ctx.lineWidth = it?.label === 'rock' ? 3 : 2;
    ctx.beginPath();
    ctx.arc(x, y, rad, 0, 2 * Math.PI);
    ctx.stroke();
    if (it?.label === 'not_rock') {
      const k = rad * 0.6;
      ctx.beginPath();
      ctx.moveTo(x - k, y - k); ctx.lineTo(x + k, y + k);
      ctx.moveTo(x + k, y - k); ctx.lineTo(x - k, y + k);
      ctx.stroke();
    }
  }
  ctx.setLineDash([]);
  ctx.strokeStyle = col.added;
  ctx.lineWidth = 2;
  for (const it of Object.values(items)) {
    if (it.source !== 'added') continue;
    const k = Math.max(6, 4 * view.s);
    ctx.strokeRect(X(it.col) - k, Y(it.row) - k, 2 * k, 2 * k);
  }
  if (hover) {
    ctx.strokeStyle = css('--ink');
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(X(hover.col), Y(hover.row), radius(hover.diameter_m) + 4, 0, 2 * Math.PI);
    ctx.stroke();
  }
}

function drawHist() {
  const svg = $('hist');
  const W = svg.clientWidth || 300;
  const H = svg.clientHeight || 120;
  const bins = [0.5, 0.75, 1, 1.5, 2, 3, 5];
  const counts = bins.slice(0, -1).map((lo, i) => shown().filter((r) => r.diameter_m >= lo && r.diameter_m < bins[i + 1]).length);
  const max = Math.max(1, ...counts);
  const bw = (W - 10) / counts.length;
  const ink = css('--det');
  let s = '';
  counts.forEach((n, i) => {
    const h = ((H - 34) * n) / max;
    const x = 5 + i * bw;
    s += `<rect x="${x + 2}" y="${H - 20 - h}" width="${bw - 4}" height="${h}" rx="3" fill="${ink}"><title>${bins[i]}–${bins[i + 1]} m: ${n} rocks</title></rect>`;
    s += `<text x="${x + bw / 2}" y="${H - 22 - h - 3}" text-anchor="middle">${n}</text>`;
    s += `<text x="${x + bw / 2}" y="${H - 6}" text-anchor="middle">${bins[i]}–${bins[i + 1]}</text>`;
  });
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = s; // numbers only, no user text
}

function refresh() {
  $('n-rocks').textContent = rocks.length ? String(shown().length) : '–';
  drawHist();
  updateLabelStats();
  draw();
}

function updateLabelStats() {
  const s = labelSummary(items);
  $('l-prec').textContent = s.precision == null ? '–' : `${Math.round(100 * s.precision)}%`;
  $('l-n').textContent = String(Object.keys(items).length);
  $('l-missed').textContent = String(s.added);
  $('l-all').textContent = String(allImages().reduce((a, im) => a + Object.keys(im.items).length, 0));
}

// ---------- interaction ----------
function toImage(ev) {
  const r = $('view').getBoundingClientRect();
  return { col: (ev.clientX - r.left - view.x) / view.s - 0.5, row: (ev.clientY - r.top - view.y) / view.s - 0.5 };
}

function nearest(p) {
  let best = null;
  let bd = Infinity;
  for (const rk of shown()) {
    const d = Math.hypot(rk.row - p.row, rk.col - p.col);
    const reach = Math.max(4, (rk.diameter_m || 1) / (image.scale_m || 0.25)) + 8 / view.s;
    if (d < reach && d < bd) {
      bd = d;
      best = rk;
    }
  }
  return best;
}

function setLabel(rk, label) {
  if (!label) {
    delete items[rk.id];
  } else {
    const patch = extractPatch(image.grey, image.w, image.h, rk.row, rk.col, WINDOW);
    if (!patch) {
      setStatus('That rock is too close to the image edge to be used for training.');
      return;
    }
    items[rk.id] = { row: rk.row, col: rk.col, label, source: 'detector', prob: rk.prob, diameter_m: rk.diameter_m, patch };
  }
  saveItems();
  draw();
}

function toggleAdded(p) {
  for (const [id, it] of Object.entries(items)) {
    if (it.source === 'added' && Math.hypot(it.row - p.row, it.col - p.col) < 6) {
      delete items[id];
      saveItems();
      draw();
      return;
    }
  }
  const patch = extractPatch(image.grey, image.w, image.h, p.row, p.col, WINDOW);
  if (!patch) return;
  items[`a${Math.round(p.row)}_${Math.round(p.col)}`] = { row: Math.round(p.row), col: Math.round(p.col), label: 'rock', source: 'added', patch };
  saveItems();
  draw();
}

function centreOn(rk) {
  const r = $('view').getBoundingClientRect();
  view.s = Math.max(view.s, 4);
  view.x = r.width / 2 - (rk.col + 0.5) * view.s;
  view.y = r.height / 2 - (rk.row + 0.5) * view.s;
  hover = rk;
  draw();
}

function wire() {
  const c = $('view');
  let drag = null;
  c.addEventListener('pointerdown', (ev) => {
    drag = { x: ev.clientX, y: ev.clientY, vx: view.x, vy: view.y, moved: false };
    c.setPointerCapture(ev.pointerId);
  });
  c.addEventListener('pointermove', (ev) => {
    if (drag) {
      const dx = ev.clientX - drag.x;
      const dy = ev.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
      view.x = drag.vx + dx;
      view.y = drag.vy + dy;
      draw();
    } else if (image && rocks.length) {
      const h = nearest(toImage(ev));
      if (h !== hover) {
        hover = h;
        draw();
      }
    }
  });
  c.addEventListener('pointerup', (ev) => {
    const d = drag;
    drag = null;
    if (!d || d.moved || !image || !labelMode) return;
    const p = toImage(ev);
    if (ev.shiftKey) {
      toggleAdded(p);
      return;
    }
    const rk = nearest(p);
    if (rk) setLabel(rk, cycleLabel(items[rk.id]?.label));
  });
  c.addEventListener('wheel', (ev) => {
    if (!image) return;
    ev.preventDefault();
    const r = c.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    const my = ev.clientY - r.top;
    const k = Math.exp(-ev.deltaY * 0.0015);
    const s = Math.min(32, Math.max(0.05, view.s * k));
    view.x = mx - ((mx - view.x) * s) / view.s;
    view.y = my - ((my - view.y) * s) / view.s;
    view.s = s;
    draw();
  }, { passive: false });
  window.addEventListener('keydown', (ev) => {
    if (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT') return;
    const key = ev.key.toLowerCase();
    if (key === 'f') fit();
    if (!labelMode || !hover) return;
    const map = { r: 'rock', n: 'not_rock', u: 'unsure', 0: null };
    if (key in map) setLabel(hover, map[key]);
  });
  window.addEventListener('resize', () => draw());

  $('thr').addEventListener('input', () => {
    threshold = parseFloat($('thr').value);
    $('thr-v').textContent = threshold.toFixed(2);
    refresh();
  });
  $('mode').addEventListener('click', () => {
    labelMode = !labelMode;
    $('mode').setAttribute('aria-pressed', String(labelMode));
    $('stage').classList.toggle('adding', labelMode);
  });
  $('next').addEventListener('click', () => {
    const todo = shown().filter((r) => !items[r.id]).sort((a, b) => Math.abs(a.prob - 0.5) - Math.abs(b.prob - 0.5));
    if (!todo.length) {
      setStatus('Every detection above the threshold is labelled. Lower the threshold to see more.');
      return;
    }
    if (!labelMode) $('mode').click();
    centreOn(todo[0]);
    setStatus(`Probability ${todo[0].prob.toFixed(2)}, ${todo[0].diameter_m.toFixed(2)} m. ${todo.length - 1} more unlabelled.`);
  });
  $('example').addEventListener('change', () => loadExample($('example').value));
  $('run').addEventListener('click', () => run());
  $('file').addEventListener('change', async () => {
    const f = $('file').files[0];
    if (!f) return;
    const name = f.name.replace(/[^\w.\- ]/g, '_').slice(0, 120);
    if (await setImage(f, name)) setStatus(`${name}: ${image.w} × ${image.h} pixels. Check the pixel scale, then Find rocks.`);
    $('file').value = '';
  });
  $('lbl').addEventListener('change', async () => {
    const f = $('lbl').files[0];
    if (!f) return;
    try {
      const g = parsePds3(await f.slice(0, 200000).text());
      if (g.scale_m) $('scale').value = g.scale_m.toFixed(4);
      if (g.incidence_deg != null) $('inc').value = g.incidence_deg.toFixed(2);
      if (g.sub_solar_azimuth_deg != null) $('az').value = g.sub_solar_azimuth_deg.toFixed(2);
      setStatus('Scale and sun angles read from the label.');
    } catch (err) {
      setStatus(`Could not read that label: ${err.message}`);
    }
    $('lbl').value = '';
  });
  $('export').addEventListener('click', () => {
    const data = buildExport(allImages(), WINDOW, model?.model_version || '');
    download(new Blob([JSON.stringify(data)], { type: 'application/json' }), 'rock_labels.json');
  });
  $('import').addEventListener('change', async () => {
    const f = $('import').files[0];
    if (!f) return;
    try {
      const data = parseImport(await f.text());
      let n = 0;
      for (const im of data.images) {
        const name = im.name.replace(/[^\w.\- ]/g, '_').slice(0, 120);
        const cur = loadItems(name);
        for (const it of im.items) {
          cur[it.id || `i${Math.round(it.row)}_${Math.round(it.col)}`] = it;
          n++;
        }
        localStorage.setItem(STORE + name, JSON.stringify(cur));
      }
      if (image) items = loadItems(image.name);
      setStatus(`Loaded ${n} labels.`);
      refresh();
    } catch (err) {
      setStatus(`Could not load labels: ${err.message}`);
    }
    $('import').value = '';
  });
  $('csv').addEventListener('click', () => {
    const head = 'row,col,diameter_m,height_m,prob,label';
    const lines = shown().map((r) => [r.row.toFixed(2), r.col.toFixed(2), r.diameter_m.toFixed(3), Number.isFinite(r.height_m) ? r.height_m.toFixed(3) : '', r.prob.toFixed(3), items[r.id]?.label || ''].join(','));
    download(new Blob([[head, ...lines].join('\n')], { type: 'text/csv' }), `${image.name}_rocks.csv`);
  });
}

function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

async function main() {
  for (const k of EXAMPLES) {
    const o = document.createElement('option');
    o.value = k;
    o.textContent = k;
    $('example').append(o);
  }
  $('thr-v').textContent = threshold.toFixed(2);
  wire();
  setStatus('Loading the model…');
  model = await (await fetch('model.json')).json();
  threshold = model.shadow_params.prob_threshold;
  $('thr').value = threshold;
  $('thr-v').textContent = threshold.toFixed(2);
  await loadExample(EXAMPLES[0]);
}

main().catch((err) => setStatus(`Could not start: ${err.message}`));

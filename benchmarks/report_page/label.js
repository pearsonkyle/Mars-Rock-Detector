// Label tab: exhaustive labels on whole tiles (format read by rockdetector.tiles.parse_tile_labels).
const $ = (id) => document.getElementById(id);
const LOCAL = 'rockdetector.tileLabels.v1';
const CYCLE = { rock: 'not', not: 'unsure', unsure: 'rock' };

let M = null; // tiles.json
let order = [];
let at = 0;
let labels = {}; // id -> {done, verdicts:{i:v}, added:[[row,col,d|null]]}
let history = [];
let db = null;
let dl = null;
let img = null;
let grey = null; // ImageData of the tile
let drag = null;

const tile = () => M.tiles[order[at]];
const lab = (id) => (labels[id] ||= { done: false, verdicts: {}, added: [] });
const scale = () => $('l-canvas').width / M.size;

function saveLocal() {
  try {
    localStorage.setItem(LOCAL, JSON.stringify(labels));
  } catch (e) {
    /* storage full or blocked: the shared store and the download still work */
  }
}

async function saveShared(id) {
  if (!db) return;
  try {
    await db.doc(`tiles/${id}`).set({ ...labels[id], at: Date.now() });
    $('l-store').textContent = 'Saved to this page’s shared store, and in this browser.';
  } catch (e) {
    $('l-store').textContent = 'The shared store refused the save, so labels stay in this browser. Download them to keep a copy.';
  }
}

function change(fn) {
  const id = tile().id;
  history.push([id, JSON.stringify(lab(id))]);
  if (history.length > 200) history.shift();
  fn(lab(id));
  saveLocal();
  draw();
}

/** Show tiles round-robin by scene, alternating inside and outside, so the first 20 cover every scene. */
function makeOrder() {
  const by = {};
  M.tiles.forEach((t, i) => ((by[t.scene] ||= { in: [], out: [] })[t.inside ? 'in' : 'out']).push(i));
  const queues = Object.keys(by)
    .sort()
    .map((s, n) => {
      const [a, b] = n % 2 ? [by[s].out, by[s].in] : [by[s].in, by[s].out];
      const q = [];
      for (let k = 0; k < Math.max(a.length, b.length); k++) q.push(...[a[k], b[k]].filter((v) => v !== undefined));
      return q;
    });
  const out = [];
  for (let k = 0; out.length < M.tiles.length; k++) for (const q of queues) if (q[k] !== undefined) out.push(q[k]);
  return out;
}

function progress() {
  const done = M.tiles.filter((t) => labels[t.id]?.done);
  const scenes = new Set(done.map((t) => t.scene));
  const added = done.reduce((a, t) => a + labels[t.id].added.length, 0);
  const rej = done.reduce((a, t) => a + Object.values(labels[t.id].verdicts).filter((v) => v === 'not').length, 0);
  const items = [
    ['Tiles done', `${done.length} of ${M.tiles.length}`],
    ['Scenes covered', `${scenes.size} of ${new Set(M.tiles.map((t) => t.scene)).size}`],
    ['Missed rocks added', String(added)],
    ['Detections rejected', String(rej)],
  ];
  $('l-prog').replaceChildren(...items.map(kv));
}

function kv([k, v]) {
  const d = document.createElement('div');
  const s = document.createElement('span');
  s.textContent = k;
  const b = document.createElement('b');
  b.textContent = v;
  d.append(s, b);
  return d;
}

async function open(i) {
  at = (i + order.length) % order.length;
  const t = tile();
  $('l-title').textContent = `${at + 1}/${order.length} · ${t.scene} · ${t.inside ? 'inside brain coral' : 'outside'}${labels[t.id]?.done ? ' · done' : ''}`;
  img = await new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => res(im);
    im.onerror = rej;
    im.src = `label/tiles/${t.id}.png`;
  });
  const c = new OffscreenCanvas(M.size, M.size);
  const cx = c.getContext('2d');
  cx.drawImage(img, 0, 0);
  grey = cx.getImageData(0, 0, M.size, M.size);
  const ds = t.rocks.map((r) => r[2]).sort((a, b) => a - b);
  $('l-tilekv').replaceChildren(
    ...[
      ['Detections', String(t.rocks.length)],
      ['Median diameter', ds.length ? `${ds[ds.length >> 1].toFixed(2)} m` : '–'],
      ['Sun incidence', `${t.incidence_deg.toFixed(1)}°`],
      ['Pixel scale', `${t.scale_m.toFixed(3)} m`],
    ].map(kv),
  );
  draw();
}

function stretched() {
  if (!$('l-stretch').checked) return grey;
  const d = grey.data;
  const hist = new Uint32Array(256);
  for (let i = 0; i < d.length; i += 4) hist[d[i]]++;
  const n = d.length / 4;
  let lo = 0;
  let hi = 255;
  for (let a = 0, s = 0; a < 256; a++) if ((s += hist[a]) > 0.005 * n) { lo = a; break; }
  for (let a = 255, s = 0; a >= 0; a--) if ((s += hist[a]) > 0.005 * n) { hi = a; break; }
  const out = new ImageData(grey.width, grey.height);
  const k = 255 / Math.max(1, hi - lo);
  for (let i = 0; i < d.length; i += 4) {
    const v = Math.max(0, Math.min(255, (d[i] - lo) * k));
    out.data[i] = out.data[i + 1] = out.data[i + 2] = v;
    out.data[i + 3] = 255;
  }
  return out;
}

function draw() {
  const cv = $('l-canvas');
  const ctx = cv.getContext('2d');
  const k = scale();
  const c = new OffscreenCanvas(M.size, M.size);
  c.getContext('2d').putImageData(stretched(), 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(c, 0, 0, cv.width, cv.height);
  const t = tile();
  const L = lab(t.id);
  // sun arrow (points towards the sun) and a 10 m scale bar
  const az = (t.sub_solar_azimuth_deg * Math.PI) / 180;
  ctx.save();
  ctx.translate(cv.width - 44, 44);
  ctx.strokeStyle = '#ffc56b';
  ctx.fillStyle = '#ffc56b';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(-22 * Math.cos(az), -22 * Math.sin(az));
  ctx.lineTo(22 * Math.cos(az), 22 * Math.sin(az));
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(26 * Math.cos(az), 26 * Math.sin(az), 6, 0, 2 * Math.PI);
  ctx.fill();
  ctx.font = '12px system-ui';
  ctx.fillText('sun', -12, 40);
  ctx.restore();
  const bar = (10 / t.scale_m) * k;
  ctx.fillStyle = 'rgba(5,7,12,.7)';
  ctx.fillRect(10, cv.height - 34, bar + 20, 26);
  ctx.fillStyle = '#fff';
  ctx.fillRect(20, cv.height - 18, bar, 4);
  ctx.font = '12px system-ui';
  ctx.fillText('10 m', 20, cv.height - 22);
  if (!$('l-show').checked) return;
  ctx.lineWidth = 1.5;
  t.rocks.forEach((r, i) => {
    const v = L.verdicts[i];
    const x = (r[1] + 0.5) * k;
    const y = (r[0] + 0.5) * k;
    const rad = Math.max(8, ((r[2] / t.scale_m) * k) / 2 + 7);
    ctx.setLineDash(v === 'unsure' ? [4, 3] : []);
    ctx.strokeStyle = { rock: '#6fe3a5', not: '#ff6b7a', unsure: '#ffc56b' }[v] || '#5fd4ff';
    ctx.beginPath();
    ctx.arc(x, y, rad, 0, 2 * Math.PI);
    ctx.stroke();
    if (v === 'not') {
      ctx.beginPath();
      ctx.moveTo(x - rad * 0.7, y - rad * 0.7);
      ctx.lineTo(x + rad * 0.7, y + rad * 0.7);
      ctx.moveTo(x + rad * 0.7, y - rad * 0.7);
      ctx.lineTo(x - rad * 0.7, y + rad * 0.7);
      ctx.stroke();
    }
  });
  ctx.setLineDash([]);
  ctx.strokeStyle = '#b48cff';
  for (const [row, col, d] of L.added) {
    ctx.beginPath();
    ctx.arc((col + 0.5) * k, (row + 0.5) * k, d ? Math.max(6, ((d / t.scale_m) * k) / 2 + 3) : 7, 0, 2 * Math.PI);
    ctx.stroke();
    if (!d) ctx.fillText('?', (col + 0.5) * k + 9, (row + 0.5) * k - 6);
  }
  if (drag && drag.moved) {
    ctx.strokeStyle = '#b48cff';
    ctx.beginPath();
    ctx.moveTo(drag.x0, drag.y0);
    ctx.lineTo(drag.x1, drag.y1);
    ctx.stroke();
  }
  progress();
}

function canvasPoint(e) {
  const cv = $('l-canvas');
  const r = cv.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * cv.width, ((e.clientY - r.top) / r.height) * cv.height];
}

function hit(x, y) {
  const t = tile();
  const k = scale();
  const L = lab(t.id);
  for (let j = L.added.length - 1; j >= 0; j--) {
    const [row, col] = L.added[j];
    if (Math.hypot((col + 0.5) * k - x, (row + 0.5) * k - y) < 9) return { added: j };
  }
  let best = null;
  t.rocks.forEach((r, i) => {
    const rad = Math.max(8, ((r[2] / t.scale_m) * k) / 2 + 7);
    const d = Math.hypot((r[1] + 0.5) * k - x, (r[0] + 0.5) * k - y);
    if (d <= rad + 2 && (!best || d < best.d)) best = { rock: i, d };
  });
  return best;
}

function onDown(e) {
  const [x, y] = canvasPoint(e);
  drag = { x0: x, y0: y, x1: x, y1: y, moved: false };
  $('l-canvas').setPointerCapture(e.pointerId);
}

function onMove(e) {
  if (!drag) return;
  const [x, y] = canvasPoint(e);
  drag.x1 = x;
  drag.y1 = y;
  if (Math.hypot(x - drag.x0, y - drag.y0) > 6) drag.moved = true;
  if (drag.moved) draw();
}

function onUp() {
  if (!drag) return;
  const d = drag;
  drag = null;
  const k = scale();
  const t = tile();
  if (d.moved) {
    const len = Math.hypot(d.x1 - d.x0, d.y1 - d.y0) / k;
    const row = (d.y0 + d.y1) / 2 / k - 0.5;
    const col = (d.x0 + d.x1) / 2 / k - 0.5;
    change((L) => L.added.push([+row.toFixed(2), +col.toFixed(2), +(len * t.scale_m).toFixed(3)]));
    return;
  }
  const h = hit(d.x0, d.y0);
  if (h && h.added !== undefined) change((L) => L.added.splice(h.added, 1));
  else if (h && h.rock !== undefined) change((L) => (L.verdicts[h.rock] = CYCLE[L.verdicts[h.rock] || 'rock']));
  else change((L) => L.added.push([+(d.y0 / k - 0.5).toFixed(2), +(d.x0 / k - 0.5).toFixed(2), null]));
}

async function done() {
  const id = tile().id;
  change((L) => (L.done = true));
  await saveShared(id);
  const next = order.findIndex((i, j) => j > at && !labels[M.tiles[i].id]?.done);
  open(next >= 0 ? next : at + 1);
}

function undo() {
  const last = history.pop();
  if (!last) return;
  labels[last[0]] = JSON.parse(last[1]);
  saveLocal();
  const i = order.findIndex((j) => M.tiles[j].id === last[0]);
  if (i !== at) open(i);
  else draw();
  saveShared(last[0]);
}

async function exportJson() {
  const data = JSON.stringify(labels, null, 1);
  if (dl) {
    try {
      await dl.save({ filename: 'tile_labels.json', data });
      return;
    } catch (e) {
      /* fall through to a plain link */
    }
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([data], { type: 'application/json' }));
  a.download = 'tile_labels.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

let started = false;
export async function initLabel() {
  if (started) return;
  started = true;
  try {
    M = await (await fetch('label/tiles.json')).json();
  } catch (e) {
    $('l-title').textContent = 'Could not load the tiles.';
    return;
  }
  try {
    labels = JSON.parse(localStorage.getItem(LOCAL) || '{}');
  } catch (e) {
    labels = {};
  }
  order = makeOrder();
  const first = order.findIndex((i) => !labels[M.tiles[i].id]?.done);
  await open(first >= 0 ? first : 0);
  const cv = $('l-canvas');
  cv.addEventListener('pointerdown', onDown);
  cv.addEventListener('pointermove', onMove);
  cv.addEventListener('pointerup', onUp);
  $('l-done').onclick = done;
  $('l-prev').onclick = () => open(at - 1);
  $('l-next').onclick = () => open(at + 1);
  $('l-undo').onclick = undo;
  $('l-stretch').onchange = draw;
  $('l-show').onchange = draw;
  $('l-export').onclick = exportJson;
  document.addEventListener('keydown', (e) => {
    if ($('p-label').hidden || $('l-tiles').hidden || e.target.closest('input,textarea,select')) return;
    const k = e.key.toLowerCase();
    if (k === 'enter') {
      e.preventDefault();
      done();
    } else if (e.key === 'ArrowRight') open(at + 1);
    else if (e.key === 'ArrowLeft') open(at - 1);
    else if (k === 'z') undo();
    else if (k === 's') {
      $('l-stretch').checked = !$('l-stretch').checked;
      draw();
    } else if (k === 'h') {
      $('l-show').checked = !$('l-show').checked;
      draw();
    }
  });
  if (window.claude?.use) {
    window.claude.use('downloads').then((d) => (dl = d)).catch(() => {});
    const timer = setTimeout(() => {
      $('l-store').textContent = 'The shared store did not answer, so labels are kept in this browser. Download them to keep a copy.';
    }, 10000);
    try {
      db = await window.claude.use('db');
      clearTimeout(timer);
      if (!db) {
        $('l-store').textContent = 'Sign in to save labels to the shared store; until then they stay in this browser.';
        return;
      }
      const snap = await db.collection('tiles').get();
      for (const d of snap.docs) {
        const v = d.data();
        const mine = labels[d.id];
        // keep whichever copy is newer; the shared one has a time stamp
        if (!mine || (v.done && !mine.done)) labels[d.id] = { done: !!v.done, verdicts: { ...v.verdicts }, added: (v.added || []).map((a) => [...a]) };
      }
      saveLocal();
      $('l-store').textContent = 'Saved to this page’s shared store, and in this browser.';
      draw();
    } catch (e) {
      clearTimeout(timer);
      $('l-store').textContent = 'Could not read the shared store, so labels are kept in this browser.';
    }
  }
}

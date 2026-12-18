// Label tab, big-rock mode: one candidate at a time, rock / not a rock / unsure.
// Labels go to the page's shared store (collection "bigrocks") and to this browser.
const $ = (id) => document.getElementById(id);
const LOCAL = 'rockdetector.bigRockLabels.v1';
const VERDICTS = ['rock', 'not', 'unsure'];

const BATCHES = {
  small: {
    dir: 'label/small',
    h1: 'Is this a small rock?',
    lead: 'Rocks of 0.75 to 1.25 m (3 to 5 pixels), the size where the detector is weakest. New candidates from 19 scenes: the 13 brain coral scenes, 4 controls and 2 brain coral scenes near 43.5°N. Each scene gives four kinds: small rocks it barely accepted, the faintest small rocks it accepted, random small rocks, and small shadows it just rejected. A blurry dark smudge with no clear bright side is fine to call Unsure.',
  },
  review: {
    dir: 'label/review',
    h1: 'Is this a rock?',
    lead: 'New candidates from all 17 scenes (13 with brain coral, 4 controls), none shown before. Each scene gives four kinds: detections the model barely accepted (probability 0.5 to 0.7), big rocks that nearly failed the full-resolution check, random accepted rocks (for an honest precision estimate), and shadows it just rejected (0.25 to 0.5, for what it misses). Each takes a few seconds.',
  },
  big: {
    dir: 'label/big',
    h1: 'Is this a big rock?',
    lead: 'The first batch: 208 big-rock candidates (1.75 m and up) from the full-, half- and quarter-resolution passes, already labelled. These trained the full-resolution confirmation of big rocks.',
  },
};
let batch = 'small';
let M = null;
let at = 0;
let labels = {}; // id -> {v: 'rock'|'not'|'unsure', d: measured diameter override m|null}
let db = null;
let dl = null;
let chip = null;
let sheet = null; // sprite sheet of the loaded batch, if it has one
let zoom = 4;

const cand = () => M.candidates[at];

function saveLocal() {
  try {
    localStorage.setItem(LOCAL, JSON.stringify(labels));
  } catch (e) {
    /* blocked storage: the shared store and the download still work */
  }
}

async function saveShared(id) {
  if (!db) return;
  try {
    await db.doc(`bigrocks/${id}`).set({ ...labels[id], at: Date.now() });
    $('b-store').textContent = 'Saved to this page’s shared store, and in this browser.';
  } catch (e) {
    $('b-store').textContent = 'The shared store refused the save, so labels stay in this browser. Download them to keep a copy.';
  }
}

function progress() {
  const n = M.candidates.length;
  const vals = M.candidates.map((q) => labels[q.id]).filter(Boolean);
  const c = (v) => vals.filter((x) => x.v === v).length;
  $('b-prog').innerHTML = [
    ['Labelled', `${vals.length} of ${n}`],
    ['Rock', c('rock')],
    ['Not a rock', c('not')],
    ['Unsure', c('unsure')],
  ]
    .map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`)
    .join('');
  $('b-bar').style.width = `${(100 * vals.length) / n}%`;
}

function draw() {
  if (!chip) return;
  const c = cand();
  const cv = $('b-canvas');
  const px = M.chip_px;
  cv.width = cv.height = px * zoom;
  const ctx = cv.getContext('2d');
  // contrast stretch on the chip's own 1st-99th percentile
  const tmp = document.createElement('canvas');
  tmp.width = tmp.height = px;
  const t = tmp.getContext('2d');
  t.drawImage(chip, 0, 0);
  const id = t.getImageData(0, 0, px, px);
  if ($('b-stretch').checked) {
    const g = [];
    for (let i = 0; i < id.data.length; i += 4) if (id.data[i]) g.push(id.data[i]);
    g.sort((a, b) => a - b);
    const lo = g[Math.floor(g.length * 0.01)] || 0;
    const hi = g[Math.floor(g.length * 0.99)] || 255;
    for (let i = 0; i < id.data.length; i += 4) {
      const v = Math.max(0, Math.min(255, ((id.data[i] - lo) * 255) / Math.max(1, hi - lo)));
      id.data[i] = id.data[i + 1] = id.data[i + 2] = v;
    }
    t.putImageData(id, 0, 0);
  }
  ctx.imageSmoothingEnabled = zoom < 3;
  ctx.drawImage(tmp, 0, 0, px * zoom, px * zoom);
  const cx = (c.col - c.chip_col) * zoom;
  const cy = (c.row - c.chip_row) * zoom;
  const r = ((c.diameter_m / c.scale_m) / 2) * zoom;
  if ($('b-show').checked) {
    const v = labels[c.id]?.v;
    const col = v === 'rock' ? '#6fe3a5' : v === 'not' ? '#ff6b7a' : v === 'unsure' ? '#ffc56b' : '#4ff0ff';
    ctx.lineWidth = 2;
    ctx.strokeStyle = 'rgba(0,0,0,.8)';
    ctx.beginPath();
    ctx.arc(cx, cy, r + 6 * (zoom / 4), 0, 2 * Math.PI);
    ctx.lineWidth = 4;
    ctx.stroke();
    ctx.strokeStyle = col;
    ctx.lineWidth = 2;
    ctx.setLineDash(v === 'unsure' ? [6, 4] : []);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  // sun arrow, from the corner toward the sun
  const az = (c.sub_solar_azimuth_deg * Math.PI) / 180;
  const ax = 36, ay = 36, L = 22;
  ctx.fillStyle = 'rgba(0,0,0,.6)';
  ctx.fillRect(4, 4, 64, 64);
  ctx.strokeStyle = '#ffc56b';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(ax - L * Math.cos(az), ay - L * Math.sin(az));
  ctx.lineTo(ax + L * Math.cos(az), ay + L * Math.sin(az));
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(ax + L * Math.cos(az), ay + L * Math.sin(az), 5, 0, 2 * Math.PI);
  ctx.fillStyle = '#ffc56b';
  ctx.fill();
  // 10 m scale bar
  const bar = (10 / c.scale_m) * zoom;
  ctx.fillStyle = 'rgba(0,0,0,.7)';
  ctx.fillRect(8, cv.height - 34, bar + 16, 26);
  ctx.fillStyle = '#fff';
  ctx.fillRect(16, cv.height - 16, bar, 4);
  ctx.font = '12px system-ui';
  ctx.fillText('10 m', 16, cv.height - 20);
  const where = c.inside ? 'inside brain coral' : 'outside brain coral';
  $('b-title').textContent = `${at + 1} / ${M.candidates.length} · ${c.scene} · ${where}`;
  $('b-kv').innerHTML = [
    ...(c.reason ? [['Why shown', c.reason], ['Detector probability', c.prob.toFixed(2)]] : []),
    ['Detector size', `${c.diameter_m.toFixed(2)} m`],
    ['Found at', c.level === 1 ? 'full resolution' : c.level === 2 ? 'half resolution' : 'quarter resolution'],
    ['Sun', `${c.incidence_deg.toFixed(0)}° from vertical`],
    ['Your label', labels[c.id]?.v ? { rock: 'rock', not: 'not a rock', unsure: 'unsure' }[labels[c.id].v] : '–'],
  ]
    .map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`)
    .join('');
  for (const v of VERDICTS) $(`b-${v}`).setAttribute('aria-pressed', labels[c.id]?.v === v);
  progress();
}

async function open(i) {
  at = Math.max(0, Math.min(M.candidates.length - 1, i));
  const c = cand();
  if (M.sprite) {
    if (!sheet) {
      sheet = new Image();
      sheet.src = `${BATCHES[batch].dir}/${M.sprite}`;
      await sheet.decode().catch(() => {});
    }
    chip = document.createElement('canvas');
    chip.width = chip.height = M.chip_px;
    chip.getContext('2d').drawImage(sheet, c.sprite_x, c.sprite_y, M.chip_px, M.chip_px, 0, 0, M.chip_px, M.chip_px);
  } else {
    chip = new Image();
    chip.src = `${BATCHES[batch].dir}/chips/${c.id}.png`;
    await chip.decode().catch(() => {});
  }
  draw();
}

async function verdict(v) {
  const c = cand();
  labels[c.id] = { v, scene: c.scene, row: c.row, col: c.col, level: c.level, diameter_m: c.diameter_m, batch, reason: c.reason || null, prob: c.prob ?? null };
  saveLocal();
  draw();
  await saveShared(c.id);
  const next = M.candidates.findIndex((q, k) => k > at && !labels[q.id]);
  if (next >= 0) open(next);
  else if (at < M.candidates.length - 1) open(at + 1);
}

async function exportJson() {
  const mine = Object.fromEntries(M.candidates.filter((q) => labels[q.id]).map((q) => [q.id, labels[q.id]]));
  const body = JSON.stringify({ candidates: `${BATCHES[batch].dir}/candidates.json`, labels: mine }, null, 1);
  const name = `${{ big: 'big_rock', small: 'small_rock' }[batch] || 'review_rock'}_labels_${new Date().toISOString().slice(0, 10)}.json`;
  if (dl) {
    try {
      await dl.save({ filename: name, mimeType: 'application/json', data: body });
      return;
    } catch (e) {
      /* fall through to a plain download */
    }
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([body], { type: 'application/json' }));
  a.download = name;
  a.click();
}

let started = false;
let loaded = null;
export async function initBigRock(which = 'small') {
  if (!BATCHES[which]) which = 'small';
  if (loaded === which) return;
  batch = which;
  loaded = which;
  sheet = null;
  $('b-h1').textContent = BATCHES[which].h1;
  $('b-lead').textContent = BATCHES[which].lead;
  try {
    M = await (await fetch(`${BATCHES[which].dir}/candidates.json`)).json();
  } catch (e) {
    $('b-title').textContent = 'Could not load the candidates.';
    return;
  }
  if (!started) {
    try {
      labels = JSON.parse(localStorage.getItem(LOCAL) || '{}');
    } catch (e) {
      labels = {};
    }
  }
  const first = M.candidates.findIndex((q) => !labels[q.id]);
  await open(first >= 0 ? first : 0);
  if (started) return;
  started = true;
  for (const v of VERDICTS) $(`b-${v}`).onclick = () => verdict(v);
  $('b-prev').onclick = () => open(at - 1);
  $('b-next').onclick = () => open(at + 1);
  $('b-stretch').onchange = draw;
  $('b-show').onchange = draw;
  $('b-zoom').onchange = (e) => {
    zoom = +e.target.value;
    draw();
  };
  $('b-export').onclick = exportJson;
  document.addEventListener('keydown', (e) => {
    if ($('l-big').hidden || $('p-label').hidden || e.target.closest('input,textarea,select')) return;
    const k = e.key.toLowerCase();
    if (k === 'r' || k === '1') verdict('rock');
    else if (k === 'n' || k === '2') verdict('not');
    else if (k === 'u' || k === '3') verdict('unsure');
    else if (e.key === 'ArrowRight') open(at + 1);
    else if (e.key === 'ArrowLeft') open(at - 1);
    else if (k === 'h') {
      $('b-show').checked = !$('b-show').checked;
      draw();
    } else if (k === 's') {
      $('b-stretch').checked = !$('b-stretch').checked;
      draw();
    }
  });
  if (window.claude?.use) {
    window.claude.use('downloads').then((d) => (dl = d)).catch(() => {});
    const timer = setTimeout(() => {
      $('b-store').textContent = 'The shared store did not answer, so labels are kept in this browser. Download them to keep a copy.';
    }, 10000);
    try {
      db = await window.claude.use('db');
      clearTimeout(timer);
      if (!db) {
        $('b-store').textContent = 'Sign in to save labels to the shared store; until then they stay in this browser.';
        return;
      }
      const snap = await db.collection('bigrocks').get();
      for (const d of snap.docs) if (!labels[d.id]) labels[d.id] = d.data();
      saveLocal();
      // push anything labelled before the store answered
      for (const id of Object.keys(labels)) if (!snap.docs.some((d) => d.id === id)) saveShared(id);
      $('b-store').textContent = 'Saved to this page’s shared store, and in this browser.';
      draw();
    } catch (e) {
      clearTimeout(timer);
      $('b-store').textContent = 'Could not read the shared store, so labels are kept in this browser.';
    }
  }
}

// Methods tab: tables and charts from the stored benchmark results (data/results/*.json).
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const f = (v, d = 3) => (v == null || !Number.isFinite(v) ? '–' : Number(v).toFixed(d));

const VALIDATION = [
  ['Classifier', 'Each labelled set held out, model trained on the rest (3 seeds)', 'held', 'benchmarks/train_all.py'],
  ['Does more data help', 'Held-out scores against training-set size', 'curve', 'benchmarks/learning_curve.py'],
  ['Browser detector', 'web/detector.js run under Node on two real HiRISE crops with a no-data corner, compared with the Python pipeline', 'Identical rocks: 201 of 201 and 24 of 24, same sizes and probabilities', 'tests/test_web_detector.py'],
  ['Repeat imaging', 'Rocks matched between two images of the same ground', 'repeat', 'benchmarks/repeat_pairs.py'],
  ['Stability', 'Retrained on random 90% subsets; image gain changed', '97% same rocks; 100% same rocks after a brightness change', 'benchmarks/validate_scene.py'],
  ['Linear gate', 'Threshold for 99% recall of labelled rocks; trees run only where they can change the result', 'Same shadows with and without the gate', 'tests/test_shadows.py'],
  ['Tiling and workers', 'Tiled, untiled and multi-process runs on synthetic scenes', 'Identical rock tables', 'tests/test_tiling.py'],
  ['Sizes from labels', 'MAP_SCALE, incidence and azimuth parsed from PDS3 labels; shadow direction', 'Unit tests pass', 'tests/test_labels.py'],
  ['DTM placement', 'Georeferenced sampling and plane removal on synthetic DEMs', 'Plane removed to 1e-6 m; slope of a known plane within 0.01°', 'tests/test_analysis.py'],
  ['Ridge relief', 'Max − min in a 21 m window on a synthetic ridge train; gaps give no value', 'Recovers the built-in 1.5 m relief', 'tests/test_analysis.py'],
  ['Whole-tile scoring', 'Precision and completeness by size from labelled tiles', 'Unit tests on synthetic labels; awaiting real tiles', 'tests/test_tiles.py'],
  ['Mask transfer', 'Classifier masks moved from RDR to ORTHO grids, registered on the browse image, against hand-made ORTHO masks', 'IoU 0.64–0.87 on 5 scenes; pointing offsets up to 1.4 km found and removed', 'benchmarks/transfer_masks.py'],
  ['Terrain matching', 'Outside density per slope bin applied to brain coral ground; synthetic regions with equal density per bin', 'Ratio 1 where the raw ratio is under 0.5; tile bootstrap covers a planted 0.7', 'rockdetector/controls.py, tests/test_controls.py'],
  ['Preprocessing and model choice', '8 preprocessing options and 7 classifiers, each labelled set held out in turn', 'prep', 'benchmarks/preprocess_compare.py'],
  ['Big-rock confirmation', 'One classifier at full and half resolution; every rock of 1.5 m or more checked at full resolution against 208 hand labels; capped at 3 m', 'Half-resolution candidates: 7 of 8 rocks and 8 of 57 non-rocks pass (in-sample). Planted 2–3 m rocks found 1.5–2.5× as often and sized 1.8–2.3 m', 'rockdetector/confirm.py'],
  ['Injection recovery', 'Identical synthetic rocks planted in crops inside and outside brain coral, run through the v1.3 survey detector', 'Inside finds 0.82× as many (1–1.5 m), 0.55× at 3 m; corrected deficit 0.90× (0.77–1.06), not significant', 'benchmarks/injection_recovery.py'],
  ['Null from control scenes', 'Fake brain coral strips on 4 scenes with no brain coral', 'Average of 11 fake sites 0.87–1.13 (95%)', 'benchmarks/control_regions.py'],
  ['Cross-check with earlier outputs', 'Share of brain coral rocks above the local plane vs the old pipeline', 'Within 4 points in 8 of 10 scenes', 'benchmarks/data/old_rock_sorting_per_image.csv'],
];

const REFS = [
  ['Golombek, M. P., et al. (2008). Size-frequency distributions of rocks on the northern plains of Mars with special reference to Phoenix landing surfaces. J. Geophys. Res. 113, E00A09.', 'https://doi.org/10.1029/2007JE003065', 'Shadow-based rock diameter and height from HiRISE.'],
  ['Kirk, R. L., et al. (2008). Ultrahigh resolution topographic mapping of Mars with MRO HiRISE stereo images. J. Geophys. Res. 113, E00A24.', 'https://doi.org/10.1029/2007JE003000', 'The DTMs used here.'],
  ['Levy, J. S., Head, J. W., & Marchant, D. R. (2009). Concentric crater fill in Utopia Planitia. Icarus 202, 462–476.', 'https://doi.org/10.1016/j.icarus.2009.02.018', 'Closed- and open-cell brain terrain.'],
  ['McEwen, A. S., et al. (2007). Mars Reconnaissance Orbiter’s High Resolution Imaging Science Experiment (HiRISE). J. Geophys. Res. 112, E05S02.', 'https://doi.org/10.1029/2005JE002605', ''],
  ['Meyer, G. S., Zheng, W., & Pritchard, M. E. (2022). Geomorphological and topographic characteristics of brain terrain in the Ismenius Lacus quadrangle, Mars. 53rd LPSC, abstract 1737.', 'https://www.hou.usra.edu/meetings/lpsc2022/pdf/1737.pdf', 'Ridge heights from sine fits on HiRISE DTMs, including ESP_033165.'],
  ['Morgan, A. M., et al. (2025). Crater retention timescales of brain coral terrain record past climatic change on Mars. Planet. Sci. J.', 'https://doi.org/10.3847/psj/adf1aa', ''],
  ['Noe Dobrea, E. Z., et al. (2007). Patterned ground as an alternative explanation for the formation of brain coral textures in the mid latitudes of Mars. 7th Int. Conf. on Mars, abstract 3358.', 'https://www.lpi.usra.edu/meetings/7thmars2007/pdf/3358.pdf', 'The sorted stone circle hypothesis.'],
  ['Pearson, K. A., et al. (2024). Mapping “brain terrain” regions on Mars using deep learning. Planet. Sci. J. 5, 167.', 'https://doi.org/10.3847/PSJ/ad5673', 'Source of the brain coral masks.'],
  ['Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. J. Mach. Learn. Res. 12, 2825–2830.', 'https://jmlr.org/papers/v12/pedregosa11a.html', ''],
];

async function getJSON(name) {
  const r = await fetch(`data/results/${name}.json`);
  if (!r.ok) throw new Error(name);
  return r.json();
}

function table(el, head, rows, numeric = []) {
  el.innerHTML =
    `<thead><tr>${head.map((h, i) => `<th${numeric.includes(i) ? ' class="n"' : ''}>${esc(h)}</th>`).join('')}</tr></thead>` +
    `<tbody>${rows.map((r) => `<tr>${r.map((c, i) => `<td${numeric.includes(i) ? ' class="n"' : ''}>${c}</td>`).join('')}</tr>`).join('')}</tbody>`;
}

function svgChart(svg, { x, y, series, xlab, ylab, xlog = false, ylim, dots = true }) {
  const W = svg.clientWidth || 480;
  const H = svg.clientHeight || 300;
  const m = { l: 56, r: 12, t: 12, b: 42 };
  const tx = (v) => (xlog ? Math.log10(v) : v);
  const X = (v) => m.l + ((tx(v) - tx(x[0])) / (tx(x[1]) - tx(x[0]))) * (W - m.l - m.r);
  const Y = (v) => H - m.b - ((v - ylim[0]) / (ylim[1] - ylim[0])) * (H - m.t - m.b);
  let out = '';
  for (const t of y) out += `<line class="ax" x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${esc(t)}</text>`;
  for (const t of series.ticks) out += `<text x="${X(t)}" y="${H - m.b + 16}" text-anchor="middle">${esc(t)}</text>`;
  out += `<text x="${(m.l + W - m.r) / 2}" y="${H - 6}" text-anchor="middle">${esc(xlab)}</text>`;
  out += `<text transform="translate(14 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">${esc(ylab)}</text>`;
  for (const s of series.lines) {
    if (s.band) {
      const up = s.band.map(([a, , hi]) => `${X(a)},${Y(hi)}`);
      const lo = s.band.map(([a, l]) => `${X(a)},${Y(l)}`).reverse();
      out += `<polygon points="${[...up, ...lo].join(' ')}" fill="${s.color}" opacity=".18"/>`;
    }
    const tip = s.name ? `<title>${esc(s.name)}</title>` : '';
    out += `<polyline points="${s.pts.map(([a, b]) => `${X(a)},${Y(b)}`).join(' ')}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ${s.dash ? 'stroke-dasharray="5 4"' : ''}>${tip}</polyline>`;
    if (dots) for (const [a, b] of s.pts) out += `<circle cx="${X(a)}" cy="${Y(b)}" r="3" fill="${s.color}"/>`;
  }
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = out;
}

const COLORS = ['var(--out)', 'var(--bc)', 'var(--post)', 'var(--ok)'];
let R = {};

function drawCurve() {
  const lc = R.learning_curve;
  if (!lc) return;
  const names = Object.keys(lc);
  $('m-curve-key').innerHTML = names.map((n, i) => `<span><i class="ln" style="background:${COLORS[i]}"></i>Held out: ${esc(n)}</span>`).join('') + '<span><i class="sq" style="background:var(--mute);opacity:.3"></i>±1 sd over seeds</span>';
  const lines = names.map((n, i) => ({
    color: COLORS[i],
    pts: lc[n].map((r) => [Math.max(r.n_train, 30), r.AP]),
    band: lc[n].map((r) => [Math.max(r.n_train, 30), r.AP - r.AP_sd, r.AP + r.AP_sd]),
  }));
  svgChart($('m-curve-chart'), {
    x: [30, 6000],
    y: [0.8, 0.85, 0.9, 0.95, 1],
    ylim: [0.78, 1.0],
    xlog: true,
    xlab: 'Labelled windows used for training (log scale)',
    ylab: 'Average precision, held-out set',
    series: { ticks: [50, 100, 300, 1000, 3000], lines },
  });
}

const PREP_NAMES = {
  raw: 'Raw pixels', zscore: 'Z-scored window', minmax: 'Min-max scaled', rank: 'Rank (percentile) scaled',
  blur_zscore: 'Blurred, z-scored', shadow_features: 'Z-scored + 8 shadow features',
  'shadow_features+gradients': 'Shadow features + gradients', blur_shadow_features: 'Blurred + shadow features',
  original_zscore: 'Original scaling, (x − mean) / (1 + std)', original_shadow: 'Original scaling + 8 shadow features',
  shadow_features_9px: 'Z-scored + shadow features, 9 px window', shadow_features_7px: 'Z-scored + shadow features, 7 px window',
  original_shadow_9px: 'Original scaling + shadow features, 9 px window',
};
const MODEL_NAMES = {
  hgb: 'Gradient-boosted trees', hgb_small: 'Smaller boosted trees', lightgbm: 'LightGBM',
  random_forest: 'Random forest', extra_trees: 'Extra trees', logistic: 'Logistic regression', mlp: 'Small neural net',
};

function drawPrep() {
  const pc = R.preprocess_compare;
  if (!pc) return;
  const sets = Object.keys(pc.sets);
  const key = sets.map((n, i) => `<span><i class="ln" style="background:${COLORS[i]}"></i>${esc(n)} (AUC ${f(pc.curves[n].AUC)})</span>`).join('');
  $('m-roc-key').innerHTML = key + `<span><i class="ln" style="background:var(--ink)"></i>Pooled (AUC ${f(pc.curves.pooled.AUC)})</span>`;
  $('m-pr-key').innerHTML = sets.map((n, i) => `<span><i class="ln" style="background:${COLORS[i]}"></i>${esc(n)} (AP ${f(pc.curves[n].AP)})</span>`).join('');
  const line = (n, i, xs, ys) => ({ name: n, color: i < 0 ? 'var(--ink)' : COLORS[i], width: i < 0 ? 1.4 : 2, dash: i < 0, pts: pc.curves[n][xs].map((v, j) => [v, pc.curves[n][ys][j]]) });
  const t = [0, 0.2, 0.4, 0.6, 0.8, 1];
  svgChart($('m-roc-chart'), {
    x: [0, 1], y: t, ylim: [0, 1.02], dots: false, xlab: 'False positive rate', ylab: 'True positive rate',
    series: { ticks: t, lines: [...sets.map((n, i) => line(n, i, 'fpr', 'tpr')), line('pooled', -1, 'fpr', 'tpr'), { color: 'var(--faint)', width: 1, dash: true, pts: [[0, 0], [1, 1]] }] },
  });
  svgChart($('m-pr-chart'), {
    x: [0, 1], y: t, ylim: [0, 1.02], dots: false, xlab: 'Recall', ylab: 'Precision',
    series: { ticks: t, lines: sets.map((n, i) => line(n, i, 'recall', 'precision')) },
  });
  const rows = pc.results.slice().sort((a, b) => b.mean_over_sets.AUC - a.mean_over_sets.AUC).map((r) => {
    const prod = r.preprocess === pc.production.preprocess && r.model === pc.production.model;
    const b = (v) => (prod ? `<b>${v}</b>` : v);
    return [b(esc(PREP_NAMES[r.preprocess] || r.preprocess)), b(esc(MODEL_NAMES[r.model] || r.model) + (prod ? ' · in use' : '')), f(r.mean_over_sets.AUC), f(r.mean_over_sets.AP), f(r.pooled.AUC), f(r.pooled.ECE, 3), Math.round(r.patches_per_s / 1000) + 'k'];
  });
  table($('m-preptable'), ['Preprocessing', 'Model', 'AUC, mean of sets', 'AP, mean of sets', 'AUC, pooled', 'ECE', 'Windows per s'], rows, [2, 3, 4, 5, 6]);
  const best = pc.results.slice().sort((a, b) => b.mean_over_sets.AUC - a.mean_over_sets.AUC)[0];
  $('m-prep-text').textContent = `Best by mean held-out AUC: ${PREP_NAMES[best.preprocess] || best.preprocess} with ${(MODEL_NAMES[best.model] || best.model).toLowerCase()}. The curves show the model in use (bold row). Scaling each window (z-score or min-max) matters most; the 8 shadow features add the rest. Tree models are within 0.01 AUC of each other, so speed decides between them.`;
}

function drawWindow() {
  const wc = R.window_compare;
  if (!wc) return;
  const rows = wc.rows.filter((r) => r.model === 'hgb');
  const scalings = [...new Set(rows.map((r) => r.scaling))];
  const ws = [...new Set(rows.map((r) => r.window))].sort((a, b) => a - b);
  $('m-win-key').innerHTML = scalings.map((sc, i) => `<span><i class="ln" style="background:${COLORS[i]}"></i>${esc(PREP_NAMES[sc] || sc)}</span>`).join('');
  const lines = scalings.map((sc, i) => ({
    name: sc, color: COLORS[i], width: 2,
    pts: ws.map((w) => [w, rows.find((r) => r.scaling === sc && r.window === w).cv.recall_at_p90]),
  }));
  const t = [0.8, 0.82, 0.84, 0.86, 0.88, 0.9];
  svgChart($('m-win-chart'), {
    x: [ws[0], ws[ws.length - 1]], y: t, ylim: [0.8, 0.9], xlab: 'Window size (px)', ylab: 'Recall at 90% precision',
    series: { ticks: ws, lines },
  });
}

function drawRepeat() {
  const rp = R.repeat_pairs;
  if (!rp) return;
  const keys = Object.keys(rp);
  const bins = rp[keys[0]].bins.map((b) => [b.d_lo_m, b.d_hi_m]);
  const mid = (b) => Math.sqrt(b[0] * b[1]);
  const mean = (k) => bins.map((b, j) => [mid(b), keys.reduce((a, key) => a + rp[key].bins[j][k], 0) / keys.length]);
  const rng = (k) => bins.map((b, j) => [mid(b), Math.min(...keys.map((key) => rp[key].bins[j][k])), Math.max(...keys.map((key) => rp[key].bins[j][k]))]);
  svgChart($('m-rep-chart'), {
    x: [0.75, 5],
    y: [0, 0.25, 0.5, 0.75, 1, 1.25],
    ylim: [0, 1.35],
    xlog: true,
    xlab: 'Rock diameter in the first image (m)',
    ylab: 'Share found again / diameter ratio',
    series: {
      ticks: [0.75, 1, 1.5, 2.5, 5],
      lines: [
        { color: 'var(--out)', pts: mean('refound'), band: rng('refound') },
        { color: 'var(--bc)', pts: mean('d_ratio_median'), band: rng('d_ratio_median') },
        { color: 'var(--mute)', pts: [[0.75, 1], [5, 1]], width: 1, dash: true },
      ],
    },
  });
  const rows = [];
  for (const key of keys) {
    for (const b of rp[key].bins) {
      rows.push([esc(key.replace(/_\d{4}/g, '')), `${b.d_lo_m}–${b.d_hi_m} m`, String(b.n), f(b.refound, 2), f(b.d_ratio_median, 2), `${f(b.d_ratio_p25, 2)}–${f(b.d_ratio_p75, 2)}`]);
    }
  }
  table($('m-reptable'), ['Pair', 'Size', 'Rocks', 'Found again', 'D ratio', 'Middle half'], rows, [2, 3, 4]);
}

function drawSets() {
  const t = R.train_all;
  if (!t) return;
  const held = Object.fromEntries(t.held_out.filter((r) => r.model.startsWith('trained')).map((r) => [r.held_out, r]));
  const src = {
    'PSP_001410 train CSV': 'PSP_001410_2210 RDR, 49° sun',
    'PSP_001410 test CSV': 'PSP_001410_2210 RDR, 49° sun',
    'ESP_016287 RDR patches': 'ESP_016287_2205 RDR, 43° sun',
  };
  const rows = Object.entries(t.sets).map(([k, v]) => [esc(k), esc(src[k] || 'ten scenes'), String(v.n), String(v.rocks), f(held[k]?.AUC), f(held[k]?.AP), f(held[k]?.F1)]);
  rows.push(['<b>All, final model</b>', '', String(t.final.n), String(t.final.rocks), '', '', '']);
  table($('m-sets'), ['Set', 'Image', 'Windows', 'Rocks', 'AUC held out', 'AP held out', 'F1 held out'], rows, [2, 3, 4, 5, 6]);
}

function drawValidation() {
  const t = R.train_all;
  const lc = R.learning_curve;
  const rp = R.repeat_pairs;
  const res = {
    held: t
      ? t.held_out
          .filter((r) => r.model.startsWith('trained'))
          .map((r) => `${esc(r.held_out)}: AUC ${f(r.AUC)}, F1 ${f(r.F1)}`)
          .join('; ')
      : '–',
    prep: R.preprocess_compare
      ? 'Production (z-scored window + shadow features, boosted trees) has the best mean held-out AUC 0.946; raw pixels 0.849. Smaller trees match it at 2.6× the speed'
      : '–',
    curve: lc ? 'Average precision levels off after about 2,000 windows (within 0.01 of the full set)' : '–',
    repeat: rp
      ? 'Found again: 36–49% at 0.75–1 m, 59–65% at 1–1.5 m, 72–75% at 1.5–2.5 m; sizes 1–2.5 m repeat within ~15%'
      : '–',
  };
  table(
    $('m-valtable'),
    ['Part', 'Check', 'Result', 'Where'],
    VALIDATION.map(([a, b, c, d]) => [esc(a), esc(b), res[c] ?? esc(c), `<code>${esc(d)}</code>`]),
  );
}

function drawDraft() {
  const d = R.draft_observables;
  if (!d) return;
  const scenes = Object.keys(d);
  const indep = scenes.filter((s) => !['ESP_035928_2195', 'ESP_055146_2220'].includes(s));
  const pooled = (box, reg) => {
    const w = indep.map((s) => d[s].area_km2[reg]);
    const v = indep.map((s) => d[s].slope_le_3deg[box][reg]);
    return v.reduce((a, x, i) => a + x * w[i], 0) / w.reduce((a, x) => a + x, 0);
  };
  const pct = (v) => `${Math.round(v * 100)}%`;
  const rel = (reg) => {
    const v = scenes.map((s) => d[s].ridge_relief_m.detrend_30m[reg].p50);
    return `${Math.min(...v).toFixed(1)}–${Math.max(...v).toFixed(1)} m`;
  };
  const size = (key) => {
    const sum = (k, side) => scenes.reduce((a, s) => a + (k ? d[s].size_by_position.brain_coral[k].n[side] : d[s].size_by_position.brain_coral.area_km2[side]), 0);
    return (sum(key, 'trough') / sum(null, 'trough') / (sum(key, 'ridge') / sum(null, 'ridge'))).toFixed(2);
  };
  // per DTM site: brain coral trough/ridge divided by the same ratio outside, so scene-wide effects cancel
  const sites = {};
  for (const s of scenes) (sites[{ ESP_035928_2195: 'ESP_035862_2195', ESP_055146_2220: 'ESP_046707_2220' }[s] || s] ||= []).push(s);
  const tr = (sc, reg, key) => {
    const sum = (k, side) => sc.reduce((a, s) => a + (k ? d[s].size_by_position[reg][k].n[side] : d[s].size_by_position[reg].area_km2[side]), 0);
    return sum(key, 'trough') / sum(null, 'trough') / (sum(key, 'ridge') / sum(null, 'ridge'));
  };
  const dbl = (key) => Object.values(sites).map((sc) => tr(sc, 'brain_coral', key) / tr(sc, 'outside', key));
  const geo = (v) => Math.exp(v.reduce((a, x) => a + Math.log(x), 0) / v.length);
  const small = dbl('0.75-1.25 m');
  const big = dbl('1.5-3 m');
  const sel = geo(big.map((x, i) => x / small[i]));
  table(
    $('m-draftable'),
    ['Prediction', 'Measured', 'Verdict and caveat'],
    [
      ['Large rocks sorted onto ridges (troughs lose large rocks first)', `Brain coral trough ÷ ridge density: ${size('0.75-1.25 m')} (0.75–1.25 m), ${size('1.25-1.5 m')} (1.25–1.5 m), ${size('1.5-3 m')} (1.5–3 m). Outside: about 1 at every size. Per DTM site, relative to the same ratio outside: ${geo(small).toFixed(2)}× for 0.75–1.25 m (${small.filter((x) => x < 1).length} of ${small.length} sites below 1), ${geo(big).toFixed(2)}× for 1.5–3 m; large ÷ small ${sel.toFixed(2)}.`, 'Troughs lose rocks of every size alike: no size sorting seen. Rock height ÷ width in troughs is 4.5% below ridges (2% outside), too small to mean trough rocks are half-buried. Rocks under 0.75 m cannot be tested, and trough shadows may be detected less often.'],
      ['Brain coral sits on ground of 3° or less', `Area at ≤ 3°, brain coral vs outside: ${pct(pooled('100m', 'brain_coral'))} vs ${pct(pooled('100m', 'outside'))} over 100 m; ${pct(pooled('30m', 'brain_coral'))} vs ${pct(pooled('30m', 'outside'))} over 30 m; ${pct(pooled('10m', 'brain_coral'))} vs ${pct(pooled('10m', 'outside'))} over 10 m.`, 'Holds at baselines of 30 m and more; across a single ridge the flanks are steeper.'],
      ['Ridges 0.2–2 m from base to crest', `Max − min within 21 m after removing a 30 m plane: brain coral median ${rel('brain_coral')} per scene, outside ${rel('outside')} (noise and roughness floor).`, 'Ridges stand 0.2–2.3 m above the floor: the high end of 0.2–2 m. 1 m DTMs smooth narrow ridges.'],
      ['More rocks on closed-cell than open-cell brain coral', 'Not measured.', 'The masks do not separate cell types. Method proposed: classify cells by DTM ridge height and spacing (closed 2–6 m tall, 10–20 m wide; open 0.5–1 m, ~5 m), checked on hand-labelled areas.'],
    ].map((r) => r.map(esc)),
  );
}

function drawRefs() {
  $('m-reflist').innerHTML = REFS.map(([t, url, note]) => `<li>${esc(t)} <a href="${esc(url)}">${esc(url.replace(/^https:\/\//, ''))}</a>${note ? ` <span class="note">${esc(note)}</span>` : ''}</li>`).join('');
}

let started = false;
export async function initMethods(modelVersion) {
  drawRefs();
  if (started) {
    drawCurve();
    drawPrep();
    drawWindow();
    drawRepeat();
    return;
  }
  started = true;
  if (modelVersion) $('m-ver').textContent = modelVersion;
  const names = ['train_all', 'learning_curve', 'repeat_pairs', 'draft_observables', 'preprocess_compare', 'window_compare'];
  const got = await Promise.allSettled(names.map(getJSON));
  names.forEach((n, i) => {
    if (got[i].status === 'fulfilled') R[n] = got[i].value;
  });
  drawSets();
  drawValidation();
  drawCurve();
  drawPrep();
  drawWindow();
  drawRepeat();
  drawDraft();
}

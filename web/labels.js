// Label bookkeeping for the standalone demo: no DOM, so it runs under Node for the tests.
// The export format is read by rockdetector.training.demo_label_patches.

export const FORMAT = 'rockdetector-labels/1';
export const LABELS = ['rock', 'not_rock', 'unsure'];
const MAX_ITEMS = 100000;

/** Next label when a mark is clicked: none -> rock -> not rock -> unsure -> none. */
export function cycleLabel(current) {
  if (current == null) return 'rock';
  const i = LABELS.indexOf(current);
  return i < 0 || i === LABELS.length - 1 ? null : LABELS[i + 1];
}

/** The size x size window of raw grey values centred on the rounded (row, col), or null at the edge. */
export function extractPatch(grey, w, h, row, col, size = 11) {
  const half = Math.floor(size / 2);
  const r = Math.round(row);
  const c = Math.round(col);
  if (r - half < 0 || c - half < 0 || r + half >= h || c + half >= w) return null;
  const out = new Array(size * size);
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) out[i * size + j] = grey[(r - half + i) * w + (c - half + j)];
  }
  return out;
}

/** A downloadable label file. `images` is [{name, scale_m, items: {id: item}}]; unlabelled items are left out. */
export function buildExport(images, window, modelVersion) {
  return {
    format: FORMAT,
    window,
    model_version: modelVersion,
    created: new Date().toISOString(),
    images: images.map((im) => ({
      name: String(im.name),
      scale_m: Number(im.scale_m),
      items: Object.entries(im.items)
        .filter(([, it]) => LABELS.includes(it.label))
        .map(([id, it]) => ({
          id,
          row: +it.row,
          col: +it.col,
          label: it.label,
          source: it.source === 'added' ? 'added' : 'detector',
          prob: it.prob == null ? null : +it.prob,
          diameter_m: it.diameter_m == null ? null : +it.diameter_m,
          patch: it.patch,
        })),
    })),
  };
}

/** Parse and check a label file; throws on anything that is not this format. */
export function parseImport(text) {
  const data = JSON.parse(text);
  if (!data || data.format !== FORMAT || !Array.isArray(data.images)) throw new Error('Not a rock label file');
  let n = 0;
  for (const im of data.images) {
    if (typeof im.name !== 'string' || !Array.isArray(im.items)) throw new Error('Bad image entry');
    for (const it of im.items) {
      if (++n > MAX_ITEMS) throw new Error('Too many labels');
      if (!LABELS.includes(it.label) || !Number.isFinite(it.row) || !Number.isFinite(it.col)) throw new Error('Bad label entry');
    }
  }
  return data;
}

/** Precision of the labelled detections and the number of rocks the detector missed. */
export function labelSummary(items) {
  let rock = 0;
  let notRock = 0;
  let added = 0;
  for (const it of Object.values(items)) {
    if (it.source === 'added') {
      if (it.label === 'rock') added++;
    } else if (it.label === 'rock') rock++;
    else if (it.label === 'not_rock') notRock++;
  }
  return { rock, notRock, added, precision: rock + notRock ? rock / (rock + notRock) : null };
}

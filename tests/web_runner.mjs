// Runs web/detector.js on a raw float32 image for tests/test_web_detector.py.
// Usage: node web_runner.mjs <image.f32> <w> <h> <model.json> <geometry.json> <out.json>
import { readFileSync, writeFileSync } from 'node:fs';
import { findRocks } from '../web/detector.js';

const [f32, w, h, modelPath, geoPath, out] = process.argv.slice(2);
const buf = readFileSync(f32);
const img = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
const model = JSON.parse(readFileSync(modelPath, 'utf8'));
const geometry = JSON.parse(readFileSync(geoPath, 'utf8'));
const { rocks } = findRocks(img, Number(w), Number(h), model, geometry, { nodata: 0 });
writeFileSync(out, JSON.stringify(rocks.map((r) => ({ ...r, height_m: Number.isNaN(r.height_m) ? null : r.height_m }))));

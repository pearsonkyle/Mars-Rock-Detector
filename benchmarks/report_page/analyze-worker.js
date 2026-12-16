// Runs the rock detector off the page's main thread for the Analyze tab.
import { findRocks } from './detector.js';

self.onmessage = (e) => {
  const { grey, w, h, model, geometry } = e.data;
  try {
    const out = findRocks(grey, w, h, model, geometry, { nodata: 0, onProgress: (f) => self.postMessage({ progress: f }) });
    self.postMessage(out, [out.shadowMask.buffer]);
  } catch (err) {
    self.postMessage({ error: String(err && err.message ? err.message : err) });
  }
};

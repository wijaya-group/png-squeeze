// filter.mjs — PNG row filters, per-row cost, and filter-choice strategies
// (per-row greedy, Viterbi DP across rows, fixed filters).
// Written fresh for this entry.
//
// A row's filter choice changes only that row's filtered bytes (filters
// reconstruct from the unfiltered previous row), so per-row costs are
// independent; the Viterbi DP adds a penalty for changing filter between
// consecutive rows, modelling the LZ77 gain of a stable filter stream.

import { deflateSync } from 'node:zlib';

export function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

/** Write the filtered form of one row (without the filter byte) into out. */
export function applyFilter(out, row, prev, bpp, f) {
  const n = row.length;
  if (f === 0) {
    out.set(row);
    return;
  }
  if (f === 1) {
    for (let x = 0; x < n; x++) {
      const left = x >= bpp ? row[x - bpp] : 0;
      out[x] = (row[x] - left) & 0xff;
    }
    return;
  }
  if (f === 2) {
    if (prev) {
      for (let x = 0; x < n; x++) out[x] = (row[x] - prev[x]) & 0xff;
    } else {
      out.set(row);
    }
    return;
  }
  if (f === 3) {
    for (let x = 0; x < n; x++) {
      const left = x >= bpp ? row[x - bpp] : 0;
      const up = prev ? prev[x] : 0;
      out[x] = (row[x] - ((left + up) >> 1)) & 0xff;
    }
    return;
  }
  // f === 4 Paeth (predictor inlined: no call per byte)
  for (let x = 0; x < n; x++) {
    const left = x >= bpp ? row[x - bpp] : 0;
    const up = prev ? prev[x] : 0;
    const upLeft = x >= bpp && prev ? prev[x - bpp] : 0;
    const p = left + up - upLeft;
    const pa = Math.abs(p - left);
    const pb = Math.abs(p - up);
    const pc = Math.abs(p - upLeft);
    const pred = pa <= pb && pa <= pc ? left : pb <= pc ? up : upLeft;
    out[x] = (row[x] - pred) & 0xff;
  }
}

/**
 * Window-greedy filter choice. For each row, try all 5 filters and keep the
 * one that minimises the ACTUAL deflated size of a window of the last
 * `windowRows` rows (already-chosen rows + the candidate row), compressed
 * with Node zlib at the given level. Scoring by real compression instead of
 * a hand-rolled cost model avoids the model bias that made the LZ-cost
 * scorer prefer Sub everywhere: a match's true price in dynamic Huffman is
 * higher than the fixed-cost estimate, so the cost model over-valued
 * match-heavy filters. The window is the same size for every candidate, so
 * the per-window Huffman-table overhead cancels in the comparison.
 */
export function windowGreedyFilters(plane, width, height, bpp, windowRows, level) {
  const rowBytes = width * bpp;
  const filters = new Uint8Array(height);
  const stream = new Uint8Array(height * (rowBytes + 1));
  const win = new Uint8Array(windowRows * (rowBytes + 1));
  for (let y = 0; y < height; y++) {
    const row = plane.subarray(y * rowBytes, (y + 1) * rowBytes);
    const prevRow = y > 0 ? plane.subarray((y - 1) * rowBytes, y * rowBytes) : null;
    const absBase = y * (rowBytes + 1);
    const winStart = Math.max(0, absBase - (windowRows - 1) * (rowBytes + 1));
    const winPrefixLen = absBase - winStart;
    // Iter7 phase 1: the window prefix (already-chosen rows) is identical
    // for all 5 filter trials of this row — copy it ONCE per row, not once
    // per trial. Each trial then writes only its own filter byte + row
    // straight into the window. Identical window bytes per trial.
    win.set(stream.subarray(winStart, absBase), 0);
    let bestF = 0;
    let bestSize = Infinity;
    for (let f = 0; f < 5; f++) {
      win[winPrefixLen] = f;
      applyFilter(win.subarray(winPrefixLen + 1, winPrefixLen + 1 + rowBytes), row, prevRow, bpp, f);
      const size = deflateSync(win.subarray(0, winPrefixLen + rowBytes + 1), { level }).length;
      if (size < bestSize) {
        bestSize = size;
        bestF = f;
      }
    }
    filters[y] = bestF;
    stream[absBase] = bestF;
    applyFilter(stream.subarray(absBase + 1, absBase + 1 + rowBytes), row, prevRow, bpp, bestF);
  }
  return filters;
}

/**
 * Sum of absolute signed-byte values for every (row, filter).
 * Returns Float64Array(height * 5), index r*5+f.
 * Iter7 phase 1 (speed, byte-identical): all five filters are scored in a
 * SINGLE pass over each row instead of five passes. The per-byte residual
 * arithmetic is identical and each filter's sum accumulates in the same
 * row order; the sums are integers, so the fused accumulation gives
 * bit-identical costs.
 */
export function rowCosts(plane, width, height, bpp) {
  const rowBytes = width * bpp;
  const costs = new Float64Array(height * 5);
  for (let y = 0; y < height; y++) {
    const row = plane.subarray(y * rowBytes, (y + 1) * rowBytes);
    const prev = y > 0 ? plane.subarray((y - 1) * rowBytes, y * rowBytes) : null;
    const base = y * 5;
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    let s4 = 0;
    for (let x = 0; x < rowBytes; x++) {
      const rx = row[x];
      const left = x >= bpp ? row[x - bpp] : 0;
      const up = prev ? prev[x] : 0;
      const upLeft = x >= bpp && prev ? prev[x - bpp] : 0;
      // Filter 0: None
      let v = rx;
      s0 += v > 127 ? 256 - v : v;
      // Filter 1: Sub
      v = (rx - left) & 0xff;
      s1 += v > 127 ? 256 - v : v;
      // Filter 2: Up
      v = (rx - up) & 0xff;
      s2 += v > 127 ? 256 - v : v;
      // Filter 3: Average
      v = (rx - ((left + up) >> 1)) & 0xff;
      s3 += v > 127 ? 256 - v : v;
      // Filter 4: Paeth (predictor inlined: no call per byte)
      const p = left + up - upLeft;
      const pa = Math.abs(p - left);
      const pb = Math.abs(p - up);
      const pc = Math.abs(p - upLeft);
      const pred = pa <= pb && pa <= pc ? left : pb <= pc ? up : upLeft;
      v = (rx - pred) & 0xff;
      s4 += v > 127 ? 256 - v : v;
    }
    costs[base] = s0;
    costs[base + 1] = s1;
    costs[base + 2] = s2;
    costs[base + 3] = s3;
    costs[base + 4] = s4;
  }
  return costs;
}

/** Per-row independent minimum-cost filter. */
export function greedyFilters(costs, height) {
  const filters = new Uint8Array(height);
  for (let y = 0; y < height; y++) {
    const base = y * 5;
    let best = 0;
    let bestCost = costs[base];
    for (let f = 1; f < 5; f++) {
      if (costs[base + f] < bestCost) {
        bestCost = costs[base + f];
        best = f;
      }
    }
    filters[y] = best;
  }
  return filters;
}

/**
 * Viterbi DP over rows: dp cost + a penalty for switching filter between
 * consecutive rows. `penalty` is in the same units as the row costs.
 */
export function viterbiFilters(costs, height, penalty) {
  const filters = new Uint8Array(height);
  const back = new Int8Array(height * 5);
  let dpPrev = new Float64Array(5);
  let dpCur = new Float64Array(5);
  for (let f = 0; f < 5; f++) dpPrev[f] = costs[f];
  for (let y = 1; y < height; y++) {
    const base = y * 5;
    for (let f = 0; f < 5; f++) {
      let best = Infinity;
      let bestG = 0;
      for (let g = 0; g < 5; g++) {
        const c = dpPrev[g] + (g === f ? 0 : penalty);
        if (c < best) {
          best = c;
          bestG = g;
        }
      }
      dpCur[f] = best + costs[base + f];
      back[base + f] = bestG;
    }
    const tmp = dpPrev;
    dpPrev = dpCur;
    dpCur = tmp;
  }
  let f = 0;
  for (let g = 1; g < 5; g++) if (dpPrev[g] < dpPrev[f]) f = g;
  for (let y = height - 1; y >= 0; y--) {
    filters[y] = f;
    if (y > 0) f = back[y * 5 + f];
  }
  return filters;
}

/** One fixed filter for every row. */
export function fixedFilters(height, f) {
  return new Uint8Array(height).fill(f);
}

/**
 * Build the filtered byte stream for a plane: per row, one filter byte
 * followed by the filtered row.
 */
export function buildStream(plane, width, height, bpp, filters) {
  const rowBytes = width * bpp;
  const out = new Uint8Array(height * (rowBytes + 1));
  // Iter7 phase 1: filter straight into the output stream (no per-row
  // scratch copy). applyFilter reads only row/prev and writes only out,
  // so writing into the output subarray gives identical bytes.
  for (let y = 0; y < height; y++) {
    const row = plane.subarray(y * rowBytes, (y + 1) * rowBytes);
    const prev = y > 0 ? plane.subarray((y - 1) * rowBytes, y * rowBytes) : null;
    const dst = y * (rowBytes + 1);
    out[dst] = filters[y];
    applyFilter(out.subarray(dst + 1, dst + 1 + rowBytes), row, prev, bpp, filters[y]);
  }
  return out;
}

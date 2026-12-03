// deflate.mjs — optimal-parse DEFLATE compressor in the manner of zopfli,
// written fresh for this entry (no copied code).
//
// Pipeline per block (default 128 KiB):
//   1. LZ77 match search: 3-byte hash, hash chains, records for every position
//      the longest match and the closest match (smallest distance).
//   2. Shortest-path parse (dynamic programming) over positions, where a step
//      is a literal or a match; match lengths are only tried where the length
//      symbol changes (plus the maximum length), which keeps the DP fast.
//   3. Cost-model iterations: first with fixed-Huffman costs, then
//      re-parsed with dynamic-Huffman costs built from the previous
//      parse's frequencies, keeping the smallest encoding seen
//      (iterations option; 2 reproduces the original single re-parse).
//   4. Each block is written with whichever of fixed / dynamic / stored is
//      smallest (measured in exact bits).
// Everything is a fixed amount of work: no clock, no randomness, so two runs
// produce identical bytes.

import { adler32 } from './png.mjs';

// ---- DEFLATE tables (RFC 1951) ----
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

const LEN_SYM = new Int32Array(259);
for (let s = 0; s < 29; s++) {
  const lo = LEN_BASE[s];
  const hi = s === 28 ? 258 : LEN_BASE[s + 1] - 1;
  for (let l = lo; l <= hi; l++) LEN_SYM[l] = 257 + s;
}
const DIST_SYM = new Int32Array(32769);
for (let s = 0; s < 30; s++) {
  const lo = DIST_BASE[s];
  const hi = s === 29 ? 32768 : DIST_BASE[s + 1] - 1;
  for (let d = lo; d <= hi; d++) DIST_SYM[d] = s;
}

// Candidate match lengths for a longest match L: every length where the
// length symbol changes, plus L itself.
const CAND = [];
for (let L = 3; L <= 258; L++) {
  const set = new Set();
  for (let s = 0; s < 29; s++) if (LEN_BASE[s] <= L) set.add(LEN_BASE[s]);
  set.add(L);
  CAND[L] = [...set].sort((a, b) => a - b);
}

const FIXED_LIT_BITS = new Int32Array(288);
for (let s = 0; s < 144; s++) FIXED_LIT_BITS[s] = 8;
for (let s = 144; s < 256; s++) FIXED_LIT_BITS[s] = 9;
for (let s = 256; s < 280; s++) FIXED_LIT_BITS[s] = 7;
for (let s = 280; s < 288; s++) FIXED_LIT_BITS[s] = 8;

// ---- Huffman code construction ----

/** Build code lengths from frequencies, limited to maxBits. */
export function buildLengths(freqs, maxBits) {
  const n = freqs.length;
  const lengths = new Int32Array(n);
  let nz = 0;
  let onlySym = -1;
  for (let i = 0; i < n; i++) {
    if (freqs[i] > 0) {
      nz++;
      onlySym = i;
    }
  }
  if (nz === 0) {
    lengths[0] = 1;
    lengths[1] = 1;
    return lengths;
  }
  if (nz === 1) {
    lengths[onlySym] = 1;
    lengths[onlySym === 0 ? 1 : 0] = 1;
    return lengths;
  }
  // Huffman tree with a binary heap (ties broken by node id: deterministic).
  const syms = [];
  for (let i = 0; i < n; i++) if (freqs[i] > 0) syms.push(i);
  const nodeFreq = [];
  const nodeSym = [];
  const nodeLeft = [];
  const nodeRight = [];
  const heap = [];
  const less = (a, b) => nodeFreq[a] !== nodeFreq[b] ? nodeFreq[a] < nodeFreq[b] : a < b;
  const heapPush = (v) => {
    heap.push(v);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!less(heap[i], heap[p])) break;
      const t = heap[i];
      heap[i] = heap[p];
      heap[p] = t;
      i = p;
    }
  };
  const heapPop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1;
        const r = l + 1;
        let m = i;
        if (l < heap.length && less(heap[l], heap[m])) m = l;
        if (r < heap.length && less(heap[r], heap[m])) m = r;
        if (m === i) break;
        const t = heap[i];
        heap[i] = heap[m];
        heap[m] = t;
        i = m;
      }
    }
    return top;
  };
  for (const s of syms) {
    nodeFreq.push(freqs[s]);
    nodeSym.push(s);
    nodeLeft.push(-1);
    nodeRight.push(-1);
    heapPush(nodeFreq.length - 1);
  }
  while (heap.length > 1) {
    const a = heapPop();
    const b = heapPop();
    nodeFreq.push(nodeFreq[a] + nodeFreq[b]);
    nodeSym.push(-1);
    nodeLeft.push(a);
    nodeRight.push(b);
    heapPush(nodeFreq.length - 1);
  }
  const root = heapPop();
  // Depths by stack walk.
  const stack = [root];
  const depth = [0];
  while (stack.length > 0) {
    const node = stack.pop();
    const d = depth.pop();
    if (nodeSym[node] >= 0) {
      lengths[nodeSym[node]] = d;
    } else {
      stack.push(nodeLeft[node]);
      depth.push(d + 1);
      stack.push(nodeRight[node]);
      depth.push(d + 1);
    }
  }
  return limitLengths(lengths, freqs, maxBits);
}

/**
 * Limit code lengths to maxBits: clamp long codes to maxBits, then lengthen
 * other codes until the Kraft sum is exactly 1, then reassign lengths to
 * symbols by descending frequency. The result is a valid complete prefix
 * code with every length in 1..maxBits.
 *
 * Repair accounting is in units of 2^-maxBits (integers). Lengthening a code
 * from k to k+1 removes 2^(maxBits-k-1) units of Kraft excess; shortening a
 * code from maxBits to maxBits-1 adds one unit. A lengthening whose cost
 * exceeds the remaining excess is paired with shortenings so the net
 * reduction is exactly the excess: the Kraft sum ends at exactly 1.
 * Throws when the multiset cannot be repaired (caller falls back to fixed
 * Huffman for that block, which is always valid).
 */
function limitLengths(lengths, freqs, maxBits) {
  let maxL = 0;
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > maxL) maxL = lengths[i];
  if (maxL <= maxBits) return lengths;
  const cnt = new Int32Array(maxBits + 1);
  let over = 0;
  for (let i = 0; i < lengths.length; i++) {
    const l = lengths[i];
    if (l > 0) {
      if (l > maxBits) over++;
      else cnt[l]++;
    }
  }
  cnt[maxBits] += over;
  // Kraft excess in units of 2^-maxBits.
  let excess = -(1 << maxBits);
  for (let l = 1; l <= maxBits; l++) excess += cnt[l] * (1 << (maxBits - l));
  if (excess < 0) throw new Error('length limiting: negative excess');
  while (excess > 0) {
    let k = maxBits - 1;
    while (k >= 1 && cnt[k] === 0) k--;
    if (k < 1) throw new Error('length limiting: no code to lengthen');
    const cost = 1 << (maxBits - (k + 1));
    if (cost <= excess) {
      cnt[k]--;
      cnt[k + 1]++;
      excess -= cost;
    } else {
      // Lengthen (cost units) and shorten (cost - excess) codes at maxBits,
      // so the net reduction is exactly the remaining excess.
      const need = cost - excess;
      if (cnt[maxBits] < need) throw new Error('length limiting: cannot repair');
      cnt[k]--;
      cnt[k + 1]++;
      cnt[maxBits] -= need;
      cnt[maxBits - 1] += need;
      excess = 0;
    }
  }
  // Verify the Kraft sum is exactly 1.
  let check = -(1 << maxBits);
  for (let l = 1; l <= maxBits; l++) check += cnt[l] * (1 << (maxBits - l));
  if (check !== 0) throw new Error('length limiting: Kraft sum is not 1');
  const syms = [];
  for (let i = 0; i < lengths.length; i++) if (freqs[i] > 0) syms.push(i);
  syms.sort((a, b) => (freqs[b] - freqs[a]) || (a - b));
  const out = new Int32Array(lengths.length);
  let idx = 0;
  for (let l = 1; l <= maxBits; l++) {
    for (let c = 0; c < cnt[l]; c++) out[syms[idx++]] = l;
  }
  if (idx !== syms.length) throw new Error('length limiting: length count mismatch');
  return out;
}

/** Canonical Huffman codes from lengths; codes are bit-reversed for LSB-first writing. */
function canonicalCodes(lengths) {
  let maxLen = 0;
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > maxLen) maxLen = lengths[i];
  const blCount = new Int32Array(maxLen + 1);
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > 0) blCount[lengths[i]]++;
  const nextCode = new Int32Array(maxLen + 1);
  let code = 0;
  for (let l = 1; l <= maxLen; l++) {
    code = (code + blCount[l - 1]) << 1;
    nextCode[l] = code;
  }
  const codes = new Int32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    const l = lengths[i];
    if (l > 0) {
      let c = nextCode[l]++;
      // Reverse l bits.
      let r = 0;
      for (let k = 0; k < l; k++) {
        r = (r << 1) | (c & 1);
        c >>>= 1;
      }
      codes[i] = r;
    }
  }
  return codes;
}

// ---- Bit writer (LSB-first) ----

class BitWriter {
  constructor(capacity) {
    this.buf = new Uint8Array(capacity);
    this.pos = 0;
    this.acc = 0; // integer < 2^53
    this.nbits = 0;
  }
  ensure(extra) {
    if (this.pos + extra + 8 > this.buf.length) {
      const grown = new Uint8Array(Math.max(this.buf.length * 2, this.pos + extra + 1024));
      grown.set(this.buf.subarray(0, this.pos));
      this.buf = grown;
    }
  }
  write(bits, len) {
    this.acc += bits * (2 ** this.nbits);
    this.nbits += len;
    while (this.nbits >= 8) {
      this.ensure(1);
      this.buf[this.pos++] = this.acc % 256;
      this.acc = Math.floor(this.acc / 256);
      this.nbits -= 8;
    }
  }
  alignToByte() {
    if (this.nbits > 0) {
      this.ensure(1);
      this.buf[this.pos++] = this.acc % 256;
      this.acc = 0;
      this.nbits = 0;
    }
  }
  writeBytes(bytes) {
    this.ensure(bytes.length);
    this.buf.set(bytes, this.pos);
    this.pos += bytes.length;
  }
  finish() {
    this.alignToByte();
    return this.buf.subarray(0, this.pos);
  }
}

// ---- LZ77 match search ----

export function findMatches(data, maxChain, coverOpts, hashBytes) {
  const n = data.length;
  const matchLen = new Uint16Array(n);
  const matchDist = new Int32Array(n);
  const matchLen2 = new Uint16Array(n);
  const matchDist2 = new Int32Array(n);
  const head = new Int32Array(65536).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  // Covering: once a long, close match is found at i, positions inside it are
  // not searched (they are still inserted into the table, cheaply, so later
  // matches can start from them). The first `keep` positions after i stay
  // searchable, so lazy alternatives right after a match start survive.
  const COVER = (coverOpts && coverOpts.cover) || 0;
  const KEEP = (coverOpts && coverOpts.keep) || 0;
  const COVER_DIST = (coverOpts && coverOpts.maxDist) || 32768;
  const HB = hashBytes || 3;
  let skipFrom = -1;
  let skipUntil = -1;
  const lastStart = HB === 4 ? n - 4 : n - 3;
  // Iter7 phase 1 (speed, byte-identical): the quick-reject path is ~95%
  // of chain visits (measured i006: 221M of 233M). Hoist the i-side
  // quick-check bytes (they only change when bestLen changes) and replace
  // the per-visit distance subtraction with a cutoff comparison; the
  // distance itself is computed lazily, only when a match of length >= 3
  // is found. No search decision changes: same candidates, same order,
  // same comparisons, same recorded matches.
  for (let i = 0; i <= lastStart; i++) {
    const h = HB === 4
      ? (((((data[i] * 31 + data[i + 1]) * 31 + data[i + 2]) * 31 + data[i + 3]) & 65535))
      : ((data[i] << 10) ^ (data[i + 1] << 5) ^ data[i + 2]) & 65535;
    if (i > skipFrom && i < skipUntil) {
      // Covered: insert only.
      prev[i] = head[h];
      head[h] = i;
      continue;
    }
    let cand = head[h];
    let bestLen = 0;
    let bestDist = 0;
    let closeLen = 0;
    let closeDist = 0;
    let steps = 0;
    const maxPossible = n - i < 258 ? n - i : 258;
    const cutoff = i - 32768;
    let qb = 0;
    let qb1 = 0;
    while (cand >= 0 && steps < maxChain) {
      if (cand < cutoff) break;
      // Quick check: this candidate can only beat the current best length if
      // it matches at offset bestLen (and bestLen-1); otherwise skip the
      // full comparison. Most chain entries fail here in a couple of loads.
      if (bestLen >= 3) {
        if (data[cand + bestLen] !== qb || data[cand + bestLen - 1] !== qb1) {
          steps++;
          cand = prev[cand];
          continue;
        }
      }
      let len = 0;
      // Compare 4 bytes at a time while they match (long matches dominate
      // the cost on repetitive data); finish byte by byte.
      while (len + 4 <= maxPossible &&
        data[cand + len] === data[i + len] &&
        data[cand + len + 1] === data[i + len + 1] &&
        data[cand + len + 2] === data[i + len + 2] &&
        data[cand + len + 3] === data[i + len + 3]) len += 4;
      while (len < maxPossible && data[cand + len] === data[i + len]) len++;
      if (len >= 3) {
        const dist = i - cand;
        if (closeLen === 0) {
          closeLen = len;
          closeDist = dist;
        }
        if (len > bestLen || (len === bestLen && dist < bestDist)) {
          bestLen = len;
          bestDist = dist;
          qb = data[i + bestLen];
          qb1 = data[i + bestLen - 1];
          if (len >= maxPossible) break;
        }
      }
      steps++;
      // Good-match chain reduction: once a decent match is found, only a
      // few more candidates can beat it, so stop the walk early.
      if (bestLen >= 64 && steps >= 8) break;
      if (bestLen >= 16 && steps >= 32) break;
      if (bestLen >= 128) break;
      cand = prev[cand];
    }
    if (bestLen >= 3) {
      matchLen[i] = bestLen;
      matchDist[i] = bestDist;
      if (COVER > 0 && bestLen >= COVER && bestDist <= COVER_DIST) {
        skipFrom = i + KEEP;
        skipUntil = i + bestLen;
      }
    }
    if (closeLen >= 3 && closeDist !== bestDist) {
      matchLen2[i] = closeLen;
      matchDist2[i] = closeDist;
    }
    prev[i] = head[h];
    head[h] = i;
  }
  return { matchLen, matchDist, matchLen2, matchDist2 };
}

// ---- Cost models ----

function makeCostModel(litBits, distBits) {
  // litBits: 288 lengths (literals + length symbols, symbol 256 = end).
  // distBits: 32 lengths.
  const litCost = new Float64Array(288);
  for (let s = 0; s < 288; s++) litCost[s] = litBits[s];
  const lenCost = new Float64Array(259);
  for (let l = 3; l <= 258; l++) {
    const s = LEN_SYM[l];
    lenCost[l] = litBits[s] + LEN_EXTRA[s - 257];
  }
  const distCost = new Float64Array(32769);
  for (let d = 1; d <= 32768; d++) {
    const s = DIST_SYM[d];
    distCost[d] = distBits[s] + DIST_EXTRA[s];
  }
  return { litCost, lenCost, distCost };
}

export const FIXED_MODEL = makeCostModel(FIXED_LIT_BITS, new Int32Array(32).fill(5));

// ---- Shortest-path parse ----

// Tokens: literal byte 0..255, or match 0x4000000 | (len << 16) | dist.
// Parses data[start..end) using the match table `m`, which is indexed by
// absolute position (findMatches over the whole stream), so a segment can
// match up to 32 KiB of history before `start` — a block boundary resets
// Huffman trees, never the dictionary. Match lengths are capped so no
// match crosses `end`. Default start/end parse the whole array, exactly
// as the original single-range call did.
export function optimalParse(data, m, model, start = 0, end = data.length, scratch = null) {
  const n = end - start;
  // Iter7 phase 1 (speed, byte-identical): reuse caller-provided scratch
  // arrays instead of allocating ~3 large typed arrays per parse (a full
  // run does dozens of parses). costs is re-filled with Infinity every
  // call; fromLen/fromDist need no clearing — the backtrack only visits
  // positions whose costs were set in THIS parse, and every such position
  // had its fromLen/fromDist written when its cost was improved (the same
  // invariant the fresh-array version relied on). Hoisted locals avoid
  // repeated property loads in the hot loop. Same DP, same ties, same
  // tokens.
  let costs;
  let fromLen;
  let fromDist;
  if (scratch && scratch.costs.length >= n + 1) {
    costs = scratch.costs;
    fromLen = scratch.fromLen;
    fromDist = scratch.fromDist;
    costs.fill(Infinity, 0, n + 1);
  } else {
    costs = new Float64Array(n + 1);
    costs.fill(Infinity);
    fromLen = new Int32Array(n + 1);
    fromDist = new Int32Array(n + 1);
  }
  costs[0] = 0;
  const { litCost, lenCost, distCost } = model;
  const ml = m.matchLen;
  const md = m.matchDist;
  const ml2 = m.matchLen2;
  const md2 = m.matchDist2;
  for (let p = 0; p < n; p++) {
    const i = start + p;
    const c = costs[p];
    if (c === Infinity) continue;
    const nc0 = c + litCost[data[i]];
    if (nc0 < costs[p + 1]) {
      costs[p + 1] = nc0;
      fromLen[p + 1] = 1;
      fromDist[p + 1] = 0;
    }
    for (let k = 0; k < 2; k++) {
      const L = k === 0 ? ml[i] : ml2[i];
      if (L < 3) continue;
      const D = k === 0 ? md[i] : md2[i];
      if (k === 1 && md[i] <= 1024) continue; // longest already close
      const maxL = L < n - p ? L : n - p;
      if (maxL < 3) continue;
      const base = c + distCost[D];
      // Candidate lengths for an effective match of maxL: every length
      // where the length symbol changes, plus maxL itself.
      const cand = CAND[maxL];
      for (let t = 0; t < cand.length; t++) {
        const l = cand[t];
        const nc = base + lenCost[l];
        if (nc < costs[p + l]) {
          costs[p + l] = nc;
          fromLen[p + l] = l;
          fromDist[p + l] = D;
        }
      }
    }
  }
  const tokens = [];
  let j = n;
  while (j > 0) {
    const l = fromLen[j];
    if (l === 1) {
      tokens.push(data[start + j - 1]);
      j -= 1;
    } else {
      tokens.push(0x4000000 | (l << 16) | fromDist[j]);
      j -= l;
    }
  }
  tokens.reverse();
  return tokens;
}

function countFreqs(tokens) {
  const lit = new Int32Array(288);
  const dist = new Int32Array(32);
  for (let t = 0; t < tokens.length; t++) {
    const tok = tokens[t];
    if (tok < 0x4000000) {
      lit[tok]++;
    } else {
      const len = (tok >>> 16) & 0x3ff;
      const d = tok & 0xffff;
      lit[LEN_SYM[len]]++;
      dist[DIST_SYM[d]]++;
    }
  }
  lit[256]++; // end of block
  return { lit, dist };
}

function tokenBits(tokens, litBits, distBits) {
  let bits = 0;
  for (let t = 0; t < tokens.length; t++) {
    const tok = tokens[t];
    if (tok < 0x4000000) {
      bits += litBits[tok];
    } else {
      const len = (tok >>> 16) & 0x3ff;
      const d = tok & 0xffff;
      const ls = LEN_SYM[len];
      const ds = DIST_SYM[d];
      bits += litBits[ls] + LEN_EXTRA[ls - 257] + distBits[ds] + DIST_EXTRA[ds];
    }
  }
  bits += litBits[256]; // end of block
  return bits;
}

// ---- Dynamic header ----

/** Trimmed lit/dist sizes and the concatenated code-length sequence. */
function seqForLengths(litLengths, distLengths) {
  let hlit = 257;
  for (let i = 287; i >= 257; i--) {
    if (litLengths[i] > 0) {
      hlit = i + 1;
      break;
    }
  }
  let hdist = 1;
  for (let i = 31; i >= 1; i--) {
    if (distLengths[i] > 0) {
      hdist = i + 1;
      break;
    }
  }
  const seqLen = hlit + hdist;
  const seq = new Int32Array(seqLen);
  seq.set(litLengths.subarray(0, hlit), 0);
  seq.set(distLengths.subarray(0, hdist), hlit);
  return { hlit, hdist, seq };
}

/** Greedy longest-run RLE of the code-length sequence (round 0 baseline). */
function rleGreedy(seq) {
  const rle = []; // {sym, extra, extraBits}
  const seqLen = seq.length;
  let i = 0;
  while (i < seqLen) {
    const v = seq[i];
    let run = 1;
    while (i + run < seqLen && seq[i + run] === v) run++;
    if (v === 0) {
      let left = run;
      while (left >= 11) {
        const take = Math.min(left, 138);
        rle.push({ sym: 18, extra: take - 11, extraBits: 7 });
        left -= take;
      }
      if (left >= 3) {
        rle.push({ sym: 17, extra: left - 3, extraBits: 3 });
        left = 0;
      }
      while (left-- > 0) {
        rle.push({ sym: 0, extra: 0, extraBits: 0 });
      }
    } else {
      rle.push({ sym: v, extra: 0, extraBits: 0 });
      let left = run - 1;
      while (left >= 3) {
        const take = Math.min(left, 6);
        rle.push({ sym: 16, extra: take - 3, extraBits: 2 });
        left -= take;
      }
      while (left-- > 0) {
        rle.push({ sym: v, extra: 0, extraBits: 0 });
      }
    }
    i += run;
  }
  return rle;
}

/**
 * DP-optimal RLE of the code-length sequence under fixed per-symbol costs
 * `clCosts` (code-length-code lengths; symbols with length 0 cost 7, a
 * pessimistic floor — the result is always re-evaluated in exact bits, and
 * the greedy RLE stays a candidate, so this can never do worse than
 * greedy). Transitions: literal; 17 for 3-10 zeros; 18 for 11-138 zeros;
 * 16 for 3-6 repeats of the previous nonzero length. Deterministic:
 * strict comparisons, first minimal transition wins.
 */
function rleOptimalDP(seq, clCosts) {
  const n = seq.length;
  const INF = 1e9;
  const dp = new Float64Array(n + 1);
  for (let i = 0; i <= n; i++) dp[i] = INF;
  dp[0] = 0;
  const from = new Int32Array(n + 1);
  const symAt = new Int32Array(n + 1);
  const extraAt = new Int32Array(n + 1);
  const extraBitsAt = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    if (dp[i] === INF) continue;
    const v = seq[i];
    const cLit = dp[i] + clCosts[v];
    if (cLit < dp[i + 1]) {
      dp[i + 1] = cLit;
      from[i + 1] = i;
      symAt[i + 1] = v;
      extraAt[i + 1] = 0;
      extraBitsAt[i + 1] = 0;
    }
    if (v === 0) {
      let run = 0;
      while (i + run < n && seq[i + run] === 0) run++;
      for (let k = 3; k <= Math.min(10, run); k++) {
        const c = dp[i] + clCosts[17] + 3;
        if (c < dp[i + k]) {
          dp[i + k] = c;
          from[i + k] = i;
          symAt[i + k] = 17;
          extraAt[i + k] = k - 3;
          extraBitsAt[i + k] = 3;
        }
      }
      for (let k = 11; k <= Math.min(138, run); k++) {
        const c = dp[i] + clCosts[18] + 7;
        if (c < dp[i + k]) {
          dp[i + k] = c;
          from[i + k] = i;
          symAt[i + k] = 18;
          extraAt[i + k] = k - 11;
          extraBitsAt[i + k] = 7;
        }
      }
    } else if (i > 0 && seq[i] === seq[i - 1]) {
      let run = 0;
      while (i + run < n && seq[i + run] === v) run++;
      for (let k = 3; k <= Math.min(6, run); k++) {
        const c = dp[i] + clCosts[16] + 2;
        if (c < dp[i + k]) {
          dp[i + k] = c;
          from[i + k] = i;
          symAt[i + k] = 16;
          extraAt[i + k] = k - 3;
          extraBitsAt[i + k] = 2;
        }
      }
    }
  }
  const rle = [];
  let p = n;
  while (p > 0) {
    rle.push({ sym: symAt[p], extra: extraAt[p], extraBits: extraBitsAt[p] });
    p = from[p];
  }
  rle.reverse();
  return rle;
}

/** Exact header bits for one RLE encoding (CL tree rebuilt from the RLE). */
function headerFromRle(rle, hlit, hdist) {
  const clFreq = new Int32Array(19);
  for (const item of rle) clFreq[item.sym]++;
  const clLengths = buildLengths(clFreq, 7);
  const clCodes = canonicalCodes(clLengths);
  let hclen = 4;
  for (let k = 18; k >= 4; k--) {
    if (clLengths[CL_ORDER[k]] > 0) {
      hclen = k + 1;
      break;
    }
  }
  let headerBits = 3 + 5 + 5 + 4 + 3 * hclen;
  for (const item of rle) headerBits += clLengths[item.sym] + item.extraBits;
  return { hlit, hdist, hclen, rle, clLengths, clCodes, headerBits };
}

/** Per-symbol DP costs from CL lengths (unused symbols cost 7, pessimistic). */
function clCostsFrom(clLengths) {
  const c = new Int32Array(19);
  for (let s = 0; s < 19; s++) c[s] = clLengths[s] > 0 ? clLengths[s] : 7;
  return c;
}

/**
 * Best dynamic header for fixed lit/dist lengths: greedy RLE, then two
 * rounds of DP-optimal RLE with the CL costs rebuilt after each round.
 * Keeps the smallest EXACT headerBits seen, so never worse than greedy.
 */
function bestHeaderForLengths(litLengths, distLengths) {
  const { hlit, hdist, seq } = seqForLengths(litLengths, distLengths);
  let best = headerFromRle(rleGreedy(seq), hlit, hdist);
  let costs = clCostsFrom(best.clLengths);
  for (let round = 0; round < 2; round++) {
    const cand = headerFromRle(rleOptimalDP(seq, costs), hlit, hdist);
    if (cand.headerBits < best.headerBits) best = cand;
    costs = clCostsFrom(best.clLengths);
  }
  return best;
}

/** Payload bits of the tokens' frequencies under given lengths, ex extra bits (constant across header candidates). */
function payloadNoExtra(litFreq, distFreq, litLengths, distLengths) {
  let bits = 0;
  for (let s = 0; s < 288; s++) if (litFreq[s] > 0) bits += litFreq[s] * litLengths[s];
  for (let s = 0; s < 32; s++) if (distFreq[s] > 0) bits += distFreq[s] * distLengths[s];
  return bits;
}

function buildDynamicHeader(litLengths, distLengths, litFreq, distFreq) {
  let best = bestHeaderForLengths(litLengths, distLengths);
  let bestLit = litLengths;
  let bestDist = distLengths;
  let bestTotal = best.headerBits + (litFreq && distFreq ? payloadNoExtra(litFreq, distFreq, bestLit, bestDist) : 0);
  // Iter6 step 3 — OptimizeHuffmanForRle-style run lengthening (single
  // perturbation per header build, exactly evaluated): a "sandwiched
  // singleton" is a code length whose two neighbours in the sequence share
  // a different length; giving the singleton its neighbours' length merges
  // three runs into one and shortens the RLE. The perturbed frequency
  // (total / 2^target) only shapes the rebuilt tree — payload is always
  // costed with the ORIGINAL frequencies, and adoption requires strictly
  // fewer exact total bits (header + payload), so this can only help or
  // tie. Candidates are screened with the cheap greedy header; only the
  // winner gets the full DP header build, then a final exact comparison.
  if (litFreq && distFreq) {
    const { hlit, hdist, seq } = seqForLengths(litLengths, distLengths);
    let litTotal = 0;
    for (let s = 0; s < 288; s++) litTotal += litFreq[s];
    let distTotal = 0;
    for (let s = 0; s < 32; s++) distTotal += distFreq[s];
    const baseGreedyBits = headerFromRle(rleGreedy(seq), hlit, hdist).headerBits;
    const baseTotalGreedy = baseGreedyBits + payloadNoExtra(litFreq, distFreq, litLengths, distLengths);
    let winLit = null;
    let winDist = null;
    let winTotalGreedy = baseTotalGreedy;
    // Collect screened candidates, rank by expected gain (merging saves
    // ~8 header bits; payload moves by freq*(curLen-target)), and evaluate
    // only the top 4 — bounding the CPU per header build. Deterministic:
    // ties break by sequence position.
    const cands = [];
    const seen = new Set();
    for (let p = 1; p + 1 < seq.length; p++) {
      if (seq[p - 1] !== seq[p + 1] || seq[p - 1] === seq[p]) continue;
      const target = seq[p - 1];
      if (target === 0) continue; // a used symbol cannot take length 0
      const isLit = p < hlit;
      const sym = isLit ? p : p - hlit;
      const freqArr = isLit ? litFreq : distFreq;
      if (freqArr[sym] <= 0) continue;
      const curLen = isLit ? litLengths[sym] : distLengths[sym];
      if (curLen === 0 || curLen === target) continue;
      // Cheap screen (no Huffman rebuild): merging the runs saves at most
      // ~2 RLE symbols (~14 bits), while lengthening the singleton costs
      // freq*(target-curLen) payload bits. Shortenings always plausibly
      // win; lengthenings only when the payload cost is small. This keeps
      // the candidate count (and the CPU) bounded — unfiltered screening
      // measured +7.8 s/run for -26 B, which would break the fresh-set wall.
      if (target > curLen && freqArr[sym] * (target - curLen) > 16) continue;
      const key = (isLit ? 'L' : 'D') + sym + ':' + target;
      if (seen.has(key)) continue;
      seen.add(key);
      const expGain = 8 + freqArr[sym] * (curLen - target);
      cands.push({ isLit, sym, target, curLen, freqArr, pos: p, expGain });
    }
    cands.sort((a, b) => (b.expGain - a.expGain) || (a.pos - b.pos));
    for (const c of cands.slice(0, 4)) {
      const { isLit, sym, target, curLen, freqArr } = c;
      const total = isLit ? litTotal : distTotal;
      const nf = freqArr.slice();
      nf[sym] = Math.max(1, Math.round(total / (1 << target)));
      if (nf[sym] === freqArr[sym]) continue;
      let nl;
      let nd;
      try {
        if (isLit) {
          nl = buildLengths(nf, 15);
          nd = distLengths;
        } else {
          nl = litLengths;
          nd = buildLengths(nf, 15);
        }
      } catch (e) {
        continue;
      }
      const gotLen = isLit ? nl[sym] : nd[sym];
      if (gotLen === curLen) continue;
      const s2 = seqForLengths(nl, nd);
      const gBits = headerFromRle(rleGreedy(s2.seq), s2.hlit, s2.hdist).headerBits;
      const tot = gBits + payloadNoExtra(litFreq, distFreq, nl, nd);
      if (tot < winTotalGreedy) {
        winTotalGreedy = tot;
        winLit = nl;
        winDist = nd;
      }
    }
    if (winLit) {
      const h = bestHeaderForLengths(winLit, winDist);
      const tot = h.headerBits + payloadNoExtra(litFreq, distFreq, winLit, winDist);
      if (tot < bestTotal) {
        best = h;
        bestLit = winLit;
        bestDist = winDist;
        bestTotal = tot;
      }
    }
  }
  // litLengths/distLengths are echoed back so callers (and the decision log)
  // always use the exact lengths this header was built from. baseLitLengths
  // / baseDistLengths are the UNPERTURBED inputs: the parse cost model must
  // use those, never the perturbed lengths, or a header perturbation would
  // steer the next parse's token set and the exact per-block gain could be
  // undone by a worse parse (measured: +31 B net when perturbed lengths
  // fed the cost model, despite -265 header bits).
  return { ...best, litLengths: bestLit, distLengths: bestDist, baseLitLengths: litLengths, baseDistLengths: distLengths };
}

// ---- Block encoding ----

function encodeFixedBlock(writer, tokens, isLast) {
  writer.write(isLast ? 1 : 0, 1);
  writer.write(1, 2); // BTYPE 01
  const litCodes = canonicalCodes(FIXED_LIT_BITS);
  const distCodes = canonicalCodes(new Int32Array(32).fill(5)); // 5-bit, bit-reversed
  for (let t = 0; t < tokens.length; t++) {
    const tok = tokens[t];
    if (tok < 0x4000000) {
      writer.write(litCodes[tok], FIXED_LIT_BITS[tok]);
    } else {
      const len = (tok >>> 16) & 0x3ff;
      const d = tok & 0xffff;
      const ls = LEN_SYM[len];
      const ds = DIST_SYM[d];
      writer.write(litCodes[ls], FIXED_LIT_BITS[ls]);
      if (LEN_EXTRA[ls - 257] > 0) writer.write(len - LEN_BASE[ls - 257], LEN_EXTRA[ls - 257]);
      writer.write(distCodes[ds], 5);
      if (DIST_EXTRA[ds] > 0) writer.write(d - DIST_BASE[ds], DIST_EXTRA[ds]);
    }
  }
  writer.write(litCodes[256], FIXED_LIT_BITS[256]);
}

function encodeDynamicBlock(writer, tokens, isLast, litLengths, distLengths, header) {
  writer.write(isLast ? 1 : 0, 1);
  writer.write(2, 2); // BTYPE 10
  writer.write(header.hlit - 257, 5);
  writer.write(header.hdist - 1, 5);
  writer.write(header.hclen - 4, 4);
  for (let k = 0; k < header.hclen; k++) {
    writer.write(header.clLengths[CL_ORDER[k]], 3);
  }
  for (const item of header.rle) {
    writer.write(header.clCodes[item.sym], header.clLengths[item.sym]);
    if (item.extraBits > 0) writer.write(item.extra, item.extraBits);
  }
  const litCodes = canonicalCodes(litLengths);
  const distCodes = canonicalCodes(distLengths);
  for (let t = 0; t < tokens.length; t++) {
    const tok = tokens[t];
    if (tok < 0x4000000) {
      writer.write(litCodes[tok], litLengths[tok]);
    } else {
      const len = (tok >>> 16) & 0x3ff;
      const d = tok & 0xffff;
      const ls = LEN_SYM[len];
      const ds = DIST_SYM[d];
      writer.write(litCodes[ls], litLengths[ls]);
      if (LEN_EXTRA[ls - 257] > 0) writer.write(len - LEN_BASE[ls - 257], LEN_EXTRA[ls - 257]);
      writer.write(distCodes[ds], distLengths[ds]);
      if (DIST_EXTRA[ds] > 0) writer.write(d - DIST_BASE[ds], DIST_EXTRA[ds]);
    }
  }
  writer.write(litCodes[256], litLengths[256]);
}

function encodeStoredBlock(writer, block, isLast) {
  writer.write(isLast ? 1 : 0, 1);
  writer.write(0, 2); // BTYPE 00
  writer.alignToByte();
  const len = block.length;
  writer.ensure(len + 4);
  writer.buf[writer.pos++] = len & 0xff;
  writer.buf[writer.pos++] = (len >>> 8) & 0xff;
  writer.buf[writer.pos++] = (~len) & 0xff;
  writer.buf[writer.pos++] = ((~len) >>> 8) & 0xff;
  writer.writeBytes(block);
}

/**
 * Best encoding of data[start..end) under the match table `m` (indexed by
 * absolute position): fixed-model parse, then cost-model iterations keeping
 * the smallest exact encoding seen (best-so-far, never the last iteration),
 * with fixed / dynamic / stored compared in exact bits. Returns
 * { tokens, mode, litLen, distLen, header, bits } — no bytes are written.
 */
export function bestBlockEncoding(data, m, start, end, iterations, scratch = null) {
  const n = end - start;
  const tokens1 = optimalParse(data, m, FIXED_MODEL, start, end, scratch);
  const freqs1 = countFreqs(tokens1);
  // Dynamic Huffman for the first parse; falls back to fixed when the
  // length-limited construction cannot be repaired (rare, skewed blocks).
  let litLen1 = null;
  let distLen1 = null;
  let header1 = null;
  try {
    litLen1 = buildLengths(freqs1.lit, 15);
    distLen1 = buildLengths(freqs1.dist, 15);
    header1 = buildDynamicHeader(litLen1, distLen1, freqs1.lit, freqs1.dist);
    litLen1 = header1.litLengths;
    distLen1 = header1.distLengths;
  } catch (e) {
    litLen1 = null;
    distLen1 = null;
    header1 = null;
  }

  let bestTokens = tokens1;
  let bestMode = 'fixed';
  let bestBits = tokenBits(tokens1, FIXED_LIT_BITS, new Int32Array(32).fill(5)) + 3;
  if (header1) {
    const dynBits1 = tokenBits(tokens1, litLen1, distLen1) + header1.headerBits;
    if (dynBits1 < bestBits) {
      bestBits = dynBits1;
      bestMode = 'dynamic';
    }
  }
  let bestLitLen = litLen1;
  let bestDistLen = distLen1;
  let bestHeader = header1;

  // Cost-model iterations (zopfli-style): re-parse with the Huffman costs
  // built from the previous parse's frequencies, keeping the smallest
  // encoding seen. Each pass reuses the match table, so it costs one DP +
  // one Huffman build — no new match search. The cost model uses the
  // UNPERTURBED base lengths (header.baseLitLengths), never a perturbed
  // header's lengths — see buildDynamicHeader.
  let curLitLen = header1 ? header1.baseLitLengths : null;
  let curDistLen = header1 ? header1.baseDistLengths : null;
  for (let it = 2; it <= iterations; it++) {
    if (!curLitLen) break;
    const model = makeCostModel(curLitLen, curDistLen);
    const tokens = optimalParse(data, m, model, start, end, scratch);
    const fixedBits = tokenBits(tokens, FIXED_LIT_BITS, new Int32Array(32).fill(5)) + 3;
    if (fixedBits < bestBits) {
      bestBits = fixedBits;
      bestTokens = tokens;
      bestMode = 'fixed';
    }
    const freqs = countFreqs(tokens);
    let litLen = null;
    let distLen = null;
    let header = null;
    try {
      litLen = buildLengths(freqs.lit, 15);
      distLen = buildLengths(freqs.dist, 15);
      header = buildDynamicHeader(litLen, distLen, freqs.lit, freqs.dist);
      litLen = header.litLengths;
      distLen = header.distLengths;
    } catch (e) {
      litLen = null;
      distLen = null;
      header = null;
    }
    if (header) {
      const dynBits = tokenBits(tokens, litLen, distLen) + header.headerBits;
      if (dynBits < bestBits) {
        bestBits = dynBits;
        bestTokens = tokens;
        bestMode = 'dynamic';
        bestLitLen = litLen;
        bestDistLen = distLen;
        bestHeader = header;
      }
    }
    curLitLen = header ? header.baseLitLengths : null;
    curDistLen = header ? header.baseDistLengths : null;
  }

  // Stored fallback: (n + 5) bytes + alignment, in bits, conservatively.
  const storedBits = (n + 5) * 8 + 11;
  if (storedBits < bestBits) {
    return { tokens: bestTokens, mode: 'stored', litLen: bestLitLen, distLen: bestDistLen, header: bestHeader, bits: storedBits };
  }
  return { tokens: bestTokens, mode: bestMode, litLen: bestLitLen, distLen: bestDistLen, header: bestHeader, bits: bestBits };
}

/**
 * Best encoding of an ALREADY-PARSED token list (no re-parse): build the
 * trees from the tokens' own frequencies and compare fixed / dynamic /
 * stored in exact bits. Used to re-group the combined token store under a
 * different segmentation without paying for another parse round.
 * `byteLen` is the group's raw byte length (for the stored comparison).
 */
export function encodingForTokens(tokens, byteLen) {
  const freqs = countFreqs(tokens);
  let litLen = null;
  let distLen = null;
  let header = null;
  try {
    litLen = buildLengths(freqs.lit, 15);
    distLen = buildLengths(freqs.dist, 15);
    header = buildDynamicHeader(litLen, distLen, freqs.lit, freqs.dist);
    litLen = header.litLengths;
    distLen = header.distLengths;
  } catch (e) {
    litLen = null;
    distLen = null;
    header = null;
  }
  let bestMode = 'fixed';
  let bestBits = tokenBits(tokens, FIXED_LIT_BITS, new Int32Array(32).fill(5)) + 3;
  if (header) {
    const dynBits = tokenBits(tokens, litLen, distLen) + header.headerBits;
    if (dynBits < bestBits) {
      bestBits = dynBits;
      bestMode = 'dynamic';
    }
  }
  const storedBits = (byteLen + 5) * 8 + 11;
  if (storedBits < bestBits) {
    return { tokens, mode: 'stored', litLen, distLen, header, bits: storedBits };
  }
  return { tokens, mode: bestMode, litLen, distLen, header, bits: bestBits };
}

/**
 * Exact bits to emit `byteLen` raw bytes as stored block(s) starting at bit
 * offset `bitOffset` (bits already used in the current partial byte):
 * 3 header bits + pad to byte + 32 LEN/NLEN bits + data, per 64 KiB chunk.
 * (The shipped stored comparison uses a conservative estimate; this exact
 * form is for the decision log.)
 */
export function storedBlockBits(byteLen, bitOffset) {
  let bits = 0;
  let off = bitOffset;
  let left = byteLen;
  do {
    const chunk = Math.min(left, 65535);
    const pad = (8 - ((off + 3) % 8)) % 8;
    bits += 3 + pad + 32 + 8 * chunk;
    off = 0; // a stored block ends byte-aligned
    left -= chunk;
  } while (left > 0);
  return bits;
}

/**
 * Exact per-mode bit costs of one ALREADY-PARSED token list: dynamic (trees
 * rebuilt from the tokens' own frequencies), fixed, and stored (exact,
 * bit-offset aware). Returns all three plus the winner. Used for the
 * per-block decision log; the shipped emission path makes the same
 * comparison inside bestBlockEncoding / encodingForTokens.
 */
export function compareBlockModes(tokens, byteLen, bitOffset) {
  const freqs = countFreqs(tokens);
  let dynamicBits = Infinity;
  let headerBits = 0;
  try {
    const litLen = buildLengths(freqs.lit, 15);
    const distLen = buildLengths(freqs.dist, 15);
    const header = buildDynamicHeader(litLen, distLen, freqs.lit, freqs.dist);
    dynamicBits = tokenBits(tokens, header.litLengths, header.distLengths) + header.headerBits;
    headerBits = header.headerBits;
  } catch (e) {
    // Dynamic unavailable (length limiting unrepairable): fixed/stored only.
  }
  const fixedBits = tokenBits(tokens, FIXED_LIT_BITS, new Int32Array(32).fill(5)) + 3;
  const storedBits = storedBlockBits(byteLen, bitOffset);
  let bestMode = 'dynamic';
  let best = dynamicBits;
  if (fixedBits < best) {
    best = fixedBits;
    bestMode = 'fixed';
  }
  if (storedBits < best) {
    best = storedBits;
    bestMode = 'stored';
  }
  return { fixedBits, dynamicBits, storedBits, headerBits, bestMode, bestBits: best };
}

/** Write one already-chosen encoding into the bit writer. */
function emitEncoding(writer, enc, rawBytes, isLast) {
  if (enc.mode === 'stored') {
    encodeStoredBlock(writer, rawBytes, isLast);
  } else if (enc.mode === 'fixed') {
    encodeFixedBlock(writer, enc.tokens, isLast);
  } else {
    encodeDynamicBlock(writer, enc.tokens, isLast, enc.litLen, enc.distLen, enc.header);
  }
}

function encodeBlock(writer, block, maxChain, iterations, isLast, coverOpts, hashBytes) {
  const n = block.length;
  if (n === 0) {
    encodeFixedBlock(writer, [], isLast);
    return;
  }
  const m = findMatches(block, maxChain, coverOpts, hashBytes);
  const enc = bestBlockEncoding(block, m, 0, n, iterations);
  emitEncoding(writer, enc, block, isLast);
}

/**
 * Compress `data` (Uint8Array) into a raw DEFLATE stream.
 * opts: { maxChain = 32, iterations = 2, blockSize = 131072,
 *         cover = { cover, keep, maxDist } | null }
 */
export function deflateOptimal(data, opts = {}) {
  const maxChain = opts.maxChain || 32;
  const iterations = opts.iterations || 2;
  const blockSize = opts.blockSize || 1048576;
  const coverOpts = opts.cover || null;
  const hashBytes = opts.hashBytes || 3;
  const writer = new BitWriter(data.length * 2 + 4096);
  let pos = 0;
  if (data.length === 0) {
    encodeFixedBlock(writer, [], true);
  } else {
    while (pos < data.length) {
      const end = Math.min(data.length, pos + blockSize);
      encodeBlock(writer, data.subarray(pos, end), maxChain, iterations, end === data.length, coverOpts, hashBytes);
      pos = end;
    }
  }
  return writer.finish();
}

/** Compress `data` into a complete zlib stream (header + deflate + adler32). */
export function zlibOptimal(data, opts = {}) {
  const deflated = deflateOptimal(data, opts);
  const out = new Uint8Array(deflated.length + 6);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(deflated, 2);
  new DataView(out.buffer).setUint32(out.length - 4, adler32(data));
  return out;
}

// ---- Zopfli-style two-stage block splitting (iteration 3) ----
//
// Stage 1: one greedy-cost (fixed-Huffman) optimal parse of the whole
// stream gives a token store. Candidate split points are token boundaries
// on a coarse grid; each candidate is scored by the entropy of the symbol
// frequencies on each side plus one block-header estimate, so a split must
// repay its own tree. Regions are split largest-first under a block cap.
// Stage 2: after the chosen segments are re-parsed with iterated
// cost models, the combined token store is re-split the same way; the new
// segmentation is adopted ONLY if its exact emitted bits (trees rebuilt
// per group, fixed/dynamic/stored compared per group) are strictly fewer
// than stage 1's — otherwise stage 1 stands. A single-block grouping of
// the same tokens is also compared exactly, so splitting never pays for
// itself only on paper. Split points are NEVER chosen at fixed byte
// intervals: every boundary is a token boundary that earned its place by
// measured cost.
//
// The match table is built ONCE over the whole stream, so a segment's
// matches may reach up to 32 KiB into earlier segments — a block boundary
// resets Huffman trees, never the dictionary (the fixed-interval blocks
// of iteration 2 re-searched matches per block and lost every
// cross-boundary match).

// Estimated bits of one dynamic block header, used ONLY inside the split
// estimator to rank candidates; every adoption decision is re-checked in
// exact bits. Calibrated from the headers this encoder actually emits
// (a few hundred bits per dynamic block).
const HEADER_BITS_EST = 400;
// Minimum segment size in bytes: below this a fresh tree cannot repay
// its header. Also the smallest split the estimator will consider.
const MIN_SEGMENT_DEFAULT = 32768;

/** Cumulative expanded byte end offset after each token. */
export function tokenByteEnds(tokens) {
  const ends = new Uint32Array(tokens.length);
  let pos = 0;
  for (let t = 0; t < tokens.length; t++) {
    const tok = tokens[t];
    pos += tok < 0x4000000 ? 1 : (tok >>> 16) & 0x3ff;
    ends[t] = pos;
  }
  return ends;
}

/** Extra bits (length + distance) carried by one token. */
function tokenExtraBits(tok) {
  if (tok < 0x4000000) return 0;
  const len = (tok >>> 16) & 0x3ff;
  const d = tok & 0xffff;
  return LEN_EXTRA[LEN_SYM[len] - 257] + DIST_EXTRA[DIST_SYM[d]];
}

/**
 * Split-cost search over one token store. One pass accumulates symbol
 * frequencies and snapshots them at candidate token boundaries; any
 * range's cost is then entropy of its frequency difference plus extra
 * bits plus one header estimate — O(alphabet) per evaluation.
 * Snapshot points are the stride grid plus k=0, k=nTok, plus any
 * caller-supplied token indices (so a segmentation computed on another
 * token store can be evaluated exactly on this one).
 */
export class SplitSearch {
  constructor(tokens, ends, extraSnapKs = [], grid = 48) {
    this.tokens = tokens;
    this.ends = ends;
    this.nTok = tokens.length;
    const stride = Math.max(1, Math.floor(this.nTok / grid));
    const want = new Set([0, this.nTok]);
    for (let k = stride; k < this.nTok; k += stride) want.add(k);
    for (const k of extraSnapKs) if (k > 0 && k < this.nTok) want.add(k);
    this.snaps = [];
    this.byK = new Map();
    const lit = new Int32Array(288);
    const dist = new Int32Array(32);
    let extra = 0;
    const snap = (k) => {
      const s = {
        k,
        byteEnd: k === 0 ? 0 : ends[k - 1],
        lit: lit.slice(),
        dist: dist.slice(),
        extra,
      };
      this.snaps.push(s);
      this.byK.set(k, s);
    };
    for (let t = 0; t <= this.nTok; t++) {
      if (t > 0) {
        const tok = tokens[t - 1];
        if (tok < 0x4000000) {
          lit[tok]++;
        } else {
          const len = (tok >>> 16) & 0x3ff;
          const d = tok & 0xffff;
          lit[LEN_SYM[len]]++;
          dist[DIST_SYM[d]]++;
          extra += tokenExtraBits(tok);
        }
      }
      if (want.has(t)) snap(t);
    }
  }

  /** Estimated bits of the token range [a, b) as one block. */
  rangeCost(a, b) {
    const sa = this.byK.get(a);
    const sb = this.byK.get(b);
    let litTotal = 1; // end-of-block symbol 256, counted once
    let cost = 0;
    for (let c = 0; c < 288; c++) {
      const f = sb.lit[c] - sa.lit[c];
      if (f > 0) litTotal += f;
    }
    cost += Math.log2(litTotal); // the end-of-block symbol itself
    for (let c = 0; c < 288; c++) {
      const f = sb.lit[c] - sa.lit[c];
      if (f > 0) cost += f * Math.log2(litTotal / f);
    }
    let distTotal = 0;
    for (let c = 0; c < 32; c++) distTotal += sb.dist[c] - sa.dist[c];
    if (distTotal > 0) {
      for (let c = 0; c < 32; c++) {
        const f = sb.dist[c] - sa.dist[c];
        if (f > 0) cost += f * Math.log2(distTotal / f);
      }
    }
    cost += sb.extra - sa.extra;
    cost += HEADER_BITS_EST;
    return cost;
  }

  /** Estimated bits of a whole segmentation given as token boundaries. */
  segmentationCost(tokBounds) {
    let total = 0;
    for (let i = 0; i + 1 < tokBounds.length; i++) total += this.rangeCost(tokBounds[i], tokBounds[i + 1]);
    return total;
  }

  /** Best split of region [a, b), or null when no candidate repays. */
  bestSplit(a, b, minSegment) {
    const byteA = a === 0 ? 0 : this.ends[a - 1];
    const byteB = b === 0 ? 0 : this.ends[b - 1];
    if (byteB - byteA < 2 * minSegment) return null;
    const whole = this.rangeCost(a, b);
    let bestK = -1;
    let bestCost = Infinity;
    for (const s of this.snaps) {
      const k = s.k;
      if (k <= a || k >= b) continue;
      if (s.byteEnd - byteA < minSegment) continue;
      if (byteB - s.byteEnd < minSegment) continue;
      const c = this.rangeCost(a, k) + this.rangeCost(k, b);
      if (c < bestCost) {
        bestCost = c;
        bestK = k;
      }
    }
    if (bestK < 0) return null;
    const saving = whole - bestCost;
    if (saving <= 0) return null;
    return { k: bestK, cost: bestCost, saving };
  }

  /**
   * Largest-region-first segmentation under a block cap: repeatedly split
   * the region whose best split saves the most estimated bits, until the
   * cap is reached or no split repays its header. Returns token boundaries
   * [0, ..., nTok] (deterministic: strict comparisons, first best wins).
   */
  findBoundaries(cap, minSegment) {
    const regions = [{ a: 0, b: this.nTok }];
    const bounds = [0, this.nTok];
    while (bounds.length - 1 < cap) {
      let best = null;
      for (const r of regions) {
        const s = this.bestSplit(r.a, r.b, minSegment);
        if (s && (!best || s.saving > best.saving)) best = { region: r, ...s };
      }
      if (!best) break;
      const r = best.region;
      regions.splice(regions.indexOf(r), 1, { a: r.a, b: best.k }, { a: best.k, b: r.b });
      bounds.push(best.k);
      bounds.sort((x, y) => x - y);
    }
    return bounds;
  }

  /** Token index in this store whose cumulative end equals bytePos. */
  tokenIndexForByte(bytePos) {
    return tokenIndexForByte(this.ends, bytePos);
  }
}

/** Token index whose cumulative end equals bytePos, or -1. */
function tokenIndexForByte(ends, bytePos) {
  if (bytePos === 0) return 0;
  let lo = 0;
  let hi = ends.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (ends[mid] === bytePos) return mid + 1;
    if (ends[mid] < bytePos) lo = mid + 1;
    else hi = mid - 1;
  }
  return -1; // not a token boundary (caller must not ask for one)
}

/**
 * Exact bits of grouping `tokens` by `byteBounds` (byte offsets, token
 * aligned): per group, trees rebuilt from that group's tokens and
 * fixed/dynamic/stored compared in exact bits. Returns total bits plus the
 * per-group encodings ready to emit.
 */
function groupExactBits(tokens, ends, byteBounds) {
  const groups = [];
  let total = 0;
  let t = 0;
  for (let g = 0; g + 1 < byteBounds.length; g++) {
    const start = byteBounds[g];
    const end = byteBounds[g + 1];
    const gtokens = [];
    while (t < tokens.length && ends[t] <= end) {
      gtokens.push(tokens[t]);
      t++;
    }
    const enc = encodingForTokens(gtokens, end - start);
    total += enc.bits;
    groups.push({ enc, start, end });
  }
  return { total, groups };
}

/**
 * Compress `data` with Zopfli-style two-stage block splitting.
 * opts: { maxChain = 32, iterations = 2, splitCap = 4,
 *         minSegment = 32768, cover, hashBytes }
 * Returns { bytes, trace } where trace records the split decision.
 */
export function deflateOptimalSplit(data, opts = {}) {
  const maxChain = opts.maxChain || 32;
  const iterations = opts.iterations || 2;
  const splitCap = opts.splitCap === undefined ? 4 : opts.splitCap;
  const minSegment = opts.minSegment || MIN_SEGMENT_DEFAULT;
  const coverOpts = opts.cover || null;
  const hashBytes = opts.hashBytes || 3;
  // Iter5 experiment knobs (defaults preserve shipped behaviour exactly):
  // grid = SplitSearch snapshot density (48, or undefined = auto-select by
  // estimator, see below); stage2ExtraCap = extra blocks stage 2 may use
  // beyond stage 1's block count (default 0); dualSeed = also offer the
  // second-seed parse's boundaries as stage-2 candidates (see below).
  const gridOpt = opts.grid;
  const stage2ExtraCap = opts.stage2ExtraCap || 0;
  const dualSeed = !!opts.dualSeed;
  const trace = {
    streamBytes: data.length,
    splitCap,
    minSegment,
    blocks: 1,
    b1Bytes: [0, data.length],
    b1Bits: 0,
    tokens1: 0,
    tokensFinal: 0,
    estB1: 0,
    estB2: 0,
    exactB2: null,
    exactSingle: 0,
    accepted: 'single',
    stageTwoAccepted: false,
  };
  if (data.length === 0) {
    trace.blockDecisions = [];
    trace.headerBitsTotal = 0;
    return { bytes: deflateOptimal(data, opts), trace };
  }
  // One match table for the whole stream: history crosses block bounds.
  const m = findMatches(data, maxChain, coverOpts, hashBytes);
  // Iter7 phase 1: one scratch set per stream, reused by every optimal
  // parse (seed, dual-seed, and all per-segment iteration parses) instead
  // of allocating fresh arrays per parse. Sized for the whole stream, so
  // every segment parse fits.
  const scratch = {
    costs: new Float64Array(data.length + 1),
    fromLen: new Int32Array(data.length + 1),
    fromDist: new Int32Array(data.length + 1),
  };
  // Stage 1 seed: fixed-model optimal parse of the whole stream.
  const tokens1 = optimalParse(data, m, FIXED_MODEL, 0, data.length, scratch);
  trace.tokens1 = tokens1.length;
  const ends1 = tokenByteEnds(tokens1);
  // Grid auto-selection (iteration 4): compare the stage-1 segmentations
  // at grid 48 vs 96 on the seed parse and adopt grid 96 only when the
  // estimator predicts a saving over 512 bits (~64 B) — the estimator's
  // measured noise. On the practice set this picks 96 for i003 (-2,482
  // bits est, -341 B actual) and i006 (-923 est, -104 B actual) and keeps
  // 48 for i002 (+60 est, +26 B actual) and i007 (-150 est, +108 B
  // actual). An explicit opts.grid overrides the auto-selection. The two
  // searches cost one extra seed-parse SplitSearch — milliseconds.
  let grid = gridOpt;
  let search1;
  let b1Tok;
  if (grid === undefined) {
    const s48 = new SplitSearch(tokens1, ends1, [], 48);
    const b48 = s48.findBoundaries(splitCap, minSegment);
    const est48 = s48.segmentationCost(b48);
    const s96 = new SplitSearch(tokens1, ends1, [], 96);
    const b96 = s96.findBoundaries(splitCap, minSegment);
    const est96 = s96.segmentationCost(b96);
    trace.estGrid48 = Math.round(est48);
    trace.estGrid96 = Math.round(est96);
    grid = est96 < est48 - 512 ? 96 : 48;
    search1 = grid === 96 ? s96 : s48;
    b1Tok = grid === 96 ? b96 : b48;
  } else {
    search1 = new SplitSearch(tokens1, ends1, [], grid);
    b1Tok = search1.findBoundaries(splitCap, minSegment);
  }
  trace.grid = grid;
  const b1Bytes = b1Tok.map((k) => (k === 0 ? 0 : k === tokens1.length ? data.length : ends1[k - 1]));
  trace.b1Bytes = b1Bytes;
  // Iteration 5 dual-seed (cheap form): re-parse with a dynamic cost model
  // built from the seed parse's own frequencies, and take THAT parse's
  // split boundaries as extra stage-2 candidates. The second seed's
  // boundaries are only ever ADOPTED through the exact-bits comparison
  // below, so this can only help or tie in exact bits — never hurt. It
  // costs one extra optimal parse + one split search per stream (no second
  // stage-1 encode: the re-parse washes the seed out, only boundaries
  // survive). Measured on the practice set the two seeds' boundaries differ
  // on every large stream, so the candidates are real, not duplicates.
  let seed2Bytes = null;
  if (dualSeed) {
    try {
      const f2 = countFreqs(tokens1);
      const model2 = makeCostModel(buildLengths(f2.lit, 15), buildLengths(f2.dist, 15));
      const tokens2 = optimalParse(data, m, model2, 0, data.length, scratch);
      const ends2s = tokenByteEnds(tokens2);
      const s2seed = new SplitSearch(tokens2, ends2s, [], grid);
      const b2TokSeed = s2seed.findBoundaries(splitCap, minSegment);
      seed2Bytes = b2TokSeed.map((k) => (k === 0 ? 0 : k === tokens2.length ? data.length : ends2s[k - 1]));
    } catch (e) {
      seed2Bytes = null;
    }
  }
  // Stage-1 encode: iterated optimal parse per segment, best-so-far kept.
  const segEncs = [];
  const combined = [];
  let bitsB1 = 0;
  for (let s = 0; s + 1 < b1Bytes.length; s++) {
    const enc = bestBlockEncoding(data, m, b1Bytes[s], b1Bytes[s + 1], iterations, scratch);
    segEncs.push({ enc, start: b1Bytes[s], end: b1Bytes[s + 1] });
    bitsB1 += enc.bits;
    for (const tok of enc.tokens) combined.push(tok);
  }
  trace.b1Bits = bitsB1;
  trace.tokensFinal = combined.length;
  // Stage 2: re-split the combined optimal token store.
  const ends2 = tokenByteEnds(combined);
  const b1Tok2 = b1Bytes.map((b) => tokenIndexForByte(ends2, b));
  // Stage-1 byte boundaries are snapshot points in the stage-2 search,
  // so stage 1's segmentation can be costed exactly on this token store.
  // The dual-seed boundaries join them as candidates (same treatment).
  const extraSnaps = [...b1Tok2];
  if (seed2Bytes) {
    for (const b of seed2Bytes) {
      const k = tokenIndexForByte(ends2, b);
      if (k > 0 && k < combined.length) extraSnaps.push(k);
    }
  }
  const search2 = new SplitSearch(combined, ends2, extraSnaps, grid);
  const b2Tok = search2.findBoundaries(segEncs.length + stage2ExtraCap, minSegment);
  const estB1 = search2.segmentationCost(b1Tok2);
  const estB2 = search2.segmentationCost(b2Tok);
  trace.estB1 = Math.round(estB1);
  trace.estB2 = Math.round(estB2);
  const b2Bytes = b2Tok.map((k) => (k === 0 ? 0 : k === combined.length ? data.length : ends2[k - 1]));
  const exactSingle = groupExactBits(combined, ends2, [0, data.length]);
  trace.exactSingle = Math.round(exactSingle.total);
  const options = [{ label: 'B1', bits: bitsB1, groups: segEncs }];
  // Iteration 5: stage-2 acceptance on EXACT bytes, always. The old code
  // only computed exactB2 when the estimator preferred B2 (estB2 < estB1),
  // but the estimator is off by thousands of bits (e.g. i002: estB2
  // 403,915 vs exactB2 408,749 in the iter4 profile), so a truly-better B2
  // could be rejected on a noisy number. Computing exactB2 costs one
  // groupExactBits call (milliseconds); adoption still requires strictly
  // fewer exact bits, so this can only help or tie.
  const exactB2 = groupExactBits(combined, ends2, b2Bytes);
  trace.exactB2 = Math.round(exactB2.total);
  options.push({ label: 'B2', bits: exactB2.total, groups: exactB2.groups });
  options.push({ label: 'single', bits: exactSingle.total, groups: exactSingle.groups });
  let chosen = options[0];
  for (let i = 1; i < options.length; i++) {
    if (options[i].bits < chosen.bits) chosen = options[i];
  }
  trace.accepted = chosen.label;
  trace.stageTwoAccepted = chosen.label === 'B2';
  trace.blocks = chosen.groups.length;
  trace.modes = chosen.groups.map((g) => g.enc.mode);
  // Iter6: per-block tree-header decision log — exact bits under each of
  // dynamic / fixed / stored for the FINAL emitted grouping, with the
  // winner and the shipped mode. Stored is exact (bit-offset aware);
  // dynamic/fixed are offset-independent.
  trace.blockDecisions = [];
  let bitOff = 0;
  for (let g = 0; g < chosen.groups.length; g++) {
    const grp = chosen.groups[g];
    const cmp = compareBlockModes(grp.enc.tokens, grp.end - grp.start, bitOff);
    trace.blockDecisions.push({
      g,
      start: grp.start,
      end: grp.end,
      bytes: grp.end - grp.start,
      mode: grp.enc.mode,
      fixedBits: cmp.fixedBits,
      dynamicBits: cmp.dynamicBits,
      storedBits: cmp.storedBits,
      headerBits: cmp.headerBits,
      winner: cmp.bestMode,
      modeMatch: cmp.bestMode === grp.enc.mode,
    });
    bitOff += grp.enc.mode === 'stored' ? cmp.storedBits : grp.enc.bits;
  }
  trace.headerBitsTotal = trace.blockDecisions.reduce((s, d) => s + d.headerBits, 0);
  // Emit the chosen grouping.
  const writer = new BitWriter(data.length * 2 + 4096);
  for (let g = 0; g < chosen.groups.length; g++) {
    const grp = chosen.groups[g];
    emitEncoding(writer, grp.enc, data.subarray(grp.start, grp.end), g === chosen.groups.length - 1);
  }
  return { bytes: writer.finish(), trace };
}

/** zlib wrapper for the split path; returns { zlib, trace }. */
export function zlibOptimalSplit(data, opts = {}) {
  const { bytes: deflated, trace } = deflateOptimalSplit(data, opts);
  const out = new Uint8Array(deflated.length + 6);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(deflated, 2);
  new DataView(out.buffer).setUint32(out.length - 4, adler32(data));
  return { zlib: out, trace };
}

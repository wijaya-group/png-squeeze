// png.mjs — minimal PNG writer for the checker-accepted subset:
// signature, IHDR, PLTE (type 3 only), tRNS, IDAT (one zlib stream), IEND.
// Bit depth 8, not interlaced. Written fresh for this entry.

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c;
  }
  return t;
})();

export function crc32(bytes, start = 0, end = bytes.length) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

const ADLER_MOD = 65521;
export function adler32(bytes) {
  let a = 1;
  let b = 0;
  let i = 0;
  while (i < bytes.length) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= ADLER_MOD;
    b %= ADLER_MOD;
  }
  return ((b << 16) | a) >>> 0;
}

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

function ascii(s) {
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

/**
 * Assemble a PNG from chunks [[type, data], ...].
 * Caller supplies chunks in order: IHDR, [PLTE], [tRNS], IDAT, IEND.
 */
export function pngOf(chunks) {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

export function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8; // bit depth
  d[9] = colourType;
  d[10] = 0; // compression
  d[11] = 0; // filter
  d[12] = 0; // interlace: none
  return d;
}

/**
 * Build a complete PNG file.
 * opts: { width, height, colourType, palette (Uint8Array RGB triples) | null,
 *         trns (Uint8Array) | null, idat (Uint8Array: the whole zlib stream) }
 * The zlib stream is split into IDAT chunks of at most 65536 bytes.
 */
export function buildPng(opts) {
  const { width, height, colourType, palette, trns, idat } = opts;
  const chunks = [['IHDR', ihdrOf(width, height, colourType)]];
  if (palette) chunks.push(['PLTE', palette]);
  if (trns) chunks.push(['tRNS', trns]);
  const CHUNK = 65536;
  for (let off = 0; off < idat.length; off += CHUNK) {
    chunks.push(['IDAT', idat.subarray(off, Math.min(idat.length, off + CHUNK))]);
  }
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

/** Wrap a raw DEFLATE stream (with BFINAL set on its last block) in a zlib envelope. */
export function zlibWrapWithAdler(deflateBytes, adler) {
  const out = new Uint8Array(deflateBytes.length + 6);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(deflateBytes, 2);
  new DataView(out.buffer).setUint32(out.length - 4, adler);
  return out;
}

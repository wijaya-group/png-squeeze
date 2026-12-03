// decode.mjs — decode a PNG file (any accepted colour type, bit depth 8,
// not interlaced) into RGBA bytes. Written fresh for this entry.
// Uses Node's zlib only to inflate the IDAT stream, and un-filters rows itself.

import { inflateSync } from 'node:zlib';

const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

/**
 * Decode PNG bytes to { width, height, rgba } (Uint8Array, 4 bytes per pixel).
 * Throws on anything it cannot read.
 */
export function decodePng(buf) {
  const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  if (bytes.length < 8) throw new Error('png too short');
  const sig = [137, 80, 78, 71, 13, 10, 26, 10];
  for (let i = 0; i < 8; i++) if (bytes[i] !== sig[i]) throw new Error('bad png signature');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colourType = 0;
  let interlace = 0;
  let palette = null; // Uint8Array RGB triples
  let trns = null; // Uint8Array
  const idatParts = [];
  while (at + 8 <= bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const dataStart = at + 8;
    const dataEnd = dataStart + len;
    if (dataEnd + 4 > bytes.length) throw new Error('chunk overruns file: ' + type);
    const data = bytes.subarray(dataStart, dataEnd);
    if (type === 'IHDR') {
      width = view.getUint32(dataStart);
      height = view.getUint32(dataStart + 4);
      bitDepth = data[8];
      colourType = data[9];
      interlace = data[12];
    } else if (type === 'PLTE') {
      palette = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idatParts.push(data);
    } else if (type === 'IEND') {
      break;
    }
    at = dataEnd + 4;
  }
  if (bitDepth !== 8) throw new Error('unsupported bit depth ' + bitDepth);
  if (interlace !== 0) throw new Error('interlaced png unsupported');
  const channels = CHANNELS[colourType];
  if (channels === undefined) throw new Error('unsupported colour type ' + colourType);
  if (colourType === 3 && !palette) throw new Error('palette png without PLTE');

  let idat;
  if (idatParts.length === 1) {
    idat = idatParts[0];
  } else {
    let total = 0;
    for (const p of idatParts) total += p.length;
    idat = new Uint8Array(total);
    let off = 0;
    for (const p of idatParts) {
      idat.set(p, off);
      off += p.length;
    }
  }
  const raw = inflateSync(idat);
  const rowBytes = width * channels;
  if (raw.length !== height * (rowBytes + 1)) {
    throw new Error('inflated size mismatch: got ' + raw.length + ', want ' + height * (rowBytes + 1));
  }

  // Un-filter into a samples plane (width*channels bytes per row).
  const samples = new Uint8Array(height * rowBytes);
  const bpp = channels; // filter byte distance in bytes (bit depth 8)
  for (let y = 0; y < height; y++) {
    const f = raw[y * (rowBytes + 1)];
    const src = y * (rowBytes + 1) + 1;
    const dst = y * rowBytes;
    const prev = y > 0 ? (y - 1) * rowBytes : -1;
    for (let x = 0; x < rowBytes; x++) {
      const v = raw[src + x];
      let recon;
      if (f === 0) {
        recon = v;
      } else if (f === 1) {
        const left = x >= bpp ? samples[dst + x - bpp] : 0;
        recon = (v + left) & 0xff;
      } else if (f === 2) {
        const up = prev >= 0 ? samples[prev + x] : 0;
        recon = (v + up) & 0xff;
      } else if (f === 3) {
        const left = x >= bpp ? samples[dst + x - bpp] : 0;
        const up = prev >= 0 ? samples[prev + x] : 0;
        recon = (v + ((left + up) >> 1)) & 0xff;
      } else if (f === 4) {
        const left = x >= bpp ? samples[dst + x - bpp] : 0;
        const up = prev >= 0 ? samples[prev + x] : 0;
        const upLeft = x >= bpp && prev >= 0 ? samples[prev + x - bpp] : 0;
        recon = (v + paeth(left, up, upLeft)) & 0xff;
      } else {
        throw new Error('unknown filter ' + f);
      }
      samples[dst + x] = recon;
    }
  }

  // Expand samples to RGBA.
  const rgba = new Uint8Array(width * height * 4);
  if (colourType === 6) {
    rgba.set(samples);
  } else if (colourType === 2) {
    for (let i = 0, j = 0; i < samples.length; i += 3, j += 4) {
      rgba[j] = samples[i];
      rgba[j + 1] = samples[i + 1];
      rgba[j + 2] = samples[i + 2];
      rgba[j + 3] = 255;
    }
  } else if (colourType === 0) {
    for (let i = 0, j = 0; i < samples.length; i++, j += 4) {
      rgba[j] = samples[i];
      rgba[j + 1] = samples[i];
      rgba[j + 2] = samples[i];
      rgba[j + 3] = 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, j = 0; i < samples.length; i += 2, j += 4) {
      rgba[j] = samples[i];
      rgba[j + 1] = samples[i];
      rgba[j + 2] = samples[i];
      rgba[j + 3] = samples[i + 1];
    }
  } else if (colourType === 3) {
    for (let i = 0, j = 0; i < samples.length; i++, j += 4) {
      const idx = samples[i] * 3;
      rgba[j] = palette[idx];
      rgba[j + 1] = palette[idx + 1];
      rgba[j + 2] = palette[idx + 2];
      rgba[j + 3] = trns && idx / 3 < trns.length ? trns[idx / 3] : 255;
    }
  }
  return { width, height, rgba };
}

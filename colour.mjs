// colour.mjs — analyse an RGBA image and build candidate lossless
// representations (palette / grey / grey+alpha / RGB / RGBA planes).
// Written fresh for this entry. Transparent pixels keep their RGB exactly:
// every conversion below copies the source samples verbatim.

/**
 * Analyse rgba (width x height x 4).
 * Returns { distinct, isGrey, isOpaque, counts: Map<key,count> } where a colour
 * key is (r<<24)|(g<<16)|(b<<8)|a as an unsigned 32-bit number.
 */
export function analyse(rgba) {
  const counts = new Map();
  let isGrey = true;
  let isOpaque = true;
  const n = rgba.length;
  for (let i = 0; i < n; i += 4) {
    const r = rgba[i];
    const g = rgba[i + 1];
    const b = rgba[i + 2];
    const a = rgba[i + 3];
    if (r !== g || g !== b) isGrey = false;
    if (a !== 255) isOpaque = false;
    const key = ((r << 24) | (g << 16) | (b << 8) | a) >>> 0;
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  return { distinct: counts.size, isGrey, isOpaque, counts };
}

/**
 * A candidate representation: a byte plane of height rows of width*bpp bytes,
 * plus the PNG colour type and (for palette) the PLTE/tRNS payloads.
 * { bpp, colourType, plane, palette, trns, label }
 */
export function candidates(rgba, width, height, info) {
  const out = [];
  const pixels = width * height;

  if (info.distinct <= 256) {
    // Palette, most frequent colours first. Index 0 goes to the commonest
    // colour on purpose: the filter byte is also 0, so runs of that colour
    // extend across row boundaries for free in the match search.
    const entries = [...info.counts.entries()].sort((a, b) => (b[1] - a[1]) || (a[0] - b[0]));
    const palette = new Uint8Array(entries.length * 3);
    const trnsFull = new Uint8Array(entries.length);
    const indexOf = new Map();
    let anyAlpha = false;
    for (let i = 0; i < entries.length; i++) {
      const key = entries[i][0];
      palette[i * 3] = (key >>> 24) & 0xff;
      palette[i * 3 + 1] = (key >>> 16) & 0xff;
      palette[i * 3 + 2] = (key >>> 8) & 0xff;
      const a = key & 0xff;
      trnsFull[i] = a;
      if (a !== 255) anyAlpha = true;
      indexOf.set(key, i);
    }
    const plane = new Uint8Array(pixels);
    for (let p = 0, i = 0; p < pixels; p++, i += 4) {
      const key = ((rgba[i] << 24) | (rgba[i + 1] << 16) | (rgba[i + 2] << 8) | rgba[i + 3]) >>> 0;
      plane[p] = indexOf.get(key);
    }
    // tRNS may be shorter than the palette: trailing opaque entries are implied.
    let trns = null;
    if (anyAlpha) {
      let last = entries.length - 1;
      while (last > 0 && trnsFull[last] === 255) last--;
      trns = trnsFull.subarray(0, last + 1);
    }
    out.push({ bpp: 1, colourType: 3, plane, palette, trns, label: 'palette' });
  }

  if (info.isGrey) {
    if (info.isOpaque) {
      const plane = new Uint8Array(pixels);
      for (let p = 0, i = 0; p < pixels; p++, i += 4) plane[p] = rgba[i];
      out.push({ bpp: 1, colourType: 0, plane, palette: null, trns: null, label: 'grey' });
    } else {
      const plane = new Uint8Array(pixels * 2);
      for (let p = 0, i = 0, j = 0; p < pixels; p++, i += 4, j += 2) {
        plane[j] = rgba[i];
        plane[j + 1] = rgba[i + 3];
      }
      out.push({ bpp: 2, colourType: 4, plane, palette: null, trns: null, label: 'grey+alpha' });
    }
  }

  if (info.isOpaque) {
    const plane = new Uint8Array(pixels * 3);
    for (let p = 0, i = 0, j = 0; p < pixels; p++, i += 4, j += 3) {
      plane[j] = rgba[i];
      plane[j + 1] = rgba[i + 1];
      plane[j + 2] = rgba[i + 2];
    }
    out.push({ bpp: 3, colourType: 2, plane, palette: null, trns: null, label: 'rgb' });
  }

  // RGBA always works.
  out.push({ bpp: 4, colourType: 6, plane: rgba, palette: null, trns: null, label: 'rgba' });
  return out;
}

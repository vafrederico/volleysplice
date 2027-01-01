import type { Detection, Grid } from "./grid";

// Keep every other pixel of the 16 x 32 BGR crop only for weak detections.
// A histogram alone cannot distinguish a stationary object from a similar shirt.
export function sampleBackground(crop: Uint8Array) {
  const out = new Uint8Array(8 * 16 * 3);
  let nonzero = 0, k = 0;
  for (let y = 0; y < 32; y += 2)
    for (let x = 0; x < 16; x += 2)
      for (let c = 0; c < 3; c++) {
        const v = crop[(y * 16 + x) * 3 + c];
        out[k++] = v;
        nonzero |= v;
      }
  return nonzero ? out : undefined;
}

function matches(a: Detection, b: Detection, tolerance: number, limit: number) {
  const left = a.background, right = b.background;
  if (!left || !right) return false;
  const size = tolerance * Math.min(a.box[3] - a.box[1], b.box[3] - b.box[1]);
  for (let c = 0; c < 4; c++) if (Math.abs(a.box[c] - b.box[c]) >= size) return false;
  let diff = 0;
  for (let c = 0; c < left.length; c++) diff += Math.abs(left[c] - right[c]);
  return diff < limit * left.length;
}

function suspect(b: Float32Array) {
  return b[4] < 0.4 || b[0] <= 2 || b[2] >= 958;
}

export function filterBackground(
  g: Grid, width: number, valid: Uint8Array, common: Float32Array,
  examples: { k: number }[],
) {
  const fixed = new Uint8Array(valid.length), filtered = new Uint8Array(g.n);
  const frames = g.detections;
  for (const [lo, hi] of g.segments)
    for (let t = lo; t < hi; t++)
      frames[t].forEach((d, j) => {
        const k = t * width + j, a = d.box;
        if (!valid[k] || !suspect(a)) return;
        // Seconds of near-stationary motion warrant a penalty, never a veto.
        const height = a[3] - a[1];
        let votes = 0;
        for (let u = t - 60; u <= t + 60; u += 10) {
          if (u === t || u < lo || u >= hi) continue;
          const hit = frames[u].some(({ box: b }, slot) => {
            if (!valid[u * width + slot] || !suspect(b) || Math.abs(b[3] - b[1] - height) >= 0.15 * height) return false;
            const dx = a[0] + a[2] - b[0] - b[2], dy = a[1] + a[3] - b[1] - b[3];
            return dx * dx + dy * dy < (0.16 * height) ** 2;
          });
          if (hit && ++votes >= 6) {
            common[k] += 0.18;
            break;
          }
        }
        if (!d.background) return;
        // Equipment may be visible for only a second between occlusions.
        // Probe every second, but require ten seconds between votes so a
        // single stationary spell can't supply all the evidence.
        votes = 0;
        for (const direction of [-1, 1])
          for (let lag = 300; lag <= 3300; lag += 10) {
            const u = t + direction * lag;
            if (u < lo || u >= hi) break;
            if (!frames[u].some((b, slot) => valid[u * width + slot] && matches(d, b, 0.08, 12))) continue;
            if (++votes >= 4) {
              fixed[k] = 1;
              return;
            }
            lag += 90;
          }
      });

  // Only the original matches may extend two ticks into a partial occlusion.
  const remove = fixed.slice();
  for (const [lo, hi] of g.segments)
    for (let t = lo; t < hi; t++)
      for (let j = 0; j < frames[t].length; j++) {
        if (!fixed[t * width + j]) continue;
        for (let u = Math.max(lo, t - 2); u <= Math.min(hi - 1, t + 2); u++)
          if (u !== t) frames[u].forEach((other, slot) => {
            const k = u * width + slot;
            if (valid[k] && matches(frames[t][j], other, 0.05, 32)) remove[k] = 1;
          });
      }
  for (const { k } of examples) remove[k] = 0;
  for (let k = 0; k < remove.length; k++)
    if (remove[k]) {
      valid[k] = 0;
      filtered[Math.floor(k / width)] = 1;
    }
  return filtered;
}

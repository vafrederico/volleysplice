import FFT from "fft.js";
import { F, range, sum } from "./grid";
const hann = Float32Array.from(range(400), (i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / 399));
const scale = F(2 / (512 * F(sum(hann.map((v) => v * v)))));
const db = (x: number) => F(10 * F(Math.log10(Math.max(1e-10, x))));
const edges = [0, 4, 8, 16, 32, 64, 128, 257];
// 25 ms Hann spectra, a 15 ms delay for flux, twenty 5 ms hops per tick.
export function contactAudio(samples: Float32Array, n: number, progress?: (fraction: number) => void) {
  const out = new Float32Array(n * 36),
    fft = new FFT(512),
    input = new Float32Array(512),
    z = fft.createComplexArray();
  const history = range(3).map(() => new Float32Array(264));
  const means = new Float32Array(7),
    maxima = new Float32Array(7);
  let total = 0,
    peak = 0,
    fluxSum = 0,
    maxFlux = 0;
  for (let k = -3; k < n * 20; k++) {
    const t = Math.floor(k / 20),
      idx = t * 36,
      j = k - t * 20;
    if (!j) {
      total = peak = maxFlux = fluxSum = 0;
      means.fill(0);
      maxima.fill(0);
    }
    const start = (k - 10) * 80 - 200;
    for (let i = 0; i < 400; i++) input[i] = (samples[start + i] ?? 0) * hann[i];
    fft.realTransform(z, input);
    const prev = history[(k + 3) % 3];
    let flux = 0,
      power = 0,
      centroid = 0;
    for (let b = 0; b < 7; b++) {
      let energy = 0;
      for (let i = edges[b]; i < edges[b + 1]; i++) {
        const mag = F(Math.sqrt(F(z[2 * i]) ** 2 + F(z[2 * i + 1]) ** 2)),
          v = F(F(mag * mag) * scale) * (i === 0 || i === 256 ? 0.5 : 1);
        energy += v;
        centroid += (v * i) / 32;
        const compressed = F(Math.log1p(1000 * Math.sqrt(v)));
        flux += Math.max(0, compressed - prev[i]);
        prev[i] = compressed;
      }
      power += energy;
      means[b] += F(energy);
      maxima[b] = Math.max(maxima[b], energy);
      const level = db(energy);
      if (k >= 0) out[idx + 21 + b] = Math.max(out[idx + 21 + b], level - prev[257 + b]);
      prev[257 + b] = level;
    }
    if (k < 0) continue;
    total += power;
    peak = Math.max(peak, power);
    flux /= 257;
    fluxSum += flux;
    if (flux > maxFlux) {
      maxFlux = flux;
      out[idx + 34] = centroid / Math.max(1e-10, power);
      out[idx + 35] = (j - 10) / 200;
    }
    if (j === 19) {
      progress?.((t + 1) / n);
      for (let b = 0; b < 7; b++) {
        out[idx + b] = db(means[b] / 20);
        out[idx + b + 7] = db(maxima[b]);
      }
      out.set([db(total / 20), db(peak), db(peak) - db(total / 20), maxFlux, fluxSum / 20], idx + 28);
    }
  }
  const window = new Float32Array(21);
  for (let t = 0; t < n; t++)
    for (let b = 0; b < 8; b++) {
      for (let j = 0; j < 21; j++) {
        const i = Math.abs(t + j - 10) % Math.max(1, 2 * n - 2);
        window[j] = out[(i < n ? i : 2 * n - 2 - i) * 36 + (b === 7 ? 31 : b)];
      }
      out[t * 36 + (b === 7 ? 33 : b + 14)] = out[t * 36 + (b === 7 ? 31 : b + 7)] - window.sort()[10];
    }
  return out;
}

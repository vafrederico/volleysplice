// Browser port of contact_pose._decode_view and _merge. Float32 intermediate
// rounding matters for bounding boxes, crop edges and the temporal features.
const { fround: f, min, max } = Math;
export const half = Float32Array.from({ length: 65536 }, (_, bits) => {
  const e = (bits >> 10) & 31, m = bits & 1023;
  const abs = e === 31 ? (m ? NaN : Infinity) : e ? (1024 + m) * 2**(e-25) : m * 2**-24;
  return bits & 32768 ? -abs : abs;
});

type Rank = (scores: Float32Array) => Uint32Array;
export function overlap(a: Float32Array, b: Float32Array) {
  const w = max(0, f(min(a[2],b[2]) - max(a[0],b[0])));
  const h = max(0, f(min(a[3],b[3]) - max(a[1],b[1])));
  const area = (r: Float32Array) => f(f(r[2]-r[0])*f(r[3]-r[1]));
  const intersection = f(w*h);
  return f(intersection / f(f(area(a) + area(b)) - intersection));
}

export function poseCandidates(data: Uint32Array, n: number, threshold: number, limit: number, rank: Rank) {
  const scores = new Uint16Array(data.buffer, data.byteOffset+4, n);
  const offsets = new Map<number, number>();
  const ids: number[] = [];
  const seen = new Set<number>();
  for (let i = 0; i < data[0]; i++) {
    const index = 1 + n/2 + i*29;
    const id = data[index];
    if (half[scores[id]] < threshold) continue;
    offsets.set(id,index+1);
    ids.push(id);
    seen.add(scores[id]);
  }
  // Equal FP16 scores are common. Only the release's tie breaker requires
  // ranking the full score plane. Never use atomic append order as a tie break.
  const order = seen.size === ids.length ? ids.sort((a,b) => scores[b]-scores[a])
    : rank(Float32Array.from(scores, x => half[x]));
  const candidates: Uint16Array[] = [];
  for (const id of order.slice(0,limit)) {
    const offset = offsets.get(id);
    if (offset !== undefined) candidates.push(new Uint16Array(data.buffer,data.byteOffset+offset*4,56));
  }
  return candidates;
}

function view(data: Uint32Array, centered: boolean, rank: Rank) {
  const scaleX = (x: number) => centered ? f(f(f(x*576)/960)+192) : f(f(x*960)/1280);
  const scaleY = (y: number) => centered ? f(f(f(f(y-14)*252)/420)+170) : f(f(f(y*360)/480)+180);
  const kept: Float32Array[] = [];
  const result: Float32Array[] = [];
  for (const raw of poseCandidates(data, centered ? 8820 : 12600, centered ? .02 : .05, 180, rank)) {
    const x = f(half[raw[0]] - half[raw[2]]*.5), y = f(half[raw[1]] - half[raw[3]]*.5);
    const l = max(0,scaleX(x)), t = max(0,scaleY(y));
    const r = min(960,scaleX(f(x+half[raw[2]]))), b = min(540,scaleY(f(y+half[raw[3]])));
    const height = f(b-t);
    if (height <= 20 || f(r-l) <= 5) continue;
    const row = new Float32Array(56);
    row.set([l,t,r,b,half[raw[4]]]);
    if (kept.some(other => overlap(row,other) > f(.54))) continue;
    kept.push(row);
    const cx = f(l+r)*.5;
    if (height > 50 && (height > 85 || (cx > 220 && cx < 740)) &&
        (!centered || (l > 196 && r < 764 && b < 418))) {
      for (let i = 5; i < 56; i+=3) {
        row[i] = scaleX(half[raw[i]]);
        row[i+1] = scaleY(half[raw[i+1]]);
        row[i+2] = half[raw[i+2]];
      }
      result.push(row);
    }
    if (kept.length === 40) break;
  }
  return result;
}

export function decodeBatch(wide: Uint32Array, center: Uint32Array, count: number, rank: Rank) {
  const result = new Float32Array(count*20*56);
  for (let i = 0; i < count; i++) {
    const record = (buffer: Uint32Array) => buffer.subarray(i*(buffer.length/count), (i+1)*(buffer.length/count));
    const a = view(record(wide),false,rank);
    const b = view(record(center),true,rank);
    const merged = a.concat(b.filter(box => !a.some(other => overlap(box,other) > f(.42))));
    const order = merged.length > 16 ? rank(Float32Array.from(merged,r => r[4]))
      : merged.map((_,j) => j).sort((j,k) => merged[k][4]-merged[j][4]);
    for (let j = 0; j < min(order.length,20); j++) result.set(merged[order[j]],(i*20+j)*56);
  }
  return result;
}

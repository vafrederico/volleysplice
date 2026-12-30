// Decode the graph's logits directly. ORT WebGPU 1.22 can corrupt the
// int64 TopK index conversion in the graph's optional coordinates output.
// Mirror sigmoid, 5x5 stride-one max pooling and stable descending TopK.
const width = 128, height = 72, area = width*height;
export function ballPeaks(logits: Float32Array, count: number) {
  if (logits.length !== count*area) throw new Error("Unexpected ball heatmap.");
  const result = new Float32Array(count*36);
  const scores = new Float32Array(area);
  for (let k = 0; k < count; k++) {
    for (let i = 0; i < area; i++) {
      const value = logits[k*area+i];
      if (!Number.isFinite(value)) throw new Error("Nonfinite ball heatmap.");
      scores[i] = 1 / (1 + Math.exp(-value));
    }
    const peaks: number[] = [];
    outer: for (let i = 0; i < area; i++) {
      if (peaks.length === 12 && scores[i] <= scores[peaks[11]]) continue;
      const x = i % width, y = Math.floor(i / width);
      for (let row = Math.max(0,y-2); row <= Math.min(height-1,y+2); row++) {
        for (let col = Math.max(0,x-2); col <= Math.min(width-1,x+2); col++) {
          if (scores[row*width+col] > scores[i]) continue outer;
        }
      }
      let at = peaks.length;
      while (at && scores[peaks[at-1]] < scores[i]) at--;
      peaks.splice(at,0,i);
      if (peaks.length > 12) peaks.pop();
    }
    peaks.forEach((index,j) => {
      const at = k*36+j*3;
      result[at] = (index % width + .5) * 960/width;
      result[at+1] = (Math.floor(index/width)+.5) * 540/height;
      result[at+2] = scores[index];
    });
  }
  return result;
}

/// <reference types="@webgpu/types" />
import type * as Ort from "onnxruntime-web";
import batch from "./replay-batch.json";
import { round } from "./replay-core/grid";
import type { FarView } from "./replay-core/roster";

export const batchSize = batch.size;
const inputBytes = 960 * 540 * 3;
const maxCandidates = 512;
const views = {
  "wide.onnx": { width: 1280, height: 480, top: 0, x: 0, y: 180, w: 960, h: 360, anchors: 12600 },
  "center.onnx": { width: 960, height: 448, top: 14, x: 192, y: 170, w: 576, h: 252, anchors: 8820 },
};
type ViewName = keyof typeof views;

// Only applied after verifying the graph digest. These are the 16 constant
// Reshape batch dimensions and the input/output dimensions of each graph.
// scripts/verify-replay-release.py checks the patch against ONNX serialization.
export function specializePose(name: ViewName, graph: ArrayBuffer, size = batchSize) {
  const bytes = new Uint8Array(graph);
  for (const offset of batch[name]) {
    if (bytes[offset] !== 1) throw new Error("Unexpected pose model batch dimension.");
    bytes[offset] = size;
  }
  return graph;
}

function kernel(device: GPUDevice, code: string, buffers: GPUBuffer[]) {
  const pipeline = device.createComputePipeline({
    layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
  });
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
    entries: buffers.map((buffer,binding) => ({ binding, resource: { buffer } })) });
  return (encoder: GPUCommandEncoder, x: number, y: number, z: number) => {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x,y,z);
    pass.end();
  };
}

// OpenCV INTER_LINEAR uses 11-bit coefficients and two intermediate
// truncations for byte images. Texture filtering gives different detections.
function prepareShader({ width, height, top, x, y }: typeof views[ViewName], fp32: boolean, far: boolean) {
  return `
@group(0) @binding(0) var<storage,read> src: array<u32>;
@group(0) @binding(1) var<storage,read_write> dst: array<${fp32 ? "vec2f" : "u32"}>;
@group(0) @binding(2) var<storage,read> coeff: array<vec4u>;
fn pixel(i:u32) -> u32 {
  let v = (src[i >> 2] >> (8u * (i & 3u))) & 255u;
  return ${far ? `coeff[${width+height+64}u + v/4u][v%4u]` : "v"};
}
fn horizontal(row:u32, col:vec4u) -> u32 {
  return (pixel(row+col.x)*col.z + pixel(row+col.y)*col.w) >> 4;
}
fn resize(row:vec4u, col:vec4u, base:u32) -> u32 {
  let a = (horizontal(base+row.x, col)*row.z) >> 16;
  let b = (horizontal(base+row.y, col)*row.w) >> 16;
  return (a + b + 2u) >> 2;
}
fn normalized(value:u32) -> u32 {
  return coeff[${width+height-2*top}u + value/4u][value%4u];
}
@compute @workgroup_size(16, 8)
fn main(@builtin(global_invocation_id) i:vec3u) {
  let pos = (i.z*${width*height/2}u + i.y*${width/2}u + i.x);
  let base = (i.z/3u)*${inputBytes}u + 2u - (i.z%3u) + ${(y*960+x)*3}u;
  var pair = vec2u(114u);
  if(i.y >= ${top}u && i.y < ${height-top}u) {
    let row = coeff[${width-top}u + i.y];
    pair = vec2u(resize(row,coeff[2u*i.x],base),resize(row,coeff[2u*i.x+1u],base));
  }
  let packed = normalized(pair.x) | (normalized(pair.y) << 16u);
  dst[pos] = ${fp32 ? "unpack2x16float(packed)" : "packed"};
}`;
}

// Some WebGPU implementations truncate pack2x16float. The release rounds
// byte/255 to nearest half. All nonzero entries are normal and none are ties.
export const normalizedHalf = Array.from({ length: 256 }, (_, byte) => {
  if (!byte) return 0;
  const exponent = Math.floor(Math.log2(byte/255));
  return ((exponent+14) << 10) + Math.round(byte * 2**(10-exponent) / 255);
});

function axis(count: number, length: number, stride: number) {
  const data = [];
  for (let i = 0; i < count; i++) {
    const f = Math.fround((i + .5) * length / count - .5);
    const a = Math.floor(f), weight = Math.round((f - a) * 2048);
    data.push(Math.max(0,a) * stride, Math.min(length-1,a+1) * stride, 2048-weight, weight);
  }
  return data;
}

// The extra view applies gamma to the original pixels, resizes to 1280x640
// and takes rows 128..607. Resizing a narrower crop changes interpolation.
export const farGamma = Array.from({ length: 256 }, (_, i) => round(255 * (i / 255) ** 1.25));

export function poseCoefficients(name: ViewName, far?: FarView) {
  const { width, height, top, w, h } = views[name];
  const rows = far ? axis(640, far.w / 2, 960*3).slice(128*4, (128+height)*4)
    : axis(height-2*top, h, 960*3);
  return new Uint32Array([...axis(width, far?.w ?? w, 3), ...rows, ...normalizedHalf, ...(far ? farGamma : [])]);
}

// The original batched roster used the adapter's pack2x16float, which can
// truncate on D3D. Its single-frame sixes pass used round-to-nearest-even.
// Match packPose for that pass, including subnormals, without reading the
// entire FP32 output back to the CPU.
const nearestHalf = `
fn toHalf(v:f32) -> u32 {
  let bits = bitcast<u32>(v);
  let sign = (bits >> 16u) & 0x8000u;
  let mag = bits & 0x7fffffffu;
  if (mag >= 0x477ff000u) { return sign | select(0x7c00u, 0x7e00u, mag > 0x7f800000u); }
  if (mag < 0x38800000u) { return sign | (bitcast<u32>(0.5 + abs(v)) & 0x7fffffu); }
  return sign | ((mag - 0x38000000u + 4095u + ((mag >> 13u) & 1u)) >> 13u);
}
fn pair(i:u32, nearest:bool) -> u32 {
  if (!nearest) { return pack2x16float(raw[i]); }
  let v = raw[i];
  return toHalf(v.x) | (toHalf(v.y) << 16u);
}`;

type Packing = "native" | "both" | "nearest";

// Keep every score for the release's tie ordering. Copy only rows that
// could survive its confidence gate. Each record is an index and 56 halves.
function selectShader(n: number, stride: number, fp32: boolean, packing: Packing) {
  return `
@group(0) @binding(0) var<storage,read> raw: array<${fp32 ? "vec2f" : "u32"}>;
@group(0) @binding(1) var<storage,read_write> compact: array<atomic<u32>>;
${packing !== "native" ? nearestHalf : `fn pair(i:u32, nearest:bool) -> u32 { return ${fp32 ? "pack2x16float(raw[i])" : "raw[i]"}; }`}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) i:vec3u, @builtin(num_workgroups) groups:vec3u) {
  if (i.x >= ${n/2}u) { return; }
  // In a two-plane dispatch plane zero seeds the roster. A single
  // plane during the zoom always uses the final decoder's rounding.
  let nearest = groups.z == 1u || i.z == 1u;
  let base = (i.y + i.z * groups.y) * ${stride}u;
  let p = i.y * ${n*28}u + i.x;
  let score = pair(p + ${n*2}u, nearest);
  atomicStore(&compact[base + 1u + i.x], score);
  for (var k=0u;k<2u;k++) {
    if (unpack2x16float(score)[k] < 0.02) {continue;}
    let row = atomicAdd(&compact[base],1u);
    if (row >= ${maxCandidates}u) {return;}
    let start = base + ${1+n/2}u + row * 29u;
    atomicStore(&compact[start], 2u*i.x+k);
    for (var j=0u;j<28u;j++) {
      let lo = (pair(p + j*${n}u, nearest) >> (k*16u)) & 65535u;
      let hi = pair(p + j*${n}u + ${n/2}u, nearest) >> (k*16u);
      atomicStore(&compact[start+1u+j], lo | (hi << 16u));
    }
  }
}`;
}

export function posePipeline(ort: typeof Ort, device: GPUDevice, sessions: Map<string, Ort.InferenceSession>,
  timings: Record<string, number>, overlap: boolean, batchSize: number, fp32: boolean, packing: Packing) {
  const dataType = fp32 ? "float32" : "float16";
  const bytesPerValue = fp32 ? 4 : 2;
  const storage = (size: number) => device.createBuffer({ size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  const frames = storage(batchSize * inputBytes);
  function view(name: ViewName) {
    const spec = views[name];
    const { width, height, anchors } = spec;
    const net = sessions.get(name)!;
    const input = storage(batchSize*3*height*width*bytesPerValue);
    const output = storage(batchSize*56*anchors*bytesPerValue);
    const stride = 1 + anchors/2 + 29*maxCandidates;
    const size = batchSize*stride*4 * (packing === "both" ? 2 : 1);
    const compact = storage(size);
    // GPU commands are submitted in order, so input/output scratch is reusable
    // after the copy is queued. Each outstanding map needs its own buffer.
    const available: GPUBuffer[] = [];
    function preprocessing(far?: FarView) {
      const coeffs = poseCoefficients(name, far);
      const coeff = storage(coeffs.byteLength);
      device.queue.writeBuffer(coeff,0,coeffs);
      return kernel(device,prepareShader({ ...spec, ...far },fp32,!!far),[frames,input,coeff]);
    }
    const standard = preprocessing();
    let zoom: ReturnType<typeof preprocessing> | undefined;
    const select = kernel(device,selectShader(anchors,stride,fp32,packing),[output,compact]);
    const feeds = { images: ort.Tensor.fromGpuBuffer(input, { dataType, dims: [batchSize,3,height,width] }) };
    const fetches = { output0: ort.Tensor.fromGpuBuffer(output, { dataType, dims: [batchSize,56,anchors] }) };
    return async (count: number, far?: FarView) => {
      const prepare = far ? (zoom ??= preprocessing(far)) : standard;
      const start = performance.now();
      const before = device.createCommandEncoder();
      prepare(before,width/32,height/8,count*3);
      device.queue.submit([before.finish()]);
      await net.run(feeds, fetches);
      const after = device.createCommandEncoder();
      after.clearBuffer(compact);
      const planes = packing === "both" && !far ? 2 : 1;
      select(after,Math.ceil(anchors/256),count,planes);
      const readback = available.pop() ??
        device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const bytes = count * stride * 4 * planes;
      after.copyBufferToBuffer(compact,0,readback,0,bytes);
      device.queue.submit([after.finish()]);
      const ready = readback.mapAsync(GPUMapMode.READ, 0, bytes).then(() => {
        const data = new Uint32Array(readback.getMappedRange(0, bytes).slice(0));
        readback.unmap();
        available.push(readback);
        const key = far ? "farPoseMs" : name;
        timings[key] = (timings[key] ?? 0) + performance.now() - start;
        for (let i = 0; i < count * planes; i++)
          if (data[i*stride] > maxCandidates) throw new Error("Pose candidate capacity exceeded.");
        const split = count * stride;
        return { rows: data.subarray(0, split), nearest: planes === 2 ? data.subarray(split) : undefined };
      });
      // Another view can still be in net.run when the map rejects.
      if (overlap) void ready.catch(() => {});
      else await ready;
      return { ready };
    };
  }
  const wide = view("wide.onnx"), center = view("center.onnx");
  // The crop is fixed for this match. Reuse the wide model and its scratch
  // buffers after the previous output copy is queued.
  return async (batch: Uint8Array[], far?: FarView, farOnly = false) => {
    for (const [i, frame] of batch.entries()) device.queue.writeBuffer(frames,i*inputBytes,frame.buffer as ArrayBuffer);
    const a = farOnly ? undefined : await wide(batch.length);
    const b = farOnly ? undefined : await center(batch.length);
    const c = far && await wide(batch.length, far);
    return { ready: Promise.all([a?.ready, b?.ready, c?.ready]) };
  };
}

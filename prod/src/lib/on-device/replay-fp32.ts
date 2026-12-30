// Use the schema bundled with the pinned ONNX Runtime Web release.
import schema from "../../../node_modules/onnxruntime-web/lib/onnxjs/ort-schema/protobuf/onnx.js";
import { half } from "./replay-pose.ts";

const { onnx } = schema;

// Only called for the two digest-verified Replay pose graphs. Each stores
// its parameters and floating Constant attributes as raw binary16 data.
export function widenPose(bytes: ArrayBuffer) {
  const model = onnx.ModelProto.decode(new Uint8Array(bytes));
  const graph = model.graph!;
  const { FLOAT, FLOAT16 } = onnx.TensorProto.DataType;
  function widen(t: schema.onnx.ITensorProto) {
    if (t.dataType !== FLOAT16) return;
    const data = t.rawData!;
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const values = new Float32Array(data.length / 2);
    for (let i = 0; i < values.length; i++) values[i] = half[view.getUint16(i * 2, true)];
    t.dataType = FLOAT;
    t.rawData = new Uint8Array(values.buffer);
  }
  graph.initializer!.forEach(widen);
  for (const node of graph.node!) {
    for (const attr of node.attribute ?? []) if (attr.t) widen(attr.t);
  }
  for (const value of [...graph.input!, ...graph.output!]) value.type!.tensorType!.elemType = FLOAT;
  return onnx.ModelProto.encode(model).finish();
}

// The single-frame path (including the extra sixes view) also feeds the
// binary16 pose decoder. Older browsers may lack native Float16Array.
export function packPose(values: Float32Array) {
  const Half = (globalThis as typeof globalThis & {
    Float16Array?: new (values: Float32Array) => { buffer: ArrayBuffer };
  }).Float16Array;
  if (Half) return new Uint16Array(new Half(values).buffer);
  const bits = new Uint32Array(values.buffer, values.byteOffset, values.length);
  const result = new Uint16Array(values.length);
  for (let i = 0; i < bits.length; i++) {
    const sign = (bits[i] >>> 16) & 0x8000;
    const magnitude = bits[i] & 0x7fffffff;
    if (magnitude >= 0x477ff000) result[i] = sign | (magnitude > 0x7f800000 ? 0x7e00 : 0x7c00);
    else if (magnitude < 0x38800000) {
      // Adding 0.5 with ULP 2^-24 rounds to a subnormal.
      const scaled = Math.fround(0.5 + Math.abs(values[i]));
      result[i] = sign | ((scaled - 0.5) * 2 ** 24);
    } else {
      result[i] = sign | ((magnitude - 0x38000000 + 4095 + ((magnitude >> 13) & 1)) >> 13);
    }
  }
  return result;
}

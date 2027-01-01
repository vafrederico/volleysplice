// Optional developer check. Run from prod with the offline reference environment
// active. Only this test invokes Python. No files, videos or weights are needed.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import cv from "@techstark/opencv-js";
import { createTestServer } from "./ui-test-server.mjs";

// Generate a moving ball, four skeletons and one short occlusion. Send the
// identical float32 inputs and both reference tensors to Node in a single pipe.
const bytes = execFileSync(process.env.PYTHON || "python", ["-c", `
import sys
import numpy as np
import cv2
from analysis.contact_identity import _appearance
from analysis.contact_landmarks import describe_frame
from analysis.contact_attribution import features
rng=np.random.default_rng(1234)
n=64;p=4
x=np.arange(p)*135+250+np.sin(np.arange(n)[:,None]/8)*24
y=np.tile([220,235,190,210],(n,1))+np.cos(np.arange(n)[:,None]/4)*4
box=np.stack([x,y,x+54,y+[140,145,83,75],rng.uniform(.7,.98,(n,p))],-1).astype('f')
pose=rng.uniform(0,1,(n,p,17,3)).astype('f')
pose[:,:,:,:2]=pose[:,:,:,:2]*(box[:,:,None,2:4]-box[:,:,None,:2])+box[:,:,None,:2]
audio=rng.normal(0,1,(n,36)).astype('f')
gray=rng.integers(0,25,(n,144,256),'uint8')
gray[:,:48,:]=gray[:1,:48,:]
for i in range(n):
 for j in range(4):
  u,v=np.rint(box[i,j,:2]/3.75).astype(int)
  gray[i,v:v+32,u:u+15]+=rng.integers(0,135,(32,15),'uint8')
 gray[i,50+i%20:54+i%20,14+3*i:18+3*i]+=160
ids=np.tile(np.arange(p),(n,1));ids[23:27,1]=-1
scene,x=features(gray,box,pose,audio,ids,np.ones(n,bool))
patch = rng.integers(0, 256, (80, 40, 3), dtype=np.uint8)
crop = cv2.resize(patch, (16, 32), interpolation=cv2.INTER_AREA)
appearance = _appearance(crop[None, None], np.ones((1, 1), bool))
image = np.zeros((540,960,3), np.uint8)
image[:80,:40] = patch
joints = np.array([[[18 + i % 2 * 4, 8 + i * 4, .9] for i in range(17)]], np.float32)
marks = describe_frame(image, np.array([[0, 0, 40, 80, .9]], np.float32), joints)
for tensor in (gray,box,pose,audio,patch,joints,appearance,marks,scene,x):
    sys.stdout.buffer.write(tensor.tobytes())
`], { cwd: fileURLToPath(new URL("../../", import.meta.url)), maxBuffer: 4 * 1024 ** 2 });
let offset = 0;
function take(n, Type = Float32Array) {
  const row = new Type(bytes.buffer, bytes.byteOffset + offset, n);
  offset += row.byteLength;
  return row;
}
await new Promise(resolve => cv.then(() => resolve()));
const server = await createTestServer();
const load = name => server.ssrLoadModule("/src/lib/on-device/replay-core/" + name + ".ts");
const { observe } = await load("visual");
const { Samples, Grid, range } = await load("grid");
const { maps } = await load("maps");
const { features, prepareMotion } = await load("features");
await server.close();

const roster = { players: ["A","B","C","D"], sides: [[0,["A","B"]]], anchors: [[0,"A",[250,224,304,364]]] };
const g = new Grid({ count: 192, fps: 30, roster });
for (let t = 0; t < g.n; t++) g.gray[t] = take(144 * 256, Uint8Array);
for (let t = 0; t < g.n; t++) g.detections[t] = range(g.p).map(() => ({ box: take(5) }));
for (const frame of g.detections) for (const d of frame) d.pose = take(51);
const ids = range(g.n).map(t => Int32Array.of(0, t >= 23 && t < 27 ? -1 : 1, 2, 3));
const input = features(g, ids, take(g.n * 36), prepareMotion(g, maps(cv, g)));
const sample = new Samples({ count: 3, fps: 30 });
const frame = new Uint8Array(960 * 540 * 3);
for (let y = 0; y < 80; y++) frame.set(take(40 * 3, Uint8Array), y * 960 * 3);
const poses = new Float32Array(20 * 56);
poses.set([0, 0, 40, 80, .9]);
poses.set(take(51), 5);
observe(cv, sample, 0, frame, poses);
input.appearance = sample.detections[0][0].appearance;
input.marks = sample.detections[0][0].marks;
for (const [name, width, rows] of [["appearance", 128, 1], ["marks", 91, 1], ["scene", 88, g.n], ["x", 199, g.n * g.p]]) {
  const expected = take(rows * width);
  const actual = input[name];
  assert.equal(actual.length, expected.length);
  let max = 0;
  for (const [i, value] of actual.entries()) {
    const error = Math.abs(value - expected[i]);
    assert.ok(error <= 1e-5, `${name} row ${Math.floor(i / width)}, channel ${i % width}: ${value} vs ${expected[i]}`);
    max = Math.max(max, error);
  }
  console.log(name, actual.length, "values, maximum absolute difference", max);
}
assert.equal(offset, bytes.byteLength);

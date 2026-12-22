import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";
import {
  combineJointScores, FALLBACK_CUTOFF, jointBallTicks, JOINT_SERVING_COLUMNS,
  jointMidrank, playerFormationRows, predictJointServing, PRIMARY_CUTOFF,
} from "../src/lib/on-device/joint-serving-model.ts";
import { trajectoryFeatures } from "../src/lib/on-device/joint-trajectory.ts";
import {
  decodePlayers, describePlayer, PLAYER_SWITCH_COLUMNS, PLAYER_SWITCH_THRESHOLD, scorePlayerSwitches,
} from "../src/lib/on-device/player-switch-model.ts";
import {
  JOINT_SERVING_MODEL_FINGERPRINT, JOINT_SERVING_FEATURE_COLUMNS, JOINT_SERVING_MODEL_ID,
} from "../src/lib/on-device/serving-side-cache.ts";
import { PLAYER_SWITCH_FEATURE_COLUMNS } from "../src/lib/on-device/side-switch-model.ts";

const bytes = name => readFileSync(new URL(`../../models/serving-side/joint-v1/${name}`, import.meta.url));
const primary = bytes("primary.bin"), fallback = bytes("shift-primary-late.bin");
const near = (actual, expected, tolerance = 1e-8) =>
  assert.ok(Math.abs(actual - expected) < tolerance, `${actual} differs from ${expected}`);

test("web constants and packaged classifier bytes match the Android contract", () => {
  const text = bytes("manifest.json").toString("utf8").replaceAll("\r\n", "\n");
  const manifest = JSON.parse(text);
  assert.equal(createHash("sha256").update(text).digest("hex"), JOINT_SERVING_MODEL_FINGERPRINT);
  assert.equal(manifest.id, JOINT_SERVING_MODEL_ID);
  assert.equal(manifest.heads.primary.confidenceCutoff, PRIMARY_CUTOFF);
  assert.equal(manifest.heads.fallback.confidenceCutoff, FALLBACK_CUTOFF);
  assert.equal(JOINT_SERVING_COLUMNS, JOINT_SERVING_FEATURE_COLUMNS);
  assert.equal(PLAYER_SWITCH_COLUMNS, PLAYER_SWITCH_FEATURE_COLUMNS);
  for (const file of Object.values(manifest.files)) {
    assert.equal(createHash("sha256").update(bytes(file.name)).digest("hex"), file.sha256);
  }
});

test("player proposals use the same center, crop, size, threshold and suppression as Android", async () => {
  const grid = 56 * 24;
  const planes = new Float32Array(grid * 5).fill(-10);
  function put(index, logit, width, height) {
    planes[index] = logit;
    planes[grid + index] = planes[2 * grid + index] = 0;
    planes[3 * grid + index] = width;
    planes[4 * grid + index] = height;
  }
  const i = 12 * 56 + 26;
  put(i, 2, 2, 1);
  put(i + 1, 1, 2, 1);
  put(i + 10, -1, 2, 1);
  put(i - 10, 3, 2, .25);
  put(i - 26, 3, 2, 1);
  const players = decodePlayers(planes, 3);
  assert.equal(players.length, 1);
  const p = players[0];
  assert.equal(p.time, 3);
  near(p.left, 94 * 960 / 224);
  near(p.right, 118 * 960 / 224);
  near(p.top, 65 * 960 / 224);
  near(p.bottom, 95 * 960 / 224);
  near(p.confidence, Math.sqrt(1 / (1 + Math.exp(-2))));
  assert.equal(p.descriptor.length, 0);
  assert.throws(() => decodePlayers(planes.subarray(0, grid), 3));

  // OpenCV resolves with itself. Only await the readiness signal.
  const cv = createRequire(import.meta.url)("@techstark/opencv-js");
  await new Promise(resolve => cv.then(() => resolve()));
  const bgr = new Uint8Array(224 * 96 * 3);
  for (let y = 35; y < 65; y++) {
    for (let x = 94; x < 118; x++) bgr[(224 * y + x) * 3 + 2] = 255;
  }
  const [person] = decodePlayers(planes, 3, bgr, cv);
  const red = Uint8Array.from({ length: 16 * 32 * 3 }, (_, i) => i % 3 === 2 ? 255 : 0);
  assert.deepEqual(person.descriptor, describePlayer(red));
});

// The same red/blue jersey stripes as Android's PlayerSwitchTest.
function stripe(width) {
  return describePlayer(Uint8Array.from({ length: 16 * 32 * 3 }, (_, i) =>
    i % 3 === (Math.floor(i / 3) % 16 < 3 + width ? 0 : 2) ? 255 : 0));
}
const jerseys = [0, 1, 0, 3, 4, 3].map((width, i) => ({
  time: 12 * i + 2, top: 180, bottom: 425, left: 420, right: 540, confidence: 1, descriptor: stripe(width),
}));
const ranges = jerseys.map((_, i) => ({ start: i * 12, end: i * 12 + 4 }));

test("jersey descriptors, gap features and probabilities match the frozen CPU reference", () => {
  const red = stripe(0);
  assert.equal(red.length, 128);
  for (let i = 0; i < 128; i += 32) {
    assert.deepEqual([...red.subarray(i, i + 32)].flatMap((v, j) => v ? [j] : []), [6, 25, 26]);
  }
  assert.throws(() => describePlayer(new Uint8Array(16 * 32)));
  const gaps = scorePlayerSwitches(jerseys, ranges);
  assert.equal(PLAYER_SWITCH_THRESHOLD, .35);
  assert.deepEqual(gaps.map(g => g.leftIndex), [1, 2, 3]);
  assert.deepEqual(gaps.filter(g => g.selected).map(g => g.leftIndex), [2]);
  [0.0012298661222812075, 0.9712223592187633, 0.015811288454378913].forEach(
    (p, i) => near(gaps[i].probability, p),
  );
  [
    0.9642557024111095, 1.0352238907071791, 0.6914946595377232, 0.5495582829455837,
    0.9941254466307761, 0.47739059889172664, 0.047315746545791626, 1,
  ].forEach((v, i) => near(gaps[1].features[i], v));
});

test("batched matching preserves scalar votes for unequal gallery sizes and skips overlapping boundaries", () => {
  const people = jerseys.flatMap((person, i) => [
    person,
    ...Array.from({ length: i % 3 + 1 }, (_, j) => ({
      ...person, descriptor: stripe(3 * Math.floor(i / 3) + j + 1), confidence: .7 + .05 * j,
    })),
  ]);
  const gaps = scorePlayerSwitches(people, ranges);
  const expected = [0.04049694267773323, 0.5471378361580446, 0.023961636874950103];
  expected.forEach((value, i) => near(gaps[i].probability, value, 1e-12));
  const overlapping = ranges.map((range, i) => i === 2 ? { ...range, end: 37 } : range);
  assert.deepEqual(scorePlayerSwitches(people, overlapping).map(gap => gap.leftIndex), [1, 3]);
  assert.throws(() => scorePlayerSwitches(people, [...ranges].reverse()), /matching windows/);
});

test("a no-switch result is distinct from insufficient or cancelled observations", () => {
  const stable = jerseys.slice(0, 4).map(p => ({ ...p, descriptor: stripe(0) }));
  const windows = ranges.slice(0, 4);
  const [gap] = scorePlayerSwitches(stable, windows);
  assert.equal(gap.selected, false);
  assert.deepEqual(gap.features, new Float64Array(8));
  assert.deepEqual(scorePlayerSwitches(stable.slice(1), windows), []);
  assert.deepEqual(scorePlayerSwitches(stable, windows.slice(0, 3)), []);
  assert.throws(() => scorePlayerSwitches([...stable].reverse(), windows));
  let checks = 0;
  assert.throws(() => scorePlayerSwitches(stable, windows, () => {
    if (++checks === 4) throw new Error("cancelled");
  }), /cancelled/);
});

test("formations break half-tick ties early, count empty ticks, and exclude pre-trim motion", () => {
  const people = [10, 10.5, 12, 12.5].map(time => ({
    time, top: 200, bottom: 400, left: 420, right: 540, confidence: .75,
  }));
  const data = { people, sampleCount: 11, gridStart: 10, start: 10, end: 15.5, starts: [12.25] };
  const [row] = playerFormationRows(data);
  assert.equal(row.length, 288);
  assert.equal(row[0], 1);
  assert.equal(row[1], .75);
  assert.equal(row[9], 0);
  near(row[36], 1 / 3, 1e-7);
  near(row[72], 1 / 3, 1e-7);
  near(row[144], -2 / 3, 1e-7);
  const [clipped] = playerFormationRows({ ...data, start: 10.1, end: 12.5 });
  assert.equal(clipped[0], 0);
  near(clipped[36], 1 / 3, 1e-7);
  assert.equal(clipped[72], 0);
  assert.throws(() => playerFormationRows({ ...data, people: [...people].reverse() }));
});

function arc(anchor, depth) {
  const peaks = new Map();
  for (let tick = anchor - 5; tick <= anchor + 20; tick++) {
    const t = tick - anchor - 6;
    const points = new Float32Array(36);
    if (Math.abs(t) <= 7) points.set([580 - 14 * t / (1 + depth * t), 170 + 2 * t * t / (1 + depth * t), .68]);
    peaks.set(tick, points);
  }
  return peaks;
}

test("triplet windows are shared, clipped to trim, and cannot cross a missing frame", () => {
  assert.deepEqual(jointBallTicks([2], 0, 30), Array.from({ length: 28 }, (_, i) => i + 14));
  assert.deepEqual(jointBallTicks([2, 2.2], 1.51, 3.5), Array.from({ length: 19 }, (_, i) => i + 16));
  const peaks = arc(50, .06);
  const missing = new Float64Array(91);
  missing[0] = 1;
  assert.deepEqual(trajectoryFeatures(5, 0, peaks, 5, 5.2), missing);
  assert.deepEqual(trajectoryFeatures(5, 0, peaks, 0, 10), trajectoryFeatures(5.05, 0, peaks, 0, 10));
  const left = new Map([...peaks].filter(([key]) => key < 56));
  peaks.delete(56);
  assert.deepEqual(trajectoryFeatures(5, 0, peaks, 0, 10), trajectoryFeatures(5, 0, left, 0, 10));
  peaks.delete(50);
  assert.deepEqual(trajectoryFeatures(5, 0, peaks, 0, 10), missing);
  peaks.set(50, new Float32Array(0));
  assert.throws(() => trajectoryFeatures(5, 0, peaks, 0, 10));
});

test("joint predictions agree with Android on opposing synthetic flights and absent evidence", () => {
  const input = {
    primary, fallback, starts: [5, 15, 25], start: 0, end: 30, gridStart: 0, sampleCount: 60, people: [],
    peaks: new Map([...arc(50, .06), ...arc(150, -.06)]),
  };
  const result = predictJointServing(input);
  assert.equal(result.rawFeatures.length, 3 * 470);
  near(result.rawFeatures[289], .6718339920043945);
  near(result.rawFeatures[380], .4757324755191803);
  assert.equal(result.rawFeatures[940 + 288], 1);
  assert.equal(result.rawFeatures[940 + 379], 1);
  [.9388401106692107, .2876885605888901, .22872407515141557].forEach((p, i) => near(result.near[i], p));
  assert.deepEqual(result.accepted, [true, false, false]);
  assert.throws(() => predictJointServing({ ...input, primary: new Uint8Array(primary.length) }));
  assert.throws(() => predictJointServing({ ...input, primary: primary.subarray(1) }));
  assert.throws(() => predictJointServing({ ...input, checkCancelled() { throw new Error("cancelled"); } }), /cancelled/);
});

test("ranks preserve ties and primary decisions survive disagreement", () => {
  const sorted = new Float64Array([-0, 0, 1, 3]);
  assert.equal(jointMidrank(sorted, 0), -.25);
  assert.equal(jointMidrank(sorted, 3), .375);
  assert.equal(jointMidrank(new Float64Array([1]), 1), 0);
  const result = combineJointScores(
    new Float64Array([PRIMARY_CUTOFF, .45, .55, .2]),
    new Float64Array([.01, FALLBACK_CUTOFF, .02, FALLBACK_CUTOFF - .001]),
  );
  assert.deepEqual(result.accepted, [true, true, true, false]);
  assert.deepEqual(result.near, new Float64Array([PRIMARY_CUTOFF, FALLBACK_CUTOFF, .02, .2]));
});

import assert from "node:assert/strict";
import test from "node:test";
import {
  bracketTimestamps,
  classifyAvcPacket,
  progressiveAvcLengthSize,
} from "../../prod/src/lib/on-device/sparse-avc.ts";
// Resolve the MP4 fixture writer against the same Mediabunny installation
// as the production extractor (its InputTrack checks require identity).
import "../../prod/scripts/test-sparse-video-source.mjs";

test("AVC packet filtering requires every NAL unit to be safe", () => {
  for (const width of [1, 2, 4]) {
    const units = (...headers: number[]) => Uint8Array.from(
      headers.flatMap(header => [...Array(width - 1).fill(0), 2, header, 0x88]),
    );
    assert.equal(classifyAvcPacket(units(9, 1, 1, 12), width, "disposable"), true);
    assert.equal(classifyAvcPacket(units(9, 6, 0x65), width, "idr"), true);
    assert.equal(classifyAvcPacket(units(0x65, 1), width, "idr"), false);
    for (const unsafe of [0, 0x81, 0x41, 0x65, 5, 6, 7, 8, 11, 19, 20, 21, 22]) {
      assert.equal(classifyAvcPacket(units(1, unsafe), width, "disposable"), false);
    }
    for (const unsafe of [units(), units(9, 12), units(1).slice(0, -1), new Uint8Array(width)]) {
      assert.equal(classifyAvcPacket(unsafe, width, "disposable"), false);
    }
  }
});

test("unsupported and malformed SPS records stay on the regular sink", () => {
  for (const description of [undefined, Uint8Array.of(1), Uint8Array.of(1, 77, 0, 0, 255, 225, 0, 2, 103, 77, 1)]) {
    assert.equal(progressiveAvcLengthSize({ codec: "avc1.4d400a", description }), null);
  }
  assert.equal(progressiveAvcLengthSize({ codec: "hev1.1.6.L93" }), null);
});

test("a union of packet batches preserves both neighbors across reorder boundaries", () => {
  const targets = [0.01, 0.05, 0.25, 0.25, 0.31, 0.4, 0.48];
  const batches = [[0, 0.2, 0.1, 0.35], [0.25, 0.3, 0.5, 0.45]];
  const retained = new Set(batches.flatMap(batch => [...bracketTimestamps(batch, targets, 0.45)]));
  assert.deepEqual([...retained].sort(), [0, 0.1, 0.2, 0.25, 0.3, 0.35]);
});

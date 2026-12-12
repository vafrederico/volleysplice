import assert from "node:assert/strict";
import test from "node:test";
import { createFileStreamReader } from "../../prod/src/lib/on-device/file-stream.ts";

const bytes = new Uint8Array(128 * 1024).map((_, i) => i ^ (i >>> 8) ^ (i >>> 16));

// Force stream chunks to cross requested boundaries. Keep real Blob slices
// for fallback reads and track when the browser would open or cancel a stream.
function fixture(mode: "normal" | "truncated" | "error" | "stall" = "normal") {
  const started = Promise.withResolvers<void>();
  const calls = { opened: 0, cancelled: 0, buffered: [] as [number, number][] };
  class Source extends Blob {
    override slice(start = 0, end = this.size) {
      const part = super.slice(start, end);
      const buffer = part.arrayBuffer.bind(part);
      part.arrayBuffer = () => {
        calls.buffered.push([start, end]);
        return buffer();
      };
      part.stream = () => {
        calls.opened++;
        let offset = start;
        return new ReadableStream({
          pull(controller) {
            started.resolve();
            if (mode === "stall") return;
            if (offset > start && mode === "error") return controller.error(new Error("read failed"));
            if (offset === end || (offset > start && mode === "truncated")) return controller.close();
            const next = Math.min(end, offset + 1031);
            controller.enqueue(bytes.slice(offset, next));
            offset = next;
          },
          cancel() { calls.cancelled++; },
        });
      };
      return part;
    }
  }
  const reader = createFileStreamReader(new Source([bytes]));
  return { reader, calls, started: started.promise };
}

test("contiguous and sparse reads share a stream and preserve chunk remainders", async t => {
  const { reader, calls } = fixture();
  t.after(() => reader.dispose());
  const ranges = [[7, 25], [25, 2015], [2061, 3040], [68576, 73219]];
  for (const [start, end] of ranges) {
    assert.deepEqual(await reader.read(start, end), bytes.slice(start, end));
  }
  assert.equal(calls.opened, 1);
  assert.deepEqual(calls.buffered, []);
});

test("overlapping reads use independent cursors and a backward seek evicts an idle stream", async () => {
  const { reader, calls } = fixture();
  const results = await Promise.all([reader.read(9000, 12700), reader.read(9500, 13600)]);
  assert.deepEqual(results, [bytes.slice(9000, 12700), bytes.slice(9500, 13600)]);
  assert.equal(calls.opened, 2);
  assert.deepEqual(await reader.read(19, 87), bytes.slice(19, 87));
  assert.equal(calls.cancelled, 1);
  reader.dispose();
  assert.equal(calls.cancelled, 3);
  assert.deepEqual(calls.buffered, []);
});

for (const mode of ["truncated", "error"] as const) {
  test(`a partial stream (${mode}) falls back to the requested range only`, async t => {
    const { reader, calls } = fixture(mode);
    t.after(() => reader.dispose());
    assert.deepEqual(await reader.read(77, 5600), bytes.slice(77, 5600));
    assert.deepEqual(calls.buffered, [[77, 5600]]);
  });
}

test("disposal stops a blocked stream and prevents more file reads", { timeout: 2000 }, async () => {
  const { reader, calls, started } = fixture("stall");
  const pending = reader.read(12, 800);
  await started;
  reader.dispose();
  await assert.rejects(pending, { name: "AbortError" });
  await assert.rejects(reader.read(12, 800), { name: "AbortError" });
  assert.deepEqual(calls, { opened: 1, cancelled: 1, buffered: [] });
});

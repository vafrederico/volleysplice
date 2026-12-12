import assert from "node:assert/strict";
import { getEventListeners } from "node:events";
import { readFile } from "node:fs/promises";
import { registerHooks } from "node:module";
import test, { type TestContext } from "node:test";
import { BlobSource, CustomSource, EncodedPacketSink } from "mediabunny";

// The root and production packages each install Mediabunny. Its packet sink
// requires the track to come from the very same module instance.
const hook = registerHooks({
  resolve(id, context, next) {
    return next(id, id === "mediabunny" ? { ...context, parentURL: import.meta.url } : context);
  },
});
const { openLocalMedia } = await import("../../prod/src/lib/on-device/media.ts");
hook.deregister();

async function syntheticMovie(t: TestContext) {
  const bytes = await readFile(new URL("../fixtures/source-fingerprint-synthetic.mp4", import.meta.url));
  class Capabilities {
    static async isConfigSupported() { return { supported: true }; }
  }
  for (const key of ["VideoDecoder", "AudioDecoder"]) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value: Capabilities });
    t.after(() => {
      if (previous) Object.defineProperty(globalThis, key, previous);
      else Reflect.deleteProperty(globalThis, key);
    });
  }
  return new File([bytes], "synthetic.mp4");
}

const mac = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36";
const chrome = mac + " Chrome/140.0.0.0 Safari/537.36";

function mockBrowser(t: TestContext) {
  const previous = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, "navigator", previous);
    else Reflect.deleteProperty(globalThis, "navigator");
  });
  function setBrowser(userAgent: string, touches = 0) {
    Object.defineProperty(globalThis, "navigator", {
      configurable: true, value: { userAgent, platform: "MacIntel", maxTouchPoints: touches },
    });
  }
  setBrowser(chrome);
  return setBrowser;
}

test("only local audio analysis in desktop Chrome on macOS uses the streaming reader", async t => {
  const file = await syntheticMovie(t);
  const setBrowser = mockBrowser(t);
  async function check(userAgent: string, analyzeAudio: boolean | undefined, streaming: boolean, touches = 0) {
    setBrowser(userAgent, touches);
    const media = await openLocalMedia(file, analyzeAudio === undefined ? undefined : { analyzeAudio });
    try {
      assert.ok(media.input.source instanceof (streaming ? CustomSource : BlobSource), userAgent);
    } finally {
      media.input.dispose();
    }
  }
  await check(chrome, true, true);
  await check(chrome, undefined, false);
  await check(chrome, false, false);
  await check(chrome, true, false, 5);
  await check(chrome.replace("Macintosh", "Windows NT 10.0"), true, false);
  await check(chrome.replace("Macintosh", "X11; Linux x86_64"), true, false);
  await check(chrome + " Edg/140.0.0.0", true, false);
  await check(mac + " Version/18.6 Safari/605.1", true, false);
  await check(mac + " Firefox/140.0", true, false);
  await check("Mozilla/5.0 (iPhone; CPU iPhone OS 18_6 like Mac OS X) CriOS/140.0 Mobile", true, false);
  Object.defineProperty(file, "stream", { value: undefined });
  await check(chrome, true, false);
});

test("the streaming and default readers return identical AAC packets", async t => {
  const file = await syntheticMovie(t);
  mockBrowser(t);
  async function packets(analyzeAudio: boolean) {
    const media = await openLocalMedia(file, { analyzeAudio });
    try {
      assert.ok(media.audioTrack);
      const output = [];
      for await (const packet of new EncodedPacketSink(media.audioTrack).packets()) {
        output.push([packet.timestamp, packet.duration, packet.data]);
      }
      return output;
    } finally {
      media.input.dispose();
    }
  }
  const original = await packets(false);
  assert.ok(original.length > 1);
  assert.deepEqual(await packets(true), original);
});

test("cancelling the opening probe releases a blocked file stream", { timeout: 2000 }, async t => {
  mockBrowser(t);
  const started = Promise.withResolvers<void>();
  const controller = new AbortController();
  let cancelled = false;
  class BlockedFile extends File {
    override slice() {
      const blob = super.slice();
      blob.stream = () => new ReadableStream({
        pull() { started.resolve(); },
        cancel() { cancelled = true; },
      });
      return blob;
    }
  }
  const file = new BlockedFile([new Uint8Array(1024)], "test.mp4");
  const pending = openLocalMedia(file, { analyzeAudio: true, signal: controller.signal });
  await started.promise;
  controller.abort();
  await assert.rejects(pending);
  assert.ok(cancelled);
  assert.equal(getEventListeners(controller.signal, "abort").length, 0);
});

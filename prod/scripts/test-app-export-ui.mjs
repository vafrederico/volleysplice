import assert from "node:assert/strict";
import { receiveMessageOnPort } from "node:worker_threads";
import { IDBFactory } from "fake-indexeddb";
import { JSDOM } from "jsdom";
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { createTestServer } from "./ui-test-server.mjs";

// Real App, RallyDesk, project persistence and export queue. Only media opening
// and encoding are controlled boundaries. Held encoding keeps later requests queued
// while source, project lifetime and deletion races exercise real App/store code.
const probe = { exports: [], nextExport: null };
globalThis.__appExportProbe = probe;
const server = await createTestServer({
  base: "/editor/",
  plugins: [{ name: "export-boundaries", enforce: "pre", transform(_code, id) {
    if (id.endsWith("/src/lib/on-device/media.ts")) return `
      export async function openLocalMedia() {
        return { info: globalThis.__appExportProbe.info, input: { dispose() {} } };
      }`;
    if (id.endsWith("/src/lib/on-device/pipeline.ts")) return `
      export const DEFAULT_FEATURE_REDUCTION_KERNEL = "synthetic";
      export const DEFAULT_VIDEO_DECODE_STRATEGY = "synthetic";
      export const VIDEO_DECODER_HARDWARE_ACCELERATION = "synthetic";
      export async function analyzeOpenedMedia() {
        const p = globalThis.__appExportProbe;
        if (!p.rally) throw new Error("Unexpected rally inference");
        return p.rally();
      }`;
    if (id.endsWith("/src/lib/on-device/replay-processing.ts")) return `
      export async function processReplay(...args) { return globalThis.__appExportProbe.insights(...args); }`;
    if (id.endsWith("/src/lib/on-device/export.ts")) return `
      export async function exportRawQualityReel(...args) {
        const p = globalThis.__appExportProbe; p.exports.push(args);
        return p.nextExport?.();
      }`;
  } }],
});
const dom = new JSDOM('<div id="root"></div>', { url: "https://example.test/editor/", pretendToBeVisual: true });
Object.assign(globalThis, {
  window: dom.window, document: dom.window.document, Element: dom.window.Element,
  HTMLElement: dom.window.HTMLElement, IS_REACT_ACT_ENVIRONMENT: true,
  indexedDB: new IDBFactory(), ResizeObserver: class { observe() {} disconnect() {} },
  requestAnimationFrame: callback => setTimeout(callback, 0), cancelAnimationFrame: clearTimeout,
});
Object.defineProperty(globalThis, "navigator", { value: dom.window.navigator, configurable: true });
window.localStorage.setItem("volleysplice:review-workspace", "editor");
window.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
window.scrollTo = () => {};
window.confirm = () => true;
window.isSecureContext = true;
window.VideoDecoder = window.AudioDecoder = window.VideoFrame = class {};
dom.window.HTMLElement.prototype.scrollIntoView = () => {};
dom.window.HTMLCanvasElement.prototype.getContext = () => null;
dom.window.HTMLMediaElement.prototype.pause = () => {};
dom.window.HTMLDialogElement.prototype.showModal = function () { this.open = true; };
dom.window.HTMLDialogElement.prototype.close = function () { this.open = false; };
const originalUrls = { create: URL.createObjectURL, revoke: URL.revokeObjectURL };
URL.createObjectURL = () => "blob:synthetic";
URL.revokeObjectURL = () => {};
const root = createRoot(document.getElementById("root"));
const waitFor = async (condition, message = "App did not settle") => {
  for (let i = 0; i < 200; i++) {
    let ready;
    await act(async () => { ready = await condition(); await new Promise(resolve => setTimeout(resolve, 5)); });
    if (ready) return;
  }
  assert.fail(`${message}: ${document.body.textContent.slice(0, 2000)}`);
};
const click = async (text) => {
  const target = [...document.querySelectorAll("button")].find(node => node.textContent === text || node.querySelector("strong")?.textContent === text);
  assert.ok(target, text); assert.equal(target.disabled, false, text);
  await act(async () => target.click());
};
const select = async (id) => {
  const target = document.querySelector('select[aria-label="Current review project"], select[aria-label="Selected project"]');
  assert.ok(target);
  await act(async () => { target.value = id; target.dispatchEvent(new window.Event("change", { bubbles: true })); });
  await waitFor(() => document.querySelector('select[aria-label="Current review project"]')?.value === id);
};
const attach = async (project, sourceFile = new File(["video"], project.source.name, { type: "video/mp4", lastModified: 100 })) => {
  const input = document.querySelector('.td-reconnect input[type="file"]'); assert.ok(input);
  Object.defineProperty(input, "files", { value: [sourceFile], configurable: true });
  await act(async () => input.dispatchEvent(new window.Event("change", { bubbles: true })));
  // Missing score predictions can retain a panel with the same visual style.
  await waitFor(() => document.querySelector(".taste-rally-desk") && !document.querySelector('.td-reconnect input[type="file"]') && document.querySelector(".rw-workspace-tabs button"));
};
const deferred = () => {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return { promise, resolve };
};

try {
  const { App } = await server.ssrLoadModule("/src/App.tsx");
  const store = await server.ssrLoadModule("/src/lib/project-store.ts");
  const { createCutDraft } = await server.ssrLoadModule("/src/lib/cut-draft.ts");
  const fixture = (id) => ({
    schemaVersion: 1, id, source: { name: `${id}.mp4`, size: 5, lastModified: 100, type: "video/mp4" },
    info: { duration: 2, width: 320, height: 240, mimeType: "video/mp4", videoCodec: "avc", canDecodeVideo: true, hasAudio: true, canDecodeAudio: true },
    analysisWindow: { start: 0, end: 2 }, roi: { x: 0, y: 0, width: 1, height: 1 },
    rallyModel: "high-recall", sideSwitchEnabled: false, status: "ready", error: null,
    analysis: { modelId: "distilled-large-recall-v1", featurePath: "local-source",
      intervals: [{ id: "R001", start: .25, end: 1.75, confidence: .9, included: true, agreement: "neural" }],
      times: new Float64Array([0]), rallyProbabilities: new Float32Array([.9]),
      featureNames: ["synthetic"], featureValues: new Float32Array([0]),
      serveProbabilities: new Float32Array([.5]), deadStateProbabilities: new Float32Array([.1]) },
    createdAt: "2026-01-01T00:00:00.000Z", updatedAt: "2026-01-01T00:00:00.000Z",
  });
  const [first, second, third] = ["synthetic-export-first", "synthetic-export-second", "synthetic-export-third"].map(fixture);
  for (const project of [first, second, third]) Object.assign(project, await store.putProject(project, { expectedSource: null }));
  probe.info = first.info;
  // Exercise the real preflight and destination setup. Stop before reading frames.
  const { exportRawQualityReel } = await server.ssrLoadModule("/src/lib/on-device/export.ts?real");
  globalThis.VideoEncoder = { async isConfigSupported(config) {
    return { supported: config.width === 320 && config.hardwareAcceleration === "no-preference" };
  } };
  globalThis.AudioEncoder = { async isConfigSupported(config) {
    return { supported: config.sampleRate === 48000 };
  } };
  const runExport = (mode = "stream-download", target) => exportRawQualityReel(
    new File([], "test.mp4"), [{ start: 0, end: 1 }],
    () => { throw new Error("Reached encoding"); }, 2, undefined, mode, { target },
  );
  const checkDestination = () => assert.rejects(runExport(), /Reached encoding/);
  const registrations = [];
  let privateFiles = 0;
  const worker = new EventTarget();
  worker.state = "activating";
  const messages = [];
  let workerPort;
  worker.postMessage = (message, [port] = []) => {
    messages.push(message);
    if (message.type !== "prepare") return;
    workerPort = port;
    const pull = () => port.postMessage({ protocol: message.protocol, type: "pull", attempt: 1 });
    port.onmessage = ({ data }) => {
      if (data.type === "chunk") pull();
      if (data.type === "close") port.postMessage({ protocol: message.protocol, type: "closed" });
      if (data.type === "close" || data.type === "error") port.close();
    };
    pull();
  };
  Object.defineProperty(navigator, "storage", { configurable: true, value: {
    async getDirectory() {
      return {
        async getFileHandle() { privateFiles++; return { createWritable: async () => new WritableStream() }; },
        async removeEntry() {},
      };
    },
  } });
  navigator.serviceWorker = { async register(url) {
    registrations.push(url.href);
    if (registrations.length === 1) throw new Error("Registration blocked");
    return { active: worker };
  } };
  probe.info = { ...first.info, width: 1920, height: 1080 };
  await assert.rejects(runExport(), /H\.264 .*1920×1080/);
  probe.info = { ...first.info, sampleRate: 12345 };
  await assert.rejects(runExport(), /AAC audio at 12345 Hz/);
  assert.equal(registrations.length, 0, "Encoder failures must precede download registration");
  assert.equal(privateFiles, 0, "Encoder failures must leave private files untouched");
  probe.info = first.info;
  const nativeTarget = { createWritable: async () => new WritableStream() };
  let pickerCalls = 0;
  window.showSaveFilePicker = async () => { pickerCalls++; return nativeTarget; };
  const native = runExport("compatible");
  assert.equal(pickerCalls, 1, "Request the picker synchronously during the click");
  await assert.rejects(native, /Reached encoding/);
  await assert.rejects(runExport("compatible", nativeTarget), /Reached encoding/);
  assert.equal(pickerCalls, 1, "Reuse an existing native target");
  delete window.showSaveFilePicker;
  assert.equal(registrations.length, 0, "Native exports bypass service worker registration");
  await checkDestination();
  assert.equal(privateFiles, 1, "Blocked worker registration falls back to private storage");
  const retry = checkDestination();
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(registrations[1], "https://example.test/editor/volleycut-export-sw.js");
  assert.equal(messages.length, 0, "Wait for activation before starting the download");
  worker.state = "activated";
  worker.dispatchEvent(new Event("statechange"));
  await retry;
  assert.equal(messages.length, 1);
  assert.equal(messages[0].type, "prepare");
  assert.equal(messages[0].fileName, "test-volleysplice.mp4");
  assert.equal(privateFiles, 1);
  probe.info = { ...first.info, width: 1920, height: 1080 };
  await assert.rejects(runExport(), /H\.264 .*1920×1080/);
  assert.equal(messages.length, 1, "A cached worker must not start a download after a failed check");
  // Port traffic alone doesn't reset Firefox's service worker idle timer.
  const { startServiceWorkerStreamDownload } = await server.ssrLoadModule("/src/lib/on-device/stream-download.ts");
  const { setInterval, clearInterval } = window;
  let heartbeatTick;
  window.setInterval = (tick, delay) => {
    assert.ok(delay > 0 && delay < 30_000);
    assert.equal(heartbeatTick, undefined);
    heartbeatTick = tick;
    return 1;
  };
  window.clearInterval = id => {
    assert.equal(id, 1);
    heartbeatTick = undefined;
  };
  try {
    for (const finish of ["close", "cancel"]) {
      const download = await startServiceWorkerStreamDownload("heartbeat.mp4");
      const prepare = messages.at(-1);
      assert.equal(prepare.type, "prepare");
      const heartbeat = { protocol: prepare.protocol, type: "heartbeat" };
      heartbeatTick();
      assert.deepEqual(messages.at(-1), heartbeat, "Send directly to the service worker");
      assert.deepEqual(receiveMessageOnPort(workerPort)?.message, heartbeat, "Keep the WebKit port heartbeat");
      if (finish === "close") await download.writable.close();
      else await download.cancel();
      assert.equal(heartbeatTick, undefined, `Stop heartbeats on ${finish}`);
    }
  } finally {
    Object.assign(window, { setInterval, clearInterval });
  }
  probe.info = first.info;
  delete globalThis.VideoEncoder;
  delete globalThis.AudioEncoder;
  delete navigator.serviceWorker;
  delete navigator.storage;
  window.localStorage.setItem(store.SELECTED_PROJECT_STORAGE_KEY, first.id);
  window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
  // Use separate projects so this exercises the actual editor lifetime, queued
  // File validation and result reload, including a trip through the setup view.
  {
    const [a, b, c, d] = ["a", "b", "c", "d"].map(id => fixture("priority-" + id));
    const output = d.analysis;
    Object.assign(d, { status: "waiting", analysis: null, servingSideEnabled: false });
    for (const project of [a, b, c, d]) {
      Object.assign(project, await store.putProject(project, { expectedSource: null }));
    }
    navigator.gpu = { requestAdapter: async () => ({ features: new Set() }) };
    const calls = [], tracking = deferred(), analysis = deferred(), exporting = deferred(), last = deferred();
    probe.insights = async (file, instance, plan, signal, report) => {
      calls.push(file.name);
      report("models"); report("video", .25);
      const resume = instance === a.instanceId ? tracking : last;
      await resume.promise;
      signal.throwIfAborted();
      report("save");
      return { first: 0, players: ["A", "B", "C", "D"], sides: [[0, ["A", "B"]]],
        peaks: new Map(), tracks: new Float32Array(0), events: [] };
    };
    probe.rally = async () => { calls.push("rallies"); await analysis.promise; return output; };
    probe.nextExport = async () => { calls.push("export"); await exporting.promise; };
    window.localStorage.setItem(store.SELECTED_PROJECT_STORAGE_KEY, a.id);
    await act(async () => root.render(React.createElement(App)));
    await waitFor(() => document.querySelector(".taste-rally-desk"));
    const panel = () => document.querySelector(".da-panel");
    const generate = async () => {
      await waitFor(() => panel()?.textContent.includes("Generate match insights"));
      await click("Generate match insights");
    };
    await attach(a); await generate();
    await waitFor(() => calls.length === 1);
    await select(b.id); await attach(b); await generate();
    await waitFor(() => panel()?.textContent.includes("Match Insights queued"));
    await act(async () => panel().querySelector("button").click());
    await generate();
    await select(c.id); await attach(c); await click("Export"); await click("Save MP4");
    const selector = document.querySelector('select[aria-label="Current review project"]');
    await act(async () => { selector.value = d.id; selector.dispatchEvent(new window.Event("change", { bubbles: true })); });
    await waitFor(() => document.body.textContent.includes("Choose original video"));
    const input = document.querySelector('input[type="file"]');
    Object.defineProperty(input, "files", { value: [new File(["video"], d.source.name, { type: "video/mp4", lastModified: 100 })] });
    await act(async () => input.dispatchEvent(new window.Event("change", { bubbles: true })));
    await waitFor(() => document.body.textContent.includes("Waiting to start"));
    await select(a.id);
    await waitFor(() => panel()?.querySelector(".da-progress"));
    assert.deepEqual(calls, [a.source.name], "Switching projects must not abort or preempt running insights");
    assert.match(document.querySelector(".rd-analysis-popover").textContent, /Match Insights/);
    const boundary = () => document.querySelector(".td-range-editor output").textContent;
    const original = boundary();
    await act(async () => document.querySelector('[aria-label="Move rally core start 0.5 seconds later"]').click());
    const edited = boundary();
    assert.notEqual(edited, original);
    await act(async () => tracking.resolve());
    await waitFor(() => calls.length === 2);
    assert.equal(calls[1], "rallies");
    await waitFor(() => panel()?.textContent.includes("4 total"));
    assert.equal(boundary(), edited, "Finishing insights must preserve edits made while tracking");
    await act(async () => analysis.resolve());
    await waitFor(() => calls.length === 3);
    assert.equal(calls[2], "export");
    await act(async () => exporting.resolve());
    await waitFor(() => calls.length === 4);
    assert.equal(calls[3], b.source.name);
    await act(async () => last.resolve());
    await waitFor(async () => await store.readReplay(b.instanceId, "result"));
    await select(b.id);
    await waitFor(() => panel()?.textContent.includes("4 total"));
    assert.equal(probe.exports.length, 1);
    // Stop an active worker after navigating away and back. Its successor
    // fails while in the background and must keep that error on its own project.
    const stopping = deferred();
    probe.insights = async (file, instance, plan, signal, report) => {
      calls.push(file.name);
      if (instance !== c.instanceId) throw new Error("Synthetic tracking error");
      report("video", .5);
      await new Promise(resolve => signal.addEventListener("abort", resolve, { once: true }));
      await stopping.promise;
      signal.throwIfAborted();
    };
    await select(c.id); await generate();
    await waitFor(() => calls.length === 5);
    await select(d.id); await generate();
    await waitFor(() => panel()?.textContent.includes("Match Insights queued"));
    await select(c.id);
    await waitFor(() => panel()?.querySelector(".da-progress"));
    await act(async () => panel().querySelector("button").click());
    assert.equal(calls.length, 5, "Wait for the cancelled worker to exit");
    await act(async () => stopping.resolve());
    await waitFor(() => calls.length === 6);
    assert.doesNotMatch(panel().textContent, /Synthetic tracking error/);
    await select(d.id);
    await waitFor(() => panel()?.textContent.includes("Synthetic tracking error"));
    assert.equal(await store.readReplay(c.instanceId, "result"), undefined);
    assert.equal(await store.readReplay(d.instanceId, "result"), undefined);
    await act(async () => root.render(null));
    for (const project of [a, b, c, d]) await store.deleteProject(project.id, project.instanceId);
    delete navigator.gpu;
    delete probe.rally;
    delete probe.insights;
    probe.exports.length = 0;
    window.localStorage.setItem(store.SELECTED_PROJECT_STORAGE_KEY, first.id);
  }
  await act(async () => root.render(React.createElement(App)));
  await waitFor(() => document.querySelector(".taste-rally-desk"));
  await attach(first); await click("Export");
  assert.equal(window.showSaveFilePicker, undefined, "Exercise the API-absent fallback through App");

  const encoding = deferred(); probe.nextExport = () => encoding.promise;
  await click("Save MP4"); await waitFor(() => probe.exports.length === 1);
  assert.equal(probe.exports[0][0].name, first.source.name);
  assert.equal(probe.exports[0][5], "stream-download");
  assert.equal(probe.exports[0][6].target, undefined);
  const videoWarning = "Using software H.264 encoding. Export will be significantly slower.";
  for (const completedSeconds of [0, 1]) {
    await act(async () => probe.exports[0][2]({
      completedSeconds, elapsedSeconds: 1, totalSeconds: 2, detail: "Encoding", videoWarning,
    }));
    assert.equal(document.querySelector('.td-export-notice[role="status"]').textContent, videoWarning);
  }
  await select(second.id); await attach(second); await click("Export"); await click("Save MP4");
  assert.equal(document.querySelector(".td-export-notice"), null, "A queued project must not inherit another export's warning");
  assert.equal(probe.exports.length, 1, "The second project stays queued during encoding");
  assert.match(document.body.textContent, /Waiting for the current video export/);
  const downloads = [];
  const originalClick = window.HTMLAnchorElement.prototype.click;
  window.HTMLAnchorElement.prototype.click = function () { downloads.push([this.download, this.href]); };
  probe.nextExport = () => ({ file: new File(["mp4"], "prepared.mp4"), fileName: "prepared.mp4" });
  await act(async () => encoding.resolve());
  await waitFor(() => probe.exports.length === 2);
  await waitFor(async () => (await store.listProjects()).filter(p => p.lastExportedAt).length === 2);
  assert.equal(probe.exports[1][0].name, second.source.name, "Queued exports retain their source project");
  assert.deepEqual(downloads, [["prepared.mp4", "blob:synthetic"]], "Deliver the private file exactly once");
  const downloadMessage = "MP4 sent to your browser. Check Downloads for the file.";
  assert.ok(document.body.textContent.includes(downloadMessage));
  window.HTMLAnchorElement.prototype.click = originalClick;

  probe.nextExport = () => { throw new Error("Synthetic encoding failure"); };
  await waitFor(() => [...document.querySelectorAll("button")].some(b => b.textContent === "Save MP4" && !b.disabled));
  await click("Save MP4");
  await waitFor(() => document.body.textContent.includes("Could not create the video: Synthetic encoding failure"));
  assert.match(document.querySelector('.td-export-notice[role="alert"]').textContent, /Synthetic encoding failure/);
  assert.equal(document.querySelector(".td-export-progress"), null, "Hide the ETA after an error");
  probe.nextExport = null;
  await click("Save MP4"); await waitFor(() => probe.exports.length === 4);
  await waitFor(() => document.body.textContent.includes(downloadMessage));

  probe.nextExport = () => { throw new DOMException("Synthetic cancel", "AbortError"); };
  await click("Save MP4"); await waitFor(() => document.body.textContent.includes("Video export was canceled."));
  probe.nextExport = null;
  const target = { createWritable: async () => new WritableStream() };
  window.showSaveFilePicker = async () => target;
  await click("Save MP4"); await waitFor(() => probe.exports.length === 6);
  assert.equal(probe.exports.at(-1)[5], "compatible");
  assert.equal(probe.exports.at(-1)[6].target, target);
  await waitFor(() => document.body.textContent.includes("Your final MP4 was saved."));

  window.showSaveFilePicker = undefined;
  const deletionHold = deferred(); probe.nextExport = () => deletionHold.promise;
  await click("Save MP4"); await waitFor(() => probe.exports.length === 7);
  await select(third.id); await attach(third); await click("Export"); await click("Save MP4");
  assert.match(document.body.textContent, /Waiting for the current video export/);
  await click("Delete");
  await waitFor(async () => !(await store.listProjects()).some(p => p.id === third.id));
  await select(first.id); await click("Export"); await click("Save MP4");
  probe.nextExport = null;
  await act(async () => deletionHold.resolve());
  await waitFor(() => probe.exports.length === 8);
  assert.equal(probe.exports.at(-1)[0].name, first.source.name, "Deleting a queued project skips its encoder and drains the next export");
  assert.equal(probe.exports.some(args => args[0].name === third.source.name), false);
  await waitFor(() => document.body.textContent.includes(downloadMessage));

  for (const race of ["fingerprint", "instance"]) {
    await act(async () => root.render(null));
    indexedDB = new IDBFactory(); window.localStorage.clear(); window.localStorage.setItem("volleysplice:review-workspace", "editor");
    const project = fixture(`synthetic-export-${race}-guard`);
    project.reviewDraft = createCutDraft({ analysisId: store.projectAnalysisId(project), recordingId: project.id,
      duration: project.info.duration, rallies: project.analysis.intervals, ignoredIntervals: [] });
    project.reviewDraft.updatedAt = new Date(Date.now() + 60000).toISOString();
    project.reviewDraft.reviewedCutIds = ["R001"];
    const blocker = fixture(`synthetic-export-${race}-blocker`);
    for (const item of [project, blocker]) Object.assign(item, await store.putProject(item, { expectedSource: null }));
    window.localStorage.setItem(store.SELECTED_PROJECT_STORAGE_KEY, blocker.id);
    window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
    await act(async () => root.render(React.createElement(App)));
    await waitFor(() => document.querySelector(".taste-rally-desk"));
    const original = new File(["video"], project.source.name, { type: "video/mp4", lastModified: 100 });
    const cached = race === "fingerprint" ? new File(["wrong"], original.name, { type: original.type, lastModified: 100 }) : original;
    const held = deferred(), started = probe.exports.length;
    probe.nextExport = () => held.promise;
    await attach(blocker); await click("Export"); await click("Save MP4");
    await waitFor(() => probe.exports.length === started + 1);
    const before = probe.exports.length;
    await select(project.id); await attach(project, cached); await click("Export");
    try {
      await click("Save MP4");
      assert.match(document.body.textContent, /Waiting for the current video export/);
      assert.equal(probe.exports.length, before, "The source-race request must remain queued");
      const current = await store.getProject(project.id);
      if (race === "fingerprint") {
        await store.putProject({ ...current, source: { ...current.source, fingerprint: await store.sourceFileFingerprint(original) } }, { expectedSource: current.source });
      } else {
        const replacement = { ...current, reviewDraft: structuredClone(current.reviewDraft) };
        delete replacement.instanceId;
        replacement.reviewDraft.scoreTracking.team1Name = "Replacement-owned review";
        await store.deleteProject(project.id, current.instanceId);
        await store.putProject(replacement, { expectedSource: null });
      }
      const expected = await store.getProject(project.id);
      probe.nextExport = null;
      await act(async () => held.resolve());
      await waitFor(() => probe.exports.length > before || /does not match|instance changed/i.test(document.body.textContent));
      assert.equal(probe.exports.length, before, `${race}: a stale queued export must be rejected BEFORE the encoder`);
      assert.match(document.body.textContent, /does not match|instance changed/i, "Source conflict must be visible");
      assert.ok(document.querySelector('.td-reconnect input[type="file"]'), "Conflicting source must be unlinked");
      assert.deepEqual(await store.getProject(project.id), expected, "Rejected export must preserve frozen analysis and reviews");
      await attach(expected, original); await click("Export"); await click("Save MP4");
      await waitFor(() => probe.exports.length === before + 1 && document.body.textContent.includes(downloadMessage));
      assert.equal(probe.exports.at(-1)[0], original, "The authoritative source remains exportable after reconnect");
      assert.deepEqual(probe.exports.at(-1)[1], [{ start: 0, end: 2, cutIds: ["R001"] }], "Source validation must preserve the frozen cut intervals");
    } finally { probe.nextExport = null; held.resolve(); }
  }
  const staleStatusFailures = [];
  for (const failureMode of ["conflict", "storage"]) {
    await act(async () => root.render(null));
    indexedDB = new IDBFactory(); window.localStorage.clear(); window.localStorage.setItem("volleysplice:review-workspace", "editor");
    const project = fixture(`synthetic-export-status-${failureMode}`);
    Object.assign(project, await store.putProject(project, { expectedSource: null }));
    window.localStorage.setItem(store.SELECTED_PROJECT_STORAGE_KEY, project.id);
    window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
    await act(async () => root.render(React.createElement(App)));
    await waitFor(() => document.querySelector(".taste-rally-desk"));
    const original = new File(["video"], project.source.name, { type: "video/mp4", lastModified: 100 });
    await attach(project, original); await click("Export");

    // Delay only the old status write's DB-open completion. Its production
    // persistence/token checks remain real; the second case injects a read error.
    const open = indexedDB.open.bind(indexedDB);
    let interceptNext = false, releaseOpen = null, settled = false, rejectOpen;
    indexedDB.open = function (...args) {
      const request = open(...args);
      if (interceptNext) {
        interceptNext = false;
        const add = request.addEventListener.bind(request);
        request.addEventListener = function (type, listener, options) {
          if (type === "error") rejectOpen = listener;
          if (type === "success") add(type, event => {
            releaseOpen = () => {
              if (failureMode === "storage") {
                Object.defineProperty(request, "error", { value: new DOMException("Synthetic delayed storage failure", "UnknownError"), configurable: true });
                rejectOpen.call(request, event); settled = true;
              } else {
                const database = request.result;
                const transaction = database.transaction.bind(database);
                database.transaction = (...transactionArgs) => {
                  const result = transaction(...transactionArgs);
                  result.addEventListener("complete", () => { settled = true; });
                  result.addEventListener("abort", () => { settled = true; });
                  return result;
                };
                listener.call(request, event);
              }
            };
          }, options);
          else add(type, listener, options);
        };
      }
      return request;
    };
    probe.nextExport = async () => { interceptNext = true; };
    try {
      await click("Save MP4"); await waitFor(() => releaseOpen !== null);
      probe.nextExport = null;
      const old = await store.getProject(project.id), recreated = { ...old };
      delete recreated.instanceId;
      await store.deleteProject(project.id, old.instanceId);
      const fresh = await store.putProject(recreated, { expectedSource: null });
      await click("Save MP4");
      await waitFor(() => document.body.textContent.includes("instance changed"));
      await attach(fresh, original);
      const expected = await store.getProject(project.id);
      await act(async () => releaseOpen()); releaseOpen = null;
      await waitFor(() => settled);
      assert.deepEqual(await store.getProject(project.id), expected, "Old status callbacks must preserve replacement storage");
      assert.equal(Boolean(document.querySelector('.td-reconnect input[type="file"]')), false,
        `${failureMode}: old status callbacks must preserve the replacement's verified source link`);
      assert.doesNotMatch(document.body.textContent, /Reopen it before saving export status|exported status could not be saved/,
        `${failureMode}: obsolete status errors must not reach the replacement review`);
    } catch (error) {
      staleStatusFailures.push(`${failureMode}: ${error.message}`);
    } finally {
      if (releaseOpen) await act(async () => releaseOpen());
      indexedDB.open = open; probe.nextExport = null;
    }
  }
  assert.deepEqual(staleStatusFailures, [], "Late export-status conflict/storage failures must be scoped to their original project instance");
  const staleDeleteFailures = [];
  for (const outcome of ["conflict", "storage", "success"]) {
    await act(async () => root.render(null));
    indexedDB = new IDBFactory(); window.localStorage.clear(); window.localStorage.setItem("volleysplice:review-workspace", "editor");
    const project = fixture(`synthetic-delete-${outcome}`);
    project.reviewDraft = createCutDraft({ analysisId: store.projectAnalysisId(project), recordingId: project.id,
      duration: project.info.duration, rallies: project.analysis.intervals, ignoredIntervals: [] });
    project.reviewDraft.updatedAt = new Date(Date.now() + 60000).toISOString();
    project.reviewDraft.scoreTracking.team1Name = "Replacement-owned review";
    Object.assign(project, await store.putProject(project, { expectedSource: null }));
    window.localStorage.setItem(store.SELECTED_PROJECT_STORAGE_KEY, project.id);
    window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
    await act(async () => root.render(React.createElement(App)));
    await waitFor(() => document.querySelector(".taste-rally-desk"));
    const original = new File(["video"], project.source.name, { type: "video/mp4", lastModified: 100 });
    await attach(project, original); await click("Export");

    // Hold the old delete's open result for failures, or its transaction-complete
    // delivery for success. Production storage and instance checks remain real.
    const open = indexedDB.open.bind(indexedDB);
    let interceptNext = true, release = null, settled = false, rejectOpen;
    indexedDB.open = function (...args) {
      const request = open(...args);
      if (!interceptNext) return request;
      interceptNext = false;
      const add = request.addEventListener.bind(request);
      request.addEventListener = function (type, listener, options) {
        if (type === "error") rejectOpen = listener;
        if (type !== "success") { add(type, listener, options); return; }
        add(type, event => {
          const deliver = () => {
            if (outcome === "storage") {
              request.result.close();
              Object.defineProperty(request, "error", { value: new DOMException("Synthetic delayed delete storage failure", "UnknownError"), configurable: true });
              rejectOpen.call(request, event); settled = true;
              return;
            }
            const database = request.result, transaction = database.transaction.bind(database);
            database.transaction = (...transactionArgs) => {
              const result = transaction(...transactionArgs);
              if (outcome === "success") {
                const addTransaction = result.addEventListener.bind(result);
                let heldCompletion = false;
                result.addEventListener = function (eventType, callback, eventOptions) {
                  if (eventType === "complete" && !heldCompletion) {
                    heldCompletion = true;
                    addTransaction(eventType, completeEvent => {
                      release = () => { callback.call(result, completeEvent); settled = true; };
                    }, eventOptions);
                  } else addTransaction(eventType, callback, eventOptions);
                };
              } else {
                result.addEventListener("complete", () => { settled = true; });
                result.addEventListener("abort", () => { settled = true; });
              }
              return result;
            };
            listener.call(request, event);
          };
          if (outcome === "success") deliver();
          else release = deliver;
        }, options);
      };
      return request;
    };
    try {
      await click("Delete"); await waitFor(() => release !== null);
      const old = await store.getProject(project.id);
      if (outcome === "success") assert.equal(old, null, "The old delete committed before completion delivery");
      else await store.deleteProject(project.id, old.instanceId);
      const recreated = { ...project }; delete recreated.instanceId;
      const fresh = await store.putProject(recreated, { expectedSource: null });
      await click("Save MP4");
      await waitFor(() => document.body.textContent.includes("instance changed"));
      await attach(fresh, original);
      const expected = await store.getProject(project.id);
      await act(async () => release()); release = null;
      await waitFor(() => settled);
      assert.deepEqual(await store.getProject(project.id), expected, "Late delete callbacks must preserve replacement storage");
      assert.ok(document.querySelector(".taste-rally-desk"), `${outcome}: replacement editor must remain open`);
      assert.equal(document.querySelector('select[aria-label="Current review project"]')?.value, project.id,
        `${outcome}: replacement project must remain selected`);
      assert.equal(Boolean(document.querySelector('.td-reconnect input[type="file"]')), false,
        `${outcome}: replacement must retain its verified source link`);
      assert.doesNotMatch(document.body.textContent, /Reopen it before deleting|Synthetic delayed delete storage failure/,
        `${outcome}: obsolete delete errors must not reach the replacement review`);
    } catch (error) {
      staleDeleteFailures.push(`${outcome}: ${error.message}`);
    } finally {
      if (release) await act(async () => release());
      indexedDB.open = open;
    }
  }
  assert.deepEqual(staleDeleteFailures, [], "Late delete conflict, storage and success callbacks must belong to their captured instance");
  console.log("App export: worker activation, private download fallback, project queue, failure/retry, cancellation, native target, deletion and source/instance races and delayed status/delete callbacks passed.");
} finally {
  await act(async () => root.unmount());
  await server.close(); dom.window.close();
  URL.createObjectURL = originalUrls.create; URL.revokeObjectURL = originalUrls.revoke;
  delete globalThis.__appExportProbe;
}

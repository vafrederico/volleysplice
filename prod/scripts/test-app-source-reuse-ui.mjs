import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { IDBFactory } from "fake-indexeddb";
import { JSDOM } from "jsdom";
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { createServer } from "vite";

// Real App setup/reuse handlers, MP4 probing, fingerprinting and persistence.
// Only WebCodecs capability queries are supplied: no decode/inference is run and
// no application module is replaced. The tiny checked-in media is synthetic.
const server = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)),
  server: { middlewareMode: true, hmr: false, ws: false }, appType: "custom" });
const dom = new JSDOM('<div id="root"></div>', { url: "https://example.test", pretendToBeVisual: true });
Object.assign(globalThis, { window: dom.window, document: dom.window.document,
  Element: dom.window.Element, HTMLElement: dom.window.HTMLElement,
  IS_REACT_ACT_ENVIRONMENT: true, indexedDB: new IDBFactory(),
  ResizeObserver: class { observe() {} disconnect() {} },
  requestAnimationFrame: callback => setTimeout(callback, 0), cancelAnimationFrame: clearTimeout });
Object.defineProperty(globalThis, "navigator", { value: dom.window.navigator, configurable: true });
let codecSupported = true;
let hardwareSupported = true;
class CodecCapabilities {
  static async isConfigSupported(config) {
    const supported = codecSupported && (hardwareSupported || config.hardwareAcceleration !== "prefer-hardware");
    return { supported, config };
  }
}
globalThis.VideoDecoder = window.VideoDecoder = CodecCapabilities;
globalThis.AudioDecoder = window.AudioDecoder = CodecCapabilities;
window.VideoFrame = class {};
window.localStorage.setItem("volleysplice:review-workspace", "editor");
window.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
window.scrollTo = () => {}; window.isSecureContext = true;
dom.window.HTMLElement.prototype.scrollIntoView = () => {};
dom.window.HTMLCanvasElement.prototype.getContext = () => null;
dom.window.HTMLMediaElement.prototype.pause = () => {};
dom.window.HTMLDialogElement.prototype.showModal = function () { this.open = true; };
dom.window.HTMLDialogElement.prototype.close = function () { this.open = false; };
const originalUrls = { create: URL.createObjectURL, revoke: URL.revokeObjectURL };
const urls = [];
URL.createObjectURL = file => { urls.push(file); return `blob:synthetic-source-${urls.length}`; };
URL.revokeObjectURL = () => {};
const root = createRoot(document.getElementById("root"));
const waitFor = async condition => {
  for (let i = 0; i < 150; i++) {
    let ready;
    await act(async () => { ready = await condition(); if (!ready) await new Promise(resolve => setTimeout(resolve, 5)); });
    if (ready) return;
  }
  assert.fail(`App did not settle: ${document.body.textContent.slice(-1500)}`);
};
const select = async id => {
  const input = document.querySelector('select[aria-label="Current review project"],select[aria-label="Selected project"]');
  assert.ok(input);
  await act(async () => { input.value = id; input.dispatchEvent(new window.Event("change", { bubbles: true })); });
};
const choose = async file => {
  const input = document.querySelector('input[type="file"][accept^="video/"]'); assert.ok(input);
  assert.ok(input.accept.split(",").includes(".hevc"), "Offer HEVC recordings in the source picker");
  Object.defineProperty(input, "files", { value: [file], configurable: true });
  await act(async () => input.dispatchEvent(new window.Event("change", { bubbles: true })));
  await waitFor(() => document.querySelector('[aria-label="Rally detection model"]'));
};
const find = async () => { const button = document.querySelector('[data-tour="source-create"]'); assert.ok(button); await act(async () => button.click()); };
try {
  const { App } = await server.ssrLoadModule("/src/App.tsx");
  const store = await server.ssrLoadModule("/src/lib/project-store.ts");
  const { openLocalMedia } = await server.ssrLoadModule("/src/lib/on-device/media.ts");
  const { createCutDraft } = await server.ssrLoadModule("/src/lib/cut-draft.ts");
  const savedProject = async id => {
    let saved;
    await act(async () => { saved = (await store.listProjects()).find(p => p.id === id); });
    return saved;
  };
  const bytes = await readFile(new URL("../../tests/fixtures/source-fingerprint-synthetic.mp4", import.meta.url));
  const changed = Buffer.from(bytes);
  const mediaPayload = changed.indexOf("mdat"); assert.ok(mediaPayload >= 0);
  changed[mediaPayload + 12] ^= 1; // Change sample content while retaining the same container/timeline metadata.
  const original = new File([bytes], "synthetic-source-reuse.mp4", { type: "video/mp4", lastModified: 100 });
  const replacement = new File([changed], original.name, { type: original.type, lastModified: original.lastModified });
  const opened = await openLocalMedia(original); const info = opened.info; opened.input.dispose();
  const other = await openLocalMedia(replacement); assert.deepEqual(other.info, info); other.input.dispose();
  const source = { ...store.projectSource(original), fingerprint: await store.sourceFileFingerprint(original) };
  assert.notEqual(await store.sourceFileFingerprint(replacement), source.fingerprint);
  const project = { schemaVersion: 1, id: store.projectId(source, info, { start: 0, end: info.duration }, "high-recall"), source, info,
    analysisWindow: { start: 0, end: info.duration }, roi: { x: 0, y: 0, width: 1, height: 1 },
    rallyModel: "high-recall", sideSwitchEnabled: false, status: "ready", error: null,
    analysis: { modelId: "distilled-large-recall-v1", featurePath: "local-source",
      intervals: [{ id: "R001", start: .1, end: .9, confidence: .9, included: true, agreement: "neural" }],
      times: new Float64Array([0]), featureNames: ["synthetic"], featureValues: new Float32Array([0]),
      rallyProbabilities: new Float32Array([.9]), serveProbabilities: new Float32Array([.1]), deadStateProbabilities: new Float32Array([.1]) },
    createdAt: "2026-01-01T00:00:00.000Z", updatedAt: "2026-01-01T00:00:00.000Z" };
  project.reviewDraft = createCutDraft({ analysisId: store.projectAnalysisId(project), recordingId: project.id,
    duration: info.duration, rallies: project.analysis.intervals, ignoredIntervals: [] });
  project.reviewDraft.reviewedCutIds = ["R001"];
  project.reviewDraft.scoreTracking.team1Name = "Retained team";
  Object.assign(project, await store.putProject(project));
  window.localStorage.setItem(store.SELECTED_PROJECT_STORAGE_KEY, project.id);
  window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
  await act(async () => root.render(React.createElement(App)));
  await waitFor(() => document.querySelector('.td-reconnect:has(input[type="file"])'));
  await select("__new__"); await waitFor(() => document.querySelector('input[type="file"][accept^="video/"]'));
  // Exercise actual setup controls, ordered source references, and the resulting probe.
  await choose(original);
  const add = async (...files) => {
    const input = [...document.querySelectorAll("input[type=file]")]
      .find(field => field.parentElement.textContent.includes("Add videos"));
    assert.ok(input.multiple);
    Object.defineProperty(input, "files", { value: files, configurable: true });
    await act(async () => input.dispatchEvent(new window.Event("change", { bubbles: true })));
  };
  const click = async label => {
    const button = [...document.querySelectorAll("button")]
      .find(node => node.getAttribute("aria-label") === label || node.textContent === label);
    assert.ok(button && !button.disabled, label);
    await act(async () => button.click());
  };
  const second = new File([bytes], "Set 2.mp4", { type: original.type });
  await add(second, new File([bytes], "Set 3.mp4"));
  assert.equal(document.querySelector('[data-tour="source-create"]'), null);
  const startButtons = n => [...document.querySelectorAll('[aria-label="Start of video ' + n + '"] button')];
  const selectedMode = n => startButtons(n).find(b => b.getAttribute("aria-pressed") === "true")?.textContent;
  assert.equal(startButtons(1).length, 0);
  assert.equal(selectedMode(2), "Append");
  await act(async () => startButtons(2)[1].click());
  await act(async () => startButtons(3)[2].click());
  assert.equal(selectedMode(2), "New set");
  assert.equal(selectedMode(3), "New match");
  await click("Move video 3 up");
  assert.equal(selectedMode(2), "New match");
  assert.equal(selectedMode(3), "New set");
  await click("Move video 3 up");
  await click("Move video 2 up");
  assert.equal(selectedMode(2), "Append");
  await click("Remove video 3");
  assert.deepEqual([...document.querySelectorAll("ol strong")].map(node => node.textContent), [second.name, original.name]);
  await add();
  await click("Remove video 2");
  await waitFor(() => document.querySelector('[data-tour="source-create"]'));
  assert.ok(document.body.textContent.includes(second.name));
  await add(original);
  let saves = 0;
  window.showSaveFilePicker = async () => { saves++; throw new Error("Unexpected pre-export write"); };
  await act(async () => startButtons(2)[1].click());
  await click("Use 2 videos");
  await waitFor(() => document.querySelector('[data-tour="source-create"]'));
  assert.equal(saves, 0);
  delete window.showSaveFilePicker;
  assert.equal(urls.at(-2), second);
  assert.equal(urls.at(-1), original);
  await add(new File([bytes], "last.mp4"));
  assert.equal(selectedMode(2), "New set");
  assert.equal(selectedMode(3), "Append");
  await click("Remove video 3");
  await click("Use 2 videos");
  await waitFor(() => document.querySelector('[data-tour="source-create"]'));
  const { recordingList, RecordingPicker } = await server.ssrLoadModule("/src/lib/on-device/recordings.ts");
  const ordered = await recordingList([second, original]);
  const marked = store.projectSource(await recordingList([second, original], undefined, undefined, undefined, [undefined, "set"]));
  assert.equal(marked.recordings[1].startMode, "set");
  const saved = store.projectSource(await recordingList([second, replacement], undefined, undefined, undefined, [undefined, "match"]));
  const reconnected = await recordingList([new File([replacement], "renamed.mp4"), second], undefined, undefined, saved.recordings);
  assert.equal(await store.sourceCanReconnectFile(saved, reconnected), true);
  const picker = new RecordingPicker();
  const part = await picker.choose([replacement], saved.recordings);
  assert.match(part.message, /1 of 2 matched/);
  assert.deepEqual(part.missing.map(item => item.name), [second.name]);
  const wrong = await picker.choose([replacement, new File(["unrelated"], second.name)], saved.recordings);
  assert.match(wrong.message, /duplicate or unrelated/);
  assert.deepEqual(wrong.missing, part.missing);
  const complete = await picker.choose([second], saved.recordings);
  assert.equal(await store.sourceCanReconnectFile(saved, complete.file), true);
  assert.deepEqual(store.projectSource(complete.file).recordings, saved.recordings);
  assert.ok((await picker.choose([second], saved.recordings)).missing, "Release partial selections after linking");
  assert.deepEqual(store.projectSource(reconnected).recordings.map(r => [r.name, r.startMode]),
    [[second.name, undefined], ["renamed.mp4", "match"]]);
  assert.equal(await store.sourceCanReconnectFile(saved, original), false);
  await assert.rejects(recordingList([second, second], undefined, undefined, saved.recordings), /Missing original video/);
  assert.notEqual(store.projectId(marked, info), store.projectId(store.projectSource(ordered), info));
  const { splitRecordingRallies } = await server.ssrLoadModule("/src/lib/on-device/recording-list.ts");
  const { restoreProjectReviewDraft } = await server.ssrLoadModule("/src/lib/review-draft-persistence.ts");
  const { scoreContext } = await server.ssrLoadModule("/src/lib/score-changes.ts");
  const recordings = [undefined, undefined, "set", "match"].map(startMode => ({ durationMs: 5000, startMode }));
  const raw = [{id:"R1",start:4,end:11,confidence:1,included:true},{id:"R2",start:17,end:19,confidence:1,included:true}];
  const rallies = splitRecordingRallies(raw, recordings);
  assert.deepEqual(rallies.map(r => [r.start, r.end]), [[4,10],[10,11],[17,19]]);
  const seed = { analysisId: "modes", recordingId: "joined", duration: 20, rallies, ignoredIntervals: [] };
  const fresh = { source: { recordings }, analysis: {} };
  const review = restoreProjectReviewDraft(fresh, seed, null);
  const tracking = review.scoreTracking;
  assert.deepEqual(tracking.scoreChanges.map(c => [c.kind, c.rallyId, c.timestamp]),
    [["set",rallies[1].id,10],["match","R2",17]]);
  assert.equal(tracking.scoreChanges[0].winner, 0);
  assert.equal(scoreContext(tracking, 12).nearTeam, 2);
  assert.equal(scoreContext(tracking, 12).set, 2);
  assert.equal(scoreContext(tracking, 18).matchNumber, 2);
  assert.equal(scoreContext(tracking, 18).set, 1);
  tracking.scoreChanges.shift();
  const reopened = restoreProjectReviewDraft({ ...fresh, reviewDraft: review }, seed, null);
  assert.deepEqual(reopened.scoreTracking.scoreChanges.map(c => c.kind), ["match"], "removed markers stay removed");
  const probe = await openLocalMedia(ordered);
  assert.ok(Math.abs(probe.info.duration - info.duration * 2) < 0.05);
  assert.equal(probe.parts.length, 2);
  assert.equal(probe.info.audioCodec, "aac");
  probe.input.dispose();
  assert.notEqual(await store.sourceFileFingerprint(ordered), await store.sourceFileFingerprint(await recordingList([original, second])));
  const firstOrder = store.projectSource(await recordingList([original, second, original]));
  const secondOrder = store.projectSource(await recordingList([original, original, second]));
  assert.equal(firstOrder.name, secondOrder.name);
  assert.equal(firstOrder.size, secondOrder.size);
  assert.notEqual(store.projectId(firstOrder, info), store.projectId(secondOrder, info));
  console.log("Source order, removal, no intermediate save, and combined duration passed.");
  const immutableBefore = await savedProject(project.id);
  await choose(replacement);
  const beforeRejectedReuse = urls.length;
  await find();
  await waitFor(() => document.body.textContent.includes("does not match"));
  assert.equal(document.querySelector('select[aria-label="Selected project"]').value, "__new__");
  assert.equal(urls.length, beforeRejectedReuse, "Rejected setup reuse must not link the candidate to the saved project");
  assert.deepEqual(await savedProject(project.id), immutableBefore, "Rejected setup reuse must not overwrite saved identity, analysis or review");
  await select(project.id); await waitFor(() => document.querySelector('.td-reconnect:has(input[type="file"])'));
  await act(async () => document.querySelector(".rw-workspace-tabs button:last-child").click());
  assert.equal([...document.querySelectorAll("button")].find(b => b.textContent === "Reconnect source for MP4").disabled, true);

  // The same setup with verified bytes reopens the immutable project, without inference.
  await select("__new__"); await waitFor(() => document.querySelector('input[type="file"][accept^="video/"]'));
  await choose(original); await find();
  await waitFor(() => document.querySelector('select[aria-label="Current review project"]')?.value === project.id && !document.querySelector('.td-reconnect:has(input[type="file"])'));
  const verifiedSaved = await savedProject(project.id);
  assert.deepEqual(verifiedSaved.analysis, project.analysis);
  assert.deepEqual(verifiedSaved.reviewDraft.reviewedCutIds, ["R001"]);
  assert.equal(verifiedSaved.reviewDraft.scoreTracking.team1Name, "Retained team");
  await act(async () => document.querySelector(".rw-workspace-tabs button:last-child").click());
  assert.equal([...document.querySelectorAll("button")].find(b => b.textContent === "Save MP4").disabled, false);

  // Legacy records retain their prior metadata-only contract through the setup path.
  await act(async () => root.render(null));
  const legacy = structuredClone(project); delete legacy.source.fingerprint;
  await store.deleteProject(project.id, (await store.getProject(project.id)).instanceId);
  Object.assign(legacy, await store.putProject(legacy, { expectedSource: null }));
  await act(async () => root.render(React.createElement(App)));
  await waitFor(() => document.querySelector('.td-reconnect:has(input[type="file"])'));
  await select("__new__"); await waitFor(() => document.querySelector('input[type="file"][accept^="video/"]'));
  await choose(original); await find();
  await waitFor(() => document.querySelector('select[aria-label="Current review project"]')?.value === project.id && !document.querySelector('.td-reconnect:has(input[type="file"])'));
  assert.equal((await savedProject(project.id)).source.fingerprint, undefined);

  // Requeue a saved fingerprinted waiting project through real setup. The
  // validation read succeeds; later source reads fail before any inference.
  await act(async () => root.render(null));
  const waiting = { ...project, instanceId: legacy.instanceId, analysis: null, status: "waiting", error: "Reconnect to resume." };
  Object.assign(waiting, await store.putProject(waiting));
  const waitingBefore = await savedProject(project.id);
  await act(async () => root.render(React.createElement(App)));
  await waitFor(() => document.body.textContent.includes("Choose original video"));
  await select("__new__");
  const transient = new File([bytes], original.name, { type: original.type, lastModified: original.lastModified });
  await choose(transient);
  let reads = 0;
  Object.defineProperty(transient, "slice", { value: (...args) => {
    if (++reads > 1) throw new Error("Synthetic source became unreadable after validation");
    return original.slice(...args);
  } });
  const waitForFailure = async previousUpdatedAt => {
    let failed;
    await waitFor(async () => {
      failed = (await store.listProjects()).find(p => p.id === project.id);
      return failed?.status === "error" && failed.updatedAt !== previousUpdatedAt &&
        [...document.querySelectorAll("button")].some(b => b.textContent === "Try again");
    });
    assert.equal(failed.id, waitingBefore.id);
    assert.equal(failed.createdAt, waitingBefore.createdAt);
    assert.deepEqual(failed.source, source, "Requeue or failed inference must never downgrade the verified source identity");
    assert.deepEqual(failed.reviewDraft, waitingBefore.reviewDraft);
    return failed;
  };
  await find();
  let failed = await waitForFailure(waitingBefore.updatedAt);
  assert.ok(reads > 1, "The production source read after setup validation must actually fail");
  assert.match(failed.error, /unreadable after validation/);

  // Rerunning an already linked failed project also retains its identity.
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 5));
    [...document.querySelectorAll("button")].find(b => b.textContent === "Try again").click();
  });
  failed = await waitForFailure(failed.updatedAt);

  // A complete App remount clears source links, not the persisted authority.
  await act(async () => root.render(null));
  await act(async () => root.render(React.createElement(App)));
  await waitFor(() => document.body.textContent.includes("Choose original video"));
  const attachPending = async file => {
    const input = document.querySelector('input[type="file"][accept^="video/"]'); assert.ok(input);
    Object.defineProperty(input, "files", { value: [file], configurable: true });
    await act(async () => input.dispatchEvent(new window.Event("change", { bubbles: true })));
  };
  const beforeWrong = urls.length;
  await attachPending(replacement);
  await waitFor(() => document.body.textContent.includes("does not match"));
  assert.equal(urls.length, beforeWrong, "Reload must not accept replacement bytes via a downgraded metadata identity");
  assert.deepEqual((await savedProject(project.id)).source, source);

  // Correct bytes retry through the pending-project chooser. The capability
  // stub then rejects decoding during real probing, so no assets/inference run.
  codecSupported = false;
  await attachPending(original);
  failed = await waitForFailure(failed.updatedAt);
  assert.match(failed.error, /cannot decode H\.264 with hardware or software/);
  assert.equal(urls.length, beforeWrong + 1);
  assert.equal(urls.at(-1), original);

  // The setup path must also preserve identity when requeuing an error record.
  codecSupported = true;
  hardwareSupported = false;
  await select("__new__"); await choose(original);
  assert.match(document.body.textContent, /Using software H\.264 decoding .*Analysis will be significantly slower/);
  codecSupported = false;
  await find();
  await waitForFailure(failed.updatedAt);

  // Retaining an existing hash must not disable first-time fingerprinting for
  // genuine legacy records. The actual run upgrades identity before probing.
  await act(async () => root.render(null));
  await store.deleteProject(project.id, (await store.getProject(project.id)).instanceId);
  await store.putProject({ ...waiting, source: store.projectSource(original) }, { expectedSource: null });
  codecSupported = true;
  hardwareSupported = true;
  await act(async () => root.render(React.createElement(App)));
  await waitFor(() => document.body.textContent.includes("Choose original video"));
  await select("__new__"); await choose(original);
  assert.doesNotMatch(document.body.textContent, /significantly slower/);
  codecSupported = false;
  await find();
  await waitFor(async () => {
    const upgraded = (await store.listProjects()).find(p => p.id === project.id);
    return upgraded?.status === "error" && upgraded.source.fingerprint === source.fingerprint;
  });
  assert.deepEqual((await savedProject(project.id)).source, source);
  console.log("App setup/requeue: wrong bytes rejected; verified/legacy reuse, waiting/error requeue, read failure, rerun, reload and valid retry preserve IDs, source identity, analysis/reviews and MP4 gates.");
} finally {
  await act(async () => root.unmount()); await server.close(); dom.window.close();
  URL.createObjectURL = originalUrls.create; URL.revokeObjectURL = originalUrls.revoke;
}

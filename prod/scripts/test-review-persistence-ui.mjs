import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { IDBFactory } from "fake-indexeddb";
import { JSDOM } from "jsdom";
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { createServer } from "vite";

// Exercise the real editor and its persistence hook without serving the app.
const server = await createServer({
  root: fileURLToPath(new URL("..", import.meta.url)),
  resolve: { dedupe: ["react", "react-dom"] },
  server: { middlewareMode: true, hmr: false },
  appType: "custom",
});
const dom = new JSDOM('<div id="root"></div>', {
  url: "https://example.test",
  pretendToBeVisual: true,
});
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  Element: dom.window.Element,
  HTMLElement: dom.window.HTMLElement,
  IS_REACT_ACT_ENVIRONMENT: true,
  indexedDB: new IDBFactory(),
  ResizeObserver: class {
    observe() {}
    disconnect() {}
  },
  requestAnimationFrame: (callback) => setTimeout(callback, 0),
  cancelAnimationFrame: clearTimeout,
});
Object.defineProperty(globalThis, "navigator", {
  value: dom.window.navigator,
  configurable: true,
});
window.localStorage.setItem("volleysplice:review-workspace", "editor");
window.matchMedia = () => ({
  matches: false,
  addEventListener() {},
  removeEventListener() {},
});
window.scrollTo = () => {};
dom.window.HTMLElement.prototype.scrollIntoView = () => {};
dom.window.HTMLCanvasElement.prototype.getContext = () => null;
dom.window.HTMLMediaElement.prototype.load = () => {};
dom.window.HTMLMediaElement.prototype.pause = () => {};
dom.window.HTMLDialogElement.prototype.showModal = function () {
  this.open = true;
};
dom.window.HTMLDialogElement.prototype.close = function () {
  this.open = false;
  this.dispatchEvent(new dom.window.Event("close"));
};
const root = createRoot(document.getElementById("root"));
const realSetItem = dom.window.Storage.prototype.setItem;
const database = globalThis.indexedDB;
const realCreateObjectURL = URL.createObjectURL;
const realAnchorClick = dom.window.HTMLAnchorElement.prototype.click;
const button = (text) =>
  [...document.querySelectorAll("button")].find(
    (node) => node.textContent === text || node.querySelector("strong")?.textContent === text,
  );
const click = async (text) => {
  const target = button(text) ?? (text === "Review" ? button("Editor") : null);
  assert.ok(target, text);
  await act(async () => target.click());
};
const waitFor = async (condition) => {
  for (let i = 0; i < 100; i += 1) {
    if (condition()) return;
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 5));
    });
  }
  assert.ok(condition(), "UI did not settle");
};

try {
  const { useDesignReview } = await server.ssrLoadModule(
    "/src/designs/useDesignReview.ts",
  );
  const { RallyDesk } = await server.ssrLoadModule(
    "/src/designs/taste/index.tsx",
  );
  const { putProject, listProjects, projectAnalysisId } =
    await server.ssrLoadModule("/src/lib/project-store.ts");
  const { buildFinalCutIntervals, createCutDraft } = await server.ssrLoadModule(
    "/src/lib/cut-draft.ts",
  );
  const project = {
    schemaVersion: 1,
    id: "ui-review-fixture",
    source: {
      name: "match.mp4",
      size: 1000,
      lastModified: 100,
      type: "video/mp4",
    },
    info: {
      duration: 60,
      width: 1920,
      height: 1080,
      mimeType: "video/mp4",
      videoCodec: "avc",
      canDecodeVideo: true,
      hasAudio: true,
      canDecodeAudio: true,
    },
    analysisWindow: { start: 0, end: 60 },
    roi: { x: 0, y: 0, width: 1, height: 1 },
    status: "ready",
    error: null,
    analysis: {
      modelId: "distilled-large-recall-v1",
      featurePath: "local-source",
      intervals: [
        {
          id: "R001",
          start: 10,
          end: 20,
          confidence: 0.5,
          included: true,
          agreement: "neural",
        },
      ],
      times: new Float64Array([0]),
      rallyProbabilities: new Float32Array([0.5]),
      serveProbabilities: new Float32Array([0.5]),
      deadStateProbabilities: new Float32Array([0.5]),
    },
    createdAt: "2026-01-01T00:00:00.000Z",
    updatedAt: "2026-01-01T00:00:00.000Z",
  };
  const seed = {
    analysisId: projectAnalysisId(project),
    recordingId: project.id,
    duration: 60,
    rallies: project.analysis.intervals,
    ignoredIntervals: [],
  };
  let key;
  // A v15 draft never persisted the final-video choice. Preview off must not
  // change its historical final-video default of on.
  project.reviewDraft = { ...createCutDraft(seed), version: 15, renderScoreOverlay: false };
  delete project.reviewDraft.renderScoreOnFinalVideo;
  project.reviewDraft.cuts[0].editableGroupId = "split:synthetic-retained";
  const sourceFile = new File([], "match.mp4", { type: "video/mp4" });
  const exports = [];
  const queueVideoExport = (request) => exports.push(request);
  let readyReview;
  let feedbackAnalysis;
  function Editor({ savedProject, Desk = RallyDesk, connected = true }) {
    const projects = React.useMemo(() => [savedProject], [savedProject]);
    const review = useDesignReview({
      projects,
      projectId: savedProject.id,
      sourceFile: connected ? sourceFile : null,
      videoUrl: connected ? "blob:synthetic-review-source" : null,
      onQueueVideoExport: queueVideoExport,
      productAnalysis: feedbackAnalysis,
    });
    if (review.state === "ready") readyReview = review;
    return review.state === "ready"
      ? React.createElement(Desk, { review })
      : React.createElement(
          "p",
          { role: "status" },
          review.message ?? "Loading",
        );
  }
  Object.assign(project, await putProject(project));
  const { projectDraftStorageKey } = await server.ssrLoadModule("/src/lib/review-draft-persistence.ts");
  key = projectDraftStorageKey(seed.analysisId, project.instanceId);
  window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
  await act(async () =>
    root.render(React.createElement(Editor, { savedProject: project })),
  );
  await waitFor(() => window.localStorage.getItem(key));
  assert.equal(JSON.parse(window.localStorage.getItem(key)).cuts[0].editableGroupId, "split:synthetic-retained");
  const scoreCheckbox = (text) => {
    const label = [...document.querySelectorAll("label")].find(
      (node) => node.textContent.includes(text),
    );
    assert.ok(label, text);
    return label.querySelector('input[type="checkbox"]');
  };
  await click("Export");
  assert.equal(scoreCheckbox("Render score on final video").checked, true);
  await click("Save MP4");
  assert.ok(exports.at(-1).scoreOverlay, "legacy preview off still exports score");
  await act(async () => scoreCheckbox("Render score on final video").click());
  await waitFor(() => JSON.parse(window.localStorage.getItem(key)).renderScoreOnFinalVideo === false);
  let savedScoreProject;
  await act(async () => { [savedScoreProject] = await listProjects(); });
  assert.equal(savedScoreProject.reviewDraft.renderScoreOnFinalVideo, false);
  assert.equal(savedScoreProject.reviewDraft.renderScoreOverlay, false);

  // Fully unmount and reopen from IndexedDB, with no local draft fallback.
  await act(async () => root.render(null));
  window.localStorage.clear();
  window.localStorage.setItem("volleysplice:review-workspace", "editor");
  window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
  await act(async () => root.render(React.createElement(Editor, { savedProject: savedScoreProject })));
  await waitFor(() => button("Export"));
  const checkScoreMenu = async (summary) => {
    await act(async () => document.querySelector(".sm-trigger").click());
    const menu = document.querySelector(".sm-panel[open]");
    assert.equal(menu.querySelector('[role="switch"]').getAttribute("aria-checked"),"true");
    assert.equal(menu.querySelector(".sm-switch small").textContent, summary);
    await act(async () => menu.querySelector('[aria-label="Close"]').click());
  };
  await checkScoreMenu("Review only");
  await click("Export");
  assert.equal(scoreCheckbox("Render score on final video").checked, false);
  await click("Save MP4");
  assert.equal(exports.at(-1).scoreOverlay, undefined, "opening the menu preserves separate output preferences");
  await act(async () => scoreCheckbox("Render score on final video").click());
  await click("Save MP4");
  assert.ok(exports.at(-1).scoreOverlay, "checking the final-video option restores its export overlay");
  // Final-video preferences participate in the editor's normal undo/redo.
  await click("Review");
  await act(async () => window.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true })));
  await click("Export");
  assert.equal(scoreCheckbox("Render score on final video").checked, false);
  await click("Review");
  await act(async () => window.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key: "y", ctrlKey: true, bubbles: true })));
  await click("Export");
  assert.equal(scoreCheckbox("Render score on final video").checked, true);
  await click("Review");
  await click("Remove rally");
  await waitFor(
    () =>
      JSON.parse(window.localStorage.getItem(key)).cuts[0].included === false,
  );
  let reloaded;
  await act(async () => {
    [reloaded] = await listProjects();
  });
  assert.equal(reloaded.reviewDraft.cuts[0].included, false);
  assert.equal(reloaded.reviewDraft.cuts[0].editableGroupId, "split:synthetic-retained");
  await act(async () =>
    root.render(
      React.createElement(Editor, { key: "reload", savedProject: reloaded }),
    ),
  );
  await waitFor(() =>
    document.querySelector('button[title^="R001 · Removed rally"]'),
  );

  dom.window.Storage.prototype.setItem = function (storageKey, value) {
    if (storageKey.startsWith("volleycut:"))
      throw new DOMException("Full", "QuotaExceededError");
    return realSetItem.call(this, storageKey, value);
  };
  globalThis.indexedDB = {
    open() {
      throw new Error("Unavailable");
    },
  };
  await click("Keep rally");
  await waitFor(() => document.querySelector(".rd-storage-alert"));
  assert.match(
    document.querySelector('[role="alert"]').textContent,
    /not saved.*Export a project backup/,
  );
  assert.equal(
    JSON.parse(window.localStorage.getItem(key)).cuts[0].included,
    false,
  );
  const closing = new dom.window.Event("beforeunload", { cancelable: true });
  window.dispatchEvent(closing);
  assert.equal(closing.defaultPrevented, true);

  dom.window.Storage.prototype.setItem = realSetItem;
  globalThis.indexedDB = database;
  await click("Remove rally");
  await waitFor(() => !document.querySelector(".rd-storage-alert"));
  const savedClosing = new dom.window.Event("beforeunload", {
    cancelable: true,
  });
  window.dispatchEvent(savedClosing);
  assert.equal(savedClosing.defaultPrevented, false);

  // A slow success from a previous edit must not hide the latest failure.
  const pending = [];
  const deferredReview = {
    ...readyReview,
    saveDraft: () => new Promise((resolve) => pending.push(resolve)),
  };
  await act(async () =>
    root.render(
      React.createElement(RallyDesk, {
        key: "deferred",
        review: deferredReview,
      }),
    ),
  );
  await waitFor(() => pending.length === 1);
  await click("Keep rally");
  assert.equal(pending.length, 2);
  await act(async () =>
    pending[1]({ saved: false, message: "Latest edit is not saved" }),
  );
  await act(async () =>
    pending[0]({ saved: true, message: "Earlier edit saved" }),
  );
  assert.equal(
    document.querySelector(".rd-storage-alert").textContent,
    "Latest edit is not saved",
  );

  // Imported highlight-only reviews must retain footage through the real editor's
  // immediate autosave. A deliberate active-level change opts into removal.
  const cleanupDraft = { ...createCutDraft(seed), suppressionInitialBehavior: "highlight-only",
    cuts: createCutDraft(seed).cuts.map(cut => ({ ...cut, agreement: "both-models" })) };
  const suggestion = { id: "cleanup-1", logicalId: "cleanup-1", suppressionEventId: "S1", start: 12, end: 13,
    score: .95, sourceProductionIds: ["R001"], eligiblePolicyIds: ["conservative", "balanced", "aggressive"] };
  const cleanupSuppression = { suggestions: [suggestion] };
  let savedCleanup;
  const mountCleanup = async (name, draft, suggestions = [suggestion]) => {
    savedCleanup = undefined;
    const cleanupReview = { ...readyReview, projectId: `cleanup-${name}`, productAnalysis: null, draft, modelDraft: draft,
      suppression: { suggestions }, cleanupSuggestions: suggestions.map(item => ({ ...item, cutId: null, decision: "pending" })),
      saveDraft: async next => { savedCleanup = next; return { saved: true, message: "Saved" }; } };
    await act(async () => root.render(React.createElement(RallyDesk, { key: name, review: cleanupReview })));
    await waitFor(() => savedCleanup);
  };
  const cleanupNavigation = () => [...document.querySelectorAll('.td-review-shortcuts button')]
    .find(node => node.textContent.includes("Review clean"));
  const navigateCleanup = async (id, retained) => {
    const target = cleanupNavigation();
    assert.ok(target && !target.disabled, "pending cleanup navigation is available");
    assert.equal(target.querySelector("span").textContent, "Review cleanup flags");
    const before = structuredClone(savedCleanup);
    await act(async () => target.click());
    const message = document.querySelector(".rd-sidebar-tool-status").textContent;
    assert.ok(message.startsWith(`${id} is flagged for automatic cleanup review`), message);
    assert.ok(message.includes(retained ? "has footage retained in the final cut" : "is currently excluded from the final cut"), message);
    assert.deepEqual(savedCleanup, before, "review navigation does not edit the cut or decisions");
  };
  const checkCleanupReadiness = async (pending) => {
    await click("Export");
    const row = [...document.querySelectorAll(".td-readiness li")]
      .find(node => node.querySelector("strong")?.textContent === "Automatic cleanup");
    assert.ok(row);
    assert.equal(row.querySelector("span").textContent, pending === 0 ? "Every suggestion reviewed"
      : `${pending} flagged ${pending === 1 ? "suggestion awaits" : "suggestions await"} review`);
    assert.equal(row.hasAttribute("data-ready"), pending === 0);
    await click("Review");
  };
  const cleanupIntervals = () => buildFinalCutIntervals(savedCleanup, cleanupSuppression);
  const retainedRally = [{ start: 8, end: 22, cutIds: ["R001"] }];
  const undoCleanup = async (key) => {
    await act(async () => window.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key, ctrlKey: true, bubbles: true })));
  };
  await mountCleanup("highlight-only", cleanupDraft);
  assert.equal(savedCleanup.suppressionInitialBehavior, "highlight-only");
  assert.deepEqual(cleanupIntervals(), retainedRally, "mount/autosave retains the exact highlighted footage");
  await navigateCleanup("R001", true);
  await checkCleanupReadiness(1);
  await click("Remove rally");
  assert.deepEqual(cleanupIntervals(), []);
  assert.equal(savedCleanup.suppressionDecisionOverrides["rally:R001"], "suppress");
  assert.equal(document.querySelector('.td-suppression-review').dataset.state, "excluded");
  await checkCleanupReadiness(0);
  await undoCleanup("z");
  assert.deepEqual(cleanupIntervals(), retainedRally);
  await navigateCleanup("R001", true);
  await checkCleanupReadiness(1);
  await undoCleanup("y");
  assert.deepEqual(cleanupIntervals(), []);
  await checkCleanupReadiness(0);
  await click("Keep rally");
  assert.deepEqual(cleanupIntervals(), retainedRally);
  assert.equal(savedCleanup.suppressionDecisionOverrides["rally:R001"], "keep");
  assert.equal(document.querySelector('.td-suppression-review').dataset.state, "kept");
  await checkCleanupReadiness(0);

  // Each fresh component must explain the effective cut, including explicit
  // overrides of the initial behavior and retained manual/touched footage.
  const removalDraft = { ...cleanupDraft, suppressionInitialBehavior: "disable-initially" };
  const cleanupCases = [
    { name: "automatic-removal", draft: removalDraft, expected: [], pending: 1 },
    { name: "touched-retained", draft: { ...removalDraft, userTouchedCutIds: ["R001"] }, expected: retainedRally, pending: 1 },
    { name: "manual-retained", draft: { ...removalDraft, cuts: removalDraft.cuts.map(cut => ({ ...cut, origin: "manual" })) }, expected: retainedRally, pending: 1 },
    { name: "ineligible-retained", draft: { ...removalDraft, selectedSuppressionPolicy: "conservative" },
      suggestions: [{ ...suggestion, eligiblePolicyIds: ["aggressive"] }], expected: retainedRally, pending: 0 },
    { name: "highlight-rally-suppress", draft: { ...cleanupDraft, suppressionDecisionOverrides: { "rally:R001": "suppress" } }, expected: [], pending: 0 },
    { name: "highlight-event-suppress", draft: { ...cleanupDraft, suppressionDecisionOverrides: { "cleanup-1": "suppress" } }, expected: [], pending: 0 },
    { name: "rally-keep", draft: { ...removalDraft, suppressionDecisionOverrides: { "rally:R001": "keep" } }, expected: retainedRally, pending: 0 },
    { name: "event-keep", draft: { ...removalDraft, suppressionDecisionOverrides: { "cleanup-1": "keep" } }, expected: retainedRally, pending: 0 },
    { name: "rally-keep-over-event-suppress", draft: { ...removalDraft, suppressionDecisionOverrides: { "rally:R001": "keep", "cleanup-1": "suppress" } }, expected: retainedRally, pending: 0 },
    { name: "rally-suppress-over-event-keep", draft: { ...cleanupDraft, suppressionDecisionOverrides: { "rally:R001": "suppress", "cleanup-1": "keep" } }, expected: [], pending: 0 },
    { name: "partial-removal", draft: { ...removalDraft, suppressionScopeOverrides: { "cleanup-1": "veto-region" } },
      expected: [{ start: 8, end: 12, cutIds: ["R001"] }, { start: 13, end: 22, cutIds: ["R001"] }], pending: 1 },
    { name: "pending-with-explicit-event-removal", draft: { ...cleanupDraft, suppressionDecisionOverrides: { "cleanup-2": "suppress" } },
      suggestions: [suggestion, { ...suggestion, id: "cleanup-2", logicalId: "cleanup-2", start: 14, end: 15 }], expected: [], pending: 1 },
  ];
  for (const { name, draft, suggestions = [suggestion], expected, pending } of cleanupCases) {
    await mountCleanup(name, draft, suggestions);
    assert.deepEqual(buildFinalCutIntervals(savedCleanup, { suggestions }), expected, name);
    assert.equal(cleanupNavigation().disabled, pending === 0, name);
    if (pending) await navigateCleanup("R001", expected.length > 0);
    await checkCleanupReadiness(pending);
    assert.deepEqual(buildFinalCutIntervals(savedCleanup, { suggestions }), expected, `${name}: review preserves geometry`);
  }

  const secondSuggestion = { ...suggestion, id: "cleanup-2", logicalId: "cleanup-2", start: 32, end: 33, sourceProductionIds: ["R002"] };
  const mixedSuggestions = [suggestion, secondSuggestion];
  await mountCleanup("mixed-pending", { ...removalDraft, userTouchedCutIds: ["R001"],
    cuts: [...removalDraft.cuts, { ...removalDraft.cuts[0], id: "R002", coreStart: 30, coreEnd: 40, keepStart: 28, keepEnd: 42 }] }, mixedSuggestions);
  assert.deepEqual(buildFinalCutIntervals(savedCleanup, { suggestions: mixedSuggestions }), retainedRally);
  await checkCleanupReadiness(2);
  await navigateCleanup("R002", false);
  await navigateCleanup("R001", true);

  await mountCleanup("cleanup-level-undo", cleanupDraft);
  const settings = document.querySelector('button[aria-label="Final cut settings"]');
  assert.ok(settings);
  await act(async () => settings.click());
  const cleanupSelect = [...document.querySelectorAll("label")].find(label => label.textContent.includes("Automatic cleanup"))?.querySelector("select");
  assert.ok(cleanupSelect);
  await act(async () => { cleanupSelect.value = "light"; cleanupSelect.dispatchEvent(new dom.window.Event("change", { bubbles: true })); });
  await waitFor(() => savedCleanup.suppressionInitialBehavior === "disable-initially");
  assert.deepEqual(cleanupIntervals(), []);
  await click("Done");
  await navigateCleanup("R001", false);
  await checkCleanupReadiness(1);
  await undoCleanup("z");
  assert.equal(savedCleanup.suppressionInitialBehavior, "highlight-only");
  assert.deepEqual(cleanupIntervals(), retainedRally);
  await navigateCleanup("R001", true);
  await checkCleanupReadiness(1);
  await undoCleanup("y");
  assert.equal(savedCleanup.suppressionInitialBehavior, "disable-initially");
  assert.deepEqual(cleanupIntervals(), []);
  await navigateCleanup("R001", false);
  await checkCleanupReadiness(1);
  console.log(`Cleanup UI: ${cleanupCases.length + 3} real-component scenarios passed, including mixed pending flags, explicit decisions, partial removal and undo/redo; exact cut geometry preserved.`);

  const invalid = {
    ...createCutDraft(seed),
    sourceRevision: "incompatible-revision",
    updatedAt: "2099-01-01T00:00:00.000Z",
  };
  const raw = JSON.stringify(invalid);
  window.localStorage.setItem(key, raw);
  await putProject({ ...project, reviewDraft: invalid });
  await act(async () =>
    root.render(
      React.createElement(Editor, {
        key: "incompatible",
        savedProject: { ...project, reviewDraft: invalid },
      }),
    ),
  );
  await waitFor(() => document.body.textContent.includes("preserved"));
  assert.equal(window.localStorage.getItem(key), raw);
  assert.deepEqual((await listProjects())[0].reviewDraft, invalid);
  assert.equal(
    button("Keep rally"),
    undefined,
    "No fresh editor may autosave over incompatible edits",
  );

  // Import a portable bundle into the actual editor, then export it through the UI.
  const { createModelFeedbackBundle } = await server.ssrLoadModule("/src/lib/model-feedback.ts");
  const { importModelFeedbackProject } = await server.ssrLoadModule("/src/lib/model-feedback-import.ts");
  const ui = JSON.parse(readFileSync(new URL("../../tests/fixtures/portable-review-preferences.json", import.meta.url), "utf8")).portableUi;
  feedbackAnalysis = {
    id: seed.analysisId, recordingId: project.id, kind: "model",
    modelId: project.analysis.modelId, duration: 60,
    analysisWindow: project.analysisWindow, width: 1920, height: 1080,
    sourceFilename: project.source.name, source: project.source,
    mediaInfo: { ...project.info, rotation: 0, videoCodecString: null,
      audioCodec: null, sampleRate: null, channels: null },
    roi: project.roi, runtimeVariant: "libswresample-wasm-v1", videoUrl: null,
    rallies: project.analysis.intervals, ignoredIntervals: [], features: null,
    inferenceTimes: project.analysis.times,
    probabilities: { rally: project.analysis.rallyProbabilities,
      serve: project.analysis.serveProbabilities, deadState: project.analysis.deadStateProbabilities },
  };
  const bundle = createModelFeedbackBundle(feedbackAnalysis, createCutDraft(seed), []);
  bundle.corrections.ui = ui;
  bundle.editorPreferences.renderScoreOnFinalVideo = false; // Canonical v1 wins.
  const imported = importModelFeedbackProject(JSON.stringify(bundle)).project;
  feedbackAnalysis = { ...feedbackAnalysis, id: projectAnalysisId(imported), recordingId: imported.id };
  await act(async () => root.render(null));
  window.localStorage.clear();
  window.localStorage.setItem("volleysplice:review-workspace", "editor");
  window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
  window.localStorage.setItem("volleysplice:export:fade-scores", "false");
  Object.assign(imported, await putProject(imported, { expectedSource: null }));
  const portableKey = projectDraftStorageKey(projectAnalysisId(imported), imported.instanceId);
  await act(async () => root.render(React.createElement(Editor, { key: "portable", savedProject: imported })));
  await waitFor(() => window.localStorage.getItem(portableKey));
  const speed = () => document.querySelector('select[aria-label="Playback speed"]');
  const selectValue = async (select, value) => {
    assert.ok(select);
    await act(async () => {
      select.value = value;
      select.dispatchEvent(new dom.window.Event("change", { bubbles: true }));
    });
  };
  assert.equal(speed().value, "1.5");
  assert.equal(document.querySelector("video").playbackRate, 1.5);
  await checkScoreMenu("Export only");
  assert.equal(scoreCheckbox("Play final cut").checked, true);
  let portableDraft = JSON.parse(window.localStorage.getItem(portableKey));
  assert.equal(portableDraft.fadeScoreOverlay, true, "project fade overrides device preference");
  assert.equal(portableDraft.confidenceReviewThreshold, .73);
  assert.deepEqual(portableDraft.reviewedCutIds, ["R001"]);
  await selectValue(speed(), "2");
  await click("Export");
  assert.equal(scoreCheckbox("Render score on final video").checked, true);
  const visibility = () => [...document.querySelectorAll("label")]
    .find((node) => node.textContent.includes("Score visibility"))?.querySelector("select");
  assert.equal(visibility().value, "fade");
  await click("Save MP4");
  assert.equal(exports.at(-1).scoreOverlay.renderPointTimeline, true);
  assert.equal(exports.at(-1).scoreOverlay.fadeScoreOverlay, true);
  await selectValue(visibility(), "always");
  await click("Review");
  await act(async () => window.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true })));
  assert.equal(speed().value, "2", "review undo keeps the latest transport speed");
  assert.equal(scoreCheckbox("Play final cut").checked, true);
  await click("Export");
  assert.equal(visibility().value, "fade", "undo restores historical project fade");
  let downloaded;
  URL.createObjectURL = (blob) => { downloaded = blob; return "blob:synthetic-project-export"; };
  dom.window.HTMLAnchorElement.prototype.click = () => {};
  await act(async () => document.querySelector('input[name="taste-export-kind"][value="feedback"]').click());
  await click("Save project");
  const reexported = JSON.parse(await downloaded.text());
  assert.deepEqual(reexported.corrections.ui, { ...ui, preferences: { ...ui.preferences, playbackRate: 2 } });
  assert.equal(reexported.editorPreferences.renderScoreOnFinalVideo, true);
  const reimported = importModelFeedbackProject(JSON.stringify(reexported)).project.importedFeedback.initialDraft;
  assert.equal(reimported.playbackRate, 2);
  assert.deepEqual(reimported.portableUi.preferences.chapterOptions, ui.preferences.chapterOptions);
  let portableSaved;
  await act(async () => { portableSaved = (await listProjects()).find((value) => value.id === imported.id); });
  await act(async () => root.render(null));
  window.localStorage.clear();
  window.localStorage.setItem("volleysplice:review-workspace", "editor");
  window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
  window.localStorage.setItem("volleysplice:export:fade-scores", "false");
  await act(async () => root.render(React.createElement(Editor, { key: "portable-reopen", savedProject: portableSaved })));
  await waitFor(() => window.localStorage.getItem(portableKey));
  assert.equal(speed().value, "2");
  portableDraft = JSON.parse(window.localStorage.getItem(portableKey));
  assert.equal(portableDraft.fadeScoreOverlay, true);
  assert.deepEqual(portableDraft.portableUi.preferences.chapterOptions, ui.preferences.chapterOptions);
  // A valid non-menu rate is exposed, activated exactly, and not rounded on reopen.
  await act(async () => root.render(null));
  window.localStorage.removeItem(portableKey);
  portableSaved.reviewDraft.playbackRate = 1.75;
  portableSaved.reviewDraft.renderScoreTimeline = false;
  await act(async () => root.render(React.createElement(Editor, { key: "portable-custom-rate", savedProject: portableSaved })));
  await waitFor(() => speed());
  assert.equal(speed().value, "1.75");
  assert.equal(document.querySelector("video").playbackRate, 1.75);
  await click("Export");
  await click("Save MP4");
  assert.equal(exports.at(-1).scoreOverlay.renderPointTimeline, false);

  // Reset clears supported review settings, never the imported transport envelope.
  await act(async () => root.render(null));
  const { RallyDesk: LabRallyDesk } = await server.ssrLoadModule(`/@fs/${fileURLToPath(
    new URL("../../components/production-lab/editor/designs/taste/index.tsx", import.meta.url),
  ).replaceAll("\\", "/")}`);
  const fixtures = JSON.parse(readFileSync(new URL("../../tests/fixtures/portable-review-preferences.json", import.meta.url), "utf8"));
  const resetFields = ["cutPreviewEnabled", "renderScoreOverlay", "renderScoreOnFinalVideo",
    "renderScoreTimeline", "fadeScoreOverlay", "playbackRate", "confidenceReviewThreshold", "reviewedCutIds"];
  for (const [deskName, Desk] of [["production", RallyDesk], ["lab", LabRallyDesk]]) {
    for (const envelope of [fixtures.portableUi, fixtures.futureUi]) {
      const caseName = `${deskName}-reset-v${envelope.schemaVersion}`;
      const input = structuredClone(bundle);
      input.corrections.ui = envelope;
      const resetProject = importModelFeedbackProject(JSON.stringify(input), {
        occupiedProjectIds: new Set((await listProjects()).map(project => project.id)),
      }).project;
      feedbackAnalysis = { ...feedbackAnalysis, id: projectAnalysisId(resetProject), recordingId: resetProject.id };
      await act(async () => root.render(null));
      window.localStorage.clear();
      window.localStorage.setItem("volleysplice:review-workspace", "editor");
      window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
      window.localStorage.setItem("volleycut:production-lab:rally-desk-tour:v1", "dismissed");
      Object.assign(resetProject, await putProject(resetProject, { expectedSource: null }));
      const resetKey = projectDraftStorageKey(projectAnalysisId(resetProject), resetProject.instanceId);
      await act(async () => root.render(React.createElement(Editor, { key: caseName, savedProject: resetProject, Desk, connected: false })));
      await waitFor(() => window.localStorage.getItem(resetKey));
      const currentDraft = () => JSON.parse(window.localStorage.getItem(resetKey));
      assert.deepEqual(currentDraft().portableUi, envelope, `${caseName}: import retention`);
      // Exercise the actual file-input/reconnect handler with synthetic metadata.
      const reconnect = document.querySelector('.td-reconnect input[type="file"]');
      assert.ok(reconnect, caseName);
      const matchingSource = new File([new Uint8Array(1000)], "match.mp4", { type: "video/mp4", lastModified: 100 });
      Object.defineProperty(reconnect, "files", { configurable: true, value: [matchingSource] });
      await act(async () => reconnect.dispatchEvent(new dom.window.Event("change", { bubbles: true })));
      // Score recovery shares this panel style and can remain after source attachment.
      await waitFor(() => !document.querySelector('.td-reconnect input[type="file"]')).catch((cause) => {
        throw new Error(`${caseName}: source reconnect failed: ${document.querySelector('.td-reconnect input[type="file"]')?.parentElement?.textContent}`, { cause });
      });
      assert.equal(readyReview.sourceFile, matchingSource);
      assert.deepEqual(currentDraft().portableUi, envelope, `${caseName}: reconnect retention`);
      await click("Remove rally");
      const beforeReset = currentDraft();
      const defaults = readyReview.modelDraft;
      await act(async () => document.querySelector('button[aria-label="App menu"]').click());
      await click("Reset project changes");
      assert.equal(document.querySelector(".rd-reset-project-dialog").open, true);
      await click("Reset project changes");
      await waitFor(() => currentDraft().cuts[0].included);
      for (const field of resetFields) assert.deepEqual(currentDraft()[field], defaults[field], `${caseName}: reset ${field}`);
      assert.deepEqual(currentDraft().portableUi, envelope, `${caseName}: reset must retain the envelope`);
      const saveProjectFromUi = async () => {
        await click("Export");
        await act(async () => document.querySelector('input[name="taste-export-kind"][value="feedback"]').click());
        await click("Save project");
        return JSON.parse(await downloaded.text());
      };
      const resetExport = await saveProjectFromUi();
      const expectedUi = envelope.schemaVersion > 1 ? envelope : { ...envelope,
        preferences: { ...envelope.preferences, cutPreviewEnabled: false,
          renderScoreOnPreviewVideo: true, renderScoreOnFinalVideo: true,
          renderScoreTimeline: false, fadeScoreOverlay: false, playbackRate: 1,
          confidenceReviewThreshold: .7, reviewedCutIds: [] } };
      assert.deepEqual(resetExport.corrections.ui, expectedUi, `${caseName}: reset export`);
      assert.equal(resetExport.editorPreferences.renderScoreOnFinalVideo, defaults.renderScoreOnFinalVideo);
      let savedReset;
      await act(async () => { savedReset = (await listProjects()).find((value) => value.id === resetProject.id); });
      assert.deepEqual(savedReset.reviewDraft.portableUi, envelope, `${caseName}: IndexedDB retention`);
      for (const field of resetFields) assert.deepEqual(savedReset.reviewDraft[field], defaults[field]);
      await act(async () => root.render(null));
      window.localStorage.removeItem(resetKey); // Reopen from IndexedDB, retaining undo history.
      await act(async () => root.render(React.createElement(Editor, { key: `${caseName}-reopen`, savedProject: savedReset, Desk, connected: false })));
      await waitFor(() => window.localStorage.getItem(resetKey));
      assert.deepEqual(currentDraft().portableUi, envelope, `${caseName}: reopen retention`);
      for (const field of resetFields) assert.deepEqual(currentDraft()[field], defaults[field], `${caseName}: reopened reset ${field}`);
      await act(async () => window.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true })));
      await waitFor(() => !currentDraft().cuts[0].included);
      assert.deepEqual(currentDraft().portableUi, envelope, `${caseName}: undo retention`);
      for (const field of resetFields.filter((field) => !["playbackRate", "cutPreviewEnabled"].includes(field))) {
        assert.deepEqual(currentDraft()[field], beforeReset[field], `${caseName}: undo ${field}`);
      }
      const undoneExport = await saveProjectFromUi();
      assert.deepEqual(undoneExport.corrections.ui, envelope.schemaVersion > 1 ? envelope : {
        ...envelope, preferences: { ...envelope.preferences, playbackRate: defaults.playbackRate, cutPreviewEnabled: defaults.cutPreviewEnabled },
      }, `${caseName}: undo export preserves extensions and existing transport semantics`);
      assert.deepEqual(importModelFeedbackProject(JSON.stringify(undoneExport)).project.importedFeedback.initialDraft.portableUi,
        undoneExport.corrections.ui, `${caseName}: reimport retention`);
    }
  }
  // Exercise production through App itself, and the lab through its real desk.
  // A corrected-only inferred ID is valid until reset removes it from the draft.
  const { App } = await server.ssrLoadModule("/src/App.tsx");
  const { SELECTED_PROJECT_STORAGE_KEY } = await server.ssrLoadModule("/src/lib/project-store.ts");
  for (const mode of ["App", "lab"]) {
    const envelope = structuredClone(fixtures.futureUi);
    envelope.preferences.reviewedCutIds = ["corrected-only-cut"];
    const input = structuredClone(bundle);
    input.corrections.ui = envelope;
    input.corrections.correctedRanges.push({ ...input.corrections.correctedRanges[0],
      id: "corrected-only-cut", coreStart: 30, coreEnd: 40, keepStart: 28, keepEnd: 42 });
    const savedProject = importModelFeedbackProject(JSON.stringify(input), {
      occupiedProjectIds: new Set((await listProjects()).map(project => project.id)),
    }).project;
    feedbackAnalysis = { ...feedbackAnalysis, id: projectAnalysisId(savedProject), recordingId: savedProject.id };
    await act(async () => root.render(null));
    window.localStorage.clear();
    window.localStorage.setItem("volleysplice:review-workspace", "editor");
    for (const prefix of ["volleycut", "volleycut:production-lab"]) {
      window.localStorage.setItem(`${prefix}:rally-desk-tour:v1`, "dismissed");
    }
    window.localStorage.setItem(SELECTED_PROJECT_STORAGE_KEY, savedProject.id);
    Object.assign(savedProject, await putProject(savedProject, { expectedSource: null }));
    const storageKey = projectDraftStorageKey(projectAnalysisId(savedProject), savedProject.instanceId);
    const mount = async (project, suffix) => {
      await act(async () => root.render(mode === "App"
        ? React.createElement(App, { key: `${mode}-${suffix}` })
        : React.createElement(Editor, { key: `${mode}-${suffix}`, savedProject: project, Desk: LabRallyDesk, connected: false })));
      await waitFor(() => speed() && window.localStorage.getItem(storageKey));
    };
    const currentDraft = () => JSON.parse(window.localStorage.getItem(storageKey));
    const saveFromUi = async () => {
      await click("Export");
      await act(async () => document.querySelector('input[name="taste-export-kind"][value="feedback"]').click());
      await click("Save project");
    };
    await mount(savedProject, "valid");
    assert.deepEqual(currentDraft().reviewedCutIds, [], `${mode}: future IDs stay inactive`);
    assert.equal(speed().value, "1");
    await saveFromUi();
    const originalDownload = downloaded;
    const originalText = await originalDownload.text();
    assert.deepEqual(JSON.parse(originalText).corrections.ui, envelope);
    await click("Review");
    await act(async () => document.querySelector('button[aria-label="App menu"]').click());
    await click("Reset project changes");
    await click("Reset project changes");
    await waitFor(() => !currentDraft().cuts.some(cut => cut.id === "corrected-only-cut"));
    await selectValue(speed(), "2"); // Failed export must retain these local edits too.
    const resetDraft = currentDraft();
    assert.deepEqual(resetDraft.portableUi, envelope);
    await saveFromUi();
    const failure = document.querySelector(".td-status-message").textContent;
    assert.match(failure, /Could not save the project:.*reviewedCutIds.*inferred cuts/);
    assert.match(failure, /Undo the rally changes/);
    assert.match(failure, /Your edits and imported preferences have been kept/);
    assert.equal(downloaded, originalDownload, `${mode}: no replacement download on failure`);
    assert.equal(await originalDownload.text(), originalText);
    assert.deepEqual(currentDraft(), resetDraft, `${mode}: failed save preserves the entire draft`);
    let persisted;
    await act(async () => { persisted = (await listProjects()).find(value => value.id === savedProject.id); });
    assert.deepEqual(persisted.reviewDraft.portableUi, envelope);
    assert.equal(persisted.reviewDraft.playbackRate, 2);
    await act(async () => root.render(null));
    window.localStorage.removeItem(storageKey);
    await mount(persisted, "reopen");
    assert.deepEqual(currentDraft().portableUi, envelope, `${mode}: stale opaque draft reopens`);
    assert.equal(speed().value, "2");
    await saveFromUi();
    assert.match(document.querySelector(".td-status-message").textContent, /Could not save the project:/);
    assert.equal(downloaded, originalDownload);
    await click("Review");
    await act(async () => window.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true })));
    await waitFor(() => currentDraft().cuts.some(cut => cut.id === "corrected-only-cut"));
    await saveFromUi();
    assert.notEqual(downloaded, originalDownload, `${mode}: undo restores an exportable identity`);
    const recovered = JSON.parse(await downloaded.text());
    assert.deepEqual(recovered.corrections.ui, envelope);
    assert.deepEqual(importModelFeedbackProject(JSON.stringify(recovered)).project.importedFeedback.initialDraft.portableUi, envelope);
  }
  console.log(
    "Review UI: legacy/final-score persistence, portable feedback import/UI export/reimport, exact playback rates, project fade precedence/undo, timeline queue options, production/lab v1/v2 reconnect/reset/persist/reopen/export/undo envelope retention, actual App/lab future-ID reset export failures preserving prior downloads and drafts, reopen/undo recovery, failed-save recovery and incompatible-draft preservation passed.",
  );
} finally {
  dom.window.Storage.prototype.setItem = realSetItem;
  globalThis.indexedDB = database;
  URL.createObjectURL = realCreateObjectURL;
  dom.window.HTMLAnchorElement.prototype.click = realAnchorClick;
  await act(async () => root.unmount());
  await server.close();
  dom.window.close();
}

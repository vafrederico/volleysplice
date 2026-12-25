import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { IDBFactory } from "fake-indexeddb";
import { JSDOM } from "jsdom";
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { createServer } from "vite";

// Actual App/RallyDesk export and file-input import, with real serialization,
// validation and persistence. Seed a completed synthetic analysis; do not run
// inference, encode video or replace any application module.
const server = await createServer({ root: fileURLToPath(new URL("..", import.meta.url)),
  server: { middlewareMode: true, hmr: false, ws: false }, appType: "custom" });
const dom = new JSDOM('<div id="root"></div>', { url: "https://example.test", pretendToBeVisual: true });
Object.assign(globalThis, { window: dom.window, document: dom.window.document,
  Element: dom.window.Element, HTMLElement: dom.window.HTMLElement,
  IS_REACT_ACT_ENVIRONMENT: true, indexedDB: new IDBFactory(),
  ResizeObserver: class { observe() {} disconnect() {} },
  requestAnimationFrame: callback => setTimeout(callback, 0), cancelAnimationFrame: clearTimeout });
Object.defineProperty(globalThis, "navigator", { value: dom.window.navigator, configurable: true });
window.localStorage.setItem("volleysplice:review-workspace", "editor");
window.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
window.scrollTo = () => {};
window.isSecureContext = true;
window.VideoDecoder = window.AudioDecoder = window.VideoFrame = class {};
dom.window.HTMLElement.prototype.scrollIntoView = () => {};
dom.window.HTMLCanvasElement.prototype.getContext = () => null;
dom.window.HTMLMediaElement.prototype.pause = () => {};
dom.window.HTMLDialogElement.prototype.showModal = function () { this.open = true; };
dom.window.HTMLDialogElement.prototype.close = function () { this.open = false; };
dom.window.HTMLAnchorElement.prototype.click = () => {};
const originalUrls = { create: URL.createObjectURL, revoke: URL.revokeObjectURL };
let downloaded;
URL.createObjectURL = blob => { downloaded = blob; return "blob:synthetic-project"; };
URL.revokeObjectURL = () => {};
const root = createRoot(document.getElementById("root"));
const waitFor = async condition => {
  for (let i = 0; i < 150; i++) {
    let ready;
    await act(async () => { ready = await condition(); if (!ready) await new Promise(resolve => setTimeout(resolve, 5)); });
    if (ready) return;
  }
  assert.fail(`App did not settle: ${document.body.textContent.slice(-1000)}`);
};
const click = async selector => {
  const target = document.querySelector(selector); assert.ok(target, selector);
  await act(async () => target.click());
};
const clickText = async text => {
  const target = [...document.querySelectorAll("button")].find(node => node.textContent === text);
  assert.ok(target, text); await act(async () => target.click());
};
try {
  const { App } = await server.ssrLoadModule("/src/App.tsx");
  const store = await server.ssrLoadModule("/src/lib/project-store.ts");
  const { createCutDraft, applyPaddingToCachedCuts } = await server.ssrLoadModule("/src/lib/cut-draft.ts");
  const { PRODUCTION_ENSEMBLE_MODEL_ID } = await server.ssrLoadModule("/src/lib/on-device/ensemble.ts");
  const duration = 1.0026666666666666;
  const baseProject = { schemaVersion: 1, id: "synthetic-app-roundtrip",
    source: { name: "synthetic-fractional.mp4", size: 1000, lastModified: 100, type: "video/mp4" },
    info: { duration, width: 320, height: 240, rotation: 0, mimeType: "video/mp4", videoCodec: "avc", videoCodecString: null,
      canDecodeVideo: true, hasAudio: false, audioCodec: null, sampleRate: null, channels: null, canDecodeAudio: false },
    analysisWindow: { start: 0, end: duration }, roi: { x: 0, y: 0, width: 1, height: 1 },
    rallyModel: "ensemble", sideSwitchEnabled: false, status: "ready", error: null,
    analysis: { modelId: PRODUCTION_ENSEMBLE_MODEL_ID, featurePath: "local-source",
      intervals: [{ id: "R001", start: .1, end: .9, confidence: .9, included: true, agreement: "both-models" }],
      times: new Float64Array([0]), rallyProbabilities: new Float32Array([.9]),
      serveProbabilities: new Float32Array([.1]), deadStateProbabilities: new Float32Array([.1]) },
    createdAt: "2026-01-01T00:00:00.000Z", updatedAt: "2026-01-01T00:00:00.000Z" };
  window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
  const download = async () => {
    await click(".rw-workspace-tabs button:last-child"); await click('input[value="feedback"]');
    downloaded = undefined; await clickText("Save project"); assert.ok(downloaded);
    return JSON.parse(await downloaded.text());
  };
  const openProjectFile = async (exported, projectId) => {
    const select = document.querySelector('select[aria-label="Current review project"]');
    await act(async () => { select.value = "__new__"; select.dispatchEvent(new window.Event("change", { bubbles: true })); });
    await waitFor(() => document.querySelector('input[accept="application/json,.json"]'));
    const input = document.querySelector('input[accept="application/json,.json"]');
    Object.defineProperty(input, "files", { value: [new File([JSON.stringify(exported)], "synthetic-project.json", { type: "application/json" })], configurable: true });
    await act(async () => input.dispatchEvent(new window.Event("change", { bubbles: true })));
    const findImported = async () => (await store.listProjects()).find(p => p.importedFeedback?.originalProjectId === projectId);
    await waitFor(findImported);
    await waitFor(() => document.querySelector(".taste-rally-desk"));
    return findImported();
  };
  for (const scenario of [
    { name: "source-edge", start: .1, end: .9, padding: 2, expectedStart: 0, expectedEnd: duration },
    { name: "reversed-core", start: .1236, end: .9874, padding: 0, expectedStart: .1236, expectedEnd: .9874 },
    { name: "submillisecond-core", start: .5001, end: .5004, padding: 0, expectedStart: .5, expectedEnd: .5004 },
  ]) {
    await act(async () => root.render(null));
    const project = structuredClone(baseProject);
    project.id += `-${scenario.name}`;
    if (scenario.name === "source-edge") {
      project.source.recordings = [
        { name: "a.mp4", sampledFingerprint: "sampled-sha256-v1:" + "a".repeat(64), durationMs: 400 },
        { name: "b.mp4", sampledFingerprint: "sampled-sha256-v1:" + "b".repeat(64), durationMs: 603, startMode: "match" },
      ];
    }
    project.analysis.intervals[0].start = scenario.start;
    project.analysis.intervals[0].end = scenario.end;
    if (scenario.padding === 0) project.analysis.intervals.push({ ...project.analysis.intervals[0], id: "R002", start: .99, end: 1 });
    let draft = createCutDraft({ analysisId: store.projectAnalysisId(project), recordingId: project.id, duration,
      rallies: project.analysis.intervals, ignoredIntervals: [] });
    draft = applyPaddingToCachedCuts(draft, scenario.padding, scenario.padding, duration);
    draft.joinGapSeconds = 0;
    draft.scoreTracking.serveMarkers = project.analysis.intervals.map(r => ({ id: `serve-${r.id}`, rallyId: r.id, timestamp: r.start,
      side: "near", origin: "manual", ignorePreviousPoint: false }));
    if (scenario.name === "reversed-core") {
      const {defaultBoardStyle,initialMatch}=await server.ssrLoadModule("/src/lib/score-changes.ts");
      draft.scoreTracking.scoreChanges = [
        {...initialMatch(draft.scoreTracking), style:{...defaultBoardStyle,rows:2,size:125}},
        {id:"set2",kind:"set",timestamp:.99,rallyId:"R002",team1Score:1,team2Score:3,
          winner:1,nearTeam:2,trackSets:true}
      ];
    }
    project.reviewDraft = draft;
    Object.assign(project, await store.putProject(project, { expectedSource: null }));
    window.localStorage.setItem(store.SELECTED_PROJECT_STORAGE_KEY, project.id);
    await act(async () => root.render(React.createElement(App)));
    await waitFor(() => document.querySelector(".taste-rally-desk"));
    const exported = await download();
    assert.deepEqual(exported.finalExportIntervals, [
      { start: scenario.expectedStart, end: scenario.expectedEnd, cutIds: ["R001"] },
      ...(scenario.padding === 0 ? [{ start: .99, end: 1, cutIds: ["R002"] }] : []),
    ], scenario.name);
    assert.deepEqual(exported.corrections.scoreTracking.excludedRallyIds, []);
    assert.equal(exported.corrections.scoreTracking.derivedFinalScore.team1Score, scenario.padding === 0 ? 1 : 0);
    const imported = await openProjectFile(exported, project.id);
    assert.equal(imported.reviewDraft.cuts[0].keepEnd, exported.corrections.correctedRanges[0].keepEnd);
    assert.deepEqual(imported.reviewDraft.scoreTracking.scoreChanges, draft.scoreTracking.scoreChanges,
      "match style, set result and source anchor survive portable import");
    const reexported = await download();
    assert.deepEqual(exported.source.recordings, project.source.recordings);
    assert.deepEqual(imported.source.recordings, project.source.recordings);
    assert.deepEqual(reexported.source.recordings, project.source.recordings);
    if (project.source.recordings) {
      const { importModelFeedbackProject } = await server.ssrLoadModule("/src/lib/model-feedback-import.ts");
      const invalid = structuredClone(exported);
      invalid.source.recordings[1].durationMs = 1;
      assert.throws(() => importModelFeedbackProject(JSON.stringify(invalid)), /recordings/);
    }
    assert.deepEqual(reexported.finalExportIntervals, exported.finalExportIntervals, "Save/open/save must preserve exact fractional bounds");
    assert.deepEqual(reexported.corrections.scoreTracking, exported.corrections.scoreTracking, "The core's serve and completed point remain included");
    assert.equal(document.body.textContent.includes("Could not open that saved project"), false);
  }
  const { initialMatch } = await server.ssrLoadModule("/src/lib/score-changes.ts");
  const { prepareScoreOverlay, scoreOverlaySnapshot } = await server.ssrLoadModule("/src/lib/score-overlay.ts");
  const first = {
    ...initialMatch({team1Name:"Cedar",team2Name:"Harbor"}), team1Score:8, team2Score:5,
    style:{rows:2,size:145,showSets:true,colors:["#16324f","#ffe36b","#ffd059","#24163e","#673ab7","#ffffff","#0f766e","#fff4c2"]},
  };
  const second = {
    ...initialMatch({team1Name:"Pine",team2Name:"Tide"}), id:"match2",timestamp:40,rallyId:"R004",
    team1Score:3,team2Score:7,team1Sets:0,team2Sets:1,nearTeam:2,trackSets:true,
    style:{rows:1,size:85,showSets:false,colors:[...first.style.colors].reverse()},
  };
  for (const enabled of [true,false]) {
    await act(async () => root.render(null));
    const project = structuredClone(baseProject);
    project.id += enabled ? "-multi" : "-multi-disabled";
    project.info.duration = project.analysisWindow.end = 75;
    project.source.recordings = [
      ["a", 15000], ["b", 10000], ["c", 10000, "set"], ["d", 20000, "match"], ["e", 20000, "set"],
    ].map(([id, durationMs, startMode]) => ({
      name: id + ".mp4", sampledFingerprint: "sampled-sha256-v1:" + id.repeat(64), durationMs,
      ...(startMode && { startMode }),
    }));
    // The reviewer removed the last seeded set and edited the other two boundaries.
    const rallies = project.analysis.intervals = [10,20,30,40,50,60].map((start,i) => ({
      id:"R00"+(i+1), start, end:start+5, confidence:.9, included:true, agreement:"both-models",
    }));
    const draft = createCutDraft({analysisId:store.projectAnalysisId(project),recordingId:project.id,
      duration:75,rallies,ignoredIntervals:[]});
    Object.assign(draft,{renderScoreOverlay:enabled,renderScoreOnFinalVideo:enabled,renderScoreTimeline:true,fadeScoreOverlay:true});
    Object.assign(draft.scoreTracking,{
      enabled,team1Name:first.team1Name,team2Name:first.team2Name,
      serveMarkers:rallies.map((r,i)=>({id:"serve-"+r.id,rallyId:r.id,timestamp:r.start,side:i%2?"far":"near",
        origin:"manual",ignorePreviousPoint:i===5})),
      sideSwitchMarkers:[{id:"switch",timestamp:55,origin:"manual"}],
      scoreChanges:[
        first,
        {id:"fix1",kind:"correction",timestamp:20,rallyId:"R002",team1Score:12,team2Score:11},
        {id:"set2",kind:"set",timestamp:30,rallyId:"R003",team1Score:0,team2Score:0,winner:1,nearTeam:2,trackSets:true},
        second,
        {id:"fix2",kind:"correction",timestamp:50,rallyId:"R005",team1Score:9,team2Score:14},
      ],
    });
    project.reviewDraft = draft;
    await store.putProject(project,{expectedSource:null});
    window.localStorage.setItem(store.SELECTED_PROJECT_STORAGE_KEY,project.id);
    await act(async()=>root.render(React.createElement(App)));
    await waitFor(()=>document.querySelector(".taste-rally-desk"));
    const exported = await download();
    assert.deepEqual(exported.source.recordings, project.source.recordings);
    assert.equal(exported.source.videoBytesIncluded, false);
    const scores = exported.corrections.scoreTracking.state;
    assert.deepEqual(scores,draft.scoreTracking,"Save project must include every score edit, even with the board off");
    const imported = await openProjectFile(exported,project.id);
    assert.deepEqual(imported.source.recordings, project.source.recordings);
    const restored = imported.reviewDraft;
    assert.deepEqual(restored.scoreTracking,scores);
    for (const key of ["renderScoreOverlay","renderScoreOnFinalVideo","renderScoreTimeline","fadeScoreOverlay"])
      assert.equal(restored[key],draft[key],key);
    const prepared = prepareScoreOverlay({scoreTracking:restored.scoreTracking});
    for (const [time,match,a,b,sets] of [[10,first,8,5,[0,0]],[20,first,12,11,[0,0]],
      [30,first,0,0,[1,0]],[40,second,3,7,undefined],[50,second,9,14,undefined]]) {
      const snap = scoreOverlaySnapshot(prepared,time);
      assert.deepEqual([snap.team1Name,snap.team2Name,snap.team1Score,snap.team2Score,snap.sets,snap.style],
        [match.team1Name,match.team2Name,a,b,sets,match.style]);
    }
    await act(async () => root.render(null));
    window.localStorage.setItem(store.SELECTED_PROJECT_STORAGE_KEY, imported.id);
    await act(async () => root.render(React.createElement(App)));
    await waitFor(() => document.querySelector(".taste-rally-desk"));
    const savedAgain = await download();
    assert.equal(savedAgain.source.projectId, imported.id);
    assert.deepEqual(savedAgain.source.recordings, project.source.recordings);
    assert.deepEqual(savedAgain.corrections.scoreTracking,exported.corrections.scoreTracking);
    assert.deepEqual(savedAgain.corrections.ui.preferences,exported.corrections.ui.preferences);
  }
  console.log("App project roundtrip passed for fractional ranges, five recordings, two matches, sets, corrections, styles and scoreboard visibility.");
} finally {
  await act(async () => root.unmount()); await server.close(); dom.window.close();
  URL.createObjectURL = originalUrls.create; URL.revokeObjectURL = originalUrls.revoke;
}

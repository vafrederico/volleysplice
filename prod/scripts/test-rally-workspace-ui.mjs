import assert from "node:assert/strict";
import { JSDOM } from "jsdom";
import React, { act } from "react";

import { createTestServer } from "./ui-test-server.mjs";

const server = await createTestServer();
const dom = new JSDOM('<div id="root"></div>', { url: "https://example.test", pretendToBeVisual: true });
Object.assign(globalThis, { window: dom.window, document: dom.window.document, Element: dom.window.Element,
  localStorage: dom.window.localStorage,
  HTMLElement: dom.window.HTMLElement, Node: dom.window.Node, IS_REACT_ACT_ENVIRONMENT: true,
  ResizeObserver: class { observe() {} disconnect() {} }, requestAnimationFrame: callback => setTimeout(callback, 0), cancelAnimationFrame: clearTimeout });
Object.defineProperty(globalThis, "navigator", { value: dom.window.navigator, configurable: true });
window.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
dom.window.HTMLElement.prototype.scrollIntoView = () => {};
dom.window.HTMLDialogElement.prototype.showModal = function() {this.open=true;};
dom.window.HTMLDialogElement.prototype.close = function() {this.open=false;};
dom.window.HTMLMediaElement.prototype.pause = () => {};
dom.window.HTMLCanvasElement.prototype.getContext = () => null;
const { createRoot } = await import("react-dom/client");
const root = createRoot(document.getElementById("root"));
const button = (name, scope = document) => [...scope.querySelectorAll("button")].find(node =>
  node.getAttribute("aria-label") === name || node.textContent.trim() === name || node.childNodes[0]?.textContent?.trim() === name);
const click = async (name, scope) => { const node = button(name, scope); assert.ok(node, `Missing ${name}`); await act(async () => node.click()); };
const key = async (key, options = {}) => act(async () => window.dispatchEvent(new window.KeyboardEvent("keydown", { key, bubbles: true, ...options })));
let saved;
try {
  const { RallyDesk } = await server.ssrLoadModule("/src/designs/taste/index.tsx");
  const { applyPaddingToCachedCuts, createCutDraft } = await server.ssrLoadModule("/src/lib/cut-draft.ts");
  const { deriveScoreAt } = await server.ssrLoadModule("/src/lib/score-tracking.ts");
  const { scoreContext } = await server.ssrLoadModule("/src/lib/score-changes.ts");
  const { restoreProjectReviewDraft } = await server.ssrLoadModule("/src/lib/review-draft-persistence.ts");
  const seed = { analysisId: "synthetic-rally-workspace", recordingId: "synthetic-rally-workspace", duration: 60,
    rallies: [{ id: "R001", start: 10, end: 20, confidence: .4, included: true }, { id: "R002", start: 30, end: 40, confidence: .4, included: true }], ignoredIntervals: [] };
  const draft = applyPaddingToCachedCuts(createCutDraft(seed), 1, 1, seed.duration);
  draft.scoreTracking.enabled = true;
  draft.scoreTracking.serveMarkers = [{ id: "S1", timestamp: 10, rallyId: "R001", side: "review", origin: "model", ignorePreviousPoint: false }];
  const review = { state: "ready", projectId: seed.recordingId, projectName: "Practice", sourceName: "Practice.mp4",
    sourceNeedsReconnect: false, sourceFile: null, videoUrl: null, productAnalysis: null,
    duration: 60, width: 320, height: 240, videoCodec: "avc", gameStart: 0, gameEnd: 60, cropCourt: false, sideSwitchEnabled: false,
    draft, modelDraft: draft, draftSeed: seed, cleanupSuggestions: [], projects: [], workActivity: [], exportJob: null,
    selectProject() {}, attachSource() {}, queueVideoExport() {}, saveDraft(value) { saved = value; return { ok: true }; } };
  const exportRequests = [];
  const connected = {
    ...review, videoUrl: "blob:practice", sourceFile: new window.File([], review.sourceName),
    queueVideoExport(request) { exportRequests.push(request); },
  };
  await act(async () => root.render(React.createElement(RallyDesk, { review: connected })));
  // Exercise the shared scoreboard against real Rallies and Editor state.
  const panel = () => document.querySelector(".sm-panel[open]");
  const menuClick = name => click(name,panel());
  const assertTrigger = (enabled, visible = enabled) => {
    const trigger = button("Scoreboard menu");
    assert.equal(trigger.textContent, enabled ? "" : "Scoreboard");
    assert.ok(trigger.closest(".sm-frame"));
    assert.ok(trigger.querySelector((enabled ? ".sm-chevron" : ".sm-label") + " svg[aria-hidden=true]"));
    assert.equal(!!document.querySelector(".sm-frame [role=img]"), visible);
  };
  assertTrigger(true);
  const inputValue = async (selector,value) => {
    const field=panel().querySelector(selector);
    assert.ok(field,selector);
    await act(async()=>{
      Object.getOwnPropertyDescriptor(dom.window.HTMLInputElement.prototype,"value").set.call(field,String(value));
      field.dispatchEvent(new window.Event("input",{bubbles:true}));
      field.dispatchEvent(new window.Event("change",{bubbles:true}));
    });
  };
  await click("Keep");
  assert.equal(button("Next review").textContent,"Next review");
  assert.equal(button("Next review").disabled,true);
  await click("Scoreboard menu");
  await menuClick("Scoreboard");
  assert.equal(saved.scoreTracking.enabled,false);
  assert.ok(panel(),"switch leaves the dropdown open");
  await menuClick("Close");
  assertTrigger(false);
  assert.equal(button("Next review").disabled,false);
  assert.equal(button("Near"),undefined);
  await key("n");
  assert.equal(saved.scoreTracking.serveMarkers[0].side,"review");
  await key("r");
  assert.match(document.querySelector(".rw-bound-head h2").textContent,/Rally 2/);
  await click("Scoreboard menu");
  await menuClick("Team names & appearance");
  await inputValue('[aria-label="Team 1 name"]',"Cedar");
  await inputValue('[aria-label="Team 2 name"]'," cedar ");
  assert.equal(button("Apply to match",panel()).disabled,true);
  await inputValue('[aria-label="Team 2 name"]',"Harbor");
  await menuClick("Two rows");
  await inputValue('input[type="range"]',125);
  const colors = ["#16324f", "#ffe36b", "#ffd059", "#24163e", "#673ab7", "#ffffff", "#0f766e", "#fff4c2"];
  for (const [i, label] of ["Cedar", "Harbor", "Sets won", "Points"].entries()) {
    await inputValue(`[aria-label="${label} background"]`, colors[i * 2]);
    await inputValue(`[aria-label="${label} text"]`, colors[i * 2 + 1]);
  }
  await menuClick("Apply to match");
  assert.equal(saved.scoreTracking.enabled,false,"appearance preview leaves scoring off");
  assertTrigger(false);
  assert.equal(saved.scoreTracking.scoreChanges[0].style.size,125);
  assert.equal(saved.scoreTracking.scoreChanges[0].style.rows,2);
  const freshProject = () => restoreProjectReviewDraft({analysis:{}}, {...seed,analysisId:"fresh-project"},localStorage);
  const preferred = { rows: 2, size: 125, showSets: true, colors };
  const firstMatch = freshProject().scoreTracking.scoreChanges[0];
  assert.deepEqual(firstMatch.style,preferred);
  assert.deepEqual([firstMatch.team1Name,firstMatch.team2Name],["Team 1","Team 2"]);
  assert.equal(restoreProjectReviewDraft({analysis:{},reviewDraft:draft},seed,localStorage).scoreTracking.scoreChanges,undefined);
  await click("Scoreboard menu");
  await menuClick("Scoreboard");
  await menuClick("Correct score");
  await inputValue('[aria-label="Cedar points"]',-1);
  assert.equal(button("Apply from rally 2",panel()).disabled,true);
  await inputValue('[aria-label="Cedar points"]',13);
  await inputValue('[aria-label="Harbor points"]',11);
  await menuClick("Apply from rally 2");
  assert.equal(deriveScoreAt(saved.scoreTracking,30).team1Score,13);
  await click("Editor");
  assertTrigger(true);
  for (const visible of [false, true]) {
    await click("Scoreboard menu");
    await menuClick("Scoreboard");
    await menuClick("Close");
    assertTrigger(visible);
    await click("Export");
    await click("Save MP4");
    const { scoreOverlay } = exportRequests.at(-1);
    if (visible) {
      const match = scoreOverlay.scoreTracking.scoreChanges[0];
      assert.deepEqual([match.team1Name, match.team2Name], ["Cedar", "Harbor"]);
      assert.deepEqual(match.style, { rows: 2, size: 125, showSets: true, colors });
    } else {
      assert.equal(scoreOverlay, undefined, "hiding the score omits it from the final MP4");
    }
    await click("Editor");
  }
  assert.equal(exportRequests.length, 2);
  assert.equal(document.querySelector(".rd-live-score button"),null,"Editor has a read-only score");
  await click("Scoreboard menu");
  await menuClick("Edit correction");
  assert.equal(panel().querySelector('[aria-label="Cedar points"]').value,"13");
  await menuClick("Cancel");
  // The timeline captures pointers for seeking. A tap still opens the saved
  // change, while a horizontal drag that starts on a flag remains a seek.
  const flag = document.querySelector('.rd-timeline [data-timeline-event="score"][aria-label*="Correction"]');
  assert.ok(flag);
  const rail = flag.closest(".rd-timeline-rail");
  rail.hasPointerCapture = () => false;
  const pointer = (element, type, clientX) => act(async () => {
    element.dispatchEvent(new window.MouseEvent(type, { bubbles: true, clientX }));
  });
  await pointer(flag, "pointerdown", 30);
  await pointer(rail, "pointerup", 30);
  assert.equal(panel().getAttribute("aria-label"), "Edit correction");
  await menuClick("Cancel");
  await pointer(flag, "pointerdown", 30);
  await pointer(rail, "pointermove", 35);
  await pointer(rail, "pointerup", 35);
  assert.equal(panel(),null);
  await act(async()=>[...document.querySelectorAll(".rd-register-list button")].at(-1).click());
  window.confirm=()=>true;
  await click("Scoreboard menu");
  await menuClick("Start new set");
  assert.equal(button("Save changes",panel()).disabled,true);
  await menuClick("Cedar");
  await menuClick("Swap sides");
  await menuClick("Save changes");
  assert.equal(saved.scoreTracking.scoreChanges.length,2);
  assert.equal(saved.scoreTracking.scoreChanges[1].winner,1);
  assert.equal(saved.scoreTracking.scoreChanges[1].nearTeam,2);
  const opening = scoreContext(saved.scoreTracking, 10);
  assert.equal(opening.trackSets,true);
  assert.deepEqual(opening.sets,[0,0]);
  assert.deepEqual(scoreContext(saved.scoreTracking,30).sets,[1,0]);
  const trackedDraft = structuredClone(saved);
  await click("Score saved · Undo");
  assert.equal(saved.scoreTracking.scoreChanges[1].kind,"correction");
  assert.equal(scoreContext(saved.scoreTracking,10).trackSets,false);
  await click("Rallies");
  assert.match(document.querySelector(".rw-bound-head h2").textContent,/Rally 2/);
  assert.ok(!document.querySelector('[aria-label="Keep or remove rally"]').parentElement.textContent.includes("⚑"));
  await click("Scoreboard menu");
  await menuClick("Start new match");
  await menuClick("Use same teams");
  await menuClick("Save changes");
  assert.equal(saved.scoreTracking.scoreChanges[1].kind,"match");
  assert.ok(!document.querySelector('[aria-label="Keep or remove rally"]').parentElement.textContent.includes("⚑"));
  assert.deepEqual(saved.scoreTracking.scoreChanges[1].style,preferred);
  assert.equal(saved.scoreTracking.scoreChanges[1].team1Name,"Cedar");
  await click("Scoreboard menu");
  await menuClick("Team names & appearance");
  await menuClick("Reset style");
  await menuClick("Cancel");
  assert.deepEqual(freshProject().scoreTracking.scoreChanges[0].style,preferred);
  await click("Scoreboard menu");
  await menuClick("Team names & appearance");
  await inputValue('[aria-label="Team 1 name"]',"Pine");
  await menuClick("Apply to match");
  assert.deepEqual(saved.scoreTracking.scoreChanges.map(m=>m.team1Name),["Cedar","Pine"]);
  assert.equal(freshProject().scoreTracking.scoreChanges[0].team1Name,"Team 1");
  await click("Keep");
  await key("r");
  assert.match(document.querySelector(".rw-bound-head h2").textContent,/Rally 1/,"restoring the board restores serve-only tasks");
  assert.ok(saved.reviewedCutIds.includes("R001"));
  await act(async()=>root.render(React.createElement(RallyDesk,{key:"tracked",review:{...connected,draft:trackedDraft}})));
  assert.match(document.querySelector(".rw-bound-head h2").textContent,/Rally 1/);
  assert.match(document.querySelector(".sm-frame [role=img]").getAttribute("aria-label"),/Sets 0 to 0/);
  await click("Scoreboard menu");
  await menuClick("Edit starting score");
  const inherited = [...panel().querySelectorAll("label")].find(label=>label.textContent.includes("Track sets won")).querySelector("input");
  assert.ok(inherited.checked && inherited.disabled);
  assert.equal(panel().querySelector('[aria-label="Cedar sets"]').value,"0");
  await menuClick("Cancel");
  await act(async()=>root.render(React.createElement(RallyDesk,{key:"fresh",review})));
  assertTrigger(true, false);
  const sidebar = () => document.querySelector('[role="separator"][aria-label="Resize rallies sidebar"]');
  const defaultSidebarWidth = sidebar().getAttribute("aria-valuenow");
  const beforeResize = structuredClone(saved);
  const beforeResizePlayhead = document.querySelector('[aria-label="Source playhead"]').value;
  await act(async () => sidebar().dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true })));
  const resizedWidth = Number(defaultSidebarWidth) + 10;
  assert.equal(Number(sidebar().getAttribute("aria-valuenow")), resizedWidth, "Left widens the sidebar on the right");
  assert.equal(JSON.parse(window.localStorage.getItem("volleysplice:rally-desk-layout:v1")).rallies, resizedWidth);
  assert.equal(document.querySelector('[aria-label="Source playhead"]').value, beforeResizePlayhead, "resize arrow keys never seek the video");
  assert.deepEqual(saved, beforeResize, "layout resizing never changes the project draft");
  await act(async () => root.render(React.createElement(RallyDesk, { key: "resized-layout", review })));
  assert.equal(Number(sidebar().getAttribute("aria-valuenow")), resizedWidth, "sidebar width survives remounting");
  await act(async () => sidebar().dispatchEvent(new window.MouseEvent("dblclick", { bubbles: true })));
  assert.equal(sidebar().getAttribute("aria-valuenow"), defaultSidebarWidth, "double-click restores the responsive default");
  await act(async () => sidebar().dispatchEvent(new window.KeyboardEvent("keydown", { key: "End", bubbles: true })));
  assert.equal(sidebar().getAttribute("aria-valuenow"), sidebar().getAttribute("aria-valuemax"));
  await click("App menu"); await click("Reset layout");
  assert.equal(sidebar().getAttribute("aria-valuenow"), defaultSidebarWidth, "Reset layout includes the Rallies sidebar");
  assert.match(document.querySelector(".rw-heading").textContent, /Reviewing 2 rallies/);
  assert.match(document.querySelector(".td-video-reconnect").textContent, /Reconnect your video.*Practice.mp4/s);
  assert.equal(button("Play").disabled, true, "Play is disabled without a video URL, even before a reconnect flag is set");
  assert.equal(document.querySelector(".td-production-score-overlay"), null, "disconnected playback does not show a floating scoreboard");
  const pausedPlayhead = document.querySelector('[aria-label="Source playhead"]').value;
  await key(" ");
  await act(async () => { await new Promise(resolve => setTimeout(resolve, 1100)); });
  assert.equal(document.querySelector('[aria-label="Source playhead"]').value, pausedPlayhead, "Space cannot advance a disconnected video");
  assert.equal(button("Pause"), undefined);
  const warning = () => document.querySelector('.rw-bounds-rail .rd-timeline-serve[data-side="review"]');
  assert.equal(warning().getAttribute("aria-label"), "Serve needs review at 0:10.0");
  assert.ok(warning().querySelector(".rd-serve-icon"));
  await click("Serve needs review at 0:10.0");
  assert.equal(Number(document.querySelector('[aria-label="Source playhead"]').value), 10);
  await click("Keep");
  assert.ok(warning(), "keeping the rally does not dismiss a serve warning");
  assert.ok(saved.reviewedCutIds.includes("R001"));
  assert.equal(button("Next review").disabled, true, "serve decision remains pending after Keep");
  await key("r");
  assert.match(document.querySelector(".rw-bound-head h2").textContent, /Rally 1/, "R respects the disabled Next review button");
  await key("f");
  assert.equal(warning(), null, "resolving the side clears the warning");
  assert.equal(saved.scoreTracking.serveMarkers[0].side, "far", "F keeps the web binding in Rallies");
  assert.equal(button("Next review").disabled, false);
  let reviewClicks = 0;
  button("Next review").addEventListener("click", () => reviewClicks++);
  await key("r");
  assert.equal(reviewClicks, 1, "R clicks the actual Next review button");
  assert.match(document.querySelector(".rw-bound-head h2").textContent, /Rally 2/);
  await key("Backspace");
  assert.equal(saved.cuts[1].included, false);
  await key("z", { ctrlKey: true });
  assert.equal(saved.cuts[1].included, true, "same undo history in focused view");
  await click("Move rally end 1 second later");
  assert.equal(saved.cuts[1].coreEnd, 41);
  await click("Editor");
  assert.equal(button("Play").disabled, true, "Editor shares the disconnected playback guard");
  assert.equal(window.localStorage.getItem("volleysplice:review-workspace"), "editor");
  assert.match(document.querySelector(".td-clip-inspector").textContent, /R002/);
  assert.match(document.querySelector(".td-range-editor").textContent, /0:41.0/);
  await click("Rallies");
  await click("All rallies (2) →");
  await key("r");
  assert.ok(document.querySelector('[aria-label="All rallies browser"]'), "R does nothing when Next review is absent");
  await click("Open rally 2");
  await click("Edit rally 2");
  assert.equal(button("Not a serve").getAttribute("aria-pressed"), "false", "absent predictions are neutral");
  await click("Not a serve");
  assert.equal(button("Not a serve").getAttribute("aria-pressed"), "true");
  assert.ok(saved.scoreTracking.removedModelMarkerIds.includes("serve-R002"));
  const moreTools = document.querySelector(".rw-more");
  const replayCheckbox = () => document.querySelector('.rw-more input[type="checkbox"]');
  assert.equal(moreTools.open, false);
  await act(async () => moreTools.querySelector("summary").click());
  assert.equal(replayCheckbox().disabled, true, "a replay needs a serve marker on the selected rally");
  const addSwitch = "Add team switch before this rally";
  const removeSwitch = "Remove team switch before this rally";
  assert.equal(button(addSwitch).nextElementSibling.querySelector("input"), replayCheckbox());
  await click(addSwitch);
  assert.deepEqual(saved.scoreTracking.sideSwitchMarkers.map(marker => [marker.timestamp, marker.origin]), [[28.999, "manual"]]);
  assert.deepEqual(saved.scoreTracking.sideSwitchMarkers[0].rallyIds, ["R002"]);
  const focusedSwitch = () => document.querySelector(".rw-bounds-switch");
  assert.equal(focusedSwitch().getAttribute("aria-label"), "Side switch at 0:29.0");
  assert.ok(parseFloat(focusedSwitch().style.getPropertyValue("--rw-switch-position")) <
    parseFloat(document.querySelector('.rw-context-rally[data-current]').style.left));
  assert.equal(button(removeSwitch).nextElementSibling.querySelector("input"), replayCheckbox());
  await key("n");
  assert.equal(saved.scoreTracking.serveMarkers.find(marker => marker.rallyId === "R002").side, "near", "N can add a missing rally serve");
  await click(removeSwitch);
  assert.equal(focusedSwitch(), null);
  assert.deepEqual(saved.scoreTracking.sideSwitchMarkers, []);
  assert.equal(deriveScoreAt(saved.scoreTracking, 30).team1Score, 1);
  await click(addSwitch);
  await click("← Review rallies");
  await click("All rallies (2) →");
  assert.match(button("Open rally 2").textContent, /0 : 1/);
  await click("Side switch at 0:29.0");
  assert.equal(document.querySelector('[aria-label="Source playhead"]').value, "28.999");
  await click("Remove side switch");
  assert.equal(button("Side switch at 0:29.0"), undefined);
  assert.deepEqual(saved.scoreTracking.sideSwitchMarkers, []);
  assert.match(button("Open rally 2").textContent, /1 : 0/);
  await click("Edit rally 2");
  assert.equal(focusedSwitch(), null);
  assert.equal(button(addSwitch).disabled, false);
  await act(async () => replayCheckbox().click());
  assert.deepEqual(saved.scoreTracking.serveMarkers.map(marker => marker.ignorePreviousPoint), [false, true], "the selected rally's serve suppresses the previous point");
  assert.ok(saved.cuts.every(cut => cut.included), "marking a replay keeps both clips included");
  await click("← Review rallies");
  await click("All rallies (2) →");
  assert.match(button("Open rally 2").textContent, /Replay of rally 1.*0 : 0/);
  assert.doesNotMatch(button("Open rally 1").textContent, /Replay/);
  await click("Open rally 2");
  await click("Edit rally 2");
  assert.equal(replayCheckbox().checked, true, "the checkbox reflects the saved replay after reopening");
  await act(async () => replayCheckbox().click());
  assert.equal(saved.scoreTracking.serveMarkers.find(marker => marker.rallyId === "R002").ignorePreviousPoint, false);
  await click("Not a serve");
  assert.ok(!saved.scoreTracking.serveMarkers.some(marker => marker.rallyId === "R002"));
  await click("← Review rallies");
  await click("All rallies (2) →");
  await click("+ Add missing rally");
  await key("r", { shiftKey: true });
  assert.notEqual(saved.pendingManualStart, null);
  await key("ArrowRight");
  await key("r", { shiftKey: true });
  assert.equal(saved.cuts.length, 3, "original missed-rally shortcut adds to the shared draft");
  await key("z", { ctrlKey: true });
  assert.equal(saved.cuts.length, 2);
  await key("Escape");
  assert.equal(saved.pendingManualStart, null);
  const scoresOff = structuredClone(draft);
  scoresOff.scoreTracking.enabled = false;
  await act(async () => root.render(React.createElement(RallyDesk, { key: "scores-off", review: {
    ...review, draft: scoresOff, modelDraft: scoresOff,
  } })));
  assert.ok(document.querySelector(".rw-bounds-rail"));
  assert.equal(warning(), null, "disabled scoring hides unresolved serves");
  const standaloneDraft = structuredClone(draft);
  standaloneDraft.reviewedCutIds = ["R001", "R002"];
  standaloneDraft.scoreTracking.serveMarkers = [{ id: "outside", timestamp: 50, side: "review", origin: "model", ignorePreviousPoint: false }];
  await act(async () => root.render(React.createElement(RallyDesk, { key: "standalone", review: {
    ...review, projectId: "synthetic-outside-serve", draft: standaloneDraft, modelDraft: standaloneDraft,
  } })));
  assert.match(document.querySelector(".rw-heading").textContent, /Reviewing 1 rally/);
  assert.ok(document.querySelector('[aria-label="Serve outside a rally"]'));
  await key("r");
  assert.ok(document.querySelector('[aria-label="Serve outside a rally"]'), "R cannot skip an unresolved standalone serve");
  await key("f");
  assert.equal(saved.scoreTracking.serveMarkers[0].side, "far");
  await key("r");
  assert.match(document.querySelector(".rw-complete").textContent, /All checked/);

  for (const [serveTime, switchTime, ignoredIntervals] of [
    [29.5, 28.999, []],
    [28.75, 28.749, []],
    [29.5, 27.999, [{ id: "ignored-gap", start: 28, end: 29, reason: "non-game-content" }]],
  ]) {
    const earlyServeDraft = structuredClone(draft);
    earlyServeDraft.ignoredIntervals = ignoredIntervals;
    earlyServeDraft.scoreTracking.serveMarkers = [
      { ...draft.scoreTracking.serveMarkers[0], side: "far" },
      { id: "early-serve", timestamp: serveTime, side: "near", origin: "manual", ignorePreviousPoint: false },
    ];
    await act(async () => root.render(React.createElement(RallyDesk, { key: `early-serve-${switchTime}`, review: { ...review, draft: earlyServeDraft } })));
    await click("All rallies (2) →");
    await click("Open rally 2");
    await click("Edit rally 2");
    await act(async () => document.querySelector(".rw-more summary").click());
    const pointWinner = () => deriveScoreAt(saved.scoreTracking, serveTime).points[0].winnerTeamId;
    assert.equal(pointWinner(), "team-1");
    await click(addSwitch);
    assert.equal(saved.scoreTracking.sideSwitchMarkers[0].timestamp, switchTime);
    assert.equal(pointWinner(), "team-2", "the early serve awards the point to the switched team");
    if (switchTime === 28.999) {
      await click("Move rally start 1 second earlier");
      await click("Move rally start 1 second earlier");
      assert.ok(saved.cuts[1].coreStart < switchTime);
      await click(removeSwitch);
      assert.deepEqual(saved.scoreTracking.sideSwitchMarkers, [], "removal follows the rally after its trim changes");
    }
  }

  for (const origin of ["manual", "model"]) {
    const existingSwitchDraft = structuredClone(draft);
    existingSwitchDraft.scoreTracking.sideSwitchMarkers = [{ id: "existing-switch", timestamp: 28.999, origin }];
    await act(async () => root.render(React.createElement(RallyDesk, { key: `existing-switch-${origin}`, review: { ...review, draft: existingSwitchDraft } })));
    await click("All rallies (2) →");
    await click("Open rally 2");
    await click("Edit rally 2");
    await act(async () => document.querySelector(".rw-more summary").click());
    if (origin === "manual") {
      await click(removeSwitch);
      assert.deepEqual(saved.scoreTracking.sideSwitchMarkers, []);
    } else {
      assert.equal(button(removeSwitch), undefined);
      assert.equal(button("Team switch before this rally added").disabled, true);
      assert.equal(saved.scoreTracking.sideSwitchMarkers.length, 1);
    }
  }

  const markerDraft = structuredClone(draft);
  markerDraft.beforePaddingSeconds = 0; markerDraft.afterPaddingSeconds = 0;
  markerDraft.cuts = markerDraft.cuts.map(cut => ({ ...cut, keepStart: cut.coreStart, keepEnd: cut.coreEnd }));
  await act(async () => root.render(React.createElement(RallyDesk, { key: "timeline-markers", review: { ...review, draft: markerDraft } })));
  await click("All rallies (2) →");
  const playheadMarker = () => {
    const markers = document.querySelectorAll(".rw-source-map [data-playhead-marker]");
    assert.equal(markers.length, 1, "the source overview has exactly one playback circle");
    return markers[0];
  };
  assert.equal(playheadMarker().dataset.playheadMarker, "1");
  await click("Open rally 2");
  assert.equal(document.querySelector('[aria-label="Source playhead"]').value, "30");
  assert.equal(playheadMarker().dataset.playheadMarker, "2", "the exact midpoint belongs only to the second column");
  for (let i = 0; i < 7; i++) await key("ArrowRight");
  assert.equal(playheadMarker().dataset.playheadMarker, "2");
  assert.equal(playheadMarker().style.top, "100%", "recording end retains one circle at the end of column two");
  await click("Open rally 1");
  assert.equal(playheadMarker().dataset.playheadMarker, "1", "seeking backward moves the same indicator back to column one");
  const list = document.querySelector(".rw-rally-list");
  Object.defineProperty(list, "clientHeight", { value: 100, configurable: true });
  list.getBoundingClientRect = () => ({ top: 0, bottom: 100 });
  list.children[0].getBoundingClientRect = () => ({ top: -80, bottom: 0 });
  list.children[1].getBoundingClientRect = () => ({ top: 0, bottom: 80 });
  const beforeScroll = document.querySelector('[aria-label="Source playhead"]').value;
  const beforeScrollDraft = structuredClone(saved);
  await act(async () => {
    list.dispatchEvent(new window.WheelEvent("wheel", { bubbles: true, deltaY: 80 }));
    list.dispatchEvent(new window.Event("scroll", { bubbles: true }));
  });
  for (const selector of [".rw-rally-list", ".rw-source-map", ".rw-source-slider"]) {
    assert.equal(document.querySelector(`${selector} [data-rally-location]`).dataset.rallyLocation, "R002", "matching diamonds follow the centered list rally");
  }
  assert.equal(document.querySelector('[aria-label="Source playhead"]').value, beforeScroll, "list scrolling never seeks the video");
  assert.deepEqual(saved, beforeScrollDraft, "list scrolling never edits the draft");
  await click("Edit rally 1");
  assert.equal(document.querySelector(".rw-bounds [data-rally-location]").dataset.rallyLocation, "R001");
  await click("Editor");
  assert.equal(document.querySelectorAll(".rd-timeline [data-rally-location]").length, 1);
  assert.equal(document.querySelector(".rd-timeline [data-rally-location]").dataset.rallyLocation, "R001");

  let playRequests = 0;
  dom.window.HTMLMediaElement.prototype.play = async () => { playRequests++; };
  function ReconnectHarness({ available = true }) {
    const [connected, setConnected] = React.useState(false);
    return React.createElement(RallyDesk, { review: { ...review,
      projectId: "synthetic-reconnect-workspace", sourceNeedsReconnect: !available || !connected,
      videoUrl: available && connected ? "blob:synthetic-reconnected-video" : null,
      attachSource: async file => {
        if (file.name !== review.sourceName) return { ok: false, videoUrl: null, message: "That video does not match the saved project." };
        setConnected(true);
        return { ok: true, videoUrl: "blob:synthetic-reconnected-video", message: "Original video reconnected." };
      },
    } });
  }
  await act(async () => root.render(React.createElement(ReconnectHarness, { key: "reconnect" })));
  let pickerClicks = 0;
  const input = document.querySelector('.td-video-reconnect input[type="file"]');
  input.addEventListener("click", () => pickerClicks++);
  await click("Reconnect video");
  assert.equal(pickerClicks, 1, "the prominent action opens the original-video picker");
  async function pickSource(name) {
    Object.defineProperty(input, "files", { value: [new dom.window.File(["synthetic"], name, { type: "video/mp4" })], configurable: true });
    await act(async () => input.dispatchEvent(new window.Event("change", { bubbles: true })));
  }
  const beforeReconnect = structuredClone(saved.cuts);
  await pickSource("wrong.mp4");
  assert.match(document.querySelector(".td-video-reconnect-status").textContent, /does not match/);
  assert.equal(button("Play").disabled, true);
  assert.deepEqual(saved.cuts, beforeReconnect, "failed reconnection preserves edits");
  await pickSource("Practice.mp4");
  assert.equal(document.querySelector(".td-video-reconnect"), null);
  assert.equal(button("Play").disabled, false, "matching video restores playback");
  assert.deepEqual(saved.cuts, beforeReconnect);
  await key(" ");
  assert.ok(button("Pause"));
  assert.equal(playRequests, 1, "Space starts the connected media element");
  await act(async () => root.render(React.createElement(ReconnectHarness, { key: "reconnect", available: false })));
  assert.equal(button("Play").disabled, true, "losing the source stops active playback");
  assert.equal(button("Pause"), undefined);
  assert.ok(document.querySelector(".td-video-reconnect"));
  window.localStorage.removeItem("volleysplice:review-workspace");
  const adjacent = { ...seed, rallies: [...seed.rallies, { id: "R003", start: 41, end: 49, confidence: .8, included: true }] };
  const overlap = applyPaddingToCachedCuts(createCutDraft(adjacent), 2, 2, seed.duration);
  overlap.scoreTracking.enabled = true;
  overlap.scoreTracking.serveMarkers = adjacent.rallies.map(({ id, start }) => ({
    id: "serve-" + id, timestamp: start, rallyId: id, side: "near", origin: "model", ignorePreviousPoint: false,
  }));
  async function openThird(value, key) {
    await act(async () => root.render(React.createElement(RallyDesk, { key,
      review: { ...review, draft: value, modelDraft: overlap, draftSeed: adjacent } })));
    if (!button("Open rally 3")) await click("All rallies (3) →");
    await click("Open rally 3");
    await click("Edit rally 3");
    assert.match(document.querySelector(".rw-bound-head h2").textContent, /Rally 3/);
  }
  await openThird(overlap, "overlap");
  await click("Keep");
  await click("Not a serve");
  assert.deepEqual(saved.scoreTracking.serveMarkers, overlap.scoreTracking.serveMarkers.slice(0, 2));
  assert.deepEqual(saved.reviewedCutIds, ["R003"]);
  const restored = restoreProjectReviewDraft({ reviewDraft: saved, analysis: {} }, adjacent, null);
  await openThird(restored, "restored");
  assert.equal(button("Not a serve").getAttribute("aria-pressed"), "true");
  await click("Far");
  assert.equal(button("Not a serve").getAttribute("aria-pressed"), "false");
  await click("Not a serve");
  assert.deepEqual(saved.scoreTracking.serveMarkers, overlap.scoreTracking.serveMarkers.slice(0, 2));
  window.localStorage.setItem("volleysplice:review-workspace", "editor");
  async function openAnalysis(draft, key, base = connected) {
    await act(async () => root.render(React.createElement(RallyDesk, { key,
      review: { ...base, draft, modelDraft: overlap, draftSeed: adjacent } })));
    const panel = document.querySelector(".da-panel");
    const summary = panel.querySelector("summary");
    assert.equal(summary.textContent, "Match Insights BETA");
    assert.equal(panel.open, false);
    await act(async () => summary.click());
    assert.equal(panel.open, true);
    return panel;
  }
  const checked = { ...overlap, reviewedCutIds: adjacent.rallies.map(r => r.id) };
  const durationHint = /several minutes, depending on your device’s speed/;
  const accuracyHint = /early version.*behind the end line.*net parallel to the bottom of the frame.*recording angle.*team size.*lighting.*block one another.*individual players/;
  function pendingInsights(panel) {
    assert.match(panel.textContent, accuracyHint);
    assert.match(panel.textContent, /Track players and the ball, identify actions, and explore statistics from your kept rallies\./);
    assert.match(panel.textContent, /Resolve all rallies.*Keep or Remove.*Near or Far/);
    assert.match(panel.textContent, durationHint);
    assert.equal(panel.querySelector("button, select"), null);
  }
  pendingInsights(await openAnalysis(overlap, "pending"));
  pendingInsights(await openAnalysis({ ...checked, scoreTracking: { ...checked.scoreTracking,
    serveMarkers: [...overlap.scoreTracking.serveMarkers, { id: "orphan", side: "review", timestamp: 55,
      origin: "manual", ignorePreviousPoint: false }] } }, "pending-serve"));
  const removedPanel = await openAnalysis({ ...checked,
    cuts: checked.cuts.map(cut => ({ ...cut, included: false })),
    scoreTracking: { ...checked.scoreTracking, serveMarkers: [] } }, "all-removed");
  assert.match(removedPanel.textContent, /Keep at least one rally/);
  assert.equal(removedPanel.querySelector("button, select"), null);
  const panelReady = await openAnalysis(checked, "reviewed");
  assert.match(panelReady.textContent, accuracyHint);
  assert.match(panelReady.textContent, durationHint);
  assert.doesNotMatch(panelReady.textContent, /Resolve all rallies/);
  assert.equal(button("Generate match insights", panelReady).disabled, false);
  await act(async () => button("Generate match insights", panelReady).click());
  assert.match(panelReady.querySelector('[role="alert"]').textContent, /Match Insights is not supported.*edit rallies/);
  assert.equal(button("Generate match insights", panelReady).disabled, false);
  assert.equal(button("Export match insights", panelReady), undefined);
  assert.equal(panelReady.nextElementSibling.classList.contains("td-clip-inspector"), true);
  const { saveTimings, replayTimingKey } = await server.ssrLoadModule("/src/lib/on-device/replay-history.ts");
  const timing = { prepare: 1, models: 2, decode: .04, audio: .01, video: .5, teams: .01, far: 0,
    identity: .02, motion: .02, paths: .01, actions: .04, save: 1 };
  saveTimings([{ key: replayTimingKey(connected) + "fp32", timing }]);
  const features = new Set();
  navigator.gpu = { requestAdapter: async () => ({ features }) };
  const estimateFor = async (key, source = connected) => {
    const panel = await openAnalysis(checked, key, source);
    await act(async () => panel.dispatchEvent(new window.Event("toggle")));
    return panel.querySelector(".da-estimate")?.textContent;
  };
  assert.match(await estimateFor("timed"), /Estimated processing time.*seconds.*Six-player teams/);
  assert.equal(await estimateFor("resized", { ...connected, height: 480 }), undefined);
  assert.equal(await estimateFor("codec", { ...connected, videoCodec: "hevc" }), undefined);
  features.add("shader-f16");
  assert.equal(await estimateFor("precision"), undefined);
  delete navigator.gpu;
  // Restore a completed analysis with no source attached. A saved name
  // should reach the action, the statistics matrix and the timeline.
  const { IDBFactory } = await import("fake-indexeddb");
  globalThis.indexedDB = new IDBFactory();
  const store = await server.ssrLoadModule("/src/lib/project-store.ts");
  const { trackingVersion } = await server.ssrLoadModule("/src/lib/on-device/tracking-cache.ts");
  const stamp = new Date().toISOString();
  const { instanceId } = await store.putProject({ schemaVersion: 1, id: review.projectId,
    source: store.projectSource(connected.sourceFile), createdAt: stamp, updatedAt: stamp,
    info: { duration: 60, width: 320, height: 240, mimeType: "video/mp4", videoCodec: "avc",
      canDecodeVideo: true, hasAudio: false, canDecodeAudio: true },
    roi: { x: 0, y: 0, width: 1, height: 1 }, status: "queued", analysis: null, error: null });
  const peaks = new Map();
  for (let tick = 120; tick <= 130; tick++) {
    const row = new Float32Array(36);
    row.set([tick * 2, 270, .95]);
    peaks.set(tick, row);
  }
  const result = { size: 0, key: JSON.stringify([instanceId, trackingVersion, "replay-v1", 0, 0, 60, []]),
    data: { first: 0, players: ["A","B","C","D"], sides: [[0,["A","B","?1"]]],
      tracks: new Float32Array(), peaks, events: [
        { f: 12, p: "A", a: "set", side: "near" }, { f: 13, p: "B", a: "attack", side: "near" }] } };
  await store.updateReplay(instanceId, "result", () => result);
  await store.updateReplay(instanceId, "names", () => ({ A: "Ari" }));
  const tracePanel = await openAnalysis(checked, "traceRange", { ...connected, projectInstanceId: instanceId });
  const traceSelector = '[role="group"][aria-label="Set traces"]';
  for (let i = 0; i < 20 && !tracePanel.querySelector(traceSelector); i++)
    await act(async () => new Promise(resolve => setTimeout(resolve, 5)));
  const traces = tracePanel.querySelector(traceSelector);
  await act(async () => tracePanel.querySelector('[aria-label="Ball trail"] input').click());
  await act(async () => traces.querySelector("input").click());
  const choose = async (select, value) => act(async () => {
    select.value = value;
    select.dispatchEvent(new window.Event("change", { bubbles: true }));
  });
  const [range, side] = traces.querySelectorAll("select");
  const tracePath = () => document.querySelector("svg.da-overlay path");
  assert.deepEqual([...range.options].map(o => o.textContent), ["Up to current time", "Whole game"]);
  assert.equal(range.value, "current");
  assert.equal(tracePath(), null);
  await choose(range, "game");
  assert.match(tracePath().getAttribute("d"), /L260,270$/);
  assert.ok(button("Replay set by Ari"));
  await choose(side, "far");
  assert.equal(tracePath(), null);
  assert.equal(button("Replay set by Ari"), undefined);
  await choose(side, "near");
  await click("Set traces settings", traces);
  assert.equal(traces.querySelector("select"), null);
  assert.equal(traces.querySelector("input").checked, true);
  assert.ok(button("Replay set by Ari"));
  await click("Set traces settings", traces);
  assert.deepEqual([...traces.querySelectorAll("select")].map(s => s.value), ["game", "near", "", ""]);
  await choose(traces.querySelector("select"), "current");
  assert.equal(tracePath(), null);
  assert.equal(button("Replay set by Ari"), undefined);
  await act(async () => document.querySelector('.rd-rally-focus-rail .da-markers button[data-action="set"]').click());
  assert.equal(tracePath().getAttribute("d"), "M240,270");
  assert.equal(button("Replay set by Ari"), undefined);
  await act(async () => document.querySelector('.rd-rally-focus-rail .da-markers button[data-action="attack"]').click());
  assert.match(tracePath().getAttribute("d"), /L260,270$/);
  assert.ok(button("Replay set by Ari"));
  // A saved result stays usable until the user changes a setting and reruns.
  assert.equal(button("Update player tracking", tracePanel), undefined);
  assert.equal(button("Update match insights", tracePanel), undefined);
  const teamSize = tracePanel.querySelector(".da-filters select");
  assert.equal(teamSize.value, "0");
  await choose(teamSize, "2");
  assert.equal(button("Update match insights", tracePanel).disabled, false);
  await choose(teamSize, "0");
  assert.equal(button("Update match insights", tracePanel), undefined);
  const setterSelector = '.da-actions select[aria-label="Player for Set at 0:12.0"]';
  const setterName = panel => panel.querySelector(setterSelector).parentElement.querySelector("b").textContent;
  assert.equal(setterName(tracePanel), "Ari");
  const restoredPanel = await openAnalysis(checked, "restoredPanel", { ...review, projectInstanceId: instanceId });
  for (let i = 0; i < 20 && !restoredPanel.querySelector(".da-actions"); i++)
    await act(async () => new Promise(resolve => setTimeout(resolve, 5)));
  assert.equal(button("Update player tracking", restoredPanel), undefined);
  assert.equal(setterName(restoredPanel), "Ari");
  assert.match(restoredPanel.querySelector(".da-stats").textContent, /Ari/);
  assert.ok(document.querySelectorAll('.da-markers button[aria-label*="Ari"]').length >= 1);
  const stats = restoredPanel.querySelector(".da-stats");
  assert.equal(stats.querySelector("select"), null);
  assert.deepEqual([...stats.querySelectorAll('[role="tab"]')].map(tab => tab.textContent),
    ["Set pairs", "Kill rate", "Serving", "Passing"]);
  assert.equal(stats.querySelector("summary").textContent, "Statistics");
  assert.match(stats.textContent, /Setter ↓Attacker →1 pair/);
  assert.match(stats.textContent, /same rally/);
  const pair = stats.querySelector('[data-pairs="1"] button');
  assert.match(pair.getAttribute("aria-label"), /Setter Ari → Attacker B/);
  assert.ok(pair.parentElement.style.background.includes("--td-accent"));
  await click("Kill rate", stats);
  const attackTable = stats.querySelector('table[aria-label="Kill rate"]');
  assert.equal(attackTable.querySelector("thead th:last-child").textContent, "Hit %");
  assert.equal(attackTable.querySelector("tbody tr:first-child td:last-child").textContent, "—");
  assert.equal(attackTable.querySelector("tfoot td:last-child").textContent, "100.0%");
  await act(async () => button("Kill rate", stats).dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true })));
  assert.equal(stats.querySelector('[aria-selected="true"]').textContent, "Serving");
  assert.equal(document.activeElement, button("Serving", stats));
  await click("Passing", stats);
  assert.deepEqual([...stats.querySelectorAll('[scope="colgroup"]')].map(th => th.textContent), ["Digs", "Receives"]);
  const boxes = restoredPanel.querySelector('[role="group"][aria-label="Player boxes"]');
  const visibility = boxes.querySelector(".da-suboptions select");
  assert.deepEqual([...visibility.options].map(option => option.textContent),
    ["Always", "Only during play", "Only during contact"]);
  assert.equal(visibility.value, "play");
  await act(async () => {
    visibility.value = "always";
    visibility.dispatchEvent(new window.Event("change", { bubbles: true }));
  });
  await act(async () => boxes.querySelector("input").click());
  assert.equal(boxes.querySelector(".da-suboptions"), null);
  await act(async () => boxes.querySelector("input").click());
  assert.equal(boxes.querySelector("select").value, "always");
  await click("Player boxes settings", boxes);
  assert.equal(boxes.querySelector("input").checked, true);
  assert.equal(boxes.querySelector("select"), null);
  await click("Player boxes settings", boxes);
  assert.equal(boxes.querySelector("select").value, "always");
  const markers = document.querySelectorAll(".rd-timeline-rail .da-markers button");
  assert.ok(markers.length >= 2);
  for (const tick of markers) {
    assert.equal(tick.textContent, "");
    assert.equal(tick.hasAttribute("title"), false);
    assert.ok(tick.getAttribute("aria-label"));
  }
  const set = document.querySelector('.rd-rally-focus-rail .da-markers button[data-action="set"]');
  const attack = document.querySelector('.rd-rally-focus-rail .da-markers button[data-action="attack"]');
  assert.equal(set.textContent, "AriSet");
  assert.equal(set.dataset.above, "false");
  assert.equal(attack.dataset.above, set.dataset.above);
  await act(async () => [...markers].find(tick => tick.dataset.action === "attack").click());
  assert.equal(attack.getAttribute("aria-current"), "true");
  await act(async () => set.click());
  assert.equal(set.getAttribute("aria-current"), "true");
  await click("Set pairs", stats);
  const setter = restoredPanel.querySelector(setterSelector);
  const row = setter.closest(".da-action-row");
  assert.equal(row.querySelector(".da-action-undo"), null);
  assert.deepEqual([...setter.options].map(o => o.textContent), ["Ari (A)", "B", "C", "D"]);
  const serverSelect = restoredPanel.querySelector('.da-actions select[aria-label^="Player for Serve"]');
  assert.equal(serverSelect.value.startsWith("?"), true);
  assert.equal([...serverSelect.options].filter(o => o.disabled).length, 2);
  async function assign(player) {
    await act(async () => {
      setter.value = player;
      setter.dispatchEvent(new window.Event("change", { bubbles: true }));
    });
  }
  await assign("C");
  assert.equal(row.dataset.side, "far");
  assert.equal(set.textContent, "CSet");
  assert.equal(set.dataset.above, "true");
  assert.equal(set.getAttribute("aria-current"), "true");
  assert.equal(attack.textContent, "BAttack");
  assert.match(stats.querySelector('[data-pairs="1"] button').getAttribute("aria-label"), /Setter C → Attacker B/);
  await assign("D");
  assert.match(row.querySelector(".da-action-undo").title, /restore Ari/);
  const actionSelector = 'select[aria-label="Action at 0:12.0"]';
  const action = row.querySelector(actionSelector);
  assert.deepEqual([...action.options].map(o => o.textContent), ["Set", "Pass", "Attack", "Free ball", "No contact"]);
  await choose(action, "pass");
  assert.equal(stats.querySelector('[data-pairs="1"]'), null);
  assert.equal(row.querySelector(".da-action-player select").value, "D");
  await choose(action, "none");
  assert.equal(row.dataset.dismissed, "true");
  assert.equal(row.querySelector(".da-action-player"), null);
  const reopened = await openAnalysis(checked, "corrected", { ...review, projectInstanceId: instanceId });
  for (let i = 0; i < 20 && !reopened.querySelector(actionSelector); i++)
    await act(async () => new Promise(resolve => setTimeout(resolve, 5)));
  const savedAction = reopened.querySelector(actionSelector);
  assert.equal(savedAction.value, "none");
  await act(async () => savedAction.closest(".da-action-row").querySelector('[aria-label^="Undo action change"]').click());
  assert.equal(savedAction.value, "set");
  const savedSetter = reopened.querySelector(setterSelector);
  assert.equal(savedSetter.value, "D");
  const noManagementButtons = panel => {
    assert.equal(button("Export match insights", panel), undefined);
    assert.equal(button("Reset match insights for this video", panel), undefined);
    assert.doesNotMatch(panel.textContent, /Rally Replay comparison/);
  };
  noManagementButtons(reopened);
  await act(async () => reopened.querySelector(".da-action-undo").click());
  assert.equal(savedSetter.value, "A");
  assert.equal(reopened.querySelector(".da-action-undo"), null);
  assert.match(reopened.querySelector('[data-pairs="1"] button').getAttribute("aria-label"), /Setter Ari → Attacker B/);
  assert.deepEqual((await store.readReplay(instanceId, "actionPlayers")).players, {});
  await click("Rallies");
  const rallyCard = document.querySelector(".rw-panel + .da-panel");
  assert.equal(rallyCard.open, false);
  assert.equal(rallyCard.querySelector("summary").textContent, "Match Insights BETA");
  await act(async () => rallyCard.querySelector("summary").click());
  noManagementButtons(rallyCard);
  assert.equal(setterName(rallyCard), "Ari");
  assert.match(rallyCard.querySelector(".da-stats").textContent, /Ari/);
  // All checked hides the timeline even when a clip is still selected.
  if (!document.querySelector(".rw-complete")) await click("All checked");
  assert.ok(document.querySelector(".rw-complete"));
  await act(async () => rallyCard.querySelectorAll(".da-action-seek")[3].click());
  assert.equal(document.querySelector(".rw-bound-head h2").textContent, "Rally 2");
  assert.equal(document.querySelector(".rw-bounds-rail").getAttribute("aria-valuenow"), "30");
  await click("← Review rallies");
  assert.ok(document.querySelector(".rw-complete"));
  await act(async () => rallyCard.querySelector('[data-pairs="1"] button').click());
  assert.equal(document.querySelector(".rw-bound-head h2").textContent, "Rally 1");
  assert.equal(document.querySelector(".rw-bounds-rail").getAttribute("aria-valuenow"), "10");
  await click("← Review rallies");
  assert.ok(document.querySelector(".rw-complete"));
  await act(async () => rallyCard.querySelectorAll(".da-action-seek")[1].click());
  assert.equal(document.querySelector(".rw-bounds-rail").getAttribute("aria-valuenow"), "12");
  await click("← Review rallies");
  await click("All rallies (3) →");
  const mapTicks = [...document.querySelectorAll(".rw-source-map .da-markers button")];
  assert.equal(mapTicks.length, 5);
  assert.ok(mapTicks.every(tick => !tick.textContent && tick.style.top && !tick.style.left));
  assert.equal(mapTicks.find(tick => tick.dataset.action === "set").style.top, "40%");
  // A serve at the exact midpoint only belongs to the second column.
  const right = document.querySelectorAll(".rw-source-track")[1];
  const midpoint = right.querySelector(".da-markers button");
  assert.equal(midpoint.style.top, "0%");
  await act(async () => midpoint.click());
  assert.match(document.querySelector(".rw-browser-position").textContent, /Rally 2 at 0:30.0/);
  await click("Hide timeline");
  assert.equal(document.querySelector(".rw-source-map"), null);
  await click("Show timeline");
  await click("Edit rally 2");
  const focusedMarkers = () => [...document.querySelectorAll(".rw-bounds-rail .da-markers button")];
  assert.equal(focusedMarkers().length, 1);
  assert.equal(focusedMarkers()[0].dataset.action, "serve");
  assert.equal(rallyCard.open, true);
  await act(async () => rallyCard.querySelector('[data-pairs="1"] button').click());
  assert.equal(document.querySelector(".rw-bound-head h2").textContent, "Rally 1");
  const rallyRail = document.querySelector(".rw-bounds-rail");
  assert.equal(rallyRail.getAttribute("aria-valuenow"), "10");
  assert.deepEqual(focusedMarkers().map(node => node.dataset.action), ["serve","set","attack"]);
  const focusedSet = focusedMarkers()[1];
  assert.equal(focusedSet.textContent, "AriSet");
  await act(async () => focusedSet.click());
  assert.equal(rallyRail.getAttribute("aria-valuenow"), "12");
  assert.equal(focusedSet.getAttribute("aria-current"), "true");
  assert.equal(rallyRail.querySelectorAll(".rw-trim-handle").length, 2);
  await click("Editor");
  assert.equal(document.querySelectorAll(".da-panel").length, 1);
  assert.ok(document.querySelector(".rd-rally-focus-rail .da-markers"));
  assert.ok(await store.readReplay(instanceId, "result"));
  const multi = { ...checked, scoreTracking: { ...checked.scoreTracking, scoreChanges: [
    { id: "set2", kind: "set", timestamp: 30, rallyId: "R002", team1Score: 0, team2Score: 0,
      nearTeam: 1, trackSets: true, winner: 1 },
    { id: "match2", kind: "match", timestamp: 41, rallyId: "R003", team1Score: 0, team2Score: 0,
      team1Name: "A", team2Name: "B", team1Sets: 0, team2Sets: 0, nearTeam: 1, trackSets: false },
  ] } };
  const matches = [0,41].map((start, i) => {
    const players = result.data.players.map(p => "M" + (i + 1) + "-" + p);
    return { start, end: i ? 60 : 41, number: i + 1, players, first: start * 10,
      tracks: result.data.tracks, sides: [[start, [...players.slice(0,2), "?1"]]] };
  });
  await store.updateReplay(instanceId, "result", () => ({
    ...result, key: JSON.stringify([...JSON.parse(result.key),
      ...matches.map(({ start, number }) => [{ start, number, switches: [] }, 0])]),
    data: { ...result.data, matches, players: matches.flatMap(m => m.players), sides: matches.flatMap(m => m.sides),
      events: [...result.data.events.map(e => ({ ...e, p: "M1-" + e.p })),
        { f: 32, p: "M1-B", a: "set", side: "near" }, { f: 33, p: "M1-A", a: "attack", side: "near" }] },
  }));
  const scoped = await openAnalysis(multi, "scoped", { ...connected, projectInstanceId: instanceId });
  const scopeSelector = 'select[aria-label="Statistics scope"]';
  for (let i = 0; i < 20 && !scoped.querySelector(scopeSelector); i++)
    await act(async () => new Promise(resolve => setTimeout(resolve, 5)));
  const scope = scoped.querySelector(scopeSelector);
  assert.deepEqual([...scope.options].map(opt => opt.textContent),
    ["All matches", "Match 1 · All sets", "Match 1 · Set 1", "Match 1 · Set 2", "Match 2"]);
  const pairs = () => scoped.querySelector(".da-pair-key span").textContent;
  assert.equal(pairs(), "2 pairs");
  const nameScope = scoped.querySelector(".da-names select");
  assert.deepEqual([...nameScope.options].map(opt => opt.textContent),
    ["Match 1 · All sets", "Match 1 · Set 1", "Match 1 · Set 2", "Match 2"]);
  const nameInput = p => scoped.querySelector('[aria-label="Name for player ' + p + '"]');
  const editName = async (p, name) => act(async () => {
    const input = nameInput(p);
    Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set.call(input, name);
    input.dispatchEvent(new window.Event("input", { bubbles: true }));
  });
  assert.equal(nameInput("M1-A").value, "Ari");
  assert.equal(scoped.querySelectorAll(".da-stats tbody tr").length, 11);
  await editName("M1-B", "Bea");
  await choose(nameScope, nameScope.options[2].value);
  assert.equal(nameInput("M1-A").placeholder, "Ari");
  await editName("M1-A", "Bea");
  await editName("M1-B", " ari ");
  assert.match(scoped.querySelector('[data-pairs="2"] button').getAttribute("aria-label"), /Setter Ari → Attacker Bea/);
  assert.equal(scoped.querySelectorAll(".da-stats tbody tr").length, 10);
  await choose(nameScope, nameScope.options[3].value);
  assert.equal(nameInput("M2-A").value, "");
  await editName("M2-C", "Ari");
  assert.equal(scoped.querySelectorAll(".da-stats tbody tr").length, 9);
  await choose(nameScope, nameScope.options[2].value);
  await editName("M1-A", "");
  assert.equal(scoped.querySelector('[data-pairs="2"]'), null);
  assert.equal(scoped.querySelectorAll(".da-stats tbody tr").length, 11);
  await editName("M1-A", "Bea");
  await choose(scope, scope.options[3].value);
  assert.equal(pairs(), "1 pair");
  assert.equal(scoped.querySelectorAll(".da-action-row").length, 7);
  assert.match(scoped.querySelector('[data-pairs="1"] button').getAttribute("aria-label"), /Setter ari → Attacker Bea/);
  await click("Serving", scoped);
  const serveTotal = () => scoped.querySelector("tfoot td").textContent;
  assert.equal(serveTotal(), "1");
  await choose(scope, scope.options[1].value);
  assert.equal(serveTotal(), "2");
  await choose(scope, scope.options[0].value);
  assert.equal(serveTotal(), "3");
  assert.equal([...scoped.querySelectorAll("tbody th")].filter(th => th.textContent.includes("Unknown")).length, 3);
  await choose(scope, scope.options[2].value);
  await click("Rallies");
  assert.equal(document.querySelector(scopeSelector).value, scope.options[2].value);
  assert.ok(document.querySelector(".rw-player .da-overlay"));
  await click("Editor");
  const detached = await openAnalysis(checked, "disconnected", review);
  assert.equal(button("Generate match insights", detached).disabled, true);
  console.log("Rallies UI: combined decisions, web shortcuts, shared Editor state, trims/undo, serve reviews, missing rallies, disconnected playback guards and source reconnection passed.");
} finally { await act(async () => root.unmount()); dom.window.close(); await server.close(); }

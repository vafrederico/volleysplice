import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { JSDOM } from "jsdom";
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { createServer } from "vite";

// Exercise chapter export through the production Rally Desk without serving the app.
const server = await createServer({
  root: fileURLToPath(new URL("..", import.meta.url)),
  resolve: { dedupe: ["react", "react-dom"] },
  server: { middlewareMode: true, hmr: false, ws: false },
  appType: "custom",
});
const dom = new JSDOM('<div id="root"></div>', { url: "https://example.test", pretendToBeVisual: true });
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  Element: dom.window.Element,
  HTMLElement: dom.window.HTMLElement,
  IS_REACT_ACT_ENVIRONMENT: true,
  ResizeObserver: class { observe() {} disconnect() {} },
  requestAnimationFrame: callback => setTimeout(callback, 0),
  cancelAnimationFrame: clearTimeout,
});
Object.defineProperty(globalThis, "navigator", { value: dom.window.navigator, configurable: true });
dom.window.HTMLDialogElement.prototype.showModal = function () { this.open = true; };
dom.window.HTMLDialogElement.prototype.close = function () { this.open = false; };
dom.window.HTMLElement.prototype.scrollIntoView = () => {};
dom.window.HTMLCanvasElement.prototype.getContext = () => null;
dom.window.HTMLMediaElement.prototype.pause = () => {};
window.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
window.scrollTo = () => {};
window.localStorage.setItem("volleycut:rally-desk-tour:v1", "dismissed");
let copied = "";
let download;
let downloadedBlob;
Object.defineProperty(navigator, "clipboard", { value: { writeText: async (text) => { copied = text; } } });
const originalCreateURL = URL.createObjectURL;
const originalRevokeURL = URL.revokeObjectURL;
URL.createObjectURL = (blob) => { downloadedBlob = blob; return "blob:chapters"; };
URL.revokeObjectURL = () => {};
dom.window.HTMLAnchorElement.prototype.click = function () { download = this.download; };
const root = createRoot(document.getElementById("root"));

try {
  const { RallyDesk } = await server.ssrLoadModule("/src/designs/taste/index.tsx");
  const { createCutDraft, applyPaddingToCachedCuts } = await server.ssrLoadModule("/src/lib/cut-draft.ts");
  const { createScoreTracking, addServeMarker } = await server.ssrLoadModule("/src/lib/score-tracking.ts");
  const seed = {
    analysisId: "synthetic-chapters", recordingId: "synthetic-chapters", duration: 60,
    rallies: [10, 40].map((start, index) => ({ id: `R${index + 1}`, start, end: start + 10, confidence: 1, included: true })),
    ignoredIntervals: [],
  };
  const fixture = (scoreTracking) => {
    const draft = { ...applyPaddingToCachedCuts(createCutDraft(seed), 0, 0, 60), scoreTracking };
    return {
      state: "ready", projectId: seed.recordingId, projectName: "Match", sourceName: "Match.mp4",
      sourceSize: 1000, sourceNeedsReconnect: true, sourceFile: null, videoUrl: null, productAnalysis: null,
      duration: 60, width: 320, height: 240, gameStart: 0, gameEnd: 60,
      cropCourt: false, sideSwitchEnabled: false, projectStatus: "ready",
      draft, modelDraft: draft, draftSeed: seed, suppression: undefined, cleanupSuggestions: [],
      projects: [], workActivity: [], exportJob: null, selectProject() {},
      attachSource: async () => ({ ok: false, message: "No source in this fixture", videoUrl: null }),
      queueVideoExport() {}, saveDraft() {},
    };
  };
  const click = async (element) => { assert.ok(element); await act(async () => element.click()); };
  const button = (text) => [...document.querySelectorAll("button")].find((node) => node.textContent === text);
  const credit = () => [...document.querySelectorAll("label")].find((node) => node.textContent.includes("Include VolleySplice credit")).querySelector("input");
  const field = name => [...document.querySelectorAll(".td-chapter-options label")]
    .find(node => node.querySelector("strong")?.textContent === name)?.querySelector("input");
  const plain = "0:10 0–0 - Team 1 serving";
  const credited = `Edited with https://volleysplice.com\n\n${plain}`;
  const openChapters = async (scoreTracking, key) => {
    await act(async () => root.render(React.createElement(RallyDesk, { review: fixture(scoreTracking), key })));
    await click(button("Export"));
    await click(document.querySelector('input[value="chapters"]'));
  };
  await openChapters(addServeMarker(createScoreTracking(), 42, "near", { id: "S2", rallyId: "R2" }), "with-serve");
  assert.equal(credit().checked, true);
  assert.equal(document.querySelector("pre").textContent, credited);
  await click(button("Copy to clipboard"));
  assert.equal(copied, credited);
  await click(button("Download text file"));
  assert.equal(download, "Match-youtube-chapters.txt");
  assert.equal(await downloadedBlob.text(), `${credited}\n`);
  await click(credit());
  assert.equal(credit().checked, false);
  assert.equal(document.querySelector("pre").textContent, plain);
  await click(button("Download text file"));
  assert.equal(await downloadedBlob.text(), `${plain}\n`);
  await click(button("Copy to clipboard"));
  assert.equal(copied, plain);
  await openChapters(createScoreTracking(), "without-serves");
  assert.equal(field("Match starts"), undefined);
  assert.equal(field("Set starts"), undefined);
  assert.equal(field("Match/set on each point"), undefined);
  assert.equal(button("Copy to clipboard").disabled, true);
  assert.equal(document.querySelector("pre").textContent, "No retained rally is available for chapters.");
  downloadedBlob = undefined;
  await click(button("Download text file"));
  assert.equal(downloadedBlob, undefined, "empty chapter export must not download a file");
  await click(document.querySelector('input[value="xml"]'));
  assert.equal(button("Reconnect source for timeline").disabled, true);

  // Exercise both timeline downloads using an actual container, without a decoder or encoder.
  const data = readFileSync(new URL("../../ios/Tests/Fixtures/ios-export-fixture.mp4.b64", import.meta.url), "ascii");
  const sourceFile = new File([Buffer.from(data, "base64")], "A & B#.mp4", { type: "video/mp4" });
  const timelineSeed = { ...seed, duration: 20, rallies: seed.rallies.map((rally, i) =>
    ({ ...rally, start: 2 + i * 10, end: 6 + i * 10 })) };
  const draft = applyPaddingToCachedCuts(createCutDraft(timelineSeed), 0, 0, 20);
  const review = { ...fixture(createScoreTracking()), sourceFile, sourceName: sourceFile.name,
    sourceNeedsReconnect: false, duration: 20, gameEnd: 20, draft, modelDraft: draft, draftSeed: timelineSeed,
    queueVideoExport() { assert.fail("Timeline export must not render video"); } };
  await act(async () => root.render(React.createElement(RallyDesk, { review, key: "timeline" })));
  await click(button("Export"));
  async function downloadTimeline(format) {
    downloadedBlob = undefined;
    await click(document.querySelector(`input[value="${format}"]`));
    await click(button("Download " + format.toUpperCase()));
    for (let i = 0; i < 100 && !downloadedBlob; i++) {
      await act(async () => new Promise(resolve => setTimeout(resolve, 10)));
    }
    assert.ok(downloadedBlob, document.querySelector(".td-status-message")?.textContent);
    assert.equal(download, "A & B#-highlights." + format);
    const doc = new window.DOMParser().parseFromString(await downloadedBlob.text(), "application/xml");
    assert.equal(doc.querySelector("parsererror"), null);
    return doc;
  }
  for (const format of ["xml", "fcpxml"]) {
    const doc = await downloadTimeline(format);
    if (format === "xml") {
      assert.equal(doc.querySelector("pathurl").textContent, "file://localhost/A%20%26%20B%23.mp4");
      const clips = doc.querySelectorAll("sequence > media > video > track > clipitem");
      assert.equal(clips.length, 2);
      assert.equal(clips[1].querySelector("in").textContent, "120");
      assert.equal(clips[1].querySelector("start").textContent, "40");
    } else {
      const clips = doc.querySelectorAll("spine > asset-clip");
      assert.equal(clips.length, 2);
      assert.equal(clips[1].getAttribute("start"), "120/10s");
      assert.equal(clips[1].getAttribute("offset"), "40/10s");
      assert.equal(doc.querySelector("asset").getAttribute("name"), sourceFile.name);
    }
  }
  const { originals } = await server.ssrLoadModule("/src/lib/on-device/recording-list.ts");
  const playlist = new File([], "playlist");
  const names = [sourceFile.name, "B.mp4", "C.mp4"];
  originals.set(playlist, names.map((name, i) => ({
    file: new File([sourceFile], name, { type: sourceFile.type }), start: i * 20, duration: 20,
  })));
  const joinedSeed = { ...seed, rallies: seed.rallies.map((rally, i) =>
    ({ ...rally, start: 18 + i * 20, end: 22 + i * 20 })) };
  const joinedDraft = applyPaddingToCachedCuts(createCutDraft(joinedSeed), 0, 0, 60);
  const joinedReview = { ...review, sourceFile: playlist, duration: 60, gameEnd: 60,
    draft: joinedDraft, modelDraft: joinedDraft, draftSeed: joinedSeed };
  await act(async () => root.render(React.createElement(RallyDesk, { review: joinedReview, key: "joined" })));
  await click(button("Export"));
  const xml = await downloadTimeline("xml");
  const pieces = [...xml.querySelectorAll("sequence > media > video > track > clipitem")];
  assert.deepEqual(pieces.map(p => p.querySelector("name").textContent), [names[0], names[1], names[1], names[2]]);
  assert.deepEqual(pieces.map(p => p.querySelector("in").textContent), ["180", "0", "180", "0"]);
  const fcp = await downloadTimeline("fcpxml");
  assert.deepEqual([...fcp.querySelectorAll("asset")].map(a => a.getAttribute("name")), names);
  assert.deepEqual([...fcp.querySelectorAll("asset-clip")].map(a => a.getAttribute("offset")),
    ["0s", "20/10s", "40/10s", "60/10s"]);
  console.log("Rally Desk XML and FCPXML timeline downloads passed.");
  const multiple = addServeMarker(createScoreTracking(),42,"near",{id:"S2",rallyId:"R2"});
  multiple.scoreChanges = [{
    id:"second",timestamp:40,rallyId:"R2",kind:"match",nearTeam:1,team1Name:"Pine",team2Name:"Tide",
    team1Score:5,team2Score:3,trackSets:true,team1Sets:1,team2Sets:0,
  }];
  await openChapters(multiple,"multiple");
  await click(credit());
  for (const name of ["Match starts","Set starts","Match/set on each point"]) assert.equal(field(name).checked,false);
  await click(field("Match/set on each point"));
  assert.equal(document.querySelector("pre").textContent,"0:10 Match 2 · Set 2 - 5–3 - Pine serving");
  await click(field("Match starts"));
  await click(field("Set starts"));
  const structured = "0:00 Match 1 · Team 1 vs Team 2\n0:10 Match 2 · Pine vs Tide / Set 2 / 5–3 - Pine serving";
  assert.equal(document.querySelector("pre").textContent,structured);
  await click(button("Copy to clipboard"));
  assert.equal(copied,structured);
  await click(button("Download text file"));
  assert.equal(await downloadedBlob.text(),structured+"\n");
  await click(field("Include score"));
  await click(field("Include serving team"));
  assert.equal(document.querySelector("pre").textContent,structured.split(" / 5–3")[0]);
  console.log("Rally Desk chapter, match, set, XML and FCPXML export checks passed.");
} finally {
  await act(async () => root.unmount());
  await server.close();
  URL.createObjectURL = originalCreateURL;
  URL.revokeObjectURL = originalRevokeURL;
  dom.window.close();
}

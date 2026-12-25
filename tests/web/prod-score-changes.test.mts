import assert from "node:assert/strict";
import test from "node:test";
import { preferredBoardStyle, rememberBoardStyle } from "../../prod/src/lib/board-preferences.ts";
import {
  createScoreTracking,
  addServeMarker,
  deriveScoreAt,
  migrateScoreTracking,
  scoreTrackingOutsideExcludedRallies,
  type ScoreTracking,
} from "../../prod/src/lib/score-tracking.ts";
import {
  drawScoreOverlay,
  type ScoreOverlayCanvasContext,
  prepareScoreOverlay,
  scoreOverlayLayout,
  scoreOverlaySnapshot,
  scorePointTimelineSnapshot,
} from "../../prod/src/lib/score-overlay.ts";
import {
  defaultBoardStyle,
  initialMatch,
  scoreContext,
  isMissingAnchor,
  reanchorChanges,
  lowContrast,
  type ScoreChange,
} from "../../prod/src/lib/score-changes.ts";

test("local scoreboard defaults exclude match data and ignore name or visibility edits", () => {
  let raw: string | null = null;
  const storage = {
    getItem: () => raw,
    setItem: (_key: string, value: string) => { raw = value; },
  };
  const custom = { ...defaultBoardStyle, rows: 2 as const, size: 145, showSets: false };
  rememberBoardStyle(storage, defaultBoardStyle, custom, false);
  assert.deepEqual(Object.keys(JSON.parse(storage.getItem()!)).sort(), ["colors", "rows", "size"]);
  rememberBoardStyle(storage, defaultBoardStyle, { ...defaultBoardStyle, showSets: false }, false);
  assert.deepEqual(preferredBoardStyle(storage), { ...custom, showSets: true });
  rememberBoardStyle(storage, defaultBoardStyle, defaultBoardStyle, true);
  assert.deepEqual(preferredBoardStyle(storage), defaultBoardStyle);
  raw = JSON.stringify({ ...custom, colors: ["bad"] });
  assert.equal(preferredBoardStyle(storage), undefined);
  assert.equal(preferredBoardStyle({ getItem() { throw Error("blocked"); } }), undefined);
  assert.doesNotThrow(() => rememberBoardStyle({ setItem() { throw Error("full"); } }, defaultBoardStyle, custom, false));
});

const start = {
  ...initialMatch({ team1Name: "Cedar", team2Name: "Harbor" }),
  team1Score: 8,
  team2Score: 5,
  trackSets: true,
  team1Sets: 1,
};
const correction: ScoreChange = {
  id: "fix",
  kind: "correction",
  timestamp: 20,
  rallyId: "R2",
  team1Score: 12,
  team2Score: 11,
};
const set: ScoreChange = {
  id: "set",
  kind: "set",
  timestamp: 40,
  rallyId: "R4",
  team1Score: 0,
  team2Score: 0,
  nearTeam: 2,
  winner: 1,
  trackSets: true,
};
const match: ScoreChange = {
  ...initialMatch({ team1Name: "ABC", team2Name: "XYZ" }),
  id: "next",
  timestamp: 60,
  rallyId: "R6",
  style: { ...defaultBoardStyle, rows: 2, size: 125 },
};
function fixture(): ScoreTracking {
  let s = createScoreTracking();
  for (let i = 0; i < 8; i++)
    s = addServeMarker(s, i * 10, i === 1 || i === 5 ? "far" : "near", {
      id: "S" + i,
      rallyId: "R" + i,
    });
  return {
    ...s,
    scoreChanges: [start, correction, set, match],
    sideSwitchMarkers: [{ id: "switch", timestamp: 40, origin: "manual" }],
  };
}
const score = (s: ScoreTracking, time: number) => {
  const d = deriveScoreAt(s, time);
  return [d.team1Score, d.team2Score, d.servingTeamId];
};

test("a correction is absolute, preserves real history, and never invents a serve", () => {
  const s = fixture();
  assert.deepEqual(score(s, 10), [8, 6, "team-2"]);
  assert.deepEqual(score(s, 20), [12, 11, "team-1"]);
  assert.deepEqual(score(s, 30), [13, 11, "team-1"]);
  assert.deepEqual(
    deriveScoreAt(s, 30).points.map((p) => p.serveMarkerId),
    ["S1", "S3"],
  );
  s.serveMarkers[1].side = "near";
  assert.deepEqual(score(s, 20), [12, 11, "team-1"]);
  s.serveMarkers[3].ignorePreviousPoint = true;
  assert.deepEqual(score(s, 30), [12, 11, "team-1"]);
  s.serveMarkers[3].ignorePreviousPoint = false;
  s.serveMarkers[3].side = "review";
  assert.deepEqual(score(s, 30), [12, 11, null]);
  s.serveMarkers[3].side = "near";
  const cut = scoreTrackingOutsideExcludedRallies(s, new Set(["R2"]));
  assert.deepEqual(score(cut, 20), [12, 11, null]);
  assert.deepEqual(score(cut, 30), [13, 11, "team-1"]);
  s.scoreChanges!.splice(2, 0, {
    ...correction,
    id: "fix2",
    timestamp: 30,
    rallyId: "R3",
    team1Score: 3,
  });
  assert.deepEqual(score(s, 30), [3, 11, "team-1"]);
});

test("explicit sides override a coincident switch, sets stay with the team and matches reset everything", () => {
  const s = fixture();
  assert.equal(scoreContext(s, 0).set, 2);
  assert.deepEqual(score(s, 40), [0, 0, "team-2"]);
  assert.deepEqual(score(s, 50), [1, 0, "team-1"]);
  assert.deepEqual(scoreContext(s, 50).sets, [2, 0]);
  assert.equal(scoreContext(s, 50).set, 3);
  assert.deepEqual(
    scorePointTimelineSnapshot(prepareScoreOverlay({ scoreTracking: s }), 40)
      .points,
    [],
  );
  assert.deepEqual(score(s, 60), [0, 0, "team-1"]);
  assert.deepEqual(scoreContext(s, 60).sets, [0, 0]);
  assert.equal(scoreContext(s, 60).trackSets, false);
  for (const winner of [0, 2, 2, 1] as const) {
    s.scoreChanges![2] = { ...set, winner };
    assert.deepEqual(scoreContext(s, 50).sets, [
      1 + Number(winner === 1),
      Number(winner === 2),
    ]);
    assert.deepEqual(scoreContext(s, 60).sets, [0, 0]);
  }
});

test("a tracked set enables earlier totals without leaking its win or crossing matches", () => {
  const second = { ...set, trackSets: false };
  const third = { ...set, id: "third", timestamp: 50, rallyId: "R5", winner: 2 as const };
  const s = { ...fixture(), scoreChanges: [third, match, correction, second] };
  const prepared = prepareScoreOverlay({ scoreTracking: s });
  const at = (time: number) => scoreOverlaySnapshot(prepared, time);
  assert.deepEqual(at(0).sets, [0, 0]);
  assert.deepEqual(at(30).sets, [0, 0]);
  assert.equal(at(30).team1Score, 13);
  assert.deepEqual(at(40).sets, [1, 0]);
  assert.deepEqual(at(50).sets, [1, 1]);
  assert.equal(at(60).sets, undefined);
  assert.equal(scoreContext(s, 40).trackedByLaterSet, true);
  assert.equal(scoreContext(s, 50).trackedByLaterSet, false);

  const removed = { ...s, scoreChanges: [correction, second, match] };
  assert.equal(scoreContext(removed, 0).trackSets, false);
  const later = {
    ...removed,
    scoreChanges: [...removed.scoreChanges, { ...third, timestamp: 70, rallyId: "R7" }],
  };
  assert.equal(scoreContext(later, 40).trackSets, false);
  assert.equal(scoreContext(later, 60).trackSets, true);
  const hidden = { ...match, style: { ...defaultBoardStyle, showSets: false } };
  const scoreTracking = { ...later, scoreChanges: [hidden, later.scoreChanges.at(-1)!] };
  assert.equal(scoreOverlaySnapshot(prepareScoreOverlay({ scoreTracking }), 60).sets, undefined);
});

test("padding picks the upcoming match without leaking its name or style into active play", () => {
  const s = fixture();
  const options = prepareScoreOverlay({
    scoreTracking: s,
    rallyRanges: [
      { coreStart: 50, coreEnd: 57, keepStart: 48, keepEnd: 59 },
      { coreStart: 60, coreEnd: 65, keepStart: 58, keepEnd: 67 },
    ],
    mergedRanges: [{ start: 48, end: 67 }],
  });
  assert.equal(scoreOverlaySnapshot(options, 56).team1Name, "Cedar");
  assert.equal(scoreOverlaySnapshot(options, 58).team1Name, "ABC");
  assert.equal(scoreOverlaySnapshot(options, 58).style?.rows, 2);
  assert.deepEqual(scoreOverlaySnapshot(options, 52).sets, [2, 0]);
  assert.equal(scoreOverlaySnapshot(options, 61).sets, undefined);
});

test("portable scores, colors, size, and rally anchors survive reopen and reject invalid edits", () => {
  const s = fixture();
  assert.deepEqual(migrateScoreTracking(JSON.parse(JSON.stringify(s)), 80), s);
  const bad = (change: ScoreChange) =>
    assert.equal(
      migrateScoreTracking({ ...s, scoreChanges: [change] }, 80),
      null,
    );
  bad({ ...match, style: { ...defaultBoardStyle, size: 116 } });
  bad({ ...match, style: { ...defaultBoardStyle, colors: ["transparent"] } });
  bad({ ...set, winner: undefined });
  bad({ ...correction, team1Score: -1 });
  const trimmed = reanchorChanges([correction], [{ id: "R2", start: 21 }]);
  assert.equal(trimmed[0].timestamp, 21);
  assert.equal(isMissingAnchor(trimmed[0], [{ id: "R3", start: 21 }]), true);
  assert.equal(
    isMissingAnchor(trimmed[0], [
      { id: "R2", start: 21 },
      { id: "R3", start: 21 },
    ]),
    true,
  );
  assert.equal(lowContrast("#ffffff", "#eeeeee"), true);
  assert.equal(lowContrast("#ffffff", "#000000"), false);
});

test("one slider scales both text and every cell and keeps stacked columns aligned", () => {
  const snapshot = scoreOverlaySnapshot(
    prepareScoreOverlay({ scoreTracking: fixture() }),
    40,
  );
  const measure = { measureText: () => ({ width: 50 }) as TextMetrics };
  for (const rows of [1, 2] as const) {
    const layouts = [75, 100, 125, 160].map((size) =>
      scoreOverlayLayout(measure, 1920, 1080, {
        ...snapshot,
        style: { ...defaultBoardStyle, rows, size },
      }),
    );
    for (const key of [
      "team1Width",
      "team2Width",
      "scoreWidth",
      "setWidth",
      "fontSize",
      "height",
      "horizontalPadding",
    ] as const) {
      assert.ok(
        layouts.every((l, i) => !i || l[key] > layouts[i - 1][key]),
        key,
      );
    }
    const narrow = scoreOverlayLayout(measure, 240, 320, {
      ...snapshot,
      style: { ...defaultBoardStyle, rows, size: 160 },
    });
    assert.ok(narrow.width <= 240 && narrow.scoreWidth > 0);
    if (rows === 2) assert.equal(narrow.team1Width, narrow.team2Width);
  }
});

test("export paints name, wins, points and point history in the match palette", () => {
  const tracking = fixture();
  const colors = [
    "#ffe0ab",
    "#130507",
    "#014853",
    "#c7f6ff",
    "#15a893",
    "#242202",
    "#eddecc",
    "#641e21",
  ];
  tracking.scoreChanges![0] = {
    ...start,
    style: { ...defaultBoardStyle, colors, rows: 2 },
  };
  const prepared = prepareScoreOverlay({
    scoreTracking: tracking,
    rallyRanges: [{ coreStart: 50, coreEnd: 54, keepStart: 50, keepEnd: 55 }],
  });
  const snapshot = scoreOverlaySnapshot(prepared, 50.5);
  const timeline = scorePointTimelineSnapshot(prepared, 50.5);
  const cells: string[] = [],
    dots: string[] = [],
    labels: string[] = [];
  const context = new Proxy(
    {
      globalAlpha: 1,
      fillStyle: "",
      measureText(text: string) {
        return { width: text.length * 10 };
      },
      fillRect() {
        cells.push(this.fillStyle);
      },
      fill() {
        dots.push(this.fillStyle);
      },
      fillText(text: string) {
        labels.push(text + " " + this.fillStyle);
      },
    },
    {
      get(object, key) {
        return key in object ? Reflect.get(object, key) : () => {};
      },
    },
  ) as unknown as ScoreOverlayCanvasContext;
  drawScoreOverlay(context, 1920, 1080, snapshot, timeline);
  assert.deepEqual(cells, [
    colors[0],
    colors[4],
    colors[6],
    colors[2],
    colors[4],
    colors[6],
  ]);
  assert.deepEqual(dots, [colors[0]]);
  assert.deepEqual(labels.slice(1, 3), ["2 " + colors[5], "01 " + colors[7]]);
  assert.equal(labels.at(-1), "1 " + colors[1]);
  const hidden = { ...snapshot, sets: undefined };
  assert.equal(scoreOverlayLayout(context, 1920, 1080, hidden).setWidth, 0);
});

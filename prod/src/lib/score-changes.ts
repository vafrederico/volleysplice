export type BoardStyle = {
  rows: 1 | 2;
  size: number;
  showSets: boolean;
  // Background, foreground pairs for team 1, team 2, sets and points.
  colors: string[];
};

export const defaultBoardStyle: BoardStyle = {
  rows: 1,
  size: 100,
  showSets: true,
  colors: [
    "#d9342b",
    "#ffffff",
    "#2367c9",
    "#ffffff",
    "#20292b",
    "#ffffff",
    "#ffffff",
    "#121517",
  ],
};

export type ScoreChange = {
  id: string;
  timestamp: number;
  rallyId?: string;
  kind: "match" | "set" | "correction";
  team1Score: number;
  team2Score: number;
  nearTeam?: 1 | 2;
  winner?: 0 | 1 | 2;
  trackSets?: boolean;
  team1Sets?: number;
  team2Sets?: number;
  team1Name?: string;
  team2Name?: string;
  style?: BoardStyle;
};

const count = (x: unknown) =>
  typeof x === "number" && Number.isSafeInteger(x) && x >= 0 && x <= 9999;
const label = (x: unknown) => typeof x === "string" && x.trim().length > 0;
export function validBoardStyle(style: BoardStyle): boolean {
  return (
    !!style &&
    [1, 2].includes(style.rows) &&
    Number.isInteger(style.size) &&
    style.size >= 75 &&
    style.size <= 160 &&
    style.size % 5 === 0 &&
    typeof style.showSets === "boolean" &&
    Array.isArray(style.colors) &&
    style.colors.length === 8 &&
    style.colors.every(
      (hex) => typeof hex === "string" && /^#[0-9a-f]{6}$/i.test(hex),
    )
  );
}

export function validScoreChanges(
  value: unknown,
  duration: number,
): value is ScoreChange[] {
  if (!Array.isArray(value)) return false;
  const times = new Set<number>(),
    ids = new Set<string>();
  return value.every((c: ScoreChange) => {
    if (
      !c ||
      !label(c.id) ||
      ids.has(c.id) ||
      !Number.isFinite(c.timestamp) ||
      c.timestamp < 0 ||
      c.timestamp > duration ||
      times.has(Math.round(c.timestamp * 1000)) ||
      (c.rallyId !== undefined && !label(c.rallyId)) ||
      !count(c.team1Score) ||
      !count(c.team2Score)
    )
      return false;
    times.add(Math.round(c.timestamp * 1000));
    ids.add(c.id);
    if (c.kind === "correction") return true;
    if (![1, 2].includes(c.nearTeam ?? 0) || typeof c.trackSets !== "boolean")
      return false;
    if (c.kind === "set") return [0, 1, 2].includes(c.winner ?? -1);
    const style = c.style;
    return (
      c.kind === "match" &&
      label(c.team1Name) &&
      label(c.team2Name) &&
      count(c.team1Sets) &&
      count(c.team2Sets) &&
      (style === undefined || validBoardStyle(style))
    );
  });
}

type Source = {
  team1Name?: string;
  team2Name?: string;
  scoreChanges?: ScoreChange[];
  sideSwitchMarkers: { timestamp: number }[];
};
export function initialMatch(
  source: Pick<Source, "team1Name" | "team2Name">,
): ScoreChange {
  return {
    id: "start",
    timestamp: 0,
    kind: "match",
    team1Name: source.team1Name ?? "Team 1",
    team2Name: source.team2Name ?? "Team 2",
    team1Score: 0,
    team2Score: 0,
    nearTeam: 1,
    trackSets: false,
    team1Sets: 0,
    team2Sets: 0,
  };
}

export function scoreContext(source: Source, time: number) {
  let match = initialMatch(source),
    set = 1,
    matchNumber = 1;
  let sets = [0, 0],
    trackedByLaterSet = false,
    sides: ScoreChange | undefined;
  let latest: ScoreChange | undefined;
  const changes = [...(source.scoreChanges ?? [])].sort((a, b) => a.timestamp - b.timestamp);
  for (const c of changes) {
    // Only the decision to track sets reaches back. Wins still start at their boundary.
    if (c.timestamp > time) {
      if (c.kind === "match") break;
      if (c.kind === "set" && c.trackSets) {
        trackedByLaterSet = true;
        break;
      }
      continue;
    }
    latest = c;
    if (c.kind === "correction") continue;
    sides = c;
    if (c.kind === "match") {
      if (c.timestamp > 0) matchNumber++;
      match = c;
      sets = [c.team1Sets ?? 0, c.team2Sets ?? 0];
      set = 1 + sets[0] + sets[1];
    } else {
      if (c.winner) sets[c.winner - 1]++;
      set++;
    }
  }
  const flips = source.sideSwitchMarkers.filter(
    (e) => e.timestamp <= time && (!sides || e.timestamp > sides.timestamp),
  ).length;
  const nearTeam = (1 + (((sides?.nearTeam ?? 1) - 1 + flips) % 2)) as 1 | 2;
  return {
    match,
    set,
    matchNumber,
    sets,
    trackSets: trackedByLaterSet || !!sides?.trackSets,
    trackedByLaterSet,
    nearTeam,
    latest,
    sides,
    style: match.style ?? defaultBoardStyle,
  };
}

type RallyAnchor = { id: string; start: number };
const millis = (time: number) => Math.round(time * 1000);

// Keep an ambiguous or missing anchor at its last known source time. Editors
// can then flag it in history instead of moving it to another rally by number.
export function reanchorChanges(
  changes: ScoreChange[],
  clips: readonly RallyAnchor[],
) {
  const byId = new Map(clips.map((clip) => [clip.id, clip]));
  const starts = new Map<number, number>();
  for (const clip of clips) {
    const key = millis(clip.start);
    starts.set(key, (starts.get(key) ?? 0) + 1);
  }
  const occupied = new Set(changes.map((change) => millis(change.timestamp)));
  return changes
    .map((change) => {
      const clip = change.rallyId && byId.get(change.rallyId);
      if (!clip || change.timestamp === 0 || clip.start === change.timestamp)
        return change;
      const key = millis(clip.start);
      if (
        !key ||
        starts.get(key) !== 1 ||
        (occupied.has(key) && millis(change.timestamp) !== key)
      )
        return change;
      return { ...change, timestamp: clip.start };
    })
    .sort((a, b) => a.timestamp - b.timestamp);
}

export function isMissingAnchor(c: ScoreChange, clips: readonly RallyAnchor[]) {
  if (!c.timestamp) return false;
  const found = clips.filter(
    (clip) => millis(clip.start) === millis(c.timestamp),
  );
  return found.length !== 1 || (!!c.rallyId && found[0].id !== c.rallyId);
}

function luminance(hex: string) {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const x = parseInt(hex.slice(i, i + 2), 16) / 255;
    return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

export function lowContrast(background: string, foreground: string) {
  const a = luminance(background),
    b = luminance(foreground);
  return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05) < 4.5;
}

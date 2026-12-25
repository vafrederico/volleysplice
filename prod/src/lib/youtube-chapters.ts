import { scoreContext } from "./score-changes.ts";
import type { EditableCut, FinalCutInterval } from "./cut-draft.ts";
import {
  deriveScoreAt,
  orderedServeMarkers,
  type ScoreTracking,
  type ServeMarker,
} from "./score-tracking.ts";

export type YouTubeChapterOptions = {
  includeRallyNumber: boolean;
  includeServeNumber: boolean;
  includeScore: boolean;
  includeServingTeam: boolean;
  includeSideSwitches: boolean;
  includeMatchStarts: boolean;
  includeSetStarts: boolean;
  includeMatchSet: boolean;
  includeCredit: boolean;
};

export type YouTubeChapter = {
  kind: "match" | "set" | "rally" | "side-switch";
  outputSeconds: number;
  sourceTimestamp: number;
  title: string;
};

export function defaultYouTubeChapterOptions(
  hasScoreTracking: boolean,
  hasSideSwitches: boolean,
): YouTubeChapterOptions {
  return {
    includeRallyNumber: !hasScoreTracking,
    includeServeNumber: false,
    includeScore: hasScoreTracking,
    includeServingTeam: hasScoreTracking,
    includeSideSwitches: hasSideSwitches,
    includeMatchStarts: false,
    includeSetStarts: false,
    includeMatchSet: false,
    includeCredit: true,
  };
}

export function chapterStructure(tracking: ScoreTracking | null) {
  const matchesWithSets = new Set<number>();
  let matchNumber = 1;
  const changes = tracking?.enabled ? tracking.scoreChanges ?? [] : [];
  for (const change of [...changes].sort((a, b) => a.timestamp - b.timestamp)) {
    if (change.kind === "match" && change.timestamp > 0) matchNumber++;
    if (change.kind === "set" || (change.kind === "match" && change.trackSets))
      matchesWithSets.add(matchNumber);
  }
  return { hasMatches: matchNumber > 1, matchesWithSets };
}

type ChapterInput = {
  intervals: readonly FinalCutInterval[];
  cuts: readonly EditableCut[];
  scoreTracking: ScoreTracking | null;
  options: YouTubeChapterOptions;
};

type OutputInterval = FinalCutInterval & { outputStart: number };

function outputIntervals(
  intervals: readonly FinalCutInterval[],
): OutputInterval[] {
  let outputStart = 0;
  return intervals.map((interval) => {
    const mapped = { ...interval, outputStart };
    outputStart += Math.max(0, interval.end - interval.start);
    return mapped;
  });
}

function outputTimeAt(
  interval: OutputInterval,
  sourceTimestamp: number,
): number {
  return (
    interval.outputStart +
    Math.max(0, Math.min(interval.end, sourceTimestamp) - interval.start)
  );
}

function firstVisiblePointForCut(
  cut: EditableCut,
  intervals: readonly OutputInterval[],
): { outputSeconds: number; sourceTimestamp: number } | null {
  const interval = intervals.find((candidate) =>
    candidate.cutIds.includes(cut.id),
  );
  if (!interval) return null;
  const sourceTimestamp = Math.max(
    interval.start,
    Math.min(interval.end, cut.keepStart),
  );
  return {
    outputSeconds: outputTimeAt(interval, sourceTimestamp),
    sourceTimestamp,
  };
}

function outputPointAtOrAfter(
  sourceTimestamp: number,
  intervals: readonly OutputInterval[],
): { outputSeconds: number; sourceTimestamp: number } | null {
  const interval = intervals.find(
    (candidate) =>
      candidate.start <= sourceTimestamp && sourceTimestamp < candidate.end,
  );
  if (interval) {
    return {
      outputSeconds: outputTimeAt(interval, sourceTimestamp),
      sourceTimestamp,
    };
  }
  const nextInterval = intervals.find(
    (candidate) => candidate.start > sourceTimestamp,
  );
  return nextInterval
    ? {
        outputSeconds: nextInterval.outputStart,
        sourceTimestamp: nextInterval.start,
      }
    : null;
}

function markerForCut(
  cut: EditableCut,
  markers: readonly ServeMarker[],
  claimedMarkerIds: Set<string>,
): ServeMarker | null {
  const available = markers.filter(
    (marker) => !claimedMarkerIds.has(marker.id),
  );
  const linked = available.find((marker) => marker.rallyId === cut.id);
  if (linked) return linked;

  const insideCore = available.filter(
    (marker) =>
      cut.coreStart <= marker.timestamp && marker.timestamp < cut.coreEnd,
  );
  const insideKept = available.filter(
    (marker) =>
      cut.keepStart <= marker.timestamp && marker.timestamp < cut.keepEnd,
  );
  const candidates = insideCore.length > 0 ? insideCore : insideKept;
  return (
    [...candidates].sort(
      (left, right) =>
        Math.abs(left.timestamp - cut.coreStart) -
          Math.abs(right.timestamp - cut.coreStart) ||
        left.timestamp - right.timestamp ||
        left.id.localeCompare(right.id),
    )[0] ?? null
  );
}

function rallyTitle(
  rallyNumber: number,
  marker: ServeMarker | null,
  isRedo: boolean,
  serveNumbers: ReadonlyMap<string, number>,
  scoreTracking: ScoreTracking | null,
  options: YouTubeChapterOptions,
  prefix: string,
  allowFallback: boolean,
): string {
  const parts: string[] = prefix ? [prefix] : [];
  if (options.includeRallyNumber) parts.push(`Rally ${rallyNumber}`);
  if (options.includeServeNumber && marker) {
    const serveNumber = serveNumbers.get(marker.id);
    if (serveNumber !== undefined) parts.push(`Serve ${serveNumber}`);
  }
  if (
    marker &&
    scoreTracking &&
    (options.includeScore || options.includeServingTeam)
  ) {
    const score = deriveScoreAt(scoreTracking, marker.timestamp);
    if (options.includeScore) {
      parts.push(`${score.team1Score}–${score.team2Score}`);
    }
    if (options.includeServingTeam) {
      const { match } = scoreContext(scoreTracking, marker.timestamp);
      const servingTeam =
        score.servingTeamId === "team-1"
          ? match.team1Name
          : score.servingTeamId === "team-2"
            ? match.team2Name
            : null;
      if (servingTeam) parts.push(`${servingTeam} serving`);
    }
  }
  if (!parts.length && !allowFallback) return "";
  if (isRedo) parts.push("Re-do");
  return parts.length > 0 ? parts.join(" - ") : `Rally ${rallyNumber}`;
}

function mergeSameSecondChapters(
  chapters: readonly YouTubeChapter[],
): YouTubeChapter[] {
  return chapters.reduce<YouTubeChapter[]>((merged, chapter) => {
    const outputSeconds = Math.max(0, Math.floor(chapter.outputSeconds));
    const previous = merged.at(-1);
    if (previous && previous.outputSeconds === outputSeconds) {
      if (!previous.title.split(" / ").includes(chapter.title)) {
        previous.title = `${previous.title} / ${chapter.title}`;
      }
      return merged;
    }
    merged.push({ ...chapter, outputSeconds });
    return merged;
  }, []);
}

export function buildYouTubeChapters({
  intervals,
  cuts,
  scoreTracking,
  options,
}: ChapterInput): YouTubeChapter[] {
  const mappedIntervals = outputIntervals(intervals);
  const visibleCuts = cuts
    .flatMap((cut) => {
      const point = firstVisiblePointForCut(cut, mappedIntervals);
      return point ? [{ cut, ...point }] : [];
    })
    .sort(
      (left, right) =>
        left.outputSeconds - right.outputSeconds ||
        left.cut.coreStart - right.cut.coreStart ||
        left.cut.id.localeCompare(right.cut.id),
    );
  const markers = scoreTracking ? orderedServeMarkers(scoreTracking) : [];
  const serveNumbers = new Map(
    markers.map((marker, index) => [marker.id, index + 1]),
  );
  const redoMarkerIds = new Set(
    markers.flatMap((marker, index) =>
      markers[index + 1]?.ignorePreviousPoint ? [marker.id] : [],
    ),
  );
  const claimedMarkerIds = new Set<string>();
  const { hasMatches, matchesWithSets } = chapterStructure(scoreTracking);
  const starts: YouTubeChapter[] = [];
  const matchStarts = new Map<number, number>();
  const setStarts = new Map<string, number>();
  // Look up the score at the rally itself, but seek to the beginning of its
  // retained padding. A fully removed set or match gets no chapter.
  if (scoreTracking && (options.includeMatchStarts || options.includeSetStarts)) {
    for (const { cut, outputSeconds, sourceTimestamp } of visibleCuts) {
      const { match, matchNumber, set } = scoreContext(scoreTracking, cut.coreStart);
      const second = Math.floor(outputSeconds);
      if (options.includeMatchStarts && hasMatches && !matchStarts.has(matchNumber)) {
        matchStarts.set(matchNumber, second);
        starts.push({
          kind: "match", outputSeconds, sourceTimestamp,
          title: `Match ${matchNumber} · ${match.team1Name} vs ${match.team2Name}`,
        });
      }
      const key = `${matchNumber}/${set}`;
      if (options.includeSetStarts && matchesWithSets.has(matchNumber) && !setStarts.has(key)) {
        setStarts.set(key, second);
        starts.push({ kind: "set", outputSeconds, sourceTimestamp, title: `Set ${set}` });
      }
    }
  }
  const sectionFields = (hasMatches && options.includeMatchStarts) ||
    (matchesWithSets.size > 0 && options.includeSetStarts) ||
    ((hasMatches || matchesWithSets.size > 0) && options.includeMatchSet);
  const rallyChapters = visibleCuts.flatMap((visible, index): YouTubeChapter[] => {
    const marker = markerForCut(visible.cut, markers, claimedMarkerIds);
    if (scoreTracking?.enabled && !marker) return [];
    if (marker) claimedMarkerIds.add(marker.id);
    const fields: string[] = [];
    if (options.includeMatchSet && marker && scoreTracking) {
      const { matchNumber, set } = scoreContext(scoreTracking, marker.timestamp);
      const second = Math.floor(visible.outputSeconds);
      if (hasMatches && matchStarts.get(matchNumber) !== second)
        fields.push(`Match ${matchNumber}`);
      if (matchesWithSets.has(matchNumber) && setStarts.get(`${matchNumber}/${set}`) !== second)
        fields.push(`Set ${set}`);
    }
    const title = rallyTitle(
      index + 1,
      marker,
      marker ? redoMarkerIds.has(marker.id) : false,
      serveNumbers,
      scoreTracking,
      options,
      fields.join(" · "),
      !sectionFields,
    );
    if (!title) return [];
    return [
      {
        kind: "rally",
        outputSeconds: visible.outputSeconds,
        sourceTimestamp: visible.sourceTimestamp,
        title,
      },
    ];
  });

  const switchChapters =
    options.includeSideSwitches && scoreTracking
      ? scoreTracking.sideSwitchMarkers
          .flatMap((marker) => {
            const point = outputPointAtOrAfter(
              marker.timestamp,
              mappedIntervals,
            );
            return point ? [point] : [];
          })
          .map(
            (point, index): YouTubeChapter => ({
              kind: "side-switch",
              ...point,
              title: `Side switch ${index + 1}`,
            }),
          )
      : [];

  const order = { match: 0, set: 1, rally: 2, "side-switch": 3 };
  return mergeSameSecondChapters(
    [...starts, ...rallyChapters, ...switchChapters].sort(
      (left, right) =>
        Math.floor(left.outputSeconds) - Math.floor(right.outputSeconds) ||
        order[left.kind] - order[right.kind] ||
        left.outputSeconds - right.outputSeconds,
    ),
  );
}

export function formatYouTubeChapterTimestamp(seconds: number): string {
  const safeSeconds = Number.isFinite(seconds)
    ? Math.max(0, Math.floor(seconds))
    : 0;
  const hours = Math.floor(safeSeconds / 3600);
  const minutes = Math.floor((safeSeconds % 3600) / 60);
  const remainder = safeSeconds % 60;
  return hours > 0
    ? `${hours}:${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}`
    : `${minutes}:${String(remainder).padStart(2, "0")}`;
}

export function youtubeChaptersText(
  chapters: readonly YouTubeChapter[],
  includeCredit = true,
): string {
  const text = chapters
    .map(
      (chapter) =>
        `${formatYouTubeChapterTimestamp(chapter.outputSeconds)} ${chapter.title}`,
    )
    .join("\n");
  return text && includeCredit
    ? `Edited with https://volleysplice.com\n\n${text}`
    : text;
}

export function youtubeChaptersFilename(sourceFilename: string): string {
  const base =
    sourceFilename
      .replace(/\.[^.]+$/, "")
      .replace(/[^a-zA-Z0-9._-]+/g, "-")
      .replace(/^-+|-+$/g, "") || "volleysplice";
  return `${base}-youtube-chapters.txt`;
}

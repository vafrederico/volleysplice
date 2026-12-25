import {
  createCutDraft,
  cutDraftStorageKey,
  cutDraftStorageKeys,
  parseCutDraft,
  type CutDraft,
  type CutDraftSeed,
} from "./cut-draft.ts";
import { withModelScoreMarkers } from "./model-review-draft.ts";
import { preferredBoardStyle } from "./board-preferences.ts";
import { initialMatch, scoreContext, type ScoreChange } from "./score-changes.ts";
import { recordingSections } from "./on-device/recording-list.ts";
import {
  putProjectReviewDraft,
  ProjectSourceConflictError,
  type VolleySpliceProject,
} from "./project-store.ts";

export type DraftSaveResult = { saved: boolean; message: string };

export function projectDraftStorageKey(analysisId: string, instanceId?: string): string {
  const key = cutDraftStorageKey(analysisId);
  return instanceId ? `${key}:instance:${instanceId}` : key;
}

export function projectDraftStorageKeys(project: Pick<VolleySpliceProject, "instanceId" | "legacyDraftStorage">, analysisId: string): string[] {
  const scoped = project.instanceId ? [projectDraftStorageKey(analysisId, project.instanceId)] : [];
  return !project.instanceId || project.legacyDraftStorage
    ? [...scoped, ...cutDraftStorageKeys(analysisId)] : scoped;
}

// Accessing localStorage itself can throw when browser storage is restricted.
export function browserDraftStorage(): Storage | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

export function restoreProjectReviewDraft(
  project: VolleySpliceProject,
  seed: CutDraftSeed,
  storage: Pick<Storage, "getItem"> | null,
): CutDraft {
  const candidates: string[] = [];
  for (const key of projectDraftStorageKeys(project, seed.analysisId)) {
    try {
      const raw = storage?.getItem(key);
      if (raw !== null && raw !== undefined) candidates.push(raw);
    } catch {
      // The project record still provides a restore path.
      break;
    }
  }
  if (project.reviewDraft !== undefined) {
    candidates.push(JSON.stringify(project.reviewDraft));
  }
  const parsed = candidates.map((raw) => ({
    raw,
    draft: parseCutDraft(raw, seed),
  }));
  const drafts = parsed
    .map(({ draft }) => draft)
    .filter((draft): draft is CutDraft => draft !== null)
    .sort(
      (left, right) =>
        (Date.parse(right.updatedAt) || 0) - (Date.parse(left.updatedAt) || 0),
    );
  const latest = drafts[0];
  // Mounting a fresh editor autosaves immediately. Never let an unreadable
  // review be replaced by initial results or an older draft during that mount.
  const unreadableLatest = parsed.some(({ raw, draft }) => {
    if (draft) return false;
    try {
      const updatedAt = Date.parse(JSON.parse(raw)?.updatedAt);
      return (
        !latest ||
        !Number.isFinite(updatedAt) ||
        updatedAt >= (Date.parse(latest.updatedAt) || 0)
      );
    } catch {
      return true;
    }
  });
  if (unreadableLatest) {
    throw new Error(
      "The saved edits could not be restored. They have been preserved. Open an exported project backup to recover your review.",
    );
  }
  const modelResults = {
    ...project.analysis!,
    sideSwitchEnabled: project.sideSwitchEnabled,
  };
  if (latest) return withModelScoreMarkers(latest, modelResults);
  if (project.importedFeedback) {
    const imported = parseCutDraft(
      JSON.stringify(project.importedFeedback.initialDraft),
      seed,
    );
    if (!imported)
      throw new Error(
        "The imported review could not be restored. Its saved data has been preserved.",
      );
    return withModelScoreMarkers(imported, modelResults);
  }
  const draft = createCutDraft(seed);
  const style = preferredBoardStyle(storage);
  if (style) draft.scoreTracking.scoreChanges = [{ ...initialMatch(draft.scoreTracking), style }];
  const seeded = withModelScoreMarkers(draft, modelResults);
  const tracking = seeded.scoreTracking;
  const sections = recordingSections(project.source?.recordings);
  for (const [index, { startMs, kind }] of sections.entries()) {
    if (startMs <= Math.round(seeded.analysisStart * 1000) || startMs >= Math.round(seeded.analysisEnd * 1000)) continue;
    const next = sections[index + 1]?.startMs ?? Infinity;
    const rally = seeded.cuts.find(c => Math.round(c.coreStart * 1000) >= startMs && Math.round(c.coreStart * 1000) < next);
    const timestamp = rally?.coreStart ?? startMs / 1000;
    const base = { id: "recording-" + startMs, timestamp, rallyId: rally?.id };
    const change: ScoreChange = kind === "match"
      ? { ...initialMatch(tracking), ...base, style }
      : { ...base, kind, team1Score: 0, team2Score: 0, winner: 0, trackSets: true,
          nearTeam: scoreContext(tracking, timestamp - 0.0005).nearTeam === 1 ? 2 : 1 };
    (tracking.scoreChanges ??= []).push(change);
  }
  return seeded;
}

export async function saveProjectReviewDraft(
  projectId: string,
  seed: CutDraftSeed,
  draft: CutDraft,
  storage: Pick<Storage, "setItem"> | null,
  instanceId?: string,
): Promise<DraftSaveResult> {
  const persisted = { ...draft, updatedAt: new Date().toISOString() };
  const raw = JSON.stringify(persisted);
  if (!parseCutDraft(raw, seed)) {
    return {
      saved: false,
      message:
        "These edits could not be saved. Export a project backup before closing this tab.",
    };
  }
  let localSaved = false;
  try {
    if (storage) {
      storage.setItem(projectDraftStorageKey(seed.analysisId, instanceId), raw);
      localSaved = true;
    }
  } catch {
    // The independent project-store write below can still save the review.
  }
  let projectSaved = false;
  try {
    await putProjectReviewDraft(projectId, persisted, instanceId);
    projectSaved = true;
  } catch (cause) {
    if (cause instanceof ProjectSourceConflictError) return { saved: false, message: cause.message };
    // A successful synchronous write is sufficient to restore after reload.
  }
  return localSaved || projectSaved
    ? { saved: true, message: "Saved on this device" }
    : {
        saved: false,
        message:
          "Edits are not saved. Browser storage is unavailable or full. Export a project backup before closing this tab.",
      };
}

import { matchesRecordings, recordingFingerprints, recordingsFor, validRecordings, type RecordingIdentity } from "./on-device/recording-list.ts";
import {
  type AnalysisWindow,
  fullAnalysisWindow,
  normalizeAnalysisWindow,
} from "./on-device/analysis-window.ts";
import { DEFAULT_RALLY_MODEL, isNeuralModelId, isRallyModelSelection, RALLY_MODEL_OPTIONS, type RallyModelSelection } from "./on-device/rally-model.ts";
import { PRODUCTION_ENSEMBLE_MODEL_ID } from "./on-device/ensemble.ts";
import { isReusableServingSideOutput } from "./on-device/serving-side-cache.ts";
import { retainNeuralServeCandidates } from "./on-device/serving-side-policy.ts";
import { isReusableSideSwitchOutput } from "./on-device/side-switch-model.ts";
import {
  SUPPRESSION_ARTIFACT_SHA256,
  SUPPRESSION_DECODER_VERSION,
  SUPPRESSION_MODEL_ID,
  SUPPRESSION_WEIGHTS_SHA256,
} from "./on-device/saved-suppression.ts";
import { SUPPRESSION_POLICY_CONTRACT_VERSION } from "./on-device/suppression-policy.ts";
import type {
  NormalizedRoi,
  OnDeviceAnalysis,
  OnDeviceMediaInfo,
} from "./on-device/types.ts";
import type { CutDraft } from "./cut-draft.ts";
import type { ScoreSpecialistErrors } from "./score-specialist-state.ts";

const DATABASE_NAME = "volleycut-projects";
const DATABASE_VERSION = 2;
const REPLAY_STORE = "replay";
const PROJECT_STORE = "projects";

export const SELECTED_PROJECT_STORAGE_KEY = "volleycut:selected-project:v1";

export type ProjectSource = {
  name: string;
  size: number;
  lastModified: number;
  type: string;
  fingerprint?: string;
  recordings?: RecordingIdentity[];
};

export type ProjectStatus =
  | "queued"
  | "analyzing"
  | "waiting"
  | "ready"
  | "error";

export type VolleySpliceProject = {
  schemaVersion: 1;
  id: string;
  /** Browser-local lifetime identity; absent only in legacy records before migration. */
  instanceId?: string;
  /** Only migrated records may restore pre-instance local draft/history keys. */
  legacyDraftStorage?: boolean;
  source: ProjectSource;
  info: OnDeviceMediaInfo;
  analysisWindow: AnalysisWindow;
  roi: NormalizedRoi;
  /** Legacy score-tracking preference retained for stored-project compatibility. */
  servingSideEnabled?: boolean;
  /** Whether inference should generate team side-switch markers. */
  sideSwitchEnabled?: boolean;
  /** Frozen matched encoder, temporal model, scaler and decoder choice. */
  /** "ensemble" can occur in archived projects only. */
  rallyModel?: RallyModelSelection | "ensemble";
  status: ProjectStatus;
  analysis: OnDeviceAnalysis | null;
  error: string | null;
  /** Failures are independent of rally readiness and survive closing the tab. */
  scoreSpecialistErrors?: ScoreSpecialistErrors;
  importedFeedback?: {
    schemaVersion: 1 | 2 | 3;
    generatedAt: string;
    importedAt: string;
    originalProjectId: string;
    originalAnalysisId: string;
    runtimeVariant: string;
    warnings: string[];
    initialDraft: CutDraft;
  };
  /** Latest editor state, mirrored from localStorage for durable project restore. */
  reviewDraft?: CutDraft;
  /** Most recent successful video export; retained across edits and reloads. */
  lastExportedAt?: string;
  createdAt: string;
  updatedAt: string;
};

export type StoredProject = VolleySpliceProject & { instanceId: string };

function migrateProjectInstance(project: VolleySpliceProject): StoredProject {
  return project.instanceId ? project as StoredProject : {
    ...project, instanceId: crypto.randomUUID(), legacyDraftStorage: true,
  };
}

function requestResult<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.addEventListener("success", () => resolve(request.result), {
      once: true,
    });
    request.addEventListener("error", () => reject(request.error), {
      once: true,
    });
  });
}

function transactionComplete(transaction: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    transaction.addEventListener("complete", () => resolve(), { once: true });
    transaction.addEventListener("abort", () => reject(transaction.error), {
      once: true,
    });
    transaction.addEventListener("error", () => reject(transaction.error), {
      once: true,
    });
  });
}

function openProjectDatabase(): Promise<IDBDatabase> {
  if (!("indexedDB" in globalThis)) {
    return Promise.reject(new Error("IndexedDB is unavailable."));
  }
  const request = indexedDB.open(DATABASE_NAME, DATABASE_VERSION);
  request.addEventListener("upgradeneeded", () => {
    const database = request.result;
    if (!database.objectStoreNames.contains(PROJECT_STORE)) {
      database.createObjectStore(PROJECT_STORE, { keyPath: "id" });
    }
    if (!database.objectStoreNames.contains(REPLAY_STORE)) {
      database.createObjectStore(REPLAY_STORE);
      request.transaction!.objectStore(PROJECT_STORE).createIndex("instanceId", "instanceId");
    }
  });
  return requestResult(request);
}

function hashText(value: string): string {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(36);
}

export function projectSource(file: File): ProjectSource {
  const recordings = recordingsFor(file)?.map(item => ({
    ...(item.startMode && { startMode: item.startMode }),
    ...(item.redactedFingerprint && { redactedFingerprint: item.redactedFingerprint }),
    name: item.file.name, sampledFingerprint: item.sampledFingerprint, durationMs: Math.round(item.duration * 1000),
  }));
  return {
    ...(recordings && { recordings }),
    name: file.name,
    size: file.size,
    lastModified: file.lastModified,
    type: file.type,
    ...(recordingFingerprints.has(file) && { fingerprint: recordingFingerprints.get(file) }),
  };
}

/** A project's recorded fingerprint cannot be removed or replaced by a stale update. */
export function retainProjectSource(
  source: ProjectSource,
  existing?: ProjectSource,
): ProjectSource {
  return existing?.fingerprint !== undefined ? existing : source;
}

export function sameProjectSource(left: ProjectSource, right: ProjectSource): boolean {
  if (left.name !== right.name || left.size !== right.size ||
      left.lastModified !== right.lastModified || left.type !== right.type ||
      left.fingerprint !== right.fingerprint) return false;
  const recordings = right.recordings;
  if (left.recordings === recordings) return true;
  if (!left.recordings || !recordings || left.recordings.length !== recordings.length) return false;
  return left.recordings.every((part, index) => {
    const other = recordings[index];
    return part.name === other.name && part.sampledFingerprint === other.sampledFingerprint &&
      part.redactedFingerprint === other.redactedFingerprint &&
      part.durationMs === other.durationMs && part.startMode === other.startMode;
  });
}

export class ProjectSourceConflictError extends Error {
  readonly project: VolleySpliceProject | null;
  constructor(
    project: VolleySpliceProject | null,
    message = project
      ? "The saved video identity changed in another tab. Choose the original video and retry."
      : "This saved project is no longer available. Open another project.",
  ) {
    super(message);
    this.name = "ProjectSourceConflictError";
    this.project = project ? normalizeStoredProject(project) : null;
  }
}

const SOURCE_FINGERPRINT_SAMPLE_BYTES = 1024 * 1024;

function hex(bytes: ArrayBuffer): string {
  return Array.from(new Uint8Array(bytes), (value) =>
    value.toString(16).padStart(2, "0"),
  ).join("");
}

/**
 * A transfer-stable identity without reading a multi-gigabyte source in full.
 * The file size and up to 1 MiB from each end are hashed together.
 */
async function fingerprintPayload(file: File) {
  const wholeFile = file.size <= SOURCE_FINGERPRINT_SAMPLE_BYTES * 2;
  const first = new Uint8Array(
    await file
      .slice(0, wholeFile ? file.size : SOURCE_FINGERPRINT_SAMPLE_BYTES)
      .arrayBuffer(),
  );
  const last = wholeFile
    ? new Uint8Array(0)
    : new Uint8Array(
        await file
          .slice(file.size - SOURCE_FINGERPRINT_SAMPLE_BYTES)
          .arrayBuffer(),
      );
  const payload = new Uint8Array(8 + first.length + last.length);
  new DataView(payload.buffer).setBigUint64(0, BigInt(file.size), true);
  payload.set(first, 8);
  payload.set(last, 8 + first.length);
  return payload;
}

async function digestPayload(payload: Uint8Array<ArrayBuffer>) {
  const digest = await crypto.subtle.digest("SHA-256", payload);
  return `sampled-sha256-v1:${hex(digest)}`;
}

export async function sourceFileFingerprint(file: File): Promise<string> {
  return digestPayload(await fingerprintPayload(file));
}

// Android's document provider masks the type and contents of MP4 location
// boxes. Walk box boundaries, never search compressed video for location tags.
export async function recordingFingerprintsForFile(file: File) {
  const payload = await fingerprintPayload(file);
  const sampledFingerprint = await digestPayload(payload);
  const view = new DataView(payload.buffer);
  const sample = SOURCE_FINGERPRINT_SAMPLE_BYTES;
  let masked = false;
  function walk(start: number, end: number, depth: number) {
    for (let pos = start; pos + 8 <= end;) {
      const tail = file.size > 2 * sample && pos >= file.size - sample;
      const limit = file.size <= 2 * sample || tail ? file.size : sample;
      const offset = 8 + pos - (tail ? file.size - 2 * sample : 0);
      if (pos + 8 > limit) return;
      const type = view.getUint32(offset + 4);
      let size = view.getUint32(offset);
      if (size === 1) {
        if (pos + 16 > limit) return;
        size = Number(view.getBigUint64(offset + 8));
        if (size < 16) return;
      }
      if (size < 8 || size > end - pos) return;
      if ((depth === 0 && type === 0x6d6f6f76) || (depth === 1 && type === 0x75647461)) { // moov, udta
        walk(pos + (view.getUint32(offset) === 1 ? 16 : 8), pos + size, depth + 1);
      } else if (depth === 2 && (type === 0x6c6f6369 || type === 0xa978797a) && pos + size <= limit) { // loci, ©xyz
        payload.fill(0, offset + 4, offset + size);
        masked = true;
      }
      pos += size;
    }
  }
  walk(0, file.size, 0);
  return masked ? { sampledFingerprint, redactedFingerprint: await digestPayload(payload) } : { sampledFingerprint };
}

type ProjectSetupOptions = {
  roi: NormalizedRoi;
  sideSwitchEnabled: boolean;
};

type ProjectSetup = ProjectSetupOptions & {
  source: ProjectSource;
  info: OnDeviceMediaInfo;
  analysisWindow: AnalysisWindow;
  rallyModel: RallyModelSelection;
};

const DEFAULT_PROJECT_SETUP: ProjectSetupOptions = {
  roi: { x: 0, y: 0, width: 1, height: 1 },
  sideSwitchEnabled: false,
};

function canonicalProjectRoi(roi: NormalizedRoi): NormalizedRoi {
  // Remove control-order arithmetic noise while retaining subpixel differences:
  // one unit at this precision is less than 0.00002 pixel even at 16K.
  const round = (value: number) => Math.round(value * 1e9) / 1e9;
  return { x: round(roi.x), y: round(roi.y), width: round(roi.width), height: round(roi.height) };
}

function projectSetupIdentity(setup: ProjectSetup): string {
  const { source, info, rallyModel, sideSwitchEnabled } = setup;
  const roi = canonicalProjectRoi(setup.roi);
  const window = normalizeAnalysisWindow(setup.analysisWindow, info.duration);
  // A list has an ordered fingerprint at creation. Ordinary files can acquire theirs later.
  return JSON.stringify([
    source.name, source.size, source.lastModified, source.type,
    ...(source.type === "application/vnd.volleysplice.recordings" ? [source.fingerprint] : []),
    info.duration, info.width, info.height, info.rotation ?? 0,
    info.mimeType, info.videoCodec, info.videoCodecString ?? null,
    info.canDecodeVideo, info.hasAudio, info.audioCodec ?? null,
    info.sampleRate ?? null, info.channels ?? null, info.canDecodeAudio,
    window.start, window.end, rallyModel,
    roi.x, roi.y, roi.width, roi.height, sideSwitchEnabled,
  ]);
}

export function projectId(
  source: ProjectSource,
  info: OnDeviceMediaInfo,
  requestedWindow: AnalysisWindow = fullAnalysisWindow(info.duration),
  rallyModel: RallyModelSelection = DEFAULT_RALLY_MODEL,
  options: ProjectSetupOptions = DEFAULT_PROJECT_SETUP,
): string {
  // A separate namespace prevents collisions with any legacy full-frame ID.
  return `project-v2-${hashText(projectSetupIdentity({
    ...options, source, info, analysisWindow: requestedWindow, rallyModel,
  }))}`;
}

function projectModelChoice(project: Pick<VolleySpliceProject, "analysis" | "rallyModel">): RallyModelSelection {
  const saved = RALLY_MODEL_OPTIONS.find(option => option.id === project.analysis?.modelId);
  return saved?.value ?? (isRallyModelSelection(project.rallyModel) ? project.rallyModel : DEFAULT_RALLY_MODEL);
}

/** Resolve legacy and current projects by their saved inputs, without renaming
 * IDs that also own review drafts, edit history, source links and selection. */
export function resolveProjectSetup(
  projects: VolleySpliceProject[],
  setup: ProjectSetup,
): { id: string; existing?: VolleySpliceProject } {
  const identity = projectSetupIdentity(setup);
  const existing = projects.find((project) =>
    !project.importedFeedback && (!project.analysis || isNeuralModelId(project.analysis.modelId)) && projectSetupIdentity({
      ...project,
      rallyModel: projectModelChoice(project),
      // This is the same legacy default used by runProject.
      sideSwitchEnabled: project.sideSwitchEnabled !== false,
    }) === identity,
  );
  if (existing) return { id: existing.id, existing };

  const baseId = projectId(
    setup.source, setup.info, setup.analysisWindow, setup.rallyModel, setup,
  );
  let id = baseId;
  // Hashes are only a storage key. A collision or an edited saved configuration
  // must never overwrite another project's analysis or review.
  for (let suffix = 2; projects.some((project) => project.id === id); suffix += 1) {
    id = `${baseId}-${suffix}`;
  }
  return { id };
}

/** Display-only identity: never change filenames, source fingerprints or project IDs. */
export function projectDisplayName(project: Pick<VolleySpliceProject,
  "source" | "analysis" | "rallyModel" | "info" | "analysisWindow" | "roi" | "sideSwitchEnabled"
>): string {
  const model = project.analysis
    ? RALLY_MODEL_OPTIONS.find(option => option.id === project.analysis!.modelId)
    : RALLY_MODEL_OPTIONS.find(option => option.value === projectModelChoice(project));
  const label = model?.label ?? "Saved model";
  const roi = canonicalProjectRoi(project.roi);
  const percent = (value: number) => `${Number((value * 100).toFixed(7))}%`;
  const crop = roi.x === 0 && roi.y === 0 && roi.width === 1 && roi.height === 1
    ? "Full frame"
    : `Crop x ${percent(roi.x)}, y ${percent(roi.y)}, ${percent(roi.width)} × ${percent(roi.height)}`;
  const window = normalizeAnalysisWindow(project.analysisWindow, project.info.duration);
  const game = window.start === 0 && window.end === project.info.duration
    ? "Full video" : `Game ${window.start}–${window.end} s`;
  const switches = `Court switches ${project.sideSwitchEnabled !== false ? "on" : "off"}`;
  return `${project.source.name} - ${label} · ${crop} · ${game} · ${switches}`;
}

export function projectAnalysisId(project: VolleySpliceProject): string | null {
  return project.analysis
    ? `${project.id}-${project.analysis.modelId}-${project.analysis.featurePath}`
    : null;
}

export function sourceMatchesFile(source: ProjectSource, file: File): boolean {
  return (
    source.name === file.name &&
    source.size === file.size &&
    source.lastModified === file.lastModified
  );
}

export async function sourceCanReconnectFile(
  source: ProjectSource,
  file: File,
): Promise<boolean> {
  if (source.recordings) return matchesRecordings(source.recordings, recordingsFor(file));
  // Legacy projects have only metadata. Once a fingerprint exists it is the
  // authority, even when all metadata still matches a replaced local file.
  if (source.fingerprint === undefined) return sourceMatchesFile(source, file);
  if (source.size !== file.size) return false;
  try {
    return source.fingerprint === (await sourceFileFingerprint(file));
  } catch {
    return false;
  }
}

function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function validInfo(value: unknown): value is OnDeviceMediaInfo {
  if (!value || typeof value !== "object") return false;
  const info = value as Partial<OnDeviceMediaInfo>;
  return (
    finite(info.duration) &&
    info.duration > 0 &&
    finite(info.width) &&
    info.width > 0 &&
    finite(info.height) &&
    info.height > 0 &&
    typeof info.mimeType === "string" &&
    typeof info.videoCodec === "string" &&
    typeof info.canDecodeVideo === "boolean" &&
    typeof info.hasAudio === "boolean" &&
    typeof info.canDecodeAudio === "boolean"
  );
}

function validRoi(value: unknown): value is NormalizedRoi {
  if (!value || typeof value !== "object") return false;
  const roi = value as Partial<NormalizedRoi>;
  return (
    finite(roi.x) &&
    finite(roi.y) &&
    finite(roi.width) &&
    finite(roi.height) &&
    roi.x >= 0 &&
    roi.y >= 0 &&
    roi.width > 0 &&
    roi.height > 0 &&
    roi.x + roi.width <= 1.000_001 &&
    roi.y + roi.height <= 1.000_001
  );
}

function validAnalysisWindow(
  value: unknown,
  duration: number,
): value is AnalysisWindow {
  if (!value || typeof value !== "object") return false;
  const window = value as Partial<AnalysisWindow>;
  return (
    finite(window.start) &&
    finite(window.end) &&
    window.start >= 0 &&
    window.start < window.end &&
    window.end <= duration + 0.000_001
  );
}

function validInterval(value: unknown): boolean {
  if (!value || typeof value !== "object") return false;
  const interval = value as Record<string, unknown>;
  return (
    typeof interval.id === "string" &&
    finite(interval.start) &&
    finite(interval.end) &&
    interval.end > interval.start &&
    finite(interval.confidence) &&
    typeof interval.included === "boolean"
  );
}

function validServeOutput(value: unknown, rows: number): boolean {
  if (!value || typeof value !== "object") return false;
  const output = value as Record<string, unknown>;
  return (
    output.probabilities instanceof Float32Array &&
    output.probabilities.length === rows &&
    !output.probabilities.some(
      (probability) =>
        !Number.isFinite(probability) || probability < 0 || probability > 1,
    ) &&
    Array.isArray(output.detections) &&
    output.detections.every((candidate) => {
      if (!candidate || typeof candidate !== "object") return false;
      const detection = candidate as Record<string, unknown>;
      return (
        finite(detection.time) &&
        detection.time >= 0 &&
        finite(detection.confidence) &&
        detection.confidence >= 0 &&
        detection.confidence <= 1
      );
    })
  );
}

function validProductionServeOutputs(value: unknown, rows: number): boolean {
  if (!value || typeof value !== "object") return false;
  const outputs = value as Record<string, unknown>;
  return (
    validServeOutput(outputs.allLabelsV2, rows) &&
    validServeOutput(outputs.previousProduction, rows)
  );
}

function validProbabilityVector(value: unknown, rows: number): boolean {
  return (
    value instanceof Float32Array &&
    value.length === rows &&
    !value.some(
      (probability) =>
        !Number.isFinite(probability) || probability < 0 || probability > 1,
    )
  );
}

function validProductionStateOutputs(value: unknown, rows: number): boolean {
  if (!value || typeof value !== "object") return false;
  const outputs = value as Record<string, unknown>;
  return (["allLabelsV2", "previousProduction"] as const).every((source) => {
    const output = outputs[source];
    if (!output || typeof output !== "object") return false;
    const state = output as Record<string, unknown>;
    return (
      validProbabilityVector(state.rallyProbabilities, rows) &&
      validProbabilityVector(state.deadStateProbabilities, rows)
    );
  });
}

function validSuppression(
  value: unknown,
  rows: number,
  allowHistoricalArtifact: boolean,
): boolean {
  if (!value || typeof value !== "object") return false;
  const suppression = value as Record<string, unknown>;
  return (
    (allowHistoricalArtifact ||
      (suppression.modelId === SUPPRESSION_MODEL_ID &&
        suppression.artifactSha256 === SUPPRESSION_ARTIFACT_SHA256 &&
        suppression.weightsSha256 === SUPPRESSION_WEIGHTS_SHA256 &&
        suppression.decoderVersion === SUPPRESSION_DECODER_VERSION &&
        suppression.policyContractVersion ===
          SUPPRESSION_POLICY_CONTRACT_VERSION)) &&
    suppression.probabilities instanceof Float32Array &&
    suppression.probabilities.length === rows &&
    Array.isArray(suppression.decodedIntervals) &&
    suppression.decodedIntervals.every(validInterval) &&
    Array.isArray(suppression.suggestions) &&
    suppression.suggestions.every((candidate) => {
      if (!candidate || typeof candidate !== "object") return false;
      const suggestion = candidate as Record<string, unknown>;
      return (
        typeof suggestion.id === "string" &&
        typeof suggestion.logicalId === "string" &&
        typeof suggestion.suppressionEventId === "string" &&
        finite(suggestion.start) &&
        finite(suggestion.end) &&
        suggestion.end > suggestion.start &&
        finite(suggestion.score) &&
        Array.isArray(suggestion.sourceProductionIds) &&
        suggestion.sourceProductionIds.every((id) => typeof id === "string") &&
        Array.isArray(suggestion.eligiblePolicyIds) &&
        suggestion.eligiblePolicyIds.every(
          (id) =>
            id === "conservative" || id === "balanced" || id === "aggressive",
        )
      );
    }) &&
    typeof suppression.identicalPolicyResults === "boolean"
  );
}

function validAnalysis(
  value: unknown,
  allowHistoricalArtifacts = false,
): value is OnDeviceAnalysis {
  if (!value || typeof value !== "object") return false;
  const analysis = value as Partial<OnDeviceAnalysis>;
  const featureNames = analysis.featureNames;
  const featureValues = analysis.featureValues;
  const featuresMissing =
    featureNames === undefined && featureValues === undefined;
  const featuresValid =
    Array.isArray(featureNames) &&
    featureNames.length > 0 &&
    featureNames.every((name) => typeof name === "string" && name.length > 0) &&
    new Set(featureNames).size === featureNames.length &&
    featureValues instanceof Float32Array &&
    analysis.times instanceof Float64Array &&
    featureValues.length === analysis.times.length * featureNames.length;
  return (
    typeof analysis.modelId === "string" &&
    analysis.modelId.length > 0 &&
    analysis.featurePath === "local-source" &&
    Array.isArray(analysis.intervals) &&
    analysis.intervals.every(
      (interval) =>
        interval &&
        typeof interval.id === "string" &&
        finite(interval.start) &&
        finite(interval.end) &&
        finite(interval.confidence) &&
        typeof interval.included === "boolean" &&
        (interval.agreement === undefined ||
          interval.agreement === "both-models" ||
          interval.agreement === "all-labels-v2-only" ||
          interval.agreement === "previous-production-only" ||
          interval.agreement === "neural"),
    ) &&
    analysis.times instanceof Float64Array &&
    (featuresMissing || featuresValid) &&
    analysis.rallyProbabilities instanceof Float32Array &&
    analysis.serveProbabilities instanceof Float32Array &&
    analysis.deadStateProbabilities instanceof Float32Array &&
    analysis.rallyProbabilities.length === analysis.times.length &&
    analysis.serveProbabilities.length === analysis.times.length &&
    analysis.deadStateProbabilities.length === analysis.times.length &&
    (analysis.productionComponents === undefined ||
      (Array.isArray(analysis.productionComponents.allLabelsV2) &&
        analysis.productionComponents.allLabelsV2.every(validInterval) &&
        Array.isArray(analysis.productionComponents.previousProduction) &&
        analysis.productionComponents.previousProduction.every(
          validInterval,
        ))) &&
    (analysis.productionServeOutputs === undefined ||
      validProductionServeOutputs(
        analysis.productionServeOutputs,
        analysis.times.length,
      )) &&
    (analysis.productionStateOutputs === undefined ||
      validProductionStateOutputs(
        analysis.productionStateOutputs,
        analysis.times.length,
      )) &&
    (analysis.sideSwitch == null ||
      (analysis.sideSwitch !== null &&
        typeof analysis.sideSwitch === "object")) &&
    (analysis.suppression === undefined ||
      validSuppression(
        analysis.suppression,
        analysis.times.length,
        allowHistoricalArtifacts,
      ))
  );
}

function validImportedFeedback(
  value: unknown,
  projectIdValue: string,
  analysisId: string | null,
): value is NonNullable<VolleySpliceProject["importedFeedback"]> {
  if (!value || typeof value !== "object" || !analysisId) return false;
  const feedback = value as Partial<
    NonNullable<VolleySpliceProject["importedFeedback"]>
  >;
  const draft = feedback.initialDraft as Partial<CutDraft> | undefined;
  return (
    (feedback.schemaVersion === 1 ||
      feedback.schemaVersion === 2 ||
      feedback.schemaVersion === 3) &&
    typeof feedback.generatedAt === "string" &&
    Number.isFinite(Date.parse(feedback.generatedAt)) &&
    typeof feedback.importedAt === "string" &&
    Number.isFinite(Date.parse(feedback.importedAt)) &&
    typeof feedback.originalProjectId === "string" &&
    feedback.originalProjectId.length > 0 &&
    typeof feedback.originalAnalysisId === "string" &&
    feedback.originalAnalysisId.length > 0 &&
    typeof feedback.runtimeVariant === "string" &&
    feedback.runtimeVariant.length > 0 &&
    Array.isArray(feedback.warnings) &&
    feedback.warnings.every((warning) => typeof warning === "string") &&
    Boolean(draft) &&
    draft?.analysisId === analysisId &&
    draft?.recordingId === projectIdValue &&
    Array.isArray(draft?.cuts) &&
    Array.isArray(draft?.ignoredIntervals)
  );
}

function validProject(value: unknown): value is VolleySpliceProject {
  if (!value || typeof value !== "object") return false;
  const project = value as Partial<VolleySpliceProject>;
  const statuses: ProjectStatus[] = [
    "queued",
    "analyzing",
    "waiting",
    "ready",
    "error",
  ];
  const importedFeedbackPresent = project.importedFeedback !== undefined;
  const analysisId =
    typeof project.id === "string" &&
    project.analysis &&
    typeof project.analysis.modelId === "string" &&
    typeof project.analysis.featurePath === "string"
      ? `${project.id}-${project.analysis.modelId}-${project.analysis.featurePath}`
      : null;
  return (
    project.schemaVersion === 1 &&
    typeof project.id === "string" &&
    project.id.length > 0 &&
    (project.instanceId === undefined || (typeof project.instanceId === "string" &&
      /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(project.instanceId))) &&
    (project.legacyDraftStorage === undefined || typeof project.legacyDraftStorage === "boolean") &&
    Boolean(project.source) &&
    typeof project.source?.name === "string" &&
    finite(project.source?.size) &&
    finite(project.source?.lastModified) &&
    typeof project.source?.type === "string" &&
    (project.source?.fingerprint === undefined ||
      (typeof project.source.fingerprint === "string" &&
        /^sampled-sha256-v1:[0-9a-f]{64}$/.test(project.source.fingerprint))) &&
    validInfo(project.info) &&
    (project.source.recordings === undefined || validRecordings(project.source.recordings, project.info.duration)) &&
    (project.analysisWindow === undefined ||
      validAnalysisWindow(project.analysisWindow, project.info.duration)) &&
    validRoi(project.roi) &&
    (project.rallyModel === undefined || project.rallyModel === "ensemble" || isRallyModelSelection(project.rallyModel)) &&
    (project.servingSideEnabled === undefined ||
      typeof project.servingSideEnabled === "boolean") &&
    (project.sideSwitchEnabled === undefined ||
      typeof project.sideSwitchEnabled === "boolean") &&
    typeof project.status === "string" &&
    statuses.includes(project.status as ProjectStatus) &&
    (project.analysis === null ||
      validAnalysis(project.analysis, importedFeedbackPresent)) &&
    (project.error === null || typeof project.error === "string") &&
    (project.scoreSpecialistErrors === undefined ||
      (project.scoreSpecialistErrors !== null &&
        typeof project.scoreSpecialistErrors === "object" &&
        Object.entries(project.scoreSpecialistErrors).every(([key, message]) =>
          (key === "servingSide" || key === "sideSwitch") && typeof message === "string"))) &&
    (!importedFeedbackPresent ||
      validImportedFeedback(
        project.importedFeedback,
        project.id,
        analysisId,
      )) &&
    (project.reviewDraft === undefined ||
      (project.reviewDraft !== null && typeof project.reviewDraft === "object")) &&
    typeof project.createdAt === "string" &&
    typeof project.updatedAt === "string" &&
    (project.status !== "ready" || project.analysis !== null)
  );
}

export function normalizeStoredProject(
  project: VolleySpliceProject,
): VolleySpliceProject {
  if (!project.analysis && !isRallyModelSelection(project.rallyModel)) {
    project = { ...project, rallyModel: DEFAULT_RALLY_MODEL };
  }
  if (project.analysis?.servingSide && Array.isArray(project.analysis.servingSide.candidates) &&
      project.analysis.servingSide.candidates.every((candidate) => candidate && candidate.interval && Array.isArray(candidate.reviewReasons))) {
    const servingSide = retainNeuralServeCandidates(project.analysis.servingSide);
    if (servingSide !== project.analysis.servingSide) {
      project = { ...project, analysis: { ...project.analysis, servingSide } };
    }
  }
  const analysisWindow = normalizeAnalysisWindow(
    project.analysisWindow,
    project.info.duration,
  );
  const windowNormalizedProject =
    project.analysisWindow &&
    project.analysisWindow.start === analysisWindow.start &&
    project.analysisWindow.end === analysisWindow.end
      ? project
      : { ...project, analysisWindow };
  const servingSideNormalizedProject =
    !windowNormalizedProject.importedFeedback &&
    windowNormalizedProject.analysis?.servingSide &&
    !isReusableServingSideOutput(
      windowNormalizedProject.analysis.servingSide,
      windowNormalizedProject.analysis.intervals,
      windowNormalizedProject.analysis.modelId,
    )
      ? {
          ...windowNormalizedProject,
          analysis: {
            ...windowNormalizedProject.analysis,
            servingSide: undefined,
          },
        }
      : windowNormalizedProject;
  const normalizedProject =
    !servingSideNormalizedProject.importedFeedback &&
    servingSideNormalizedProject.analysis?.sideSwitch &&
    !isReusableSideSwitchOutput(
      servingSideNormalizedProject.analysis.sideSwitch,
    )
      ? {
          ...servingSideNormalizedProject,
          analysis: {
            ...servingSideNormalizedProject.analysis,
            sideSwitch: undefined,
          },
        }
      : servingSideNormalizedProject;
  if (
    normalizedProject.analysis &&
    !normalizedProject.importedFeedback &&
    !isNeuralModelId(normalizedProject.analysis.modelId) &&
    (normalizedProject.analysis.modelId !== PRODUCTION_ENSEMBLE_MODEL_ID ||
      normalizedProject.analysis.intervals.some(
        (interval) => !interval.agreement,
      ))
  ) {
    return {
      ...normalizedProject,
      status: "waiting",
      rallyModel: projectModelChoice(normalizedProject),
      analysis: null,
      error:
        "The rally model changed. Reconnect the source to run current inference; compatible cached features will be reused.",
    };
  }
  if (
    normalizedProject.status === "queued" ||
    normalizedProject.status === "analyzing"
  ) {
    if (normalizedProject.analysis) {
      // Rally evidence was checkpointed before score specialists. Reopening can
      // recover missing specialists without decoding the rally model again.
      return { ...normalizedProject, status: "ready", error: null };
    }
    return {
      ...normalizedProject,
      status: "waiting",
      error: "Reconnect the source file to resume local inference.",
    };
  }
  return normalizedProject;
}

export async function listProjects(): Promise<StoredProject[]> {
  const database = await openProjectDatabase();
  try {
    const transaction = database.transaction(PROJECT_STORE, "readwrite");
    const complete = transactionComplete(transaction);
    const values = await requestResult(
      transaction.objectStore(PROJECT_STORE).getAll() as IDBRequest<unknown[]>,
    );
    const projects = values.filter(validProject).map((project) => {
      const migrated = migrateProjectInstance(project);
      if (!project.instanceId) transaction.objectStore(PROJECT_STORE).put(migrated);
      return normalizeStoredProject(migrated) as StoredProject;
    });
    await complete;
    return projects
      .sort((left, right) => right.updatedAt.localeCompare(left.updatedAt));
  } finally {
    database.close();
  }
}

export async function getProject(id: string): Promise<StoredProject | null> {
  const database = await openProjectDatabase();
  try {
    const transaction = database.transaction(PROJECT_STORE, "readwrite");
    const complete = transactionComplete(transaction);
    const stored = await requestResult(transaction.objectStore(PROJECT_STORE).get(id) as IDBRequest<unknown>);
    if (!validProject(stored)) {
      await complete;
      if (stored === undefined) return null;
      throw new Error("The saved project is invalid. Open another project.");
    }
    const migrated = migrateProjectInstance(stored);
    if (!stored.instanceId) transaction.objectStore(PROJECT_STORE).put(migrated);
    await complete;
    return normalizeStoredProject(migrated) as StoredProject;
  } finally {
    database.close();
  }
}

/** Linearize a source validation without holding an IDB transaction open during file I/O. */
export async function confirmProjectSource(id: string, expected: ProjectSource, expectedInstanceId: string | undefined): Promise<StoredProject> {
  const database = await openProjectDatabase();
  try {
    const transaction = database.transaction(PROJECT_STORE, "readwrite");
    const complete = transactionComplete(transaction);
    const store = transaction.objectStore(PROJECT_STORE);
    const raw = await requestResult(store.get(id) as IDBRequest<unknown>);
    const stored = validProject(raw) ? migrateProjectInstance(raw) : null;
    if (stored && validProject(raw) && !raw.instanceId) store.put(stored);
    if (!stored || !expectedInstanceId || stored.instanceId !== expectedInstanceId || !sameProjectSource(stored.source, expected)) {
      await complete;
      throw new ProjectSourceConflictError(stored,
        stored && stored.instanceId !== expectedInstanceId
          ? "This project instance changed in another tab. Reopen it and choose the original video again." : undefined);
    }
    await complete;
    return normalizeStoredProject(stored) as StoredProject;
  } finally {
    database.close();
  }
}

/** Updates require the persisted instanceId; explicit creation mints a fresh one.
 * Source-bound writes also require expectedSource (null requires an absent ID).
 * Same-instance background writes may omit expectedSource and retain current identity. */
export async function putProject(
  project: VolleySpliceProject,
  options: { expectedSource?: ProjectSource | null } = {},
): Promise<StoredProject> {
  if (!validProject(project)) throw new Error("The project record is invalid.");
  const database = await openProjectDatabase();
  try {
    const transaction = database.transaction(PROJECT_STORE, "readwrite");
    const complete = transactionComplete(transaction);
    const store = transaction.objectStore(PROJECT_STORE);
    const stored = await requestResult(store.get(project.id) as IDBRequest<unknown>);
    const existing = validProject(stored) ? migrateProjectInstance(stored) : null;
    if (existing && validProject(stored) && !stored.instanceId) store.put(existing);
    const expected = options.expectedSource;
    const wrongInstance = existing
      ? (project.instanceId !== existing.instanceId &&
          !(project.instanceId === undefined && validProject(stored) && stored.instanceId === undefined && expected === undefined))
      : project.instanceId !== undefined && expected !== null;
    if (wrongInstance || (expected !== undefined && (expected === null
        ? stored !== undefined
        : !existing || !sameProjectSource(existing.source, expected))) ||
        (existing?.source.fingerprint !== undefined && project.source.fingerprint !== undefined &&
          existing.source.fingerprint !== project.source.fingerprint)) {
      await complete;
      throw new ProjectSourceConflictError(existing, wrongInstance && existing
        ? "This project instance changed in another tab. Reopen it before saving or retrying." : undefined);
    }
    // Analysis/source updates use the app's project snapshot, which may predate
    // editor saves. Merge the latest review in the same transaction as the put.
    if (existing) {
      project = {
        ...project,
        instanceId: existing.instanceId,
        legacyDraftStorage: existing.legacyDraftStorage,
        createdAt: existing.createdAt,
        source: retainProjectSource(project.source, existing.source),
      };
      const storedDraft = existing.reviewDraft;
      if (storedDraft && (!project.reviewDraft ||
          (Date.parse(storedDraft.updatedAt) || 0) >= (Date.parse(project.reviewDraft.updatedAt) || 0))) {
        project = { ...project, reviewDraft: storedDraft };
      }
      if (existing.lastExportedAt && (!project.lastExportedAt || existing.lastExportedAt > project.lastExportedAt)) {
        project = { ...project, lastExportedAt: existing.lastExportedAt };
      }
    } else {
      project = { ...project, instanceId: crypto.randomUUID(), legacyDraftStorage: false };
    }
    store.put(project);
    await complete;
    return project as StoredProject;
  } finally {
    database.close();
  }
}

export async function markProjectExported(projectIdToUpdate: string, exportedAt: string, expectedInstanceId: string | undefined): Promise<void> {
  const database = await openProjectDatabase();
  try {
    const transaction = database.transaction(PROJECT_STORE, "readwrite");
    const complete = transactionComplete(transaction);
    const store = transaction.objectStore(PROJECT_STORE);
    const stored = await requestResult(store.get(projectIdToUpdate) as IDBRequest<unknown>);
    // Update the latest record atomically, preserving concurrent review edits.
    // An export finishing after deletion must not recreate the project.
    if (!validProject(stored) || !expectedInstanceId || stored.instanceId !== expectedInstanceId) {
      await complete;
      throw new ProjectSourceConflictError(validProject(stored) ? stored : null,
        "This project instance is unavailable or changed. Reopen it before saving export status.");
    }
    store.put({ ...stored, lastExportedAt: exportedAt });
    await complete;
  } finally {
    database.close();
  }
}

export async function putProjectReviewDraft(
  projectIdToUpdate: string,
  reviewDraft: CutDraft,
  expectedInstanceId: string | undefined,
): Promise<void> {
  const database = await openProjectDatabase();
  try {
    const transaction = database.transaction(PROJECT_STORE, "readwrite");
    const complete = transactionComplete(transaction);
    const store = transaction.objectStore(PROJECT_STORE);
    const stored = await requestResult(
      store.get(projectIdToUpdate) as IDBRequest<unknown>,
    );
    if (!validProject(stored) || !expectedInstanceId || stored.instanceId !== expectedInstanceId) {
      await complete;
      throw new ProjectSourceConflictError(validProject(stored) ? stored : null,
        "This project instance is unavailable or changed. Reopen it before saving edits.");
    }
    if (reviewDraft.recordingId !== stored.id || reviewDraft.analysisId !== projectAnalysisId(stored)) {
      throw new Error("The review does not belong to this project's analysis.");
    }
    // Opening a database for each save can complete out of order.
    if (!stored.reviewDraft ||
        (Date.parse(stored.reviewDraft.updatedAt) || 0) <= (Date.parse(reviewDraft.updatedAt) || 0)) {
      store.put({ ...stored, reviewDraft });
    }
    await complete;
  } finally {
    database.close();
  }
}

export async function deleteProject(projectIdToDelete: string, expectedInstanceId: string | undefined): Promise<void> {
  const database = await openProjectDatabase();
  try {
    const transaction = database.transaction([PROJECT_STORE, REPLAY_STORE], "readwrite");
    const complete = transactionComplete(transaction);
    const store = transaction.objectStore(PROJECT_STORE);
    const stored = await requestResult(store.get(projectIdToDelete) as IDBRequest<unknown>);
    if (!validProject(stored) || !expectedInstanceId || stored.instanceId !== expectedInstanceId) {
      await complete;
      throw new ProjectSourceConflictError(validProject(stored) ? stored : null,
        "This project instance is unavailable or changed. Reopen it before deleting.");
    }
    for (const key of replayKeys) transaction.objectStore(REPLAY_STORE).delete([expectedInstanceId, key]);
    store.delete(projectIdToDelete);
    await complete;
  } finally {
    database.close();
  }
}

// Keep large observations out of project listings and routine draft saves.
const analysisKeys = ["result", "names", "actionPlayers"] as const;
const replayKeys = ["tracking", ...analysisKeys] as const;
type ReplayKey = typeof replayKeys[number];

/** Drop the local Replay run in one transaction. Tracking is shared with the main pass. */
export async function resetDeepAnalysis(instance: string): Promise<void> {
  const database = await openProjectDatabase();
  try {
    const tx = database.transaction(REPLAY_STORE, "readwrite");
    const complete = transactionComplete(tx);
    const store = tx.objectStore(REPLAY_STORE);
    for (const key of analysisKeys) store.delete([instance, key]);
    await complete;
  } finally { database.close(); }
}

export async function readReplay<T>(instance: string, key: ReplayKey): Promise<T | undefined> {
  const database = await openProjectDatabase();
  try {
    const store = database.transaction(REPLAY_STORE).objectStore(REPLAY_STORE);
    return await requestResult(store.get([instance, key]));
  } finally { database.close(); }
}

/** Serialize detector updates and reject late writes after project deletion. */
export async function updateReplay<T>(instance: string, key: ReplayKey,
  update: (previous: T | undefined) => T): Promise<void> {
  const database = await openProjectDatabase();
  try {
    const tx = database.transaction([PROJECT_STORE, REPLAY_STORE], "readwrite");
    const complete = transactionComplete(tx);
    const store = tx.objectStore(REPLAY_STORE);
    const live = tx.objectStore(PROJECT_STORE).index("instanceId").getKey(instance);
    const current = store.get([instance, key]);
    current.onsuccess = () => {
      if (live.result !== undefined) store.put(update(current.result), [instance, key]);
    };
    await complete;
    if (live.result === undefined) throw new Error("This project is no longer available.");
  } finally { database.close(); }
}

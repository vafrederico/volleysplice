import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { sameRecording, portableRecording } from "../../prod/src/lib/on-device/recording-list.ts";
import test from "node:test";

import {
  audioFeatureCacheKey,
  visualFeatureCacheKey,
} from "../../prod/src/lib/on-device/feature-cache.ts";
import {
  fullAnalysisWindow,
  normalizeAnalysisWindow,
} from "../../prod/src/lib/on-device/analysis-window.ts";
import {
  ALL_LABELS_V2_BUNDLE_SHA256,
  PREVIOUS_PRODUCTION_BUNDLE_SHA256,
  PRODUCTION_ENSEMBLE_ALGORITHM_VERSION,
  PRODUCTION_ENSEMBLE_MODEL_ID,
} from "../../prod/src/lib/on-device/ensemble.ts";
import { DEFAULT_ON_DEVICE_RUNTIME_VARIANT } from "../../prod/src/lib/on-device/runtime-variants.ts";
import {
  SERVING_SIDE_ANCHOR_CONTRACT,
  SERVING_SIDE_FEATURE_VERSION,
  SERVING_SIDE_MODEL_FINGERPRINT,
  SERVING_SIDE_MODEL_ID,
} from "../../prod/src/lib/on-device/serving-side-model.ts";
import {
  SIDE_SWITCH_CANDIDATE_CONTRACT,
  SIDE_SWITCH_FEATURE_NAMES,
  SIDE_SWITCH_FEATURE_VERSION,
  SIDE_SWITCH_MODEL_ID,
} from "../../prod/src/lib/on-device/side-switch-model.ts";
import {
  normalizeStoredProject,
  projectAnalysisId,
  projectDisplayName,
  projectId,
  resolveProjectSetup,
  sourceCanReconnectFile,
  sourceFileFingerprint,
  recordingFingerprintsForFile,
  sourceMatchesFile,
  type ProjectSource,
  type VolleySpliceProject,
} from "../../prod/src/lib/project-store.ts";
import type {
  OnDeviceAnalysis,
  OnDeviceMediaInfo,
} from "../../prod/src/lib/on-device/types.ts";

const source: ProjectSource = {
  name: "match.mp4",
  size: 123_456,
  lastModified: 1_786_752_000_000,
  type: "video/mp4",
};

const info: OnDeviceMediaInfo = {
  duration: 90,
  mimeType: "video/mp4",
  width: 1920,
  height: 1080,
  rotation: 0,
  videoCodec: "avc",
  videoCodecString: "avc1.640028",
  canDecodeVideo: true,
  hasAudio: true,
  audioCodec: "aac",
  sampleRate: 48_000,
  channels: 2,
  canDecodeAudio: true,
};

function cachedAnalysis(modelId: string, currentShape = false): OnDeviceAnalysis {
  return {
    modelId,
    featurePath: "local-source",
    intervals: [
      {
        id: "R001",
        start: 1,
        end: 2,
        confidence: 0.9,
        included: true,
        ...(currentShape ? { agreement: "both-models" as const } : {}),
      },
    ],
    times: new Float64Array([0]),
    rallyProbabilities: new Float32Array([0]),
    serveProbabilities: new Float32Array([0]),
    deadStateProbabilities: new Float32Array([0]),
  };
}

function storedProject(analysis: OnDeviceAnalysis): VolleySpliceProject {
  return {
    schemaVersion: 1,
    id: "project-fixture",
    source,
    info,
    analysisWindow: fullAnalysisWindow(info.duration),
    roi: { x: 0, y: 0, width: 1, height: 1 },
    status: "ready",
    analysis,
    error: null,
    createdAt: "2026-08-15T00:00:00.000Z",
    updatedAt: "2026-08-15T00:00:00.000Z",
  };
}

test("project IDs are stable for the same local source fingerprint", () => {
  assert.equal(projectId(source, info), projectId({ ...source }, { ...info }));
  assert.match(projectId(source, info), /^project-v2-[a-z0-9]+$/);
});

test("project IDs change when source identity or timeline changes", () => {
  const id = projectId(source, info);
  assert.notEqual(
    id,
    projectId({ ...source, lastModified: source.lastModified + 1 }, info),
  );
  assert.notEqual(
    id,
    projectId(source, { ...info, duration: info.duration + 0.001 }),
  );
});

test("setup resolution preserves legacy identity and compares every inference input", () => {
  const saved = { ...storedProject(cachedAnalysis("distilled-large-recall-v1", true)),
    id: "project-1v8p28b", sideSwitchEnabled: false };
  const setup = { source, info, analysisWindow: saved.analysisWindow,
    roi: saved.roi, rallyModel: "high-recall" as const, sideSwitchEnabled: false };
  assert.equal(resolveProjectSetup([saved], setup).existing, saved);
  assert.equal(resolveProjectSetup([saved], setup).id, saved.id);
  assert.notEqual(projectId(source, info), saved.id, "New full-frame IDs use a separate namespace");

  for (const change of [
    { roi: { ...saved.roi, x: 0.1, width: 0.9 } },
    { roi: { ...saved.roi, y: 0.1, height: 0.9 } },
    { roi: { ...saved.roi, width: 0.9 } },
    { roi: { ...saved.roi, height: 0.9 } },
    { sideSwitchEnabled: true },
    { analysisWindow: { start: 1, end: 90 } },
    { analysisWindow: { start: 0, end: 89 } },
    { rallyModel: "high-f1" as const },
    { source: { ...source, size: source.size + 1 } },
    { info: { ...info, rotation: 90 as const } },
    { info: { ...info, width: 1280 } },
    { info: { ...info, hasAudio: false } },
  ]) {
    const changed = resolveProjectSetup([saved], { ...setup, ...change });
    assert.equal(changed.existing, undefined, JSON.stringify(change));
    assert.notEqual(changed.id, resolveProjectSetup([], setup).id, JSON.stringify(change));
  }

  assert.equal(resolveProjectSetup([saved], {
    ...setup, analysisWindow: { start: -1, end: 100 },
    roi: { height: 1, width: 1, y: 0, x: 0 },
  }).existing, saved, "Equivalent normalized windows and ROI field order reuse safely");
});

test("legacy defaults, source fingerprints and changed saved settings resolve safely", () => {
  const saved = storedProject(cachedAnalysis("distilled-large-recall-v1", true));
  const setup = { source, info, analysisWindow: saved.analysisWindow,
    roi: saved.roi, rallyModel: "high-recall" as const, sideSwitchEnabled: true };
  assert.equal(resolveProjectSetup([saved], setup).existing, saved,
    "Missing side-switch preference means enabled, as in runProject");
  assert.equal(resolveProjectSetup([saved], { ...setup, sideSwitchEnabled: false }).existing, undefined);
  const fingerprinted = { ...saved, source: { ...source, fingerprint: "sampled-sha256-v1:fixture" } };
  assert.equal(resolveProjectSetup([fingerprinted], setup).existing, fingerprinted);

  const baseId = resolveProjectSetup([], setup).id;
  const changed = { ...saved, id: baseId, sideSwitchEnabled: false };
  assert.deepEqual(resolveProjectSetup([changed], setup), { id: `${baseId}-2` });
  assert.deepEqual(resolveProjectSetup([changed, { ...changed, id: `${baseId}-2` }], setup),
    { id: `${baseId}-3` });
  assert.equal(resolveProjectSetup([{ ...changed, sideSwitchEnabled: true }], setup).id, baseId);
});

test("ROI matching and hashing share canonical precision for requested and saved values", () => {
  const saved = { ...storedProject(cachedAnalysis("distilled-large-recall-v1", true)),
    roi: { x: 0.7, y: 0.7, width: 1 - 0.7, height: 1 - 0.7 }, sideSwitchEnabled: false };
  const setup = { source, info, analysisWindow: saved.analysisWindow,
    roi: { x: 0.7, y: 0.7, width: 0.3, height: 0.3 },
    rallyModel: "high-recall" as const, sideSwitchEnabled: false };
  const id = projectId(source, info, setup.analysisWindow, setup.rallyModel, setup);
  assert.equal(id, projectId(source, info, setup.analysisWindow, setup.rallyModel,
    { ...setup, roi: saved.roi }));
  assert.equal(resolveProjectSetup([saved], setup).existing, saved);
  assert.equal(resolveProjectSetup([{ ...saved, roi: setup.roi }], { ...setup, roi: saved.roi }).id, saved.id);
  assert.equal(resolveProjectSetup([], setup).id, id);
  for (const field of ["x", "y", "width", "height"] as const) {
    const different = { ...setup, roi: { ...setup.roi, [field]: setup.roi[field] - 1e-8 } };
    assert.equal(resolveProjectSetup([saved], different).existing, undefined, field);
    assert.notEqual(projectId(source, info, setup.analysisWindow, setup.rallyModel, different), id, field);
  }
  assert.deepEqual(saved.roi, { x: 0.7, y: 0.7, width: 1 - 0.7, height: 1 - 0.7 },
    "Canonical comparisons never rewrite existing analysis metadata");
});

test("project IDs and visual caches are isolated by marked game window", () => {
  const fullId = projectId(source, info);
  const firstGame = { start: 10, end: 80 };
  const secondGame = { start: 12, end: 80 };
  assert.notEqual(fullId, projectId(source, info, firstGame));
  assert.notEqual(
    projectId(source, info, firstGame),
    projectId(source, info, secondGame),
  );

  const roi = { x: 0, y: 0, width: 1, height: 1 };
  const localSource = {
    name: source.name,
    size: source.size,
    lastModified: source.lastModified,
  };
  assert.notEqual(
    visualFeatureCacheKey(localSource, info, roi, undefined, firstGame),
    visualFeatureCacheKey(localSource, info, roi, undefined, secondGame),
  );
});

test("legacy projects default to the full source window", () => {
  const legacy = storedProject(
    cachedAnalysis(PRODUCTION_ENSEMBLE_MODEL_ID, true),
  ) as VolleySpliceProject & { analysisWindow?: undefined };
  delete legacy.analysisWindow;
  assert.deepEqual(
    normalizeStoredProject(legacy as VolleySpliceProject).analysisWindow,
    { start: 0, end: info.duration },
  );
  assert.deepEqual(normalizeAnalysisWindow({ start: -5, end: 120 }, 90), {
    start: 0,
    end: 90,
  });
});

test("reconnected files must match name, size, and modification time", () => {
  const matching = { ...source } as File;
  assert.equal(sourceMatchesFile(source, matching), true);
  assert.equal(
    sourceMatchesFile(source, { ...matching, size: matching.size + 1 } as File),
    false,
  );
  assert.equal(
    sourceMatchesFile(source, { ...matching, name: "other.mp4" } as File),
    false,
  );
});

test("sampled source fingerprints reconnect identical transferred files", async () => {
  const bytes = new Uint8Array(2_200_000);
  bytes.fill(23, 0, 1_100_000);
  bytes.fill(91, 1_100_000);
  const original = new File([bytes], "original.mp4", {
    type: "video/mp4",
    lastModified: 100,
  });
  const transferred = new File([bytes], "renamed.mp4", {
    type: "video/mp4",
    lastModified: 200,
  });
  const changed = new File([bytes.slice(0, -1), new Uint8Array([92])], "renamed.mp4", {
    type: "video/mp4",
    lastModified: 200,
  });
  const fingerprint = await sourceFileFingerprint(original);
  const fingerprintSource: ProjectSource = {
    name: original.name,
    size: original.size,
    lastModified: original.lastModified,
    type: original.type,
    fingerprint,
  };
  assert.equal(await sourceCanReconnectFile(fingerprintSource, transferred), true);
  assert.equal(await sourceCanReconnectFile(fingerprintSource, changed), false);
});

test("recording hashes retain the original and recognize only Android's masked location box", async () => {
  function box(type: string, body: Uint8Array) {
    const bytes = new Uint8Array(body.length + 8);
    new DataView(bytes.buffer).setUint32(0, bytes.length);
    bytes.set(Buffer.from(type, "latin1"), 4);
    bytes.set(body, 8);
    return bytes;
  }
  const location = box("loci", new Uint8Array(27).fill(11));
  const moov = box("moov", box("udta", location));
  const masked = moov.slice();
  masked.fill(0, masked.length - location.length + 4);
  for (const media of [box("mdat", location), box("mdat", new Uint8Array(2_200_000))]) {
    const original = new File([media, moov], "original.mp4");
    const redacted = new File([media, masked], "copy.mp4");
    const pair = await recordingFingerprintsForFile(original);
    assert.deepEqual(pair, {
      sampledFingerprint: await sourceFileFingerprint(original),
      redactedFingerprint: await sourceFileFingerprint(redacted),
    });
    const maskedOnly = { sampledFingerprint: pair.redactedFingerprint };
    assert.ok(sameRecording(pair, maskedOnly));
    assert.ok(sameRecording(maskedOnly, pair));
    assert.equal(sameRecording(pair, { sampledFingerprint: "different" }), false);
    assert.deepEqual(portableRecording({ ...pair, name: "clip.mp4", durationMs: 1000 }),
      { ...pair, name: "clip.mp4", durationMs: 1000 });
    assert.equal((await recordingFingerprintsForFile(new File([media], "video.mp4"))).redactedFingerprint, undefined);
  }
});

test("a stored fingerprint wins over identical metadata and read failures stay disconnected", async () => {
  const original = new File(["original"], "synthetic-reconnect.mp4", { type: "video/mp4", lastModified: 100 });
  const source = { name: original.name, size: original.size, lastModified: original.lastModified,
    type: original.type, fingerprint: await sourceFileFingerprint(original) };
  const replacement = new File(["replaced"], original.name, { type: original.type, lastModified: original.lastModified });
  assert.equal(sourceMatchesFile(source, replacement), true, "The replacement deliberately collides on every metadata field");
  assert.equal(await sourceCanReconnectFile(source, replacement), false);
  assert.equal(await sourceCanReconnectFile(source, original), true);
  const unreadable = new File(["original"], original.name, { type: original.type, lastModified: original.lastModified });
  Object.defineProperty(unreadable, "slice", { value: () => { throw new Error("Synthetic read failure"); } });
  assert.equal(await sourceCanReconnectFile(source, unreadable), false);
  assert.equal(await sourceCanReconnectFile({ ...source, fingerprint: "" }, original), false, "An invalid present fingerprint cannot enable metadata fallback");
});

test("legacy projects without fingerprints retain exact metadata reconnection", async () => {
  const file = new File(["legacy"], "synthetic-legacy.mp4", { type: "video/mp4", lastModified: 100 });
  const source = { name: file.name, size: file.size, lastModified: file.lastModified, type: file.type };
  assert.equal(await sourceCanReconnectFile(source, file), true);
  assert.equal(await sourceCanReconnectFile(source, new File(["legacy"], file.name, { lastModified: 101 })), false);
});

test("audio feature caches are isolated by source and analysis timestamps", () => {
  const localSource = {
    name: source.name,
    size: source.size,
    lastModified: source.lastModified,
  };
  const times = new Float64Array([0, 0.25, 0.5]);
  const key = audioFeatureCacheKey(
    localSource,
    info,
    DEFAULT_ON_DEVICE_RUNTIME_VARIANT,
    times,
  );
  assert.equal(JSON.parse(key).schema, 2, "Old startup-noise-floor audio caches must not be reused");
  assert.equal(
    key,
    audioFeatureCacheKey(
      { ...localSource },
      { ...info },
      DEFAULT_ON_DEVICE_RUNTIME_VARIANT,
      new Float64Array(times),
    ),
  );
  assert.notEqual(
    key,
    audioFeatureCacheKey(
      localSource,
      info,
      DEFAULT_ON_DEVICE_RUNTIME_VARIANT,
      new Float64Array([0, 0.25, 0.75]),
    ),
  );
});

test("production inference cache identity includes both bundles and ensemble logic", () => {
  const assetHash = (filename: string) =>
    createHash("sha256")
      .update(
        readFileSync(
          new URL(`../../prod/public/runtime/${filename}`, import.meta.url),
        ),
      )
      .digest("hex");
  assert.equal(
    ALL_LABELS_V2_BUNDLE_SHA256,
    assetHash("model-1ca43e38eefc.json"),
  );
  assert.equal(
    PREVIOUS_PRODUCTION_BUNDLE_SHA256,
    assetHash("model-9c92b8e9333f.json"),
  );
  assert.match(
    PRODUCTION_ENSEMBLE_MODEL_ID,
    new RegExp(PRODUCTION_ENSEMBLE_ALGORITHM_VERSION),
  );
  assert.ok(PRODUCTION_ENSEMBLE_MODEL_ID.includes(ALL_LABELS_V2_BUNDLE_SHA256));
  assert.ok(
    PRODUCTION_ENSEMBLE_MODEL_ID.includes(
      PREVIOUS_PRODUCTION_BUNDLE_SHA256,
    ),
  );

  const project = storedProject(
    cachedAnalysis(PRODUCTION_ENSEMBLE_MODEL_ID, true),
  );
  assert.equal(normalizeStoredProject(project), project);
  assert.ok(projectAnalysisId(project)?.includes(PRODUCTION_ENSEMBLE_MODEL_ID));
});

test("stale single-model and prior-ensemble inference caches require re-inference", () => {
  for (const modelId of [
    "model-1ca43e38eefc",
    "ensemble-1ca43e38eefc-9c92b8e9333f",
  ]) {
    const normalized = normalizeStoredProject(
      storedProject(cachedAnalysis(modelId)),
    );
    assert.equal(normalized.status, "waiting");
    assert.equal(normalized.analysis, null);
    assert.match(normalized.error ?? "", /model changed/);
  }
});

test("an ensemble cache without per-range agreement provenance is stale", () => {
  const normalized = normalizeStoredProject(
    storedProject(cachedAnalysis(PRODUCTION_ENSEMBLE_MODEL_ID)),
  );
  assert.equal(normalized.status, "waiting");
  assert.equal(normalized.analysis, null);
});

test("a serving-side cache with changed candidate anchors is discarded without invalidating the project", () => {
  const project = storedProject(
    cachedAnalysis(PRODUCTION_ENSEMBLE_MODEL_ID, true),
  );
  project.analysis!.servingSide = {
    modelId: SERVING_SIDE_MODEL_ID,
    modelFingerprint: SERVING_SIDE_MODEL_FINGERPRINT,
    featureVersion: SERVING_SIDE_FEATURE_VERSION,
    anchorContract: SERVING_SIDE_ANCHOR_CONTRACT,
    features: { rows: 0, columns: 237, values: new Float64Array(0) },
    candidates: [],
  };
  const normalized = normalizeStoredProject(project);
  assert.equal(normalized.status, "ready");
  assert.equal(normalized.analysis?.servingSide, undefined);
  assert.ok(normalized.analysis);
});

test("a side-switch cache with changed model identity is discarded without invalidating the project", () => {
  const project = storedProject(
    cachedAnalysis(PRODUCTION_ENSEMBLE_MODEL_ID, true),
  );
  project.analysis!.sideSwitch = {
    modelId: SIDE_SWITCH_MODEL_ID,
    modelFingerprint: "sha256:stale",
    featureVersion: SIDE_SWITCH_FEATURE_VERSION,
    candidateContract: SIDE_SWITCH_CANDIDATE_CONTRACT,
    features: {
      rows: 0,
      columns: SIDE_SWITCH_FEATURE_NAMES.length,
      values: new Float64Array(0),
    },
    candidates: [],
  };
  const normalized = normalizeStoredProject(project);
  assert.equal(normalized.status, "ready");
  assert.equal(normalized.analysis?.sideSwitch, undefined);
  assert.ok(normalized.analysis);
});


test("matched neural variants retain their own projects and survive restore without ensemble agreement", () => {
  const recall = projectId(source, info, fullAnalysisWindow(info.duration), "high-recall");
  const f1 = projectId(source, info, fullAnalysisWindow(info.duration), "high-f1");
  assert.notEqual(recall, f1);
  assert.equal(recall, projectId(source, info));
  for (const modelId of ["distilled-large-recall-v1", "distilled-large-f1-v1"]) {
    const saved = storedProject(cachedAnalysis(modelId));
    const restored = normalizeStoredProject(saved);
    assert.equal(restored.status, "ready");
    assert.equal(restored.analysis, saved.analysis);
  }
});


test("project picker distinguishes recall and F1 without changing source or saved identity", () => {
  const recall = storedProject(cachedAnalysis("distilled-large-recall-v1"));
  const f1 = storedProject(cachedAnalysis("distilled-large-f1-v1"));
  const originalSource = { ...recall.source };
  const originalId = recall.id;
  const setupLabel = " · Full frame · Full video · Court switches on";
  assert.equal(projectDisplayName(recall), `match.mp4 - Maximum coverage${setupLabel}`);
  assert.equal(projectDisplayName(f1), `match.mp4 - Balanced${setupLabel}`);
  assert.equal(projectDisplayName({ ...recall, analysis: null, rallyModel: "high-f1" }), `match.mp4 - Balanced${setupLabel}`);
  assert.equal(projectDisplayName(storedProject(cachedAnalysis(PRODUCTION_ENSEMBLE_MODEL_ID, true))), `match.mp4 - Saved model${setupLabel}`);
  assert.deepEqual(recall.source, originalSource);
  assert.equal(recall.id, originalId);
});

test("display labels use canonical crops and preserve the saved configuration", () => {
  const saved = { ...storedProject(cachedAnalysis(PRODUCTION_ENSEMBLE_MODEL_ID, true)),
    roi: { x: 0.7, y: 0, width: 1 - 0.7, height: 1 },
    analysisWindow: { start: 10, end: 80 }, sideSwitchEnabled: false };
  const before = structuredClone(saved);
  assert.equal(projectDisplayName(saved),
    "match.mp4 - Saved model · Crop x 70%, y 0%, 30% × 100% · Game 10–80 s · Court switches off");
  assert.equal(projectDisplayName(saved), projectDisplayName({ ...saved, roi: { ...saved.roi, width: 0.3 } }));
  assert.notEqual(projectDisplayName(saved), projectDisplayName({ ...saved, roi: { ...saved.roi, width: 0.3 - 1e-8 } }));
  assert.deepEqual(saved, before);
});

test("retired jobs resume with Maximum coverage without reusing completed ensemble results", () => {
  const saved = { ...storedProject(cachedAnalysis(PRODUCTION_ENSEMBLE_MODEL_ID, true)), rallyModel: "ensemble" as const };
  assert.equal(normalizeStoredProject(saved).analysis, saved.analysis);
  const queued = normalizeStoredProject({ ...saved, status: "queued", analysis: null });
  assert.equal(queued.rallyModel, "high-recall");
  assert.equal(resolveProjectSetup([saved], {
    source, info, analysisWindow: saved.analysisWindow, roi: saved.roi,
    rallyModel: "high-recall", sideSwitchEnabled: true,
  }).existing, undefined);
});

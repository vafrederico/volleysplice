import assert from "node:assert/strict";
import test from "node:test";
import { sideSwitchProjectFixture } from "../fixtures/web-side-switch-project.ts";
import { importModelFeedbackProject } from "../../prod/src/lib/model-feedback-import.ts";
import { parseModelFeedback, ModelFeedbackValidationError } from "../../prod/src/lib/model-feedback-validation.ts";
import { createModelFeedbackBundle, encodeNumericArray } from "../../prod/src/lib/model-feedback.ts";
import { createModelReviewDraft } from "../../prod/src/lib/model-review-draft.ts";
import { isReusableSideSwitchOutput } from "../../prod/src/lib/on-device/side-switch-model.ts";
import { normalizeStoredProject } from "../../prod/src/lib/project-store.ts";
import { restoreProjectReviewDraft } from "../../prod/src/lib/review-draft-persistence.ts";
import { deriveScoreAt } from "../../prod/src/lib/score-tracking.ts";

function playerFeedback() {
  const fixture = sideSwitchProjectFixture();
  fixture.bundle.source.runtimeVariant = "native-android-distilled-large-v1";
  const output = fixture.bundle.initialInference.sideSwitch!;
  output.modelId = "side-switch-player-appearance-v1/tiny-fp32";
  output.modelFingerprint = "sha256:c66565fe6f036c6dbc1047d22bcd30e4820fcb15859e09b4ab595637159cd895";
  output.featureVersion = "SIDE-SWITCH-PLAYER8-V1";
  output.candidateContract = "player-appearance-gaps-v1";
  const values = Float64Array.from({ length: 8 }, (_, i) => (i - 4) / 8);
  output.features = { rows: 1, columns: 8, values: encodeNumericArray(values, [1, 8]) };
  output.candidates = output.candidates.slice(0, 1);
  return { ...fixture, output, values };
}

test("pinned player evidence survives local storage, import, review reset and re-export", () => {
  const { analysis, bundle, output, seed, values } = playerFeedback();
  const { project } = importModelFeedbackProject(JSON.stringify(bundle));
  const sideSwitch = project.analysis!.sideSwitch!;
  assert.deepEqual(sideSwitch.features.values, values);
  assert.equal(isReusableSideSwitchOutput(sideSwitch), true);
  const reopened = normalizeStoredProject({ ...project, importedFeedback: undefined });
  assert.deepEqual(reopened.analysis!.sideSwitch, sideSwitch);
  assert.equal(isReusableSideSwitchOutput({ ...sideSwitch, modelFingerprint: "changed" }), false);
  assert.equal(isReusableSideSwitchOutput({ ...sideSwitch, candidateContract: "range-boundaries-dead-peaks-v1" }), false);
  assert.equal(isReusableSideSwitchOutput({
    ...sideSwitch, candidates: [{ ...sideSwitch.candidates[0], kind: "internal-dead-state-peak" }],
  }), false);
  const reset = createModelReviewDraft(seed, project.analysis!);
  assert.deepEqual(reset.scoreTracking.sideSwitchMarkers.map(m => m.timestamp), [25]);
  const reexport = createModelFeedbackBundle({ ...analysis, sideSwitch }, reset, []);
  assert.deepEqual(reexport.initialInference.sideSwitch, output);

  output.modelId = "archived-player-model";
  output.features = { rows: 0, columns: 8, values: encodeNumericArray(new Float64Array(), [0, 8]) };
  output.candidates = [];
  const archived = parseModelFeedback(bundle).initialInference.sideSwitch!;
  assert.equal(archived.modelId, output.modelId);
  assert.equal(archived.features.rows, 0);
  assert.equal(isReusableSideSwitchOutput(archived), false);
});

test("player and union side-switch contracts cannot be mixed", () => {
  const { bundle, output } = playerFeedback();
  const legacy = sideSwitchProjectFixture().bundle.initialInference.sideSwitch!;
  output.candidateContract = legacy.candidateContract;
  assert.throws(() => parseModelFeedback(bundle), /sideSwitch\.candidateContract/);
  output.candidateContract = "player-appearance-gaps-v1";
  output.featureVersion = legacy.featureVersion;
  assert.throws(() => parseModelFeedback(bundle), /sideSwitch\.candidateContract/);
  output.featureVersion = "SIDE-SWITCH-PLAYER8-V1";
  output.features.columns = legacy.features.columns;
  assert.throws(() => parseModelFeedback(bundle), /sideSwitch\.features\.columns/);
  output.features.columns = 8;
  output.candidates[0].kind = "internal-dead-state-peak";
  assert.throws(() => parseModelFeedback(bundle), /sideSwitch\.candidates\[0\]\.kind/);
});

test("side-switch raw evidence and corrected review independently survive import/re-export/reset", () => {
  const { analysis, bundle } = sideSwitchProjectFixture();
  const parsed = parseModelFeedback(bundle);
  assert.deepEqual(parsed.initialInference.sideSwitch, analysis.sideSwitch);
  const { project } = importModelFeedbackProject(JSON.stringify(bundle));
  assert.equal(project.sideSwitchEnabled, true);
  assert.deepEqual(project.analysis!.sideSwitch, analysis.sideSwitch);
  const imported = project.importedFeedback!.initialDraft;
  const seed = {
    analysisId: imported.analysisId, recordingId: project.id, duration: project.info.duration,
    rallies: project.analysis!.intervals, ignoredIntervals: [],
  };
  const restored = restoreProjectReviewDraft(project, seed, null);
  assert.deepEqual(restored.scoreTracking, bundle.corrections.scoreTracking.state);
  const reexport = createModelFeedbackBundle({
    ...analysis, id: seed.analysisId, recordingId: project.id,
    sideSwitch: project.analysis!.sideSwitch, sideSwitchEnabled: project.sideSwitchEnabled,
  }, restored, bundle.finalExportIntervals);
  assert.deepEqual(reexport.initialInference.sideSwitch, bundle.initialInference.sideSwitch);
  assert.deepEqual(reexport.corrections.scoreTracking, bundle.corrections.scoreTracking);
  const reset = createModelReviewDraft(seed, { ...project.analysis!, sideSwitchEnabled: project.sideSwitchEnabled });
  assert.deepEqual(reset.scoreTracking.sideSwitchMarkers.map(m => [m.id, m.timestamp, m.origin]), [
    ["switch-boundary-1", 25, "model"], ["switch-internal-2", 45, "model"],
  ]);
  assert.deepEqual(reset.scoreTracking.removedModelMarkerIds, []);
  assert.notDeepEqual(deriveScoreAt(restored.scoreTracking, 60), deriveScoreAt(reset.scoreTracking, 60));
  const resetExport = createModelFeedbackBundle(analysis, reset, []);
  const resetImport = importModelFeedbackProject(JSON.stringify(resetExport)).project;
  assert.deepEqual(resetImport.importedFeedback!.initialDraft.scoreTracking, reset.scoreTracking);
});

test("disabled preference survives independently of absent, empty or populated side-switch output", () => {
  for (const presence of ["absent", "empty", "populated"]) {
    const { analysis, bundle } = sideSwitchProjectFixture(false);
    if (presence === "absent") bundle.initialInference.sideSwitch = null;
    if (presence === "empty") {
      bundle.initialInference.sideSwitch!.candidates = [];
      // Valid completed output can retain proposal evidence and select no events.
    }
    const { project } = importModelFeedbackProject(JSON.stringify(bundle));
    assert.equal(project.sideSwitchEnabled, false);
    const initialDraft = project.importedFeedback!.initialDraft;
    const seed = { analysisId: initialDraft.analysisId, recordingId: project.id, duration: 60,
      rallies: project.analysis!.intervals, ignoredIntervals: [] };
    const restored = restoreProjectReviewDraft(project, seed, null);
    assert.deepEqual(restored.scoreTracking, initialDraft.scoreTracking, "keep saved corrections until reset");
    const reset = createModelReviewDraft(seed, { ...project.analysis!, sideSwitchEnabled: project.sideSwitchEnabled });
    assert.deepEqual(reset.scoreTracking.sideSwitchMarkers, []);
    const exported = createModelFeedbackBundle({ ...analysis, sideSwitch: project.analysis!.sideSwitch,
      sideSwitchEnabled: project.sideSwitchEnabled }, restored, []);
    assert.equal(exported.source.generateSideSwitchMarkers, false);
    assert.deepEqual(exported.initialInference.sideSwitch, bundle.initialInference.sideSwitch);
  }
});

test("legacy absent and explicit-null raw output remain compatible without invented switch evidence", () => {
  for (const version of [1, 2, 3]) {
    for (const absent of [true, false]) {
      const { bundle } = sideSwitchProjectFixture();
      const legacy = JSON.parse(JSON.stringify(bundle));
      legacy.schemaVersion = version;
      delete legacy.source.generateSideSwitchMarkers;
      if (absent) delete legacy.initialInference.sideSwitch;
      else legacy.initialInference.sideSwitch = null;
      const { project } = importModelFeedbackProject(JSON.stringify(legacy));
      assert.equal(project.sideSwitchEnabled, true, "retain the historical web default");
      assert.equal(project.analysis!.sideSwitch, undefined);
      const draft = project.importedFeedback!.initialDraft;
      assert.equal(draft.scoreTracking.sideSwitchMarkers[0].timestamp, 35);
    }
  }
});

test("zero-row empty specialist result stays present and round-trips", () => {
  const { bundle } = sideSwitchProjectFixture();
  const output = bundle.initialInference.sideSwitch!;
  output.features.rows = 0;
  output.features.values = encodeNumericArray(new Float64Array(), [0, output.features.columns]);
  output.candidates = [];
  assert.equal(importModelFeedbackProject(JSON.stringify(bundle)).project.analysis!.sideSwitch!.features.rows, 0);
});

test("malformed side-switch payloads fail clearly at the offending field", () => {
  const cases: Array<[string, (bundle: any) => void]> = [
    ["generateSideSwitchMarkers", b => { b.source.generateSideSwitchMarkers = "false"; }],
    ["generateSideSwitchMarkers", b => { b.source.generateSideSwitchMarkers = null; }],
    ["sideSwitch", b => { b.initialInference.sideSwitch = []; }],
    ["modelId", b => { b.initialInference.sideSwitch.modelId = ""; }],
    ["modelFingerprint", b => { b.initialInference.sideSwitch.modelFingerprint = null; }],
    ["featureVersion", b => { b.initialInference.sideSwitch.featureVersion = "future"; }],
    ["candidateContract", b => { b.initialInference.sideSwitch.candidateContract = "future"; }],
    ["columns", b => { b.initialInference.sideSwitch.features.columns = 1; }],
    ["rows", b => { b.initialInference.sideSwitch.features.rows = -1; }],
    ["shape", b => { b.initialInference.sideSwitch.features.values.shape = [2, 34]; }],
    ["shape", b => { b.initialInference.sideSwitch.features.rows = 25_000_001; b.initialInference.sideSwitch.features.values.shape = [25_000_001, 34]; }],
    ["data", b => { b.initialInference.sideSwitch.features.values.data = "bad"; }],
    ["finite", b => { const out = b.initialInference.sideSwitch; const bytes = new Float64Array(3 * 34); bytes[0] = Infinity; out.features.values = encodeNumericArray(bytes, [3, 34]); }],
    ["candidates", b => { b.initialInference.sideSwitch.candidates = {}; }],
    ["candidates", b => { b.initialInference.sideSwitch.candidates.push(...b.initialInference.sideSwitch.candidates); }],
    ["unique", b => { b.initialInference.sideSwitch.candidates[1].id = b.initialInference.sideSwitch.candidates[0].id; }],
    ["timestamp", b => { b.initialInference.sideSwitch.candidates[0].timestamp = 61; }],
    ["timestamp", b => { b.initialInference.sideSwitch.candidates[0].timestamp = -1; }],
    ["probability", b => { b.initialInference.sideSwitch.candidates[0].probability = 1.1; }],
    ["kind", b => { b.initialInference.sideSwitch.candidates[0].kind = "other"; }],
    ["sourceRangeIds", b => { b.initialInference.sideSwitch.candidates[0].sourceRangeIds = [""]; }],
  ];
  for (const [field, mutate] of cases) {
    const { bundle } = sideSwitchProjectFixture();
    mutate(bundle);
    assert.throws(() => importModelFeedbackProject(JSON.stringify(bundle)), error =>
      error instanceof ModelFeedbackValidationError && error.message.includes(field), field);
  }
});

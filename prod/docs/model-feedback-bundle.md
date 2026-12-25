# Model-feedback bundle

Clicking **Share / download model feedback** in the production editor exports `<source>.model-feedback.json`. It captures everything needed to improve the models without including raw video, while still aligning cleanly to the original recording when you have it.

## Format and contents

Top-level header:

```json
{
  "schema": "volleycut-model-feedback",
  "schemaVersion": 3
}
```

A bundle contains:

- **Source & run metadata:** file metadata, sampled fingerprint, media metadata, game window, feature ROI, and runtime variant.
- **Base features:** the 104-column audiovisual feature matrix and source-relative timestamps.
- **Rally model output:** selected model ID, display name, initial ranges, and timestamped probability traces (each tagged with its producing model ID).
- **Neural classifier scores:** all four sigmoid heads (`live`, `serve`, `end`, `keep`) when the project used **Balanced** or **Maximum coverage** and retained them.
- **Component serve outputs:** serve probability traces and decoded serve contacts from both legacy production models under `initialInference.componentServeOutputs`.
- **Serving-side data (`initialInference.servingSide`)** includes model ID, fingerprint, feature and anchor contracts, row-aligned raw values, verdicts, probabilities, review reasons and serve-gate evidence. Joint serving stores 470 columns per start, consisting of 288 player values and two 91-value ball windows in primary then shifted order. The earlier centered and fixed-flight models retain 237 columns. Ranks are computed across the complete candidate set.
- **Team switches (`initialInference.sideSwitch`)** carry their own model identity and candidate contract. The player model stores eight features per scored gap and emits candidates only for selected gaps. Its row count can exceed the number of candidates, including when there are no selections. The earlier model uses 34 columns. Neither model exports player crops.
- **Legacy ensemble & suppression state:** untouched raw ranges from both production models, plus the suppression model ID, probability trace, decoded events, and policy-eligible suggestion spans.
- **User edits:** corrected editor ranges, ignored intervals, and portable preview/output/playback/review preferences under `corrections.ui` (unknown UI extensions are kept; see [portable review preferences](../../docs/portable-review-preferences.md)).
- **Suppression decisions:** selected policy, explicit and dormant decisions, touched inferred ranges, default whole-rally scope plus any per-suggestion veto-region overrides, and each suggestion's effective state and scope.
- **Score tracking** (`corrections.scoreTracking.state`) includes the enabled flag, team names, serve markers, original and corrected serving sides, replay flags, side switches, and IDs of deleted model markers. The surrounding `scoreTracking` object also stores excluded rally IDs and the derived score.
- **Matches, sets and score corrections** travel together in `corrections.scoreTracking.state.scoreChanges`, even when scoring is disabled. Each event has a source timestamp in seconds and may reference a rally ID. Match events carry team names, starting scores and set totals, court sides, set tracking and optional scoreboard styling (rows, size, colors and set visibility). Set events record the previous winner, court sides and new starting scores. Corrections replace the points at that time. Preview, final video, timeline and fade settings are in `corrections.ui.preferences`.
- **Training & export outputs:** explicit feedback labels, final padded/joined export intervals, and materialization provenance.

### Feedback label rules

- **Disabled model range** -> false positive
- **Included manual range** -> false negative
- **Enabled model range** -> confirmed model range
- **Disabled manual range** -> kept under `discardedManualRanges`, not used as a training label
- **Ignored intervals** -> outside the training/evaluation universe; never treat them as dead-time negatives

## Model identity and neural scores

- `initialInference.modelId` is the stable ID of the model that produced the rally ranges.
- `modelSelection` is `high-f1` (Balanced · BETA), `high-recall` (Maximum coverage · BETA), or `ensemble` (Legacy model); `modelLabel` is a human-readable label. Importing preserves the bundle's `modelId` rather than overwriting it with the current default.
- `probabilityModelIds` names the model behind each primary `rally`, `serve`, and `deadState` trace (`probabilityModelId` is the older singular field for the rally trace).
  - Web neural runs store the neural live score for `rally` and legacy auxiliary models for `serve`/`deadState`.
  - Android regenerates those three auxiliary traces from the retained AV feature cache using the legacy model.
  - `componentsRole` distinguishes legacy components used only for score support from a full Legacy rally ensemble run.
- `initialInference.neuralScores` stores the neural model's raw sigmoid outputs before smoothing and boundary decoding: `modelId`, `heads: ["live", "serve", "end", "keep"]`, source-relative Float64 `timestamps`, and row-major Float32 `probabilities` of shape `[rows, 4]`. The neural `serve` head is separate from the legacy serve-head evidence used for scoring.
  - Both web and Android save these scores on new runs and restore them on import, even when the AV feature matrix is missing.
  - Older projects without retained neural scores export with a warning and leave the field out—exporting never regenerates embeddings to backfill them.

At 4 Hz, storing timestamps plus four scores takes 96 bytes per video second raw (~15.4 kB base64 for 2 minutes, ~136 kB for the 17m41s benchmark, or ~461 kB per hour, plus minimal JSON metadata). AV features, auxiliary outputs, and user edits add to that. Image embeddings are **never** exported. Importing restores inference and edits without re-analyzing the video; switching to a different neural model still requires its encoder and the source video.

## Binary numeric arrays

Large numeric arrays are stored as base64-encoded little-endian bytes instead of JSON number arrays. Each entry specifies `dataType` (`float32` or `float64`) and row-major `shape`.

Python decoding example:

```python
import base64
import json
from pathlib import Path

import numpy as np

bundle = json.loads(Path("match.model-feedback.json").read_text())

def decode_array(payload):
    dtype = {"float32": "<f4", "float64": "<f8"}[payload["dataType"]]
    return np.frombuffer(base64.b64decode(payload["data"]), dtype=dtype).reshape(payload["shape"])

times = decode_array(bundle["features"]["timestamps"])
features = decode_array(bundle["features"]["values"])
rally_probability = decode_array(bundle["initialInference"]["probabilities"]["rally"])
all_labels_serve_probability = decode_array(
    bundle["initialInference"]["componentServeOutputs"]["allLabelsV2"]["probabilities"]
)
previous_serve_contacts = bundle["initialInference"]["componentServeOutputs"][
    "previousProduction"
]["detections"]
serving_side_features = decode_array(
    bundle["initialInference"]["servingSide"]["features"]["values"]
)
serving_side_candidates = bundle["initialInference"]["servingSide"]["candidates"]
score_tracking = bundle["corrections"]["scoreTracking"]
```

## Pairing with raw video

All timestamps are in seconds from the start of the original video, even when only a marked game window was analyzed. A video file matches `source.file` when both its byte length and its `sampled-sha256-v1` fingerprint match:

- `sampled-sha256-v1` = SHA-256 of an 8-byte little-endian file size, followed by the first 1 MiB and last 1 MiB of the file (or the entire file if <= 2 MiB).

For multi-video projects, schema v3 adds an optional ordered `source.recordings` array. Each entry contains the original basename in `name`, the file's `sampledFingerprint` using the algorithm above, and the video track length in `durationMs` rounded to milliseconds. Array order defines playback order. After the first recording, optional `startMode` values `set` and `match` record how the video was added. An omitted value continues the previous recording. These choices seed a new review only. Saved score changes take precedence on reopen and import, including when the user removed a seeded marker. All analysis and review times remain relative to the start of the complete timeline. No device paths, access permissions or video bytes are required in this list.

When the list is present, use it to match the selected originals by fingerprint, check their durations and restore the saved order. The top-level `source.file` can describe a local playlist with a platform-specific fingerprint. A single matching playlist file cannot replace the original recordings.

For MP4 files with location metadata, the web and iOS exporters may include a second `redactedFingerprint` on each recording. Android's file picker can mask that metadata even when the user selects the original video. The additional fingerprint uses the same sampling algorithm with the type and payload of sampled `moov/udta/loci` and `moov/udta/©xyz` boxes zeroed. Their size fields remain intact. All three apps accept either fingerprint and check the duration. Web and iOS also compare an original file's masked fingerprint to projects saved with only the Android-masked fingerprint. The original fingerprint stays in the project when available. No location values are exported.

Because matching relies on this fingerprint, you can reconnect the same video even after renaming or copying it with a new timestamp. External scripts can verify the fingerprint and seek straight to any feature or range timestamp; video bytes are never embedded in the JSON.

Backward compatibility:
- Projects created before schema v1 feature retention export with `features: null` and a warning; rerunning analysis from the source video produces a complete bundle.
- Older projects without serving-side results export `initialInference.servingSide: null` while keeping final score-marker edits.

## Importing into the app

Click **Import model feedback** on the new-project screen to load a bundle as a fresh local project. Import validates and decodes the JSON and restores inference and edits without rerunning any models. Importing the same file twice creates a second project rather than overwriting the first.

Because `videoBytesIncluded` is always `false`, imported projects open without video attached. Reconnect the original recording in the editor; VolleySplice checks the metadata or sampled fingerprint before unlocking playback and export, without overwriting the imported inference or edits.

On Android, if `features` is present, import also populates the app-private native feature cache: it validates the base feature names and timeline, splits frame and audio columns, rebuilds the contextual matrix, and saves the cache under the imported source identity. Later Android re-exports can then include features, probabilities, and suppression analysis without re-decoding the video. Bundles with `features: null` still import cleanly, though they cannot reconstruct missing feature data.

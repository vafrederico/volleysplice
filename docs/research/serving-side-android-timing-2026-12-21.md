# Android serving-side timing on a Pixel 10 Pro

For the new Android default, see [two overlapping windows](#two-overlapping-windows-on-the-pixel).
“Current Android” in the experiments refers to the previous production
serving model, retained as the fallback. The earlier experiments below
describe player generation before joint serving was enabled.

Player-only serving saved 2.89 seconds on a 121-second 1080p60 clip with
team switches on, and 2.78 seconds with switches off. Adding the player
verifier to the existing model changed median elapsed time by at most
0.21 seconds on that clip. The small differences for the verifier fall
within the variation between runs.

## What ran

- A physical Pixel 10 Pro ran a separate, non-debuggable, R8-minified Android
  benchmark based on the release build at `7c06b29e`, signed with a debug
  certificate. The app used CPU models and hardware video decoding.
- Two 121-second stream copies preserved the original video and audio.
  The HEVC 1920 × 1080 clip had six detected rallies. The AVC 960 × 540 clip
  had eight. Each method ran three times per clip and switch setting in
  rotated order, for 36 timed runs after six warm-ups.
- Timing covered model opening through the end of fresh Maximum coverage
  analysis, including audio, rally detection and scoring. The initial media
  probe, file transfer, UI and export were outside the timer. Saved feature
  caches were bypassed. Each run could reuse results from its own video scan.
- **Current** uses the existing grayscale features and three serving heads.
  **Current + players** adds a formation check to reviews when all three
  heads agree on direction and two pass their cutoffs. It requires player
  support of at least 0.95. **Players only** uses the formation refit with
  cutoff 0.86617544 in place of the current side model. All three preserve
  the app's separate checks for whether the rally starts with a serve.
- When switches were on, all three methods shared the same 2 Hz player
  detector with the switch model. With switches off, only the two new
  methods ran that detector and they skipped appearance descriptors.

## Fresh analysis

Every value other than the range is a median. Scoring includes the serving
and optional team-switch work after the scan. Serving decode is a subset of
that time. Process CPU accumulates work across cores and is not a power
measurement.

| Video | Switches | Serving method | Analysis, s | Range, s | Scoring, ms | Serving decode, ms | Process CPU, s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1080p60 | On | Current | 15.94 | 15.44–16.05 | 2917 | 2398 | 47.35 |
| 1080p60 | On | Current + players | 15.74 | 15.58–15.77 | 2843 | 2405 | 47.15 |
| 1080p60 | On | Players only | 13.05 | 12.98–13.15 | 93 | 0 | 43.35 |
| 1080p60 | Off | Current | 15.77 | 15.60–16.08 | 2732 | 2425 | 43.98 |
| 1080p60 | Off | Current + players | 15.81 | 15.42–15.89 | 2783 | 2366 | 46.60 |
| 1080p60 | Off | Players only | 12.99 | 12.91–13.08 | 3 | 0 | 43.87 |
| 540p30 | On | Current | 12.17 | 12.12–17.05 | 2951 | 2407 | 33.04 |
| 540p30 | On | Current + players | 12.34 | 12.04–23.62 | 3058 | 2574 | 33.12 |
| 540p30 | On | Players only | 9.98 | 9.31–15.94 | 114 | 0 | 28.47 |
| 540p30 | Off | Current | 16.62 | 12.77–17.46 | 2831 | 2489 | 34.62 |
| 540p30 | Off | Current + players | 12.52 | 12.10–16.55 | 2881 | 2484 | 32.92 |
| 540p30 | Off | Players only | 9.03 | 7.99–13.42 | 4 | 0 | 27.25 |

The 540p30 runs varied substantially before scoring. With switches off, the
hybrid's median total was 4.10 seconds below current even though its scoring
stage was 51 ms longer. The apparent total improvement for the hybrid is
unreliable. The more consistent comparison across both clips is the
reduction of roughly 2.7–2.8 seconds in post-scan scoring for players only.

## Where the time goes

The current model requests 96 extra grayscale frames for six rallies and
128 for eight. Median frame reading alone took 2.4–2.5 seconds. The new
formation calculation, including loading weights and applying the policy,
took 1.2–2.9 ms per clip across configurations. A player-only release would
need a new feedback format or deferred feature extraction to avoid computing
the original 237 columns during normal analysis.

There were 243 player samples on the 1080p60 video and 242 on the 540p30
video. On 1080p60, player detection took roughly 4.2–4.3 seconds on a worker
overlapping the rally scan. Adding that work when switches were off raised
median CPU time for the hybrid from 43.98 to 46.60 seconds, while elapsed
time rose by 0.04 seconds. Replacing the serving model brought CPU time to
43.87 seconds. With switches on, replacing it cut CPU time from 47.35 to
43.35 seconds.

The recorded hashes matched for rally boundaries, audio, serve checks,
switch evidence when enabled, and like-for-like player scores and current
features. Each method's serving decisions repeated consistently. The
formation port agreed with the Python reference on its test fixture to
within 0.000000007. Every primary run started and ended with normal thermal
status and all current-model runs reused the rally encoder's in-memory
results.

## Two slow cases in the current implementation

Each diagnostic ran once per method on the 540p30 input. These results
are excluded from the medians above.

| Scenario | Current | Players only | Extra encoder work in current |
| --- | ---: | ---: | ---: |
| Analyze the first 120 of 121 seconds, switches off | 46.18 s | 8.54 s | 33.49 s |
| Enable scoring later with switches on, scoring time only | 45.17 s | 8.79 s | 35.50 s |

The selected window ended at 120 seconds. The last detected anchor at
118.125 seconds needed samples at 120 and 120.5 seconds. The
[serving runtime](../../android/app/src/main/java/com/volleycut/nativeanalysis/NeuralServingRuntime.kt)
uses the original media duration for context. The
[embedding lookup](../../android/app/src/main/java/com/volleycut/nativeanalysis/NeuralRallyPipeline.java)
recomputed all 91 requested samples when two were missing. If retaining the
current model, reuse the 89 available samples and fetch just the missing
ones. Confirm equivalent serving outputs before changing the implementation.

The deferred test ran the scoring stage on the same detected rallies with
neither shared players nor a live rally pipeline. The current method rebuilt
97 samples. Players only still needed a video pass for the 2 Hz detector.
For each method, the resulting serving decisions and switch features matched
its own fresh run.

## Ball detector cost

On one four-second window from the 540p30 clip, the 10 Hz ball detector
took **1.107 seconds** per window on a single CPU thread. The three runs
after warm-up took 1.113, 1.105 and 1.107 seconds, with identical summed
peak confidence. Each run packed 43 predecoded 512 × 288 frames into 41
overlapping triplets, ran ONNX Runtime one triplet at a time and read the
peaks. Session setup took another 17 ms once. This excludes decoding, image
resizing, trajectory fitting and final classification. The follow-up below
includes all of those stages.

## Follow-up with no precomputed player detections

### When Android generates player features

The [project service](../../android/app/src/main/java/com/volleycut/nativeanalysis/ProjectAnalysisService.kt)
enables automatic team switches only when scoring is enabled. On compatible
full-frame 16:9 input (at least 224 × 126 after rotation), the
[analysis engine](../../android/app/src/main/java/com/volleycut/nativeanalysis/AnalysisEngine.java)
can attach a [player detector](../../android/app/src/main/java/com/volleycut/nativeanalysis/PlayerVideo.kt)
to the rally scan. It consumes the same two frames per second. A separate
worker produces player boxes and appearance features while rally analysis
continues. The switch model needs at least four detected rallies to use
those results. The shipping serving-side model does not use player boxes.

With switches off the shipping app skips player detection. The new methods
explicitly enable it, retaining box coordinates and skipping appearance
descriptors. If a live player stream is unavailable at scoring time, the
[scoring stage](../../android/app/src/main/java/com/volleycut/nativeanalysis/ScoreSpecialistInference.kt)
can decode images and generate the boxes again. The earlier 1–3 ms measured
only the final formation calculation. The original full-analysis measurements
already included detection whenever used.

### New comparison on the same two videos

The Pixel ran 24 fresh analyses with switches **off**, three per method and
clip, rotating order after two pilot runs. The separate optimized APK used
the same hardware decoding, Maximum coverage settings and cache bypass as
the first comparison. Every player path started with zero detections and
created its own detector. All model creation, image preparation, inference
and final serving decisions during analysis are included.

For the combined model a second hardware decoder sought to windows around
rally starts. Each window used 43 images spanning 4.2 seconds at 10 Hz for
41 overlapping triplets. A single CPU inference worker ran alongside decode.
The timer includes frame selection, bilinear YUV resize, BGR conversion,
detector setup, inference, peak extraction, trajectory fitting, ranking and
the combined classifier. The full path also scored the player-only model
for comparison. Full recovery can use these same scores for both policies.
The selective version ran ball detection on low-confidence player scores
only and recomputed ball ranks over that subset.

Median times are in seconds. The player column measures detector calls on
the worker. The ball column measures the extra video pass. The worker overlaps
rally analysis, so adding either column to the total would double-count work.

| Video | Serving method | Total | Range | Player worker | Ball pass | Process CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1080p60 | Current | 15.50 | 15.23–17.08 | 0.00 | 0.00 | 42.56 |
| 1080p60 | Players only | 12.61 | 12.34–13.31 | 4.13 | 0.00 | 36.50 |
| 1080p60 | Players + ball | 20.27 | 19.68–20.53 | 3.87 | 7.67 | 55.15 |
| 1080p60 | Ball on player reviews only | 12.63 | 12.32–12.89 | 4.07 | 0.00 | 39.68 |
| 540p30 | Current | 11.53 | 10.76–12.13 | 0.00 | 0.00 | 29.55 |
| 540p30 | Players only | 9.37 | 8.65–10.37 | 2.92 | 0.00 | 26.56 |
| 540p30 | Players + ball | 19.82 | 19.56–20.10 | 2.88 | 9.93 | 44.05 |
| 540p30 | Ball on player reviews only | 14.48 | 13.63–15.12 | 2.70 | 4.46 | 34.50 |

Players only reduced total time by 18.7% on each clip relative to current
in this run. It processed 243 and 242 player samples, respectively. Cropping
took another 0.31 and 0.24 seconds within the scan. The combined model cost
7.66 and 10.45 seconds more than players only. The full decoder delivered
246 and 328 ball predictions. After the ball pass, the trajectory and
combined scoring stage took a median of 16.4 and 2.7 ms respectively.

None of the six 1080p60 scores fell below the player cutoff. The selective
path did no ball work on that clip. On 540p30 it ran 123 ball predictions
across three of eight candidates. The extra pass took 4.46 seconds. All
three remained below the combined cutoff. For review and error counts,
use the [paired evaluation](serving-side-tracking-2026-12-21.md#using-players-first-and-ball-tracking-for-recovery)
on 968 labeled serves. The timing clips use automatic rally starts, the
full-development refit and the app's separate checks for a valid serve.

### Scoring without the original video scan

A separate test kept the six known rally intervals and serve evidence from
the 1080p60 clip and reran scoring with switches off. No live rally encoder,
player detections or ball peaks carried over. Each test reopened the video.
This isolates the time to generate features and classify once rally starts
are known. These individual timings are separate from fresh analysis.

| Scoring only, one run per method | Wall time | Player samples generated | Ball predictions |
| --- | ---: | ---: | ---: |
| Current | 43.80 s | 0 | 0 |
| Players only | 18.54 s | 243 | 0 |
| Players + ball | 27.16 s | 243 | 246 |
| Ball on player reviews only | 18.52 s | 243 | 0 |

The current method spent 41.07 seconds rebuilding rally encoder features.
The player-only decode and detection pass took 18.49 seconds. Combined
scoring spent 19.19 seconds on that pass and 7.88 seconds on the ball pass.
The small difference between the two runs without ball work is ordinary
timing variability. Each method reproduced its fresh decisions. All runs
started and ended with normal thermal status.

The Kotlin port matched the Python refit on archived formation and ball
evidence for all 968 cases to within 1e-5. The phone decoder resizes YUV
planes before color conversion, so the test of the classifier does not
establish identical pixels or accuracy on device.

## Full recovery with 1 s and 1.5 s windows

On December 22 the Pixel ran the same two 121-second videos again. **Full
1 s** took approximately the same time as current Android on 1080p60 and
1.56 s longer on 540p30. **Full 1.5 s** added 0.76 s and 2.70 s respectively
over current. The earlier 4 s full pass took 20.27 s and 19.82 s on the same
inputs in a separate session.

Each method ran once to warm up and three more times in rotated order per
clip. The table shows median seconds and the full measured range. All 24
measured runs used a separate optimized, non-debuggable Android build, CPU
inference, hardware decoding, Maximum coverage and team switches off. Each
run opened its models and generated its own features, including the 2 Hz
player detections for the three new methods. The timer included audio, the
rally scan, scoring and the separate check for a valid serve. The player
worker ran during the scan. The ball pass is included in the total.

| Video | Serving method | Total | Range | Player worker | Ball pass | Process CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1080p60 | Current | 15.28 | 15.12–15.66 | 0.00 | 0.00 | 43.72 |
| 1080p60 | Players only | 12.69 | 12.63–12.73 | 4.27 | 0.00 | 42.65 |
| 1080p60 | Full · 1 s | 15.17 | 14.99–15.51 | 4.06 | 2.38 | 46.78 |
| 1080p60 | Full · 1.5 s | 16.04 | 15.89–16.65 | 4.17 | 3.33 | 48.43 |
| 540p30 | Current | 11.37 | 10.27–11.75 | 0.00 | 0.00 | 29.25 |
| 540p30 | Players only | 9.94 | 8.65–10.33 | 2.72 | 0.00 | 27.14 |
| 540p30 | Full · 1 s | 12.93 | 12.37–19.21 | 2.65 | 4.06 | 33.87 |
| 540p30 | Full · 1.5 s | 14.07 | 13.91–15.40 | 2.75 | 5.45 | 35.86 |

Full recovery runs ball tracking at **every** automatic start. It keeps the
player model's automatic decisions and applies the joint model to deferrals.
The 1 s window spans the start through +1 s. The 1.5 s window adds half a
second before the start. At 10 Hz they produce 11 and 16 predictions per
start. Each needs one extra image on either end for the three-frame input.

- On 1080p60 the ball pass cost 0.40 s and 0.56 s per start for the two
  windows. Six starts produced 66 and 96 predictions. The player model
  deferred none of them.
- On 540p30 the ball pass cost 0.51 s and 0.68 s per start. Eight starts
  produced 88 and 128 predictions. Both windows left the same three player
  deferrals for review. One 1 s run took 19.21 s overall, including 5.55 s
  for the ball pass. All trials are included. Thermal status stayed normal.

The lower-resolution clip had keyframes 8.33 s apart, compared with 1.00 s
on 1080p60. Both short windows required decoding 1,397 frames on 540p30,
compared with 680 and 920 frames on 1080p60. The number of starts and the
distance to a keyframe affect cost, so scaling by duration alone is unreliable.

The phone reproduced the same rally starts, audio and serve checks across
methods. Scores and decisions repeated within each method. Replaying saved
features for 968 development cases per window reproduced all 1,936
near/far/review decisions. A floating-point difference at a rank tie moved
probabilities by up to 0.00155 for 1 s and 0.00096 for 1.5 s. This check
covers the classifier. Pixel decoding and resizing can still change inputs.

For accuracy and workload, see [the 32-video comparison including the beach
export](serving-side-beach-2026-12-22.md#combined-comparison-including-the-project-export).
Extending the window from 1 s to 1.5 s saved 12 reviews across 1,177 markers
and added one mismatch. Some labels are provisional. The two timing clips
alone are too small to measure recovery quality.

## Two overlapping windows on the Pixel

On the 121-second 1080p60 clip with automatic team switches off, the
[two-window candidate](serving-side-joint-windows-2026-12-22.md) took
**17.74 s**. This adds 2.39 s (15.5%) to current Android, saves 2.40 s
(11.9%) over the standalone four-second joint model, and adds 0.81 s to
the first window alone. With switches on, the comparison was 17.95 s versus 15.15 s.

The same device processed the two SDR stream copies used in the previous
benchmark. Both copies matched the original checksums. A separate
non-debuggable, R8-minified, release-derived package used CPU inference
and hardware video decoding. The device ran each method once to warm up,
then three times in rotating order. The 1080p60 switches-on pair was
measured in a separate run. The table shows median seconds and the full
measured range. Differences use unrounded medians.

| Video | Switches | Serving model | Total, s | Range, s | Scoring, s | Ball pass, s | Process CPU, s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1080p60 | Off | Current Android | 15.36 | 15.31–15.45 | 2.65 | — | 43.59 |
| 1080p60 | Off | Players + ball 4 s | 20.14 | 20.00–20.82 | 7.51 | 7.50 | 56.61 |
| 1080p60 | Off | First window only | 16.93 | 16.79–17.87 | 4.03 | 4.02 | 50.05 |
| 1080p60 | Off | Two windows | 17.74 | 17.62–17.93 | 4.93 | 4.90 | 52.63 |
| 540p30 | Off | Current Android | 15.60 | 11.59–19.47 | 2.82 | — | 32.34 |
| 540p30 | Off | Players + ball 4 s | 19.22 | 18.86–25.87 | 10.64 | 10.62 | 46.12 |
| 540p30 | Off | First window only | 17.18 | 15.70–18.23 | 6.61 | 6.59 | 40.46 |
| 540p30 | Off | Two windows | 16.63 | 15.22–23.88 | 7.97 | 7.93 | 40.98 |
| 1080p60 | On | Current Android | 15.15 | 15.13–15.52 | 2.68 | — | 46.72 |
| 1080p60 | On | Two windows | 17.95 | 17.81–18.23 | 5.20 | 5.07 | 51.67 |
| Dolby Vision 1080p30 | Off | Current Android | 22.67 | 22.67–25.29 | 5.46 | — | 41.40 |
| Dolby Vision 1080p30 | Off | Two windows | 24.27 | 24.01–24.58 | 6.49 | 6.47 | 50.75 |
| VP9 4K60 | Off | Current Android | 88.65 | 86.02–89.42 | 17.03 | — | 130.11 |
| VP9 4K60 | Off | Two windows | 94.85 | 93.85–94.85 | 21.68 | 21.67 | 142.24 |

The timer ran from model opening through Maximum coverage analysis,
including audio, rally detection, fresh feature generation and scoring.
The initial media probe, file transfer, UI and export were outside the timer.
All runs bypassed saved caches. Each new method generated its own player
features during the 2 Hz scan. Scoring includes the serve gate, ball pass
where applicable and team-switch scoring if enabled. Process CPU counts
work across cores. None of these columns should be added to total time.

### Cost of the second window

The first classifier looks from 0.5 s before to 1.5 s after each start.
The second uses the following 2 s starting at the anchor and shifts its
trajectory phases 0.5 s later. A **single** detector pass covers the union
from −0.5 to +2 s. It generates 26 predictions per start from 28 sampled
frames at 10 Hz. Both classifiers fit trajectories and rank features over
all starts. The second answer only applies to a first-window deferral.

| Video | Model | Decoded frames | Detector predictions | Inference, s | Ball pass/start, s | Both fits or single fit, ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1080p60 | Players + ball 4 s | 1820 | 246 | 6.95 | 1.25 | 12.2 |
| 1080p60 | First window only | 1100 | 126 | 3.71 | 0.67 | 8.0 |
| 1080p60 | Two windows | 1280 | 156 | 4.40 | 0.82 | 19.3 |
| 540p30 | Players + ball 4 s | 1667 | 328 | 9.20 | 1.33 | 12.4 |
| 540p30 | First window only | 1487 | 168 | 4.91 | 0.82 | 4.9 |
| 540p30 | Two windows | 1577 | 208 | 6.06 | 0.99 | 11.1 |
| Dolby Vision 1080p30 | Two windows | 681 | 156 | 4.48 | 1.08 | 13.5 |
| VP9 4K60 | Two windows | 1521 | 130 | 5.25 | 4.33 | 10.1 |

The table above uses switches-off runs. The detector and video decoder
overlap. The ball pass includes setup, decode, resize, packing, inference
and peak extraction. Fit time includes trajectory fitting, ranking,
classifiers and routing. On 1080p60 the second fit itself took 8.3 ms per
clip. On 540p30 it took 4.6 ms. The extra five detector predictions per
start and their frame reads account for most of the second window's cost.

The additional scoring time over a single window was **0.90 s on 1080p60**
and **1.36 s on 540p30**. Compared with four seconds, the two windows cut
the actual ball pass by 34.6% and 25.4% respectively. The lower-resolution
video has eight automatic starts and keyframes spaced 8.33 s apart. The
1080p60 clip has six starts and keyframes 1 s apart.

The 540p30 **total** varied substantially. The two-window runs lasted
23.88, 16.63 and 15.22 s while their scoring stages lasted 7.97, 8.04
and 7.32 s. All runs are included. The lower median total relative to one
window is explained by changes outside scoring. For this input, use the
stage breakdown when estimating the incremental cost. Full-game times
also depend on the frequency of starts and keyframe spacing.

### Verification and scope

The device reproduced all 968 two-window reference decisions on archived
evidence from the fixed refits. The largest difference in either joint
probability was below 0.000182. This checks the Android implementation
against the exported model, separately from the held-source accuracy study.
Live timing used fresh detections. Across comparison runs the audio, rally
boundaries and independent serve checks agreed. The first-window scores
were identical with and without the second window. The baseline and
four-second predictions matched earlier runs. Both detector passes used the hardware decoder and the phone reported normal thermal status.

One of six 1080p60 starts went to review under the first window and was
resolved by the second. On 540p30 the same four of eight remained for
review. These two clips cannot establish accuracy. For the comparison on
1,047 reviewed serves, see the [joint evaluation](serving-side-joint-windows-2026-12-22.md#independently-reviewed-directions).
The benchmark left both installed app versions unchanged.

### Format checks

The native 3840×2160 VP9/Matroska clip at 60 fps took 94.85 s versus
88.65 s (+7.0%) for 121 seconds of video. The median scoring stage was
21.68 s versus 17.03 s. The benchmark's ball pass scanned the container
timestamps separately. The app reuses the rally scan's index when available.
Both versions processed the clip faster than playback.

The 121-second Dolby Vision stream (1080p29.97, profile 8.4, HLG)
took 24.27 s versus 22.67 s (+7.0%). The hardware HEVC decoder returned
SDR for the ball samples. An earlier remux with preroll and negative
timestamps failed in the rally scan before scoring. The sample in the
table starts at the original first keyframe. These results cover that
profile and container on this phone.

The integrated app then used the packaged 470-column model on all four
inputs with the same rally boundaries, audio, serve gates and serving
verdicts as the benchmark. These single verification runs took 18.34 s
(1080p60), 17.18 s (540p30), 22.27 s (Dolby Vision) and 83.09 s (4K60).
The integrated 4K scoring stage took 12.53 s with the existing timestamp
index. Use the repeated comparisons above for performance estimates.

When scoring was requested separately after the 1080p60 scan, regenerating
the players and running both heads took 24.28 s and yielded the same raw
features and decisions. Supplying a cropped region to the scoring stage
selected the previous 237-column Maximum coverage serving model. Its
separate pass took 47.12 s. These are single functional checks with
different input regions, outside the fresh-analysis timing comparison.

## Shared player detection and team switches

After committing the Android integration, we measured the extra cost of
enabling automatic switches during a fresh analysis. Both settings use
the same 2 Hz player detector and the same 10 Hz ball triplets. Switching
also resizes player crops, computes appearance descriptors, matches them
across gaps and scores those gaps. The descriptor work overlaps the rally
scan. The switch evaluation column below counts only matching and scoring.

| 121 s input | Pairs | Off, s | On, s | Change | Paired difference, s | Pair range, s | Switch evaluation, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p60 | 4 | 17.45 | 17.71 | +1.5% | +0.14 | +0.08 to +0.70 | 95 |
| 540p30 | 3 | 17.56 | 17.73 | +1.0% | +0.17 | −0.62 to +1.60 | 106 |
| Dolby Vision 1080p30 | 2 | 22.31 | 23.00 | +3.1% | +0.69 | +0.39 to +0.98 | 178 |

Each pair used the same optimized application and media, bypassed caches,
and opened the models anew. Order alternated within each series. The
1080p60 and 540p30 series exclude one warm-up per setting. Dolby Vision
is a smaller two-pair check including both runs per setting. The paired
difference is the median of on minus off within pairs. It can differ from
the difference of the two medians. Negative values mean the measured run
with switches on finished earlier. The media and serving results, including
the 470-column feature hashes, matched between settings. These estimates
apply to shared player detection during fresh scoring. If the player path
is unavailable, the previous switch model may require its own frame reads.

### Videos with no expected changes of ends

We regenerated player detections on five full 960 × 540 research proxies
with the packaged CPU detector, host OpenCV decoding and Android's Kotlin
box decoding, appearance matching and switch scoring. Automatic rally
windows were held fixed. There was no fitting or threshold adjustment.
The 0.35 decision threshold is applied to an uncalibrated score.

| Scope | Recording index | Automatic rallies | Scored gaps | Highest score | Calls | Wrong-side reference rallies |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Held out | indoor-source-01 | 39 | 36 | 0.0555 | 0 | 0 / 38 |
| Held out | indoor-source-07 | 37 | 34 | 0.0310 | 0 | 0 / 36 |
| Held out | recording-044 | 37 | 34 | 0.2727 | 0 | 0 / 37 |
| Development | indoor-source-04 | 43 | 40 | 0.0634 | 0 | 0 / 41 |
| Development | indoor-source-06 | 42 | 39 | 0.0887 | 0 | 0 / 39 |

The three held-out recordings represent two source groups. They had zero
calls in 104 eligible gaps. The two development recordings had zero in 79.
No candidate midpoint fell inside an ignored interval. The closest score
was 0.2727 at 12:01 on recording-044. Roster checks and the source projects
support the no-switch labels, though two recordings used sampled roster
checks. These games were previously
examined and only test false alarms. Their 183 gaps are correlated within
games. The earlier [seven-game replay](side-switch-player-change-2026-12-21.md)
counted one false call and one miss on automatic windows, even though the
side at each reference rally midpoint was correct. Keep the optional
switch control while checking additional independent games.

## Original investment decision

Prioritize validating player-only serving on new full games. In the
[held-source development comparison](serving-side-tracking-2026-12-21.md)
on 968 non-beach serves, the exploratory player-only policy had 770 correct
calls, four wrong and 194 reviews, against 736 correct, nine wrong and 223
reviews for current. It also turned two previously correct calls into
errors. Keep the current model with player verification as the lower-risk
option if preserving every existing call is important. It recovered 36
correct calls without changing an existing automatic answer. Adding ball
evidence to that verifier gained two more on balance. This comparison used
the current serving model as the base. Starting from the standalone player
model instead, the full combined model resolved 92 reviews with two added
errors. Selective ball tracking resolved 74 with one added error and used
about a fifth of the ball predictions. This is a candidate for optional
recovery when fewer manual decisions justify extra processing time.

The early tests measured processing cost on two short clips on one device.
Neither those clips nor the development metrics establish accuracy on new
games. The subsequent two-window implementation ships in the Android
source tree with the previous model available for fallback.

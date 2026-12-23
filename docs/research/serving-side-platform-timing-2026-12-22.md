# Processing time for joint serving and player-based team switches

Compare the old and new versions **within a platform**. Each timed run starts without previously generated detections, covers rally analysis and scoring, and uses Maximum coverage. Switches are optional. The new serving model includes the player pass even when switches are off. See the [model package](../../models/serving-side/README.md), [independent review results](serving-side-joint-windows-2026-12-22.md) and [Pixel benchmark](serving-side-android-timing-2026-12-21.md).

## Web on a Windows desktop

Chrome 159 on a Ryzen 9 5900X ran the production bundle with the WebGPU rally encoder, hardware-preferred decoding and single-threaded ONNX Runtime Web SIMD workers for detection. Timings include fresh feature extraction, model initialization and inference. They exclude browser launch, source selection, result hashing, project saves and real network transfers. The benchmark supplies the packaged assets locally. Each trial ran in a fresh browser. Times are seconds for about 121 seconds of video. The baseline uses centered serving and the previous 34-input switch model when enabled.

| Source | Switches | Trials per build | Old total | Joint total | Change | Old scoring | Joint scoring |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p60 | Off | 3 | 18.318 | 14.304 | −21.9% | 6.895 | 3.320 |
| 1080p60 | On | 3 | 21.499 | 14.768 | −31.3% | 10.264 | 3.503 |
| 540p30 | Off | 3 | 10.175 | 11.031 | +8.4% | 3.670 | 4.237 |
| 540p30 | On | 3 | 14.177 | 11.731 | −17.3% | 7.693 | 4.511 |
| 1080p Dolby Vision | Off | 1 | 26.401 | 27.665 | +4.8% | 5.028 | 6.015 |
| 1080p Dolby Vision | On | 1 | 27.575 | 27.194 | −1.4% | 7.143 | 6.104 |

Each column reports its own median. Scoring begins at the end of rally inference, so it excludes the player work overlapped with rally extraction. Use **total** for the cost comparison. The marginal change for enabling switches with the new model was +0.464 s on 1080p60 and +0.700 s on 540p30. The single Dolby Vision pair is a format check. Small differences can reflect timing variation.

### Optimizations and checks

- The [sampling code](../../prod/src/lib/on-device/tracking-samples.ts) shares the 2 Hz encoder crops and bounds queued requests. Ball inference uses one worker below six logical processors, two at six to eleven and three at twelve or more. In exploratory 540p30 trials, one worker took 13.89 s and three took 11.16 s. A fourth gave no consistent benefit across the four HD and SD settings. All three configurations produced identical score hashes on these inputs.
- The [appearance model](../../prod/src/lib/on-device/player-switch-model.ts) batches histogram comparisons and reuses symmetric matches. Scoring 61,281 previously extracted crops across 14 games took 7.24 s before and 1.66 s after this change in Node. That comparison excludes detection, decoding and descriptor generation. All 4,120 gap features and all 515 decisions matched the Android JVM reference on common inputs, including 34 selected gaps.
- All 968 serving decisions matched the reference on shared inputs. In the browser runs, rally intervals, feature values and probability hashes stayed identical to the old build. The joint model returned six starts with zero reviews on HD, eight with four reviews on SD and four with four reviews on Dolby Vision. These short videos test execution. Review counts depend on the rally starts supplied by each platform. They do not estimate accuracy.
- A separate 121-second 4K60 VP9 run with switches on took 38.041 s and used both new models for five starts. This is a compatibility check with no paired 4K web baseline. A fractional 540p30 game window also produced identical fresh and cached results.
- Repeating a cached analysis produced identical hashes on 1080p60 with switches off and 540p30 with switches on. The repeat regenerates player samples from video when only encoder features are cached. Blocking the player graph restored both earlier outputs. Blocking the ball graph alone restored earlier serving and retained player-based switches. Balanced and Legacy also ran joint scoring on 540p30.
- To reproduce, use the same authorized source on each revision. In `prod`, run `npm run prepare-assets`, set `WEB_BENCH_INPUT`, `WEB_BENCH_BROWSER` and `WEB_BENCH_HARNESS` as described in [the runner](../../prod/scripts/benchmark-analysis.mjs), then run `node scripts/benchmark-analysis.mjs`. Set `WEB_BENCH_SIDE_SWITCH` to `0` or `1`. Use separate runs for `WEB_BENCH_CACHE=1` or `WEB_BENCH_MISSING_DETECTOR=player` or `ball`. Keep raw logs outside Git.

## Physical iPad with optimized iOS builds

The iPad Air (M3, iPadOS 27.2.1) ran signed ARM64 Release builds of the earlier and current pipelines with Swift `-O` and native `-O3`. Both used Maximum coverage and the same two full-length clips as the simulator. Each trial launched a new process and used an empty analysis cache. Timing includes source fingerprinting, decoding, detection and scoring. It excludes installation, app launch, project serialization and export.

| Full clip | Switches | Prior (s) | Joint (s) | Change | Prior reviews | Joint reviews |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1080p60 HEVC | Off | 9.921 | 9.455 | −4.7% | 0 / 6 | 0 / 6 |
| 1080p60 HEVC | On | 11.687 | 9.451 | −19.1% | 0 / 6 | 0 / 6 |
| 540p30 AVC | Off | 1.959 | 2.663 | +36.0% | 6 / 8 | 4 / 8 |
| 540p30 AVC | On | 2.206 | 2.684 | +21.7% | 6 / 8 | 4 / 8 |

Each cell reports the median of five runs. Six additional runs occurred immediately after installation. The earlier build ran SD first (3.977, 3.541 and 2.279 s), and the joint build ran HD first (8.978, 9.097 and 8.948 s). These first launches used different clips, so the table excludes them. All 46 runs stayed in the nominal thermal state. Enabling switches changed the joint median by −0.004 s on HD and +0.020 s on SD, within run-to-run variation. The model selected none of the three HD or five SD gaps. Neither clip tests detection of a true side change.

Both iPad builds produced identical rally probabilities. All 14 shared serving decisions matched the simulator for each build. The simulator also marked an HD start at 120.125 s for review. On the iPad, only the last two of 485 samples crossed the rally threshold at the end of the clip. The [decoder](../../ios/Sources/VolleyCore/NeuralRallyContract.swift) requires four samples or a peak of at least 0.90. The peak was 0.518. This difference occurs before serving inference. On SD, three reviews became automatic far-side calls and one far-side call became a review. These counts measure review workload, not accuracy.

A separate run through the iPad interface reproduced the SD benchmark's rally, serving and switch outputs. Playback worked and a manual serving edit persisted after relaunch. The exported 75.25 s H.264 video with AAC audio and a score overlay decoded fully. All eight embedded chapter times and titles matched the accompanying text file.

## iOS Release on the Macbox simulator

The paired tests used the same iOS simulator and source clips with optimizations enabled in the app and hosted tests (`-O` Swift, `-O3` native code). They start with empty analysis caches. Elapsed time includes source fingerprinting, decoding, feature generation, rally inference, serving and any requested switch scoring. It excludes simulator startup, project serialization and export. Small differences between runs do not establish a speed advantage.

The previous version ran `serving-side-centered-recall-v1` and, when enabled, `side-switch-hard-negative-mining-v1/union34-top2-x2`. Check the active IDs in each receipt. A successful run alone cannot distinguish the new models from fallback. Simulator CPU and software video decoding make these measurements unsuitable for estimating physical iPhone throughput or thermal behavior.

### Full-duration benchmark

| Full clip | Switches | Trials per build | Prior (s) | Joint (s) | Change | Prior reviews | Joint reviews |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p60 | Off | 1 | 63.786 | 63.562 | −0.4% | 1 / 7 | 1 / 7 |
| 1080p60 | On | 1 | 72.816 | 61.459 | −15.6% | 1 / 7 | 1 / 7 |
| 540p30 | Off | 3 | 7.943 | 9.042 | +13.8% | 6 / 8 | 4 / 8 |
| 540p30 | On | 3 | 8.165 | 8.905 | +9.1% | 6 / 8 | 4 / 8 |

HD uses HEVC and SD uses AVC. SD entries are medians of three fresh trials per version. The HD comparison has one trial per configuration. With switching off, HD stayed near the previous total, and the SD median increased by 1.10 s. With switching on, HD took 11.36 s less and SD took 0.74 s more. The new switch model scored four HD gaps and five SD gaps, selecting none. The slightly lower joint totals with switching on are consistent with run-to-run noise. The SD scoring medians were 2.565 s off and 2.649 s on.

The simulator had seven HD starts, including one near the end of the clip that was absent on iPad, Android and web. The eight SD starts also differed in timing across platforms. The earlier and joint builds agreed on rally anchors within each environment, so compare their speeds within that environment. Changes in the number of reviews on these clips are descriptive and do not measure correctness.

During profiling, a single worker took 62.97 s on 1080p60 versus 63.79 s for the old build. Both returned seven starts and one review. The first 540p30 baseline took 7.94 s, including 1.46 s of scoring. With one detector worker the first joint version took 11.70 s, including 5.13 s of scoring. That regression motivated parallel execution of independent ball triplets. Player detection remains sequential because it needs the preceding frame.

The three-worker version using the entire ball graph took 9.66 and 9.75 s in two SD runs with switches off, versus 7.94 and 8.04 s for the baseline. With switches on, that version took 10.16 s versus 8.17 s. To reduce intermediate arrays, [native code](../../ios/App/VideoPreprocessingBridge.mm) now builds six input planes in one pass. The [derived graph](../../ios/Models/ball-head.onnx) uses the original detector weights. Each worker can hold four triplets including the one being processed. Five non-uniform synthetic triplets gave byte-identical logits and peaks in both graphs in the Release iOS test host.

In a separate CPU test, the production C++ packing function reproduced all 7,077,888 values of the six input planes across eight synthetic triplets. The first SD run with these changes took 9.00 s. Sampling, decoding and input conversion used about 2.38 s, and only 0.03 s was spent submitting and draining the detector jobs. The 4.19 s of summed inference work overlapped with decoding and other workers. These times are part of the 2.45 s scoring stage. On HD, the final scorer took 10.69 s, including 10.63 s sampling and 0.02 s waiting. On the same inputs all eight SD and seven HD serving probabilities and decisions matched the original joint graph. Frame selection and rally counts can differ across the three platforms.

### Window boundary check

An initial test capped the same media at exactly 120 s and used one ball worker. On each source the two versions used the same rally starts. Both new models were active when requested. With switches enabled the HD run scored four gaps and SD scored six, with zero selected. The new serving probabilities were identical with switches off and on for each clip.

| 120 s window | Switches | Prior (s) | Joint (s) | Change | Joint reviews / starts |
| --- | --- | ---: | ---: | ---: | ---: |
| 1080p60 | Off | 113.05 | 65.25 | −42.3% | 1 / 7 |
| 1080p60 | On | 123.74 | 61.87 | −50.0% | 1 / 7 |
| 540p30 | Off | 13.28 | 12.27 | −7.6% | 3 / 9 |
| 540p30 | On | 12.82 | 11.83 | −7.7% | 3 / 9 |

An end-of-window cut can change the final candidate list and how much of the centered model's image context the earlier rally pass already supplied. For example, the 120 s HD run included a start at 118.875 s, requiring context beyond the cutoff. At full duration, the last HD start shifted to 120.125 s and the earlier scorer could use the source boundary. On the previous build the HD scoring stage fell from 58.26 s to 11.97 s, and the SD scoring stage fell from 6.56 s to 1.46 s in the first full trial. Reporting the trimmed window alone would overstate the benefit of changing models. The full-duration runs are the primary comparison.

### Model and resource checks

- The Release app loaded the two heads and both bundled ONNX detectors. Hosted tests exercised NV12 conversion, out-of-order samples, ball triplets separated by time gaps and the earlier scoring path on a cropped video. The cropped-video test read the synthetic fixture from the staged test source because the Release app excludes test media. The Macbox Swift suite passed 290 tests. The packaging suite passed 49 tests.
- A separate optimized Swift replay on Linux used the frozen refit, cached formation features and ball peaks. It matched all 968 primary, shifted and final serving decisions. A rounding difference below 3 × 10⁻¹⁷ in a velocity feature changed a tied rank. The largest individual head probability difference was below 0.000182. The chosen probability differed by less than 10⁻¹⁵. The frozen refit saw eligible development examples during fitting, so this replay measures implementation consistency. Use the [held-source results](serving-side-joint-windows-2026-12-22.md) for review and error estimates.
- On 61,281 common 16×32 player patches across 14 games, Swift and the Android JVM agreed on 515 gap decisions and 34 selected gaps. This isolates appearance descriptors and gap scoring. It excludes video decoding, detection and patch resizing. A separate synthetic comparison found identical player crop bytes and packed tensor inputs for 96 combinations of size, orientation, color matrix and range.
- Reproduce with [the iOS instructions](../../ios/TESTING.md#player-and-ball-scoring). Run the same hosted test harness with a 122 s limit against both builds to cover the entire clip, including fractional final seconds. Keep detailed receipts and project exports in private storage.

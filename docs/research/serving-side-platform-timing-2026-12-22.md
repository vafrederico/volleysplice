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

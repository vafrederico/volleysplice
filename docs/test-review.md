# December 2026 test review

## Good tests

These checks caught mistakes during development. Preserve the behavior if the harness changes.
The first two failures were also reproduced by running the same test against the parent and the fix.

| Check | Failure evidence |
| --- | --- |
| [Opaque AV1 with HLG or PQ](../tests/web/prod-hdr-frame-pool.test.mts) | The old HEVC-only branch returned no worker pool for AV1. Reproduced before `ed51d150`, passed at that commit. |
| [Confirmed upload with a missing resume file](../ios/scripts/tests/test_ci_release.py) | The release helper treated a confirmed upload as a rejection. The mocked response failed before `c17ac3b7` and passed at that commit. |
| [Match padding and exported colors](../tests/web/prod-score-changes.test.mts) | Local assertions caught the previous match's name in the next match's padding and default colors painted instead of the chosen palette. |
| [Fractional video end](../android/app/src/test/java/com/volleycut/nativeanalysis/ModelFeedbackExporterTest.kt) | `finalRallyAtFractionalVideoEndSurvivesImportAndReopen` exposed an import exception at a sub-millisecond boundary. |
| [Player identity](../analysis/tests/test_contact_identity.py) | Two local failures exposed incorrect player assignments when similar teammates crossed or changed ends. |

Other failures worth retaining coverage for include archived side-switch identity, verdict corrections, score recovery with a replaced source, sparse AVC timestamps, browser policy parity and Swift portable review preferences. Some failures were in the fixtures or harness. For instance, the first-run tour took over the editor in PRs 59 and 60. A failure alone does not establish a product bug.

## Decisions

Four small-model reviews covered web, production and script tests, native suites, and Python analysis. Keep is the default for the remaining cases. A quiet month alone is weak evidence for deletion.

| Decision | Scope and reason |
| --- | --- |
| Delete | Five source scans in `prod-shared-specialist-inference` matched spellings, retired controls, design variants and tutorial copy. The real [specialist coordinator](../prod/scripts/test-score-specialists.mjs) counts decode calls. UI tests exercise recovery, progress and the tutorial. |
| Delete | The mobile list test pinned CSS text and could pass with an unusable viewport. Actual mobile scrolling remains a manual layout check. |
| Trim | Replace timeline implementation matching with real pointer events on [rally and serve buttons](../prod/scripts/test-review-navigation-ui.mjs). [Score flag taps and drags](../prod/scripts/test-rally-workspace-ui.mjs) run in the same gate. |
| Trim | Run the project setup script directly without a second Node process or a success-message assertion. |
| Trim | Leave three repeated large-list cases in [split limit tests](../tests/web/explicit-split-limits.test.mts). The production UI still exercises acceptance and rejection at the limit, oversized IDs, ignored-ID collisions, undo, persistence and backup round trips. |
| Trim | Share the two identity audit suites' test bodies. Both auditor implementations still execute each contract and the v2 source-difference check still runs. |
| Keep | The Android OpenCV startup smoke test relies on application initialization. Other JNI tests call the loader themselves and could mask a broken startup path. |
| Keep | Preserve all six Gradle probe builds. They exercise the repository's rejection of stale, skipped or missing work and acceptance of cached compilation with fresh tests. |
| Keep | Keep the frozen research checks intact. The published source differs from historic pins. Updating the pins merely to obtain a green run would invalidate their evidence. |

## Measurements

Three alternating local runs per version used the same workspace, installed dependencies and pinned Node version on Ubuntu for web, and the checked-in Gradle wrapper on Windows for Android. The baseline was `c2eb0605`. The comparison uses median seconds. During paired timing, Node ran the setup script as a direct test file. The final root suite imports it in the same test process to leave the root package manifest unchanged. Linux and Windows shared a host, so timing includes ordinary resource contention.

| Scope | Before | After |
| --- | ---: | ---: |
| Web tests including production scripts | 89.1 | 32.6 |
| Web through static build verification | 91.1 | 34.7 |
| Gradle gate self-tests | 35.9 | 13.0 |
| Android including bootstrap and JVM tests | 56.5 | 32.5 |
| Local estimate for both parallel jobs | 91.1 | 34.7 |
| Python analysis discovery | 140.3 | 139.7 |
| Root test command, sum of component medians | 143.6 | 142.7 |
| Web, Android and analysis test time, sum of medians | 285.6 | 204.5 |

The parallel estimate takes the longer job in each pair. It excludes checkout, tool installation, cache download, runner queues and the separate secret scan. Aggregate test time excludes static build and model preparation. Do not add the root time again. Python discovery used ten configured baseline runs and three follow-ups. The root command runs only the root web tests and analysis. The long production scripts and Android probes run in the app regression workflow.

Ten local baseline passes covered root web, browser contracts, production scripts, Python, Android JVM, portable Swift and release helper suites. Two optional web fixtures skipped. All 459 JVM tests and 311 Swift tests passed on each run. Device-only, hosted Xcode, live-browser and private-media qualification runs are outside these timings. The unchanged Swift suite is outside the comparison.

The timestamp check failed nine times in ten during initial discovery and ten times in ten after configuring the ledger. Ten targeted reruns and all three configured follow-ups passed after controlling the observed ctime. An outdated manifest stopped the encoder corruption test before the intended assertion. Its updated fixture now checks the exact rejection and uses same-length bytes. All 19 remaining analysis errors also occurred on the baseline and concern pinned research sources. No failure was retried by the test runner or marked as a skip.

## How to interpret failures

The 30-day window ended on December 25, 2026 (Pacific time). Forgejo Actions was disabled. None of the 22 recently updated PRs or their 72 distinct commits had recorded checks. The public mirror had 28 manual workflow runs and no PR runs. The hosted PR failure rate and wall time are unknown. Of the manual runs, 13 succeeded, 13 failed and two were cancelled. One simulator revision both passed and failed, which alone does not establish a flake. Manual release and simulator runs are a different population.

The local review used retained command results from 437 project threads. Repeated log excerpts, missing tools, cancellations, fixture changes, deployment failures and compile errors were distinguished from failing behavior assertions. Raw transcripts and private inputs stay outside the repository.

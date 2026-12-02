# VolleyCut Android Play Store release audit

**Date:** 2026-08-19 · **Package:** `com.volleycut.nativeanalysis` · **Audited version:** `0.10.3` (`versionCode` 17)

## Verdict

All source-level blockers from the first audit are fixed. Shipping still requires signing the final AAB, completing the Play Console foreground-service declaration and demo video, and repeating device validation on the release build.

## Resolved findings

- **Android compatibility & lint:** `minSdk` is `34` (Android 14), covering Java 34 stream APIs and Java 33 byte-array conversions; Android 15 batched `MediaCodec.queueInputBuffers()` stays API-gated; `MediaExtractor` flags now map properly to `MediaCodec` flags. Post-fix checks all passed: `testDebugUnitTest`, `lintDebug` (0 errors), `lintRelease` (0 errors), `assembleDebug`, `assembleRelease` (unsigned APK), and `bundleRelease` (unsigned AAB). Remaining lint items are non-blocking warnings (localization/`UseKtx`, dependency versions, ARM64-only ChromeOS, monochrome adaptive icon).
- **Foreground-service timeouts:** `ProjectAnalysisService` and `ExportService` override `onTimeout(int, int)` to cancel active/queued work, mark jobs as errors/failed, delete partial exports, release wake locks, and call `stopSelf()` per [Android's timeout guidance](https://developer.android.com/develop/background-work/services/fgs/timeout). `ProcessingTimeoutTracker` keeps a bounded local history, triggers an editor dialog via a package-scoped broadcast, and posts a notification.
- **Privacy, backup, & attribution:** Footer links to `https://www.volleysplice.com/privacy.html` and shows an **Open source** dialog with Apache 2.0 attributions; `android:allowBackup="false"` and `data_extraction_rules.xml` exclude app data from cloud backup and device transfer; privacy/terms pages cover both Android and web (`volleycut@vafrederico.com`).
- **Benchmark isolation:** `MainActivity` is debug-manifest only and benchmark buttons are gated behind `BuildConfig.DEBUG`, leaving only the editor launcher in release builds.
- **Media3 `1.10.1` retained:** [Media3 1.11.0 release notes](https://developer.android.com/jetpack/androidx/releases/media3) target HLS/DASH, sessions, Cast, and Ktor (none used here) with no security/CVE fixes, so `1.10.1` stays put to avoid unnecessary playback/export churn.

## Remaining submission work

1. **Sign the final AAB:** Have the key owner run `android/sign-aab.ps1` (or `sign-release.sh`) locally before uploading to Play App Signing—never commit keys or passwords.
2. **Play Console `mediaProcessing` declaration & demo video:** Provide the required use-case statement, deferral/interruption impact statement, and a public or unlisted demonstration video for Android 14+ foreground services ([Google Play FGS requirements](https://support.google.com/googleplay/android-developer/answer/13392821)), using the prepared answers in `play-console-answers.md` and a short rights-cleared, non-personal clip.
3. **Repeat device validation:** On Android 14–17, test clean install, choose/relink, analysis, interruption, editing, export, cancel, project deletion, privacy link, and open-source dialog. Separately test the shortened FGS timeout path on Android 15–17 (Android 14 does not provide `onTimeout`). Also verify the supported ARM64 device catalog and the final signed artifact.
   - *Pixel 10 Pro check (2026-08-19, `0.10.3-debug`, Android 17/API 37):* Editor, footer links, open-source dialog, debug benchmark activity, and short-clip inference all passed; a longer HEVC clip hit the shortened `mediaProcessing` timeout cleanly with no native crash, marking the project `ERROR`, showing the timeout dialog, and posting the notification (timeout override removed afterward).
4. **Refresh store assets if UI changed:** Recheck the 8 featured Play screenshots and their 8 source captures; keep APKs out of Git and the website.

## Known trade-offs & positive security posture

- **Trade-offs:** `arm64-v8a` only (no x86_64 ChromeOS/emulators), English-only UI, no monochrome adaptive icon layer yet, R8 minification enabled.
- **Positive checks:** Zero `INTERNET`, broad storage, camera, mic, location, contacts, ads, SMS, Call Log, or all-files permissions; system document picker with persisted read grants; no ads, analytics, accounts, WebView, or remote calls; non-exported foreground services and dynamic receivers with immutable `PendingIntent`s; failed/cancelled exports delete incomplete files; `targetSdk 37` exceeds [Play's API 36 requirement](https://developer.android.com/google/play/requirements/target-sdk).

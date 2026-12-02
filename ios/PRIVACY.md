# iOS privacy manifest and Release resource checks

`App/PrivacyInfo.xcprivacy` declares no tracking, no tracking domains, and no collected data types. VolleySplice processes videos locally with no analytics or upload client (Files/Photos exports are user-initiated local actions; revisit these declarations if remote collection is ever added).

## Declared required-reason APIs

Per Apple's [required-reason API policy](https://developer.apple.com/documentation/bundleresources/describing-use-of-required-reason-api) and [approved reasons](https://developer.apple.com/documentation/bundleresources/app-privacy-configuration/nsprivacyaccessedapitypes/nsprivacyaccessedapitypereasons) (required even for local-only apps):

| Category | Reason | Usage |
| --- | --- | --- |
| User Defaults | `CA92.1` | App preferences and tutorial progress via `@AppStorage` and `UserDefaults.standard` |
| System boot time | `35F9.1` | `AnalysisProgress` and `ProcessingQueue` use `systemUptime` for elapsed time, rate, and throttling (never device fingerprinting) |
| File timestamps | `C617.1` | Project/checkpoint freshness, persistence checks, and storage cleanup inside the app container |
| File timestamps | `3B52.1` | User-selected source recording metadata for source matching and relinking |

## Release packaging and audit

- `generate-project.py` bundles `.xcprivacy` files in Copy Bundle Resources, and `prepare-source.py` preserves them.
- Release builds exclude `golden.json`, `base.bin`, test fixtures/bundles, and Debug diagnostic entry points via `EXCLUDED_SOURCE_FILE_NAMES`, while keeping the five production model JSONs and branding (staged under `Fixtures/`) and leaving test inputs available for `swift test`.
- Before saving/uploading a Release, `scripts/audit-release.py` inspects both the `.xcarchive` app and exported `.ipa`, enforcing the manifest and production models, rejecting test fixtures/unexpected JSON or media, flagging any tracking/collection declarations, and writing `privacy-resource-audit.json` beside `VolleySplice.xcarchive.zip`.
- **Important limits:** `privacy-resource-audit.json` is a bundle/declaration check—not Xcode's privacy report—and does not scan compiled symbols in statically linked libraries like OpenCV. To generate Apple's official report ([Apple docs](https://developer.apple.com/documentation/bundleresources/describing-data-use-in-privacy-manifests)), open `VolleySplice.xcarchive.zip` in Xcode Organizer on a Mac, Control-click the archive, choose **Generate Privacy Report**, and compare it against this manifest and App Store Connect's privacy answers (must be done on a Mac after a credentialed GitHub Release build).

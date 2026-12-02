# iOS export-compliance review

`App/Info.plist` sets `ITSAppUsesNonExemptEncryption = false`, declaring in App Store Connect that VolleySplice uses no non-exempt encryption (allowed when an app and its linked libraries use no encryption or only exempt encryption; see [Apple's key docs](https://developer.apple.com/documentation/bundleresources/information-property-list/itsappusesnonexemptencryption) and [export-compliance overview](https://developer.apple.com/help/app-store-connect/manage-app-information/overview-of-export-compliance)).

## Source and binary review

- **Source:** CryptoKit is called only in `AnalysisPipeline`, `ScoreAnalysis`, `SourceVideoAccess`, `ProjectArchive`, `ServingSideInference`, `SideSwitchInference`, and `SuppressionPolicyEngine` for SHA-256 hashing (model integrity, source matching, cache keys, local IDs). There is no app-level encryption, key agreement, custom TLS, or network upload client (Photos/Files downloads and device backups are handled by Apple/providers).
- **Inspected build (`VolleySplice-1.0.0-1.zip`):** Local inspection matched the GitHub Actions upload hash and `release.json`:

| Field | Value |
| --- | --- |
| App | `com.volleysplice.VolleySplice`, `1.0.0` (build `1`) |
| Commit | `92c5fae3546173fd468498761736a79a3344b903` |
| Xcode | `26.3` (build `17C529`) |
| Artifact ZIP SHA-256 | `120ffef4f044ef71f92962f86181cafdc52694c2db96b3a4c76e0bca03f312e0` |
| IPA SHA-256 | `7694fcbb21a400ccc3975e5beae2bb3d5fd78ffe72b0532a7a9120fbc577bfec` |
| Executable SHA-256 | `175b1969aa61f42a4c2b081cc2762932b12585d460a93b2fda9e559a613ec65a` |

- Inspecting the arm64 Mach-O load commands and 1,854 symbols found only CryptoKit `HashFunction` (`init`/`update`/`finalize`), `SHA256`, and `SHA256Digest`—no encryption primitives or third-party crypto libraries. (Note: symbol inspection is not exhaustive disassembly of stripped/static code; reassess whenever dependencies or crypto usage change.)
- Build `1` predates `ITSAppUsesNonExemptEncryption` and `PrivacyInfo.xcprivacy`; upload a fresh build number (e.g. `1.0.0` build `2`) rather than reusing build `1`.

## Release audit and Store URLs

- The Release audit checks `ITSAppUsesNonExemptEncryption = false` in both archive and IPA and saves app identity, version/build, executable hashes, and IPA hash to `privacy-resource-audit.json` alongside `release.json`. (It verifies the plist flag, not binary crypto behavior.)
- **App Store URLs:**
  - Privacy Policy: `https://www.volleysplice.com/privacy.html`
  - Support: `https://www.volleysplice.com/support.html` (standalone page; deploy the static site before submitting and keep the App Store Connect support inbox monitored)
  - Terms: `https://www.volleysplice.com/terms.html`

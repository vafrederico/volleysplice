# iOS releases from Windows with GitHub Actions

The **iOS release** workflow builds on GitHub's `xcode-27` runner with Xcode `27.2` (iOS 27 SDK for iPhone Duo support, keeping the `17.0` deployment target), runs portable Swift tests, archives Release, and exports an App Store Connect-signed IPA—no local Mac required. Local Mac simulator builds can stay on Xcode `26.3`.

Uses checksum-pinned OpenCV `4.12.0` and Microsoft's prebuilt ONNX Runtime `1.24.2` staged as a local Swift package. To reproduce the local ONNX Runtime setup on a Mac:

```sh
python3 scripts/prepare-onnxruntime.py
python3 scripts/generate-project.py --local-onnxruntime
```

For offline staging, pass `--archives <dir>` containing `pod-archive-onnxruntime-c-1.24.2.zip` and `pod-archive-onnxruntime-objc-1.24.2.zip` (both SHA-256 verified).

## One-time Apple setup

1. Enroll in the paid [Apple Developer Program](https://developer.apple.com/programs/) and accept all agreements (free teams cannot distribute to TestFlight/App Store).
2. Register explicit App ID **`com.volleysplice.VolleySplice`** in [Certificates, Identifiers & Profiles](https://developer.apple.com/account/resources/) (matches the app's background-task config) and note your 10-character **Team ID**.
3. Create an **Apple Distribution** certificate (see Windows OpenSSL steps below).
4. Create an **App Store Connect** distribution provisioning profile (not Development, Ad Hoc, or Enterprise) for that App ID and certificate, and download the `.mobileprovision` file ([Apple profile guide](https://developer.apple.com/help/account/provisioning-profiles/create-an-app-store-provisioning-profile)).
5. Create the iOS app record in [App Store Connect](https://appstoreconnect.apple.com/) with that Bundle ID, app name, primary language, and SKU ([upload guide](https://developer.apple.com/help/app-store-connect/manage-builds/upload-builds)).

## Create a distribution `.p12` on Windows

Run in a private local folder outside Git and cloud sync using Git for Windows' `mingw64` OpenSSL 3 (`C:\Program Files\Git\mingw64\bin\openssl.exe`; keep passwords in a password manager, never in commands or chat):

```powershell
$openssl = 'C:\Program Files\Git\mingw64\bin\openssl.exe'
& $openssl genrsa -aes256 -out apple-distribution.key.pem 2048
& $openssl req -new -sha256 -key apple-distribution.key.pem `
  -out apple-distribution.csr -subj '/emailAddress=you@example.com/CN=Your Name/C=US'
```

Upload `apple-distribution.csr` in Apple's portal, download `distribution.cer`, then build the macOS-Keychain-compatible `.p12` (`-legacy` requires the matching `mingw64` OpenSSL and `ossl-modules` path—not Git's `usr\bin\openssl`):

```powershell
& $openssl x509 -inform DER -in distribution.cer -out distribution.pem
& $openssl pkcs12 -export -legacy `
  -provider-path 'C:\Program Files\Git\mingw64\lib\ossl-modules' `
  -inkey apple-distribution.key.pem `
  -in distribution.pem -out distribution.p12 -name 'VolleySplice Distribution'
```

Back up the encrypted private key and `.p12` safely (a `.cer` alone cannot sign, and don't revoke existing certs blindly). The export password is your `IOS_DISTRIBUTION_P12_PASSWORD`.

## GitHub `ios-release` environment

Create **`ios-release`** under **Settings > Environments**, restricted to trusted release branches/tags (requires GitHub-hosted macOS runner minutes):

| Type | Name | Value |
| --- | --- | --- |
| Variable | `IOS_TEAM_ID` | 10-character Apple Developer Team ID |
| Secret | `IOS_DISTRIBUTION_P12_BASE64` | Base64 of `distribution.p12` (cert + private key) |
| Secret | `IOS_DISTRIBUTION_P12_PASSWORD` | P12 export password |
| Secret | `IOS_APP_STORE_PROFILE_BASE64` | Base64 of `.mobileprovision` |
| Secret *(upload only)* | `ASC_KEY_ID` | App Store Connect team API Key ID (**Developer** role) |
| Secret *(upload only)* | `ASC_ISSUER_ID` | App Store Connect Issuer ID (not Team ID) |
| Secret *(upload only)* | `ASC_PRIVATE_KEY_P8` | Full `.p8` text incl. BEGIN/END lines (**not** base64; [API key docs](https://developer.apple.com/help/app-store-connect/get-started/app-store-connect-api)) |

Set them from PowerShell via `gh` without printing secrets (unpiped commands prompt privately):

```powershell
$repo = 'OWNER/REPO'
gh variable set IOS_TEAM_ID --env ios-release --repo $repo --body 'YOURTEAMID'
[Convert]::ToBase64String([IO.File]::ReadAllBytes('C:\private\distribution.p12')) |
  gh secret set IOS_DISTRIBUTION_P12_BASE64 --env ios-release --repo $repo
gh secret set IOS_DISTRIBUTION_P12_PASSWORD --env ios-release --repo $repo
[Convert]::ToBase64String([IO.File]::ReadAllBytes('C:\private\VolleySplice.mobileprovision')) |
  gh secret set IOS_APP_STORE_PROFILE_BASE64 --env ios-release --repo $repo

# Optional App Store Connect upload:
gh secret set ASC_KEY_ID --env ios-release --repo $repo
gh secret set ASC_ISSUER_ID --env ios-release --repo $repo
Get-Content -Raw 'C:\private\AuthKey_YOURKEYID.p8' |
  gh secret set ASC_PRIVATE_KEY_P8 --env ios-release --repo $repo
```

No Apple ID password, 2FA code, or personal GitHub token is used; the runner creates a temporary keychain and cleans it up in `always()` ([GitHub signing guide](https://docs.github.com/en/actions/how-tos/deploy/deploy-to-third-party-platforms/sign-xcode-applications)).

## Running a release

1. Open **Actions > iOS release > Run workflow** on a trusted ref.
2. Enter a 3-part version (e.g. `1.0.0`) and a strictly higher build number (`1–9999`) for every upload (overrides Xcode for that run without editing source).
3. Leave **Upload to App Store Connect** unchecked for an artifact-only build, or check it to upload.
4. Download `VolleySplice-VERSION-BUILD` (retained 14 days; saved before upload so it stays available even if Apple rejects): `VolleySplice.ipa`, `dSYMs.zip`, `VolleySplice.xcarchive.zip`, `privacy-resource-audit.json`, and `release.json` (commit, version, Xcode version, IPA SHA-256). Keep `dSYMs.zip` securely for shipped builds.
5. In App Store Connect, complete export-compliance prompts and TestFlight/App Review submission separately (App Store IPAs install via TestFlight, not direct sideloading).

Note on `ITMS-90208`: a build phase raises the embedded ONNX Runtime framework's `MinimumOSVersion` plist field to match its actual Mach-O requirement (never lowering binary requirements), re-signs it, and audits every embedded framework's plist against all Mach-O slices before upload.

## Maintenance and checks

- Renew expiring certs/profiles and update secrets together (workflow rejects expired, wrong-team, wrong-app, or non-store profiles and checks cert match).
- `xcode-27` and `DEVELOPER_DIR` (`/Applications/Xcode_27.2.app/Contents/Developer`) are pinned—update both when Apple raises SDK minimums or GitHub rotates runners.
- Local script tests: `python -m unittest discover -s ios/scripts/tests -p 'test_*.py'`.
- Related docs: [Privacy & Release resource checks](PRIVACY.md), [Export compliance](EXPORT-COMPLIANCE.md).

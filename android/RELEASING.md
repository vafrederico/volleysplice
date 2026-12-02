# Android releases with GitHub Actions

The **Android release** workflow builds VolleySplice on Ubuntu, runs JVM tests and debug/release lint, builds the debug APK and release AAB, signs the AAB with a dedicated Play upload key, and saves the AAB, R8 `mapping.txt`, `release.json`, and native debug symbols as 30-day artifacts. It can optionally publish to Play internal testing and, after manual approval, promote that exact build to production (100% by default).

The workflow reads `versionCode` and `versionName` directly from `app/build.gradle.kts`—bump and commit both before running a release (the workflow never edits version numbers).

## Signing key setup

Never upload the permanent `volleycut-release.jks` direct-install key to GitHub (losing it permanently breaks direct APK updates). Instead, create a separate resettable RSA Play **upload key**, register its certificate in Play Console (**Test and release > Setup > App signing**), and store only that upload key in the `android-release` GitHub environment. Google Play App Signing keeps the actual app-signing key.

Generate the upload key locally in a private folder outside Git and cloud sync (`keytool` prompts interactively for passwords—never put passwords in CLI flags, files, or chat):

```powershell
& 'C:\Program Files\Android\Android Studio\jbr\bin\keytool.exe' -genkeypair `
  -keystore C:\private\volleysplice-play-upload.jks `
  -alias volleysplice-play-upload -keyalg RSA -keysize 4096 -validity 10000

& 'C:\Program Files\Android\Android Studio\jbr\bin\keytool.exe' -exportcert -rfc `
  -keystore C:\private\volleysplice-play-upload.jks `
  -alias volleysplice-play-upload `
  -file C:\private\volleysplice-play-upload-cert.pem
```

If Play currently uses the permanent key as its upload key, use Play Console's upload-key reset flow to switch (the app-signing and upload certificates should differ afterward). Keep an encrypted backup of the upload keystore outside GitHub.

## Google Play API & Workload Identity

1. Enable **Google Play Android Developer API** (`androidpublisher.googleapis.com`) in a Google Cloud project.
2. Create two service accounts and invite both under Play Console **Users and permissions**, scoped strictly to `com.volleycut.nativeanalysis`:
   - **Internal publisher:** *View app information* + *Release apps to testing tracks*
   - **Production publisher:** *View app information* + *Release to production, exclude devices, and use Play App Signing*
3. Configure a Google Cloud Workload Identity Pool/provider trusting `https://token.actions.githubusercontent.com/`, restricted to this repository (prefer numeric owner/repo claims), binding `roles/iam.workloadIdentityUser` so `android-release` can impersonate only the internal publisher and `android-production` only the production publisher. No service-account JSON keys needed.

## GitHub environments

**`android-release`** (limit to trusted branches/tags):

| Type | Name | Value |
| --- | --- | --- |
| Secret | `ANDROID_UPLOAD_KEYSTORE_BASE64` | Base64-encoded Play upload JKS |
| Secret | `ANDROID_UPLOAD_STORE_PASSWORD` | Upload keystore password |
| Secret | `ANDROID_UPLOAD_KEY_PASSWORD` | Upload key password |
| Variable | `ANDROID_UPLOAD_KEY_ALIAS` | e.g. `volleysplice-play-upload` |
| Variable | `ANDROID_UPLOAD_CERT_SHA256` | SHA-256 of the registered Play upload cert |
| Variable | `GCP_WORKLOAD_IDENTITY_PROVIDER` | Full Workload Identity provider resource name |
| Variable | `GCP_PLAY_PUBLISHER_SERVICE_ACCOUNT` | Internal publisher service-account email |

**`android-production`** (trusted refs, require reviewer, block self-review):

| Type | Name | Value |
| --- | --- | --- |
| Variable | `GCP_WORKLOAD_IDENTITY_PROVIDER` | Full Workload Identity provider resource name |
| Variable | `GCP_PLAY_PUBLISHER_SERVICE_ACCOUNT` | Production publisher service-account email |

Populate signing secrets with `gh` (unpiped `gh secret set` prompts privately):

```powershell
$repo = 'OWNER/REPO'
[Convert]::ToBase64String(
  [IO.File]::ReadAllBytes('C:\private\volleysplice-play-upload.jks')
) | gh secret set ANDROID_UPLOAD_KEYSTORE_BASE64 --env android-release --repo $repo

gh secret set ANDROID_UPLOAD_STORE_PASSWORD --env android-release --repo $repo
gh secret set ANDROID_UPLOAD_KEY_PASSWORD --env android-release --repo $repo
gh variable set ANDROID_UPLOAD_KEY_ALIAS --env android-release --repo $repo `
  --body 'volleysplice-play-upload'
gh variable set ANDROID_UPLOAD_CERT_SHA256 --env android-release --repo $repo `
  --body 'REGISTERED_UPLOAD_CERTIFICATE_SHA256'
```

## Running a release

1. Bump and commit `versionCode` (must increase for every Play upload) and `versionName` in `app/build.gradle.kts`.
2. Open **Actions > Android release > Run workflow** on a trusted ref and pick a target:
   - **`artifact-only`:** builds, signs, verifies, and archives the AAB without calling Play.
   - **`internal`:** publishes to Play internal testing (uploading R8 `mapping.txt` and native symbols alongside).
   - **`production`:** publishes to internal testing, then pauses at `android-production` so you can test the Play-installed build before approving rollout.
3. Rollout fraction defaults to `1` (100%, sent as `completed` with no `userFraction`). Enter `(0, 1)` (e.g. `0.10` for 10%) for a staged rollout, then adjust or complete it later in Play Console.

Note: Play review, Managed Publishing, or new permission/foreground-service declarations can still hold availability in Play Console. The workflow retains its GitHub artifact for **30 days**—containing the signed AAB, `release.json`, `mapping.txt`, and native debug symbols when generated—and always deletes the temporary keystore even if a step fails.

## Promoting an existing internal build

Run **Actions > Android promote to production > Run workflow** with the existing `versionCode` (e.g. `29`) and rollout fraction (`1` or e.g. `0.10`), then approve `android-production`. This verifies the version is active in internal testing, copies its release name/notes, and promotes it without rebuilding, signing, uploading, or bumping versions. To change the fraction after a failed run, start a fresh workflow run rather than clicking **Re-run job** (which reuses the original inputs and commit).

## Local credential-free checks

```powershell
python -m unittest discover -s android/scripts/tests -p 'test_*.py'
python android/scripts/ci-release.py metadata `
  --gradle-file android/app/build.gradle.kts
```

On the first credentialed setup, start with an `artifact-only` run, then `internal`, before enabling `production`.

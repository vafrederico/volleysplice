# VolleySplice Play Store submission pack

## Graphics & screenshots (refreshed 2026-09-08)

- `app-icon-512.png` — 512×512 PNG launcher icon (symbol only, no wordmark)
- `feature-graphic-1024x500.png` — 1024×500 RGB PNG using **VolleySplice** and **Bump. Set. Splice.** (rebrand artwork and prompts live in [`../../docs/brand.md`](../../docs/brand.md))
- `screenshots/phone-upload-featured/` — 8 ordered 1080×2160 RGB PNGs with Play Store headers mirroring the in-app tutorial
- `screenshots/phone-release-sources-v2/` — 8 raw 1080×2160 captures at 400 dpi
- `screenshots/tablet-release-sources-v1/` — 8 ordered 2560×1600 landscape PNGs at 240 dpi showing the three-column tablet workspace
- `screenshots/phone-upload-final/` — old VolleyCut brand captures (**do not upload**)

Phone and tablet screenshots come from VolleySplice `0.10.12` running the minified, non-debuggable `screenshot` build (`com.volleycut.nativeanalysis.screenshot`, debug-signed only because Android refuses unsigned APKs—the unsigned release APK stays untouched) on the Pixel 10 Pro Android 17 emulator.

## Submission text & legal pages

- `store-listing.md` — title, descriptions, category, contact fields, release notes, and alt text
- `play-console-answers.md` — Data safety, content, audience, app access, and foreground-service answers
- `release-audit.md` — release-readiness findings and checklist
- Legal pages (`../../prod/public/privacy.html`, `../../prod/public/terms.html`) deploy to `https://www.volleysplice.com/privacy.html` and `https://www.volleysplice.com/terms.html` (shared by Android and web; Android links to Privacy and Open source in-app).

## Original pre-rebrand feature graphic prompt

Generated from `logo.png` into `feature-graphic-source.png`, then resized to 1024×500 RGB:

> Create a polished wide Google Play feature graphic for VolleyCut, an offline Android app that automatically finds volleyball rallies in a user-selected recording and helps trim them into a highlight video. Preserve the recognizable volleyball, video timeline, scissors motif, navy and electric-blue palette, and exact VolleyCut spelling. Use a clean deep-navy-to-blue abstract court-line background with subtle motion trails and a video-editing timeline. Keep the design crisp, modern, restrained, and uncluttered. No device mockup, rating badge, pricing, Google Play mark, claim, extra copy, or watermark.

## Featured phone screenshot provenance & regeneration

`scripts/compose_featured_screenshots.py` strips Android system bars from `screenshots/phone-release-sources-v2/` and composites the unmodified UI captures onto a generated backdrop with the logo and these 8 headline/copy pairs:

1. `Bump. Set. Splice.` / `Choose your game video. Find the rallies. Keep the moments that matter.`
2. `Fine-tune only when you need to` / `Automatic cleanup, clip padding, short breaks, and review sensitivity live in Settings.`
3. `Save the finished video` / `Save the final video when the review looks right—or create YouTube chapters.`
4. `Check the score markers` / `Correct which side serves, add missed serves, and record team side switches.`
5. `Start with what needs attention` / `Review automatic cleanup, clips, and serves; ignored footage stays out of the queues.`
6. `Review the suggested clips` / `Each timeline block is a clip planned for the final video—select one to check it.`
7. `Fix one clip` / `Keep or remove a rally, then adjust padding, rally length, or split at the playhead.`
8. `Add anything VolleySplice missed` / `Mark a missed rally, or leave out camera gaps, breaks, and other unusable footage.`

Backdrop prompt:

> Create a polished, restrained portrait background for VolleyCut using a deep-navy indoor volleyball court, subtle electric-blue court lines, faint net geometry, and a small coral-orange accent glow. Preserve generous clean negative space for store copy and a darker lower region for a real app screenshot. Background only: no phone mockup, app interface, logo, text, icons, badges, people, or watermark.

The review captures show real app output from a full 1,105.833 s match transcoded to an emulator-compatible 371,854,171-byte MPEG-4 copy (private source kept outside Git; build IDs and image hashes live in `screenshots/capture-manifest.json`), with the screenshot build hiding only the decoded video layer behind black while preserving real UI state:

- **Initial capture run:** Ran fresh on-device analysis on the full transcoded match (33,175 frames, 4,424 rows, 61 rallies, 50 serves, `11–13` score at `9:25.9`).
- **September 2026 refresh:** Imported the saved model-feedback JSON from that analysis and reconnected the matching 371,854,171-byte MPEG-4 source on the emulator—capturing the phone score view at `1:51.1` (`1–2`), the main tablet workspace at `9:26.8` (`11–13`), and the Setup screen before choosing another source.

Regenerate with Python + Pillow:

```powershell
python android/play-store/scripts/compose_featured_screenshots.py
```

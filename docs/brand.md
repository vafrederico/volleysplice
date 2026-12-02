# VolleySplice brand

The product name is **VolleySplice** (formerly VolleyCut). Use lowercase `volleysplice` for the wordmark and new download filenames. The tagline is **Bump. Set. Splice.**

## Where to use the tagline

Use **Bump. Set. Splice.** in the web and Android first-run/new-project intro, website meta description, README, Google Play full description, and Play feature graphic. Leave it out of editing controls, progress bars, notifications, errors, and legal pages.

## Brand assets

- `logo.png` — horizontal master (2159 × 728, solid white background)
- `public/volleysplice-logo.png` — internal lab wordmark (920 × 310)
- `prod/public/runtime/volleysplice-logo.png` — web wordmark (920 × 310)
- `android/app/src/main/res/drawable-xxxhdpi/volleysplice_logo.png` — Android wordmark and white splash artwork (920 × 310)
- `prod/public/runtime/volleysplice-icon-transparent.png` and Android `volleysplice_icon.png` — volleyball/video/scissors symbol without text (existing favicons and launcher icons keep this same symbol)
- `android/play-store/feature-graphic-source.png` — generated feature graphic master
- `android/play-store/feature-graphic-1024x500.png` — normalized 1024 × 500 RGB Google Play feature graphic

Web and Android headers pair the transparent symbol with a native text wordmark (bold italic lowercase: navy `volley`, blue `splice`). Android's compact desktop review header shows only the accessible symbol to leave room for controls; the white-background horizontal logo stays on the splash screen.

## Intentional legacy (`volleycut`) names

Some technical identifiers intentionally keep the old name:

- **Android:** package ID `com.volleycut.nativeanalysis` (and debug suffix), Play listing URL, intent actions, preference files, and notification channel IDs—keeping the package lets updates install seamlessly over existing installs.
- **Web & formats:** IndexedDB, `localStorage`, and OPFS keys; JSON schema/model kind strings; export service-worker URL/protocol; internal API headers—keeps existing projects and feedback bundles compatible.
- **Infrastructure & ops:** existing hostnames, support email, service names, SDK env vars, signing-key filename/alias, and NAS paths.
- **Historical records:** frozen models, datasets, research reports, external note titles, and older release screenshots.

Privacy policy and terms links point to `https://www.volleysplice.com/privacy.html` and `https://www.volleysplice.com/terms.html`. Note that changing web origins isolates IndexedDB storage—users migrating origins can export model-feedback JSON and reconnect their source video.

Rebranded phone and tablet screenshots were recaptured on 2026-09-08 from the screenshot build (see `android/play-store/README.md` and `capture-manifest.json`; never upload the legacy `phone-upload-final` set).

## Generated artwork provenance

Both the wordmark and feature graphic were edited with the built-in image generation tool (an early checkerboard-background attempt was rejected), keeping originals outside Git and resizing runtime outputs mechanically with Sharp.

Wordmark replacement prompt:

> Use case: text-localization. Edit target: existing horizontal VolleyCut production logo. Replace the wordmark "volleycut" with exact lowercase text "volleysplice". Keep "volley" deep navy and "splice" electric blue, and preserve the bold italic sports typography and the left-hand volleyball/video/scissors/timeline symbol. Expand width for the new word so the full logo is visible with a small even margin. Background MUST be plain solid pure white #FFFFFF, completely flat. No checkerboard, no transparency pattern, no texture, no watermark, no campaign line, no extra text. Preserve original symbol design and colors as closely as possible. Production logo, clean sharp lettering.

Final wordmark framing correction:

> Use case: precise-object-edit. Edit target: the attached VolleySplice horizontal production logo. Correct ONLY the framing and the slightly clipped right edge of the final "e". Keep the exact lowercase wordmark "volleysplice", with "volley" navy and "splice" blue, existing bold italic font and volleyball/video/scissors artwork unchanged. Fit the ENTIRE logo inside the canvas with a solid white margin of at least 6 percent of canvas width on BOTH the left and the right, plus a small white top and bottom margin. Scale the whole logo down uniformly to create that space. No ink may touch any edge. The final e must be fully visible and complete. Background is plain solid white #FFFFFF, no checkerboard or texture. Do not add text, icons, campaign lines or watermarks. Keep wide horizontal approximately 3:1 composition.

Final feature-graphic prompt:

> Use case: text-localization. Asset type: Google Play feature graphic, final canvas exactly 1024 by 500 pixels. Edit target: attached existing VolleyCut feature graphic. Rebrand it to "volleysplice": spell v o l l e y s p l i c e exactly, all lowercase, preserving bold italic typography with "volley" white and "splice" electric blue. Keep the established volleyball/video/scissors logo symbol on the left, the dark navy and electric-blue court background and subtle video timeline. Adjust logo scale so the complete longer wordmark fits comfortably within the frame with safe margins. Add the campaign line "Bump. Set. Splice." beneath the wordmark in clean readable white sans-serif, smaller than the brand, but readable at thumbnail size. Preserve polished restrained composition. No other text, no phone mockups, no badges, no watermark. Solid opaque background.

# Local Tokamak SwiftUI control probe

Compiles the app's real `CourtsideReviewControls.swift` offline using [Tokamak StaticHTML](https://github.com/TokamakUI/Tokamak) (no hosted playground; public packages download normally).

- **Pinned revision:** `e0d8e9db462938610337327ade58161aa3b698ac` (archived repo—pin this exact commit), Swift `6.4.1` on Linux in Swift 5 mode.

Set `VOLLEYCUT_TOKAMAK_ROOT` to a local checkout of that commit, load the lab Swift environment, and run from Linux/WSL (using an external E-backed work/cache dir in the Windows lab; repeat with `--width 768` and `--width 844` for tablet/landscape):

```sh
python3 ios/Previews/CourtsideDeck/render.py \
  --work-dir "$VOLLEYCUT_PREVIEW_BUILD_ROOT" \
  --output "$VOLLEYCUT_PREVIEW_OUTPUT/portrait.html" --width 390
```

`render.py` copies `CourtsideReviewControls.swift`, the package manifest, and synthetic `Preview.swift` into `--work-dir` without touching the repo or native app. Its host adapter shims StaticHTML's missing `.disabled(...)` convenience modifier and ignores `contentShape` (no hit testing in StaticHTML).

Checked-in probes ([portrait](rendered/portrait.html), [tablet](rendered/tablet.html), [landscape](rendered/landscape.html)) rendered cleanly with zero console errors in HTML preview. Treat them strictly as **compile and content probes, not native layout approval**—the shell/score/timeline/video are synthetic placeholders, StaticHTML can't run state changes or gestures, and its width/grid layout differs from Apple SwiftUI. Native Apple validation lives in [Courtside Deck](../../COURTSIDE-DECK.md) and [the device receipt](device-verification.json).

*(Evaluated alternatives: [Coddy](https://coddy.tech/playground/swiftui) is server-side with no local install/API; [SwiftWebUI](https://github.com/SwiftWebUI/SwiftWebUI) wasn't installed; [Tokamak's StaticHTMLRenderer](https://github.com/TokamakUI/Tokamak/blob/main/Sources/TokamakStaticHTML/StaticHTMLRenderer.swift) provided the local build.)*

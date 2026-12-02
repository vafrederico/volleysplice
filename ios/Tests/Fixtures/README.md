# Synthetic simulator media and serving goldens

Checked-in synthetic test fixtures for UI, export, and ONNX golden checks—no personal videos or user projects. Keeping these ~28 KB base64 files in Git avoids requiring FFmpeg before every build:

- **`ios-editor-fixture.mp4.b64`:** 20 stream-copied repeats of Android's 1-second `overlay-fixture.mp4.b64` (320×240, 20 s).
- **`ios-export-fixture.mp4.b64`:** Same stream with explicit limited-range Rec.709 H.264 VUI/container tags added via FFmpeg `h264_metadata` (no re-encode; Android's untagged fixture intentionally trips the production tagged-SDR guard).
- **`neural-serving-golden.json`:** Synthetic 3-row raw-logit reference for both serving heads generated with ONNX Runtime `1.24.2` CPU (recipe stored inside the JSON). Checked at `1e-5` tolerance by the Debug physical check before running external diagnostics; excluded from Release.

`scripts/prepare-source.py` decodes these into the ignored `ios/Fixtures/` staging folder. `SimulatorParityFixture` activates only in `DEBUG` Simulator with `--parity-editor`; `DeviceExportCheck` exports `[1, 6)`, `[6.5, 11)`, and `[14, 18)` (covering a joined gap, ignored gap, score changes, point timeline, and chapters). Don't delete these files without updating `prepare-source.py`, the UI fixture loader, and the rendering integration tests.

# Complete native FP32 pipeline benchmark

Build with `-PpipelineBenchmark :app:assembleDebug` to install the isolated benchmark app `com.volleycut.nativeanalysis.pipelinebenchmark` (without `-PpipelineBenchmark`, benchmark sources and neural dependencies stay out). Point `VOLLEYCUT_BENCH_BUILD_DIR`, `GRADLE_USER_HOME`, Gradle project cache, and temp dirs to NAS.

## Input contract

- New runs always use the full frame (matching the normal app); archived cropped plans are rejected rather than replayed under a different contract. Every result records its actual ROI.
- For Mobile models, `input-contract.json` must sit next to the ONNX graphs. The driver checks graph/pool hashes, verifies the full-frame content box against MediaStore dimensions, and recomputes the four regional pools before running (regenerate the contract if source aspect ratio changes).

## Workflow scripts

1. **`scripts/prepare-pixel-complete-pipeline.py`:** Exports frozen high-recall FP32 DINO-TCN and Mobile-TCN checkpoints, fold scalers, and target-99% decoders (no training or retuning), checking dynamic ONNX exports against PyTorch at multiple lengths.
2. **`scripts/benchmark-pixel-complete-pipeline.py`:** Transfers artifacts and runs cold, fresh video-to-results benchmarks (no warm cache)—extracting AV104 once per case, image embeddings + Mobile quality scalars for neural cases, normalized fused inputs, TCN probabilities, rally bounds, and full serving-side + side-switch specialist extraction/inference on each model's own rallies.
   - Neural rally inference doesn't consume legacy rally predictions, but score specialists still need legacy serve/rally/dead-state evidence (plus small legacy suppression/merge overhead), so that cost is included in every neural total.
   - Includes the initial separate image-embedding decode pass, model loading, and inference diagnostics in the timer; excludes post-run report serialization/ADB pulls and MP4 export.
3. **`scripts/validate-pixel-complete-pipeline.py`:** Replays saved device fused tensors through desktop ONNX and the Python decoder to verify inference parity (separate from qualifying native RGB conversion and frame selection against training-time OpenCV/nearest-PTS extraction).

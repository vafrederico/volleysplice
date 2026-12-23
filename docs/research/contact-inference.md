# Offline player and action inference

The model estimates a contact time, a player from a supplied roster and a grouped action. An attack and an opposing block can be simultaneous. Separate primary and block outputs preserve that distinction.

## Run a local export

Install the dependencies in the extracted bundle and put ffmpeg on PATH. From the bundle directory, use the command for its layout. Choose a new output directory for each run.

~~~sh
python -m analysis.contact_tracking_predict --video input.mp4 --roster roster.json --team team.onnx --context context.onnx --pose-wide wide.onnx --pose-center center.onnx --output dual-results
python -m analysis.contact_tracking_predict --video input.mp4 --roster roster.json --team team.onnx --context context.onnx --pose-packed packed.onnx --output packed-results
~~~

Both commands assume constant 30 or 60 fps and synchronized audio. Use the optional --audio argument to supply a separate audio stream aligned to the recording. The older contact models use --motion and --actor together instead of --team and --context.

For the refined model, add `--role role.onnx --shot shot.onnx` to either command. These two graphs run together. They use jersey appearance, player roles and short action windows to refine the contact sequence. A separate pose check can add an opposing block. The optional `--onset` flag checks impact sounds and outgoing motion for ambiguous receptions and digs. Keep the flag off to reproduce the frozen seven-game comparison.

For crowded sixes games, the dual detector also accepts `--far-zoom`. It reuses the wide model for a third pass at every sampled tick. Include far-side roster examples across the width of the court to define the crop. The extra pass adds compute and keeps the same model file sizes. Leave this option off for the original benchmark.

## Supply a roster

Provide stable player names, a representative set of example rectangles and the near team at frame zero and every change of ends. More examples from different court positions can improve re-identification. Use a separate roster when a lineup changes. Select examples independently of the contacts to be scored.

~~~json
{
  "players": ["A", "B", "C", "D"],
  "anchors": [
    [0, "A", [160, 220, 220, 450]],
    [0, "B", [500, 240, 580, 419]],
    [0, "C", [350, 220, 390, 330]],
    [0, "D", [660, 225, 704, 330]]
  ],
  "sides": [[0, ["A", "B"]], [1200, ["C", "D"]]],
  "ignored": []
}
~~~

Each anchor uses a zero-based source frame and a box in a 960 × 540 image, in left, top, right, bottom order. Side changes apply at the first sampled frame on or after the supplied frame. Exclusions use half-open intervals in source frames. No rally, serve or action markers are required. Inference is offline and uses frames on both sides of a proposed touch.

## Output and comparison

- events.jsonl contains the frame, seconds, action, player, alternate player, uncalibrated local scores and the selected player's box and center when available. Sequence context may select a player whose local score is below the alternative's score.
- A roster correction can change the predicted actor while the original tracker still has two players swapped. Verify the corresponding rectangle separately when using those events as geometry labels.
- tracks.npz contains a 10 Hz grid of boxes, centers and a measured mask in roster order. Multiply the row index by step to recover the source frame. A positive score without a measurement indicates an interpolated box. A zero score indicates missing geometry.
- Pass includes reception and defense. Attack includes dumps. Serve, set, freeball and block remain separate. Reference-to-prediction assignment uses time only, with one match per event. At ±250 ms, joint recall is the fraction of scorable references with a matching time, player and action. Joint precision counts unmatched predictions against the model and omits a match whose reference is missing either label.
- The desktop reference uses NumPy, SciPy, OpenCV and ONNX Runtime. For a mobile implementation, preserve the two court crops, channel normalization, source timestamps, model metadata and roster order. The model input grid is 10 Hz even for a 60 fps source. Sequence search and per-recording normalization need future observations. Bounded processing can spool observations and use overlapping neural windows in a second pass.

## Training and export

The team model in analysis/contact_team.py takes scene features, player features, camera-side membership and a mask for padded roster positions. The auxiliary loss supervises the acting side and action at the target player's location. The actor model takes a 25-tick window and uses presence on the near or far team as a separate channel. Its training objective combines roster classification, grouped action and team classification. For reproducibility, lock the model weights, decoder metadata and split before evaluating.

The contact network in analysis/contact_joint.py loads the decoder parameters from the contact.sequence ONNX metadata. Keep that metadata when optimizing or converting the graph. A pose implementation change can alter track assignments. Benchmark the complete recording pipeline alongside tests that reuse detections.

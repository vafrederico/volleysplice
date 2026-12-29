# Rally Replay offline inference

Run from the repository root with a **trusted** extracted copy of the selected
release. Check the model archive against the private replay ledger's
`modelSha256` before extraction. The tool imports Python code from that
directory. Keep inputs, extracted files, caches and outputs outside Git.
The existing viewer reads precomputed predictions and needs no GPU.

## Generate a replay

Use the same constant-rate 960×540 proxy, aligned audio and roster as the
release. The optional `--audio` replaces the embedded stream. Supply the paths
through private local configuration. Each command needs a new output directory.

By default `--device auto` selects the batched CUDA path for proxies of at
least 15 seconds if the CUDA provider is available. It also tries CUDA
when the duration probe is unavailable. Short clips use CPU to avoid
model startup. A CUDA failure during setup or observation generation
restarts from the original proxy with a CPU cache key. The JSON records
`requestedDevice`, `device` and `deviceReason`. Explicit device choices
stay pinned. Passing a CUDA library, an initialized runner, or a nondefault
sixes mode requires CUDA. See the [device benchmarks](shared-analysis-pipeline.md#device-selection).

~~~sh
python -m analysis.replay_inference --device cpu --workers 5 \
  --bundle "$BUNDLE" --video "$PROXY" --roster "$ROSTER" --output "$CPU_OUT"

python -m analysis.replay_inference --device cuda \
  --bundle "$BUNDLE" --video "$PROXY" --roster "$ROSTER" --output "$GPU_OUT"
~~~

The CPU path uses the bundle's NumPy, SciPy, OpenCV, ONNX Runtime and
FFmpeg dependencies. For the measured CPU optimization install the optional
`onnx` package on x86-64. The runner uses a temporary directory to inspect
the graph optimized for that host. It removes matching layout conversions
around pointwise activations only for complete channel blocks without
other consumers. With these conversions removed, concurrent CPU workers
use up to five sessions per pose graph. Each session can use its own
helper thread and briefly spin between calls. Additional workers share
the sessions. The separate single-threaded far view on CUDA still uses
one session. Other platforms and installations without `onnx` use the
ordinary CPU session. The release files stay unchanged.

To accelerate resizing and roster work on either backend, build the
optional Cython extension locally. In the measured Linux environment,
with a C compiler, Python development headers and setuptools installed,
run the following from the checkout root.

~~~sh
python -m pip install "Cython>=3,<4"
python -m Cython.Build.Cythonize -i analysis/_replay_kernels.pyx
python -m unittest analysis.tests.test_replay_kernels
~~~

Rebuild after changing the extension or Python version. Without it the
same entry points use OpenCV and NumPy. The typed code preserves
the order of both tracking passes, the float32 state, the float64 spatial
calculation and SciPy's assignment solver. Build without fast math or
multiply-add contraction. The tests compare the solver inputs, IDs,
smoothed features and weighted histograms with the Python implementations.

CUDA needs ONNX, CUDA-enabled PyTorch, ONNX Runtime
GPU and their matching CUDA and cuDNN libraries. The GPU runs the two pose
graphs in batches of 12 and the ball graph on adjacent 10 Hz frame triplets.
Six-player teams retain the release's additional CPU far-court pass.
Both paths run the team, motion and check graphs as applicable and enable
the selected borrow, formation, body motion, service, court label and pass
checks. The two backends can give different predictions. Compare each
against its own baseline.

For the faster CUDA measurements below, optionally compile the
pose and ball operators. Keep the adjacent `replay_pose_inputs.cuh`
header beside the CUDA source. Use the CUDA toolkit matching the
runtime and the ONNX Runtime C and C++ session headers matching the
installed package. The following Linux build targets the measured GPU
(compute capability 8.6). Set the architecture for the actual device
and keep the shared library outside Git.

~~~sh
nvcc -O3 -std=c++17 -arch=sm_86 -Xcompiler -fPIC --shared --cudart shared \
  -I"$ORT_HEADERS" analysis/replay_bias_silu.cu -o "$REPLAY_CUDA_OPS"
~~~

Add `--cuda-ops "$REPLAY_CUDA_OPS"` to the CUDA command, or pass
`cuda_ops=Path(library)` when constructing `ReplayCuda`. Only load a
trusted library. The runner checks every FP16 bit pattern with four
biases against the installed CUDA provider before loading either pose
model. For ball inference it checks the structure of the input graph
and compares all six feature planes against the installed provider on
randomized pixels for each batch length from one to twelve. For the
pose inputs it checks both crops and the padded center rows against
OpenCV. A mismatch stops the run. Older libraries still use OpenCV or
the standard ONNX ball input pipeline for operators they lack. Rebuild
the library to enable all three optimizations. To run the optional tests
against your trusted build, use the following command.

~~~sh
VOLLEYCUT_TEST_REPLAY_CUDA_OPS="$REPLAY_CUDA_OPS" \
  python -m unittest analysis.tests.test_replay_inference
~~~

The ordinary CUDA path needs no compiler
or custom operator. Cache keys include the operator library bytes when
it is selected.

For CUDA with twelve players, the default `--sixes-pass batch` decodes
the far view in sixteen chunks like the current batch job. A seek can
return the frame following the requested position even when OpenCV reports
that exact position. Use `--sixes-pass archive` for the older planar CPU
graph with the same seeks. This limits optimizations to the basic level
on the extra CPU pose session only. Both modes fail if a seek or frame
read fails. For a stream-copied clip missing its final seeked frame,
`--sixes-pass linear` uses the continuously decoded frames. It can change
the predictions. Compare it only to a sequential reference. Each mode
has its own cache key.

The outputs are `events.jsonl`, `tracks.npz` and `ball-peaks.npz`. Pass
`--verify "$REFERENCE"` with a directory in that layout to require identical
JSONL bytes and identical array names, dtypes, shapes and bytes. Verification
runs after timing. Keep media conversion, roster preparation, rally grouping
and viewer packaging outside this measurement.

## Rerun scoring

Add `--cache "$PRIVATE_CACHE"` on both runs to store observations on the first
run and reuse them on the second. The four-player benchmark used roughly
17 KiB per tick. More detections and sixes landmark descriptors increase
that size. The cache contains sensitive
video-derived data including player crops. Use a private local directory.
It is safe to discard these files when finished.

The key covers media and optional audio bytes, visual models, extraction
code, backend and runtime information. Sixes also depends on the roster
because the anchors determine the zoom crop. Other rosters can change
without repeating detections. On a hit the runner checks the payload,
then recomputes roster assignments, player motion, normalized features,
temporal scores, contact decisions and exports. It can reuse the motion
grid, detection zones and peaks before assigning players to those detections.
Once both motion measurements and trajectories are available, the cache
omits the original grayscale frames. A mask restores zero-filled crop
slots exactly. The four-player cache fell from 312.7 MB to 69.1 MB.
An invalid checksum stops the run.
CUDA cache validation needs `nvidia-smi`. To measure a fresh run omit
`--cache` entirely.

## Reading the timings

The last line of standard output is JSON. All times are wall seconds.
`elapsed` includes loading the bundle and excludes verification.
`seconds.total` measures the recording, including any model initialization
inside that call. The `reused` flag identifies an observation cache hit.
On a fresh CUDA invocation, `model_setup` includes one initialization
pass on the padding pixels of each pose model. The two sessions select
convolution plans concurrently with graph capture disabled. The first
real batch starts graph capture on the inference thread. The runner
discards the initialization outputs.

* `audio` includes FFmpeg and acoustic features. It overlaps visual work.
* `visual` covers decode, pose, appearance crops, grayscale and any sixes
  descriptors. CUDA also computes dense ball peaks here. CPU `ball` runs in
  parallel with the pose reader.
* `cuda` covers the batched input transfers, normalization, ONNX calls and
  candidate retrieval. Its `wide`, `center` and `ball` times include host
  overhead and synchronization. With the pose input operator, `wide`
  includes the shared transfer and both resizes. Use `cuda` for the whole
  stage. These are wall times including waits.
* `slot_features` sums the background worker's trajectory and motion map
  computations. `feature_wait` measures the time spent collecting the final
  results after visual inference. Most of the worker time overlaps `visual`.
* `contacts` includes tracking, feature generation, temporal inference,
  corrections and decoding. The model and feature subtotals are nested.
  Use the total for speedup calculations because these intervals overlap.

Start with one recording at a time. `--workers` controls concurrent CPU pose
frames and defaults to four. More workers require more memory and can slow
down inference. At 1,200 ticks or more, CUDA streams completed detections
and grayscale frames to a separate process in blocks of 192 ticks. Each
block carries ten ticks of context on both sides where available and
continues the camera displacement from the previous block. Long uncached
CPU runs instead overlap trajectory calculation with roster tracking if
enough shared memory is available (36 KiB per tick plus scratch space).
Use `--workers 1` to disable the extra process.

## Benchmark on the selected release

The measurements use WSL2 on a Ryzen 9 5900X with an RTX 3080, Python 3.12,
OpenCV 4.12, NumPy 2.2.4, ONNX Runtime GPU 1.23.2 and PyTorch 2.11.
The proxies and extracted release were staged locally. The CPU and CUDA
pipelines use different precision, batching and tie ordering. The CPU
reference is the unmodified release CLI with two threads, the selected
pass-check flags and a separate dense ball pass. The CUDA reference is the
release batch job, including its detector cache writes, prefetch, dense
ball pass and cached contact prediction. The CUDA job matched the archived
predictions on both full recordings before optimization.

### Full recordings

Realtime speed is video duration divided by processing time. At 2× realtime
a two-minute clip takes one minute. Speedup is the original processing time
divided by the current processing time. These results include inference,
features and exports starting from prepared proxies, with no observation
cache reuse. Durations use the full source frame count at 30 fps.

| Video | Pipeline | Before (s) | Before realtime | Now (s) | Now realtime | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 6m 39s | CUDA, four players | 33.95 | 11.76× | 12.50 | 31.92× | 2.71× |
| 6m 39s | CPU, four players | 619.89 | 0.64× | 198.16 | 2.01× | 3.13× |
| 14m 45s | CUDA, eight players | 87.81 | 10.08× | 29.63 | 29.87× | 2.96× |
| 13m 54s | CUDA and CPU, twelve players | 474.59 | 1.76× | 291.83 | 2.86× | 1.63× |

Both four-player runs used the same recording. The CPU baseline here
is a repeat of the original release with the other benchmark jobs idle.
The mixed twelve-player baseline included cold GPU calls and concurrent
diagnostic work. It also requires a separate CPU pose pass. All three
current GPU runs use the optional pose activation operator. The four- and
eight-player GPU rows average two runs with both input operators and the
histogram lookup enabled. The full CPU and mixed measurements predate the
input operators and histogram change. See the paired trials below for
variation between benchmark sessions.

### One video from a fresh process

These CUDA timings include Python startup, imports, model loading, the
first GPU calls and output writes. The original job sums the time from
starting each of its two processes to its completion message. The current
job uses one process. Both exclude process shutdown, any queue polling
after completion and output verification. Neither uses cached observations.

| Video | Original release (s) | Original realtime | Current (s) | Current realtime | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6m 39s, four players | 42.89 | 9.31× | 18.69 | 21.35× | 2.29× |
| 14m 45s, eight players | 96.28 | 9.19× | 35.63 | 24.84× | 2.70× |

The original release ran once per video. The current times are medians
of three launches with both input operators, before the histogram lookup
change. They took 19.02, 18.69 and 18.55 seconds on four players and
33.52, 35.85 and 35.63 seconds on eight. All six runs matched event bytes,
track arrays and dense peaks. The four-player median fell 10.8% from the
preceding 20.96 seconds. The eight-player change from 35.31 seconds
was smaller than the spread between runs.

Before adding the input operators, parallel pose initialization reduced
medians from 21.01 and 39.60 seconds to 20.96 and 35.31. The shorter
video was essentially flat. The longer median fell by 4.29 seconds
(10.8%). Individual measurements varied with host load. The first pair
on the longer video went from 33.10 to 34.94 seconds, while the two
repeat pairs went from 39.60 to 35.31 and from 41.61 to 38.17 seconds.
All twelve runs matched event bytes, track arrays and dense peaks.
With and without the optional CUDA library, both pose models reproduced
the raw outputs and selected rows on 24 frames and a repeated batch.

### CPU

The tables use wall seconds per recording. The CPU clip runs include model
setup. Both CUDA jobs ran separately with the same warmup, excluding process
startup. The CPU entries are individual runs, so small differences are
inconclusive. The two CPU clips use the first 36 seconds of
`video-24` and `video-11` with in-range roster entries. The latter retained
one additional source frame after stream copying.

| CPU scope | Original contacts | Extra dense ball pass | Original total | Five workers | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 360 ticks, four players | 52.91 | 4.09 | 57.01 | 23.39 | 2.44× |
| 361 ticks, twelve players | 98.34 | 4.90 | 103.23 | 34.86 | 2.96× |

| CPU stage, seconds | Four players before | After | Twelve players before | After |
| --- | ---: | ---: | ---: | ---: |
| Visual pipeline including decode | 51.93 | 22.51 | 96.57 | 33.73 |
| Dense ball pass | 4.09 | 12.22 | 4.90 | 12.09 |
| Audio and acoustic features | 0.34 | 0.74 | 0.42 | 0.76 |
| Team inference | 0.006 | 0.005 | 0.021 | 0.018 |
| Complete contact stage including tracking | 0.40 | 0.32 | 1.09 | 0.57 |

The original wide and center pose calls took 27.00 and 19.18 seconds
on the four-player clip. With twelve players they took 64.29 and 22.61
seconds, including the extra wide pass. Input preparation for the two
standard views took 4.11 and 4.50 seconds respectively. On the four-player
clip, tracking and feature generation took 0.35 seconds. On the twelve-player
clip the separate tracking, trajectory and feature calls took 0.32, 0.17
and 0.22 seconds. Pose calls now overlap across workers. Audio and dense
ball detection took longer in parallel but finished before the visual
stage. Scoring reused the requested ball samples.

Repeating the unmodified CPU runs gave 57.03 and 88.36 seconds. Relative
to those runs the gains were 2.44× and 2.53×. Before the optional compiled
roster loops, five workers took 19.60 and 32.23 seconds. With seven workers
the same clips took 19.73 and 29.92 seconds. All of these runs matched
the release events, track arrays and ball peaks. Removing 40 pairs of
layout conversions per model also preserved 72 raw pose tensors across
the wide and center models and the single-threaded far-court configuration.

After the compiled roster and link changes, five workers sharing a
single session per graph took 19.57 and 31.96 seconds. The shared
configuration repeated at 19.45 and 32.09. Two trials with independent
session pools took 18.43 and 29.20 seconds, then 18.67 and 29.17. The
integrated runner took 18.47 and 29.15. After the color stripe change
below the twelve-player clip took 30.01 seconds. Contact processing
fell from 0.61 to 0.57 seconds while the visual stage took 0.87 seconds
longer. Every trial passed verification. On a separate two-model pose
test, the peak resident size grew from about
1.04 GiB to 1.37 GiB and average CPU use rose from 6.3 to 10.9 cores.
Reduce `--workers` if memory or CPU capacity is tight.

The earlier compiled area resize runs took 18.28 and 28.94 seconds.
During the histogram experiment the previous code repeated at 21.49
and 33.64 seconds, versus 23.39 and 34.86 with the new code. The extra
1.89 and 1.22 seconds were almost entirely in the unchanged visual stage,
which took 1.88 and 1.20 seconds longer. The contact stage decreased by
9 and 5 ms. All four CPU jobs passed output checks. These individual
trials show no overall CPU speedup from the histogram change.

The full CPU run on 3,992 ticks matched all 66 events, track arrays and
ball peaks from the original release. Its visual stage fell from 566.88
to 194.77 seconds. The original input preparation, wide and center pose
calls took 45.55, 293.91 and 209.62 seconds. The separate dense ball
pass took 43.44 seconds originally and 96.38 seconds while overlapping
the visual stage. Contact processing fell from 6.73 to 2.54 seconds.
Before the motion resize change the optimized job took 204.10 seconds.

An earlier full CPU run took 796.61 seconds originally and 262.18
seconds with five workers. Other research jobs shared the
machine during those runs, and the latter included saving intermediate
arrays for verification. This measurement predates both the separate
trajectory process and CPU layout changes. All boxes, crops, grayscale
frames, pose points and audio features were byte-identical. Replaying those
measurements with the separate process also reproduced the original events
and arrays.

### CUDA batch job

The two full recordings use the anonymous replay ledger indexes `video-24`
and `video-32`. Times below include all sampled ticks, including the final
short batch. A 360-tick clip warmed the sessions before each run.

| Stage, seconds | 3,992 ticks before | After | 8,851 ticks before | After |
| --- | ---: | ---: | ---: | ---: |
| Visual pipeline including decode | 27.57 | 11.63 | 73.18 | 27.36 |
| Wide pose call including shared input | 6.63 | 6.35 | 15.71 | 12.50 |
| Center pose call | 4.89 | 3.57 | 11.39 | 8.17 |
| Ball call | 1.87 | 0.99 | 4.29 | 2.42 |
| Audio and acoustic features | 2.41 | 4.06 | 5.35 | 8.22 |
| Background motion maps and trajectories | — | 4.79 | — | 10.70 |
| Wait for final feature results | — | 0.15 | — | 0.06 |
| Tracking and remaining feature generation | 3.62 | 0.37 | 8.61 | 1.30 |
| Team inference | 0.045 | 0.057 | 0.164 | 0.248 |
| Complete contact stage including tracking | 3.76 | 0.53 | 8.97 | 1.82 |
| **Total** | **33.95** | **12.50** | **87.81** | **29.63** |
| **Speedup** | | **2.71×** | | **2.96×** |

Most savings came from overlapping decode, resize, inference, postprocessing
and audio, dropping redundant host copies and avoiding the handoff through
intermediate files. Audio itself took longer while running concurrently.
The original reader and resizer occupied 26.97 and 71.81 seconds respectively
on the two recordings, overlapping GPU calls. The new pipeline also overlaps
reading with resizing. CUDA graph capture reuses fixed-shape pose operations.
Moving grayscale conversion out of serial postprocessing brought the
end-to-end times from 16.37 and 38.06 seconds down to 14.00 and 31.03.
Streaming motion and trajectory calculations during visual inference then
reduced the wait for features. The original tracking stage includes those
calculations. The separate worker computes zones for all detections before
the roster is known, so it does more work while reducing elapsed time.

With streaming and NumPy roster processing the totals were 12.89 and
29.53 seconds. The table uses the optional compiled roster loops. These
cut the remaining tracking and feature generation from 0.89 to 0.38
seconds and from 2.65 to 1.29 seconds respectively. On fixed observations
the roster calculation alone fell from 0.754 to 0.228 and from 1.982 to
0.790 seconds (medians of three). Batching the adjacent-frame assignment
weights then lowered the link calculation from 54 to 23 ms and from 139
to 65 ms. The link indices and weights were identical on all three full
recordings, including both sets of links for twelve players.

### Player appearance features

The latest roster change gathers four overlapping patches directly from
each crop. Each histogram bin can contain an integer weight from 0 to 210.
The optional extension looks up the normalized and scaled value for each
count, preserving the float64 square root and float32 scaling. Without
the extension, direct patch selection still applies.

On fixed detections, the complete descriptors matched byte for byte on
191,252 crops. The following medians use three runs per version in alternating
order. The roster totals include appearance. For twelve players they include
both assignments and both template maps. All of those outputs, and the
four- and eight-player IDs and recovered boxes, matched exactly.

| Players | Crops | Appearance before → after (ms) | Roster before → after (ms) | Roster time saved |
| --- | ---: | ---: | ---: | ---: |
| 4 | 17,008 | 115 → 62 | 245 → 187 | 23.8% |
| 8 | 59,180 | 432 → 224 | 903 → 700 | 22.5% |
| 12 | 115,064 | 1,479 → 899 | 5,797 → 4,947 | 14.7% |

In two uncached full runs per version, reversing the order for the second
pair, the combined tracking and remaining feature time fell from 0.432 to
0.368 seconds and from 1.488 to 1.301 seconds. Full times averaged
12.48 → 12.50 seconds on four players and 30.26 → 29.63 seconds on eight.
The two new eight-player runs took 31.20 and 28.06 seconds. The spread
exceeds the average gain. Both versions spent more time in visual inference
than in the earlier 10.22- and 25.85-second measurements. All eight full
runs matched every event byte, track array and ball peak.
Rescoring the original twelve-player detections also reproduced all
232 events, tracks and ball peaks.

### CUDA optimizations

After the link changes, the totals were 12.42 and 27.60 seconds. Writing
normalized bytes directly into the FP16 pose inputs and adding biases
with a separate broadcast operation reduced them to 11.68 and 26.56.
Both pose graphs reproduced every raw value across 24 frames. The ball
model now normalizes 14 frames per full batch and takes overlapping slices
for the 12 triplets. Ball calls fell from 1.41 to 1.22 seconds and from
3.22 to 2.78. The longer recording's total stayed roughly flat. All logits
and peaks agreed on a sample at each batch length from one to twelve.
Reusing adjacent differences in both directions changed 200 logits and
one peak value on a single-frame tail, so the two differences stay separate.

Without the optional CUDA library, the totals were 11.51 and 26.68 seconds.
The library combines 83 bias and activation pairs per pose graph. On
24 frames both raw tensors and selected rows were identical. An additional
instrumented pass matched all boxes, crops, gray frames, pose points, audio
features and peaks on both recordings. Its totals were 10.78 and 26.76
seconds. Decode alone occupied 23.80 seconds of the longer recording,
limiting the end-to-end gain despite faster model calls.

Using the optional library with OpenCV resizing took 10.81 and 26.05
seconds. The compiled extension now computes area averages for the two
fixed downscales with integer weights summing to 15 on each axis. On
24 randomized frames the ball resize fell from 3.55 to 0.75 ms per frame
and the motion resize from 2.33 to 0.28 ms. On the full recordings the
time spent preparing batches fell from 9.46 to 4.72 seconds and from
20.59 to 8.22 seconds in instrumented runs. This overlaps inference and
decode, so the gain in total time was much smaller. All intermediate
observations and output files passed the same comparisons. The CPU
visual pass also uses the new motion resize. The separate CPU ball
pass still uses the original detector.

The optional ball kernel reads three adjacent frames and writes the
normalized BGR planes, the two mean absolute color changes and their
minimum directly into the first convolution's input. The provider used
different reduction orders and rounding for one tick and for longer
batches. The kernel preserves both. Logits and peaks matched the original
graph on all twelve batch lengths. Full jobs matched every event and array.

An earlier measurement with the compiled resize took 10.78 and 25.36
seconds. To account for variation we timed the new ball kernel and the
preceding version twice each, reversing the order for the second pair.
The ball stage fell from 1.23 to 0.76 seconds and from 2.92 to 1.87
seconds (38% and 36%). The corresponding total times fell from 11.20 to
10.87 seconds and from 26.26 to 26.01 seconds (3.0% and 1.0%). On the
longer video one pair improved by 0.70 seconds and the other regressed
by 0.19 seconds. The gain in the model stage was consistent across pairs.

The pose input operator transfers one 960×540 frame and writes both resized
views directly into the fixed FP16 model inputs. It reproduces OpenCV's
integer interpolation and rounding before normalization. Pose uploads fell
from 3,052,800 to 1,555,200 bytes per tick. Transfer and preparation together
fell from 1.86 to 0.95 ms per 12 ticks in isolation. The two input tensors
matched across 72 real and 24 synthetic frames. Raw pose outputs and selected
rows also matched on the 24-frame comparison and short batches.

With the ball kernel on both sides of a new paired comparison, the total
fell from 10.75 to 10.22 seconds on four players (4.9%). The eight-player
job was effectively flat at 25.91 and 25.85 seconds. Both configurations
ran twice in opposite order, with identical events, track arrays and peaks
on every run. An instrumented comparison also matched the intermediate
observations. Decode occupied 22.98 seconds of the longer run.

Two independent decoders reduced isolated decode time from 2.33–2.56 to
1.87 ms per tick on a 960-tick sample of the longer recording. Seeking
one frame early and checking timestamps reproduced every sampled pixel
on all 21,184 ticks across three recordings. Full diagnostic runs took
11.28 and 31.82 seconds with matching intermediate arrays and outputs.
The extra contention erased the isolated gain, so the main reader stays
sequential.

Both fresh runs missed the 10× target. On the shorter recording, the measured
CUDA stage alone occupied 11.18 seconds against a 3.39-second budget for the
whole pipeline. The corresponding figures on the longer recording were
23.87 and 8.78 seconds. These are measurements of this implementation on this
machine. Changes to precision, batch size, score ordering or convolution
selection require fresh parity checks. In particular, padding the last ball
batch changed confidence scores even when the contact stream was identical.
Pose batches of 6 or 24 and a channels-last CUDA layout changed selected
pose values on a 24-frame comparison, so the runner keeps batches of 12.

Separate PyTorch profiler traces each covered ten warmed calls to
`ReplayCuda._infer` on the first full batch of `video-24`. The following
numbers sum CUDA activity durations grouped by kernel name, divided by
ten. They exclude CPU preparation and host waits. They describe this batch
and kernel selection, and are not a theoretical minimum.

| Milliseconds per 12 ticks | Separate | Fused pose activation | Both input operators and fused activation |
| --- | ---: | ---: | ---: |
| Convolutions and matrix multiplications | 9.57 | 9.64 | 9.74 |
| Additions including bias | 3.79 | 0.91 | 0.92 |
| Layout conversions and transposes | 3.39 | 3.41 | 3.30 |
| QuickGelu activations | 3.33 | 0.29 | 0.29 |
| Combined bias and activation | — | 3.07 | 3.10 |
| Concatenation and splitting | 2.40 | 2.41 | 2.32 |
| Memory copies | 1.67 | 1.67 | 0.97 |
| Pose and ball input operators | — | — | 0.25 |
| Remaining kernels | 2.57 | 2.58 | 1.15 |
| **All device activity** | **26.72** | **23.98** | **22.04** |

For 10×, the whole job has about 10.21 ms per 12 ticks on the shorter
recording and 11.91 ms on the longer one. The measured convolutions,
matrix multiplications and combined bias and activation took 12.84 ms. Improving
Python feature generation alone cannot close that gap with these kernels.

The two optimized outputs matched all 66 and 178 published events,
respectively, as well as every track array and every dense ball peak.
On both recordings the streaming implementation also reproduced all slot
assignments and the normalized 88 scene and 199 per-player features from
the whole-recording implementation byte for byte.
Separate checks covered 361 ticks of sixes, including a single-tick tail.
Agreement on this sample does not establish parity for the whole catalog.

An older catalog entry, `video-01`, has a different track schema and 244
archived events. The unmodified batch job produced 245 events on that input.
Before the streaming change the runner matched the batch job on all
8,685 ticks, including all 245 events, tracks and ball peaks. This recording
is excluded from the published-file comparison above.

### Twelve players

On `video-11` (8,341 ticks), the original job took 73.28 seconds to
extract the principal views and ball peaks, 375.32 seconds for the
extra CPU pass and 25.98 seconds for prediction. This single run included
cold GPU calls and some concurrent diagnostic work. It is a separate
measurement from the two warmed GPU comparisons above.

Before the final batching of link weights, the optimized batch mode with
seven workers reproduced all event bytes, tracks and ball peaks of this
job in 283.85 seconds against 474.59 seconds
originally (1.67×). The visual stage took 275.03 seconds, including 61.78
seconds in CUDA calls. Background features took 13.11 seconds with a final
wait of 0.09 seconds. Contact scoring took 8.23 seconds, including 5.67
for the two roster views, 1.09 for features and 0.45 for team inference.
Rescoring the saved batch observations with the final link code also
matched all three output files.

On the same 8,341 ticks, the twelve-player tracker computes appearance
features over six horizontal stripes on each player crop. Gathering the
pixels in channel and pixel order lets NumPy reduce across many crops at
once while retaining each stripe's summation order. Sorting 30 brightness
values and interpolating the two percentiles directly was faster than
partitioning at the four required ranks. The stripe calculation fell
from 1.594 to 0.371 seconds (4.29×) and both roster views together from
5.40 to 4.16 seconds on fixed detections (medians of three). All 60
features matched byte for byte on 115,064 crops. Both sets of slot IDs
and the two template maps also matched.

With the CUDA input, ball and stripe changes, a fresh seven-worker run
matched all 232 events, tracks and peaks in **284.84 seconds** (1.67×).
The visual stage took 277.07 seconds, including 61.58 seconds in CUDA
calls. Background features took 12.78 seconds and the final wait was
0.11 seconds. Contact scoring fell to 7.13 seconds, including 4.34 seconds
for both roster views, 1.18 for features and 0.48 for team inference.
The visual stage varied by more than the scoring improvement. An earlier
nine-worker run with the CUDA changes and original stripes also verified
in 286.18 seconds. The extra CPU view still dominates this workload.

The latest seven-worker run with both the CUDA operator and compiled
resize passed the same checks in **291.83 seconds**. Visual work took
284.55 seconds, including 61.36 seconds of CUDA calls. The background
feature process ran for 13.09 seconds and its final wait was 0.10 seconds.
Contact processing took 6.63 seconds. The total rose by 6.99 seconds
from the preceding measurement. Neither change speeds up the CPU pose
model for the far view.

The current batch job and older archived prediction both contain 232
events, but have different scores and tracks. Two implementation details
matter here. The fifteen nonzero seeks landed one source frame later than
continuous decoding on this proxy. Reusing the main frames for the extra
view produced only 229 events. Independently, on ten inspected ticks the
CPU pose model in ONNX Runtime 1.22.1 matched the archived detections and
1.23.2 matched the new batch job. The basic optimization level on 1.23.2
restored the older behavior. The archive mode took 341.36 seconds with
seven workers and matched all archived event bytes, tracks and ball peaks.
There is no corresponding original wall time for the older runtime.

### Repeated input

With `--cache` and separate activations, a fresh standalone CUDA invocation on `video-24` took
19.46 seconds including model initialization and cache creation. Three
subsequent invocations all passed `--verify`. The median was 1.112 seconds
per recording, or 1.73 seconds including bundle loading. That is **30.54×**
against the original 33.95-second batch job and **10.36×** against the
11.51-second fresh pass with separate activations. Checking the inputs took 0.42 seconds
and reading and verifying the cache took 0.08 seconds (medians).
With the optional library, creating a new cache took 18.75 seconds and the
three verified hits had a median of 1.160 seconds (1.82 with bundle loading).
The GPU kernels only run when creating the cache.
In an earlier twelve-player CPU clip run, creating the cache took 33.42
seconds and a subsequent run took 1.04 seconds, both
including bundle loading and passing verification. A cache hit skips the
visual networks, audio extraction, motion maps and trajectory fit. These
gains apply only to rescoring an existing recording.

### Reproduce the warm CUDA measurement

For measurements across recordings, keep one release and one `ReplayCuda`
instance alive. The example expects three sets of local CLI arguments in
playback order, starting with the warmup. Use one process per job and a
main guard for the trajectory worker. Each reference directory must have
the three output files described above.

~~~python
from pathlib import Path
from types import SimpleNamespace

import cv2

from analysis.replay_cuda import ReplayCuda
from analysis.replay_inference import _load_release, predict, verify_outputs


def benchmark(bundle, recordings, cuda_ops=None):
    # Keep PyTorch out of the spawned feature worker.
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    release = _load_release(Path(bundle).resolve(strict=True))
    cuda = ReplayCuda(release.ROOT, cuda_ops=cuda_ops)
    for video, roster, output, reference in recordings:
        args = SimpleNamespace(
            video=Path(video), roster=Path(roster), output=Path(output),
            device="cuda", workers=4, audio=None, cache=None,
        )
        print(predict(release, args, cuda))
        verify_outputs(Path(reference), args.output)
~~~

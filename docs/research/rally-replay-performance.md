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

~~~sh
python -m analysis.replay_inference --device cpu --workers 5 \
  --bundle "$BUNDLE" --video "$PROXY" --roster "$ROSTER" --output "$CPU_OUT"

python -m analysis.replay_inference --device cuda \
  --bundle "$BUNDLE" --video "$PROXY" --roster "$ROSTER" --output "$GPU_OUT"
~~~

The CPU path uses the bundle's NumPy, SciPy, OpenCV, ONNX Runtime and
FFmpeg dependencies. CUDA also needs ONNX, CUDA-enabled PyTorch, ONNX Runtime
GPU and their matching CUDA and cuDNN libraries. The GPU runs the two pose
graphs in batches of 12 and the ball graph on adjacent 10 Hz frame triplets.
Six-player teams retain the release's additional CPU far-court pass.
Both paths run the team, motion and check graphs as applicable and enable
the selected borrow, formation, body motion, service, court label and pass
checks. The two backends can give different predictions. Compare each
against its own baseline.

The outputs are `events.jsonl`, `tracks.npz` and `ball-peaks.npz`. Pass
`--verify "$REFERENCE"` with a directory in that layout to require identical
JSONL bytes and identical array names, dtypes, shapes and bytes. Verification
runs after timing. Keep media conversion, roster preparation, rally grouping
and viewer packaging outside this measurement.

## Rerun scoring

Add `--cache "$PRIVATE_CACHE"` on both runs to store observations on the first
run and reuse them on the second. Budget roughly 73 KiB per tick for smaller
rosters, plus landmark descriptors for sixes. The cache contains sensitive
video-derived data including player crops. Use a private local directory.
It is safe to discard these files when finished.

The key covers media and optional audio bytes, visual models, extraction
code, backend and runtime information. Sixes also depends on the roster
because the anchors determine the zoom crop. Other rosters can change
without repeating detections. On a hit the runner checks the payload,
then recomputes roster assignments, motion and normalized features, temporal
scores, contact decisions and exports. An invalid checksum stops the run.
CUDA cache validation needs `nvidia-smi`. To measure a fresh run omit
`--cache` entirely.

## Reading the timings

The last line of standard output is JSON. All times are wall seconds.
`elapsed` includes loading the bundle and excludes verification.
`seconds.total` measures the recording, including any model initialization
inside that call. The `reused` flag identifies an observation cache hit.

* `audio` includes FFmpeg and acoustic features. It overlaps visual work.
* `visual` covers decode, pose, appearance crops, grayscale and any sixes
  descriptors. CUDA also computes dense ball peaks here. CPU `ball` runs in
  parallel with the pose reader.
* `cuda` covers the batched input transfers, normalization, ONNX calls and
  candidate retrieval. Its `wide`, `center` and `ball` times include host
  overhead and synchronization. These are not kernel profiler timings.
* `contacts` includes tracking, feature generation, temporal inference,
  corrections and decoding. The model and feature subtotals are nested.
  Use the total for speedup calculations because these intervals overlap.

Start with one recording at a time. `--workers` controls concurrent CPU pose
frames and defaults to four. More workers require more memory and can slow
down inference. For long uncached recordings a separate process can calculate
trajectories while the main process tracks the roster. This requires an extra
36 KiB of shared memory per tick plus scratch space. Use `--workers 1` to run
those stages sequentially.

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

The tables use wall seconds per recording. The CPU clip runs include model
setup. Both CUDA jobs ran separately with the same warmup, excluding process
startup. Each table entry is one full pass, so small differences are not
evidence of a speedup. The two CPU clips use the first 36 seconds of
`video-24` and `video-11` with in-range roster entries. The latter retained
one additional source frame after stream copying.

| CPU scope | Original contacts | Extra dense ball pass | Original total | Five workers | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 360 ticks, four players | 52.91 | 4.09 | 57.01 | 22.53 | 2.53× |
| 361 ticks, twelve players | 98.34 | 4.90 | 103.23 | 35.83 | 2.88× |

| CPU stage, seconds | Four players before | After | Twelve players before | After |
| --- | ---: | ---: | ---: | ---: |
| Visual pipeline including decode | 51.93 | 21.93 | 96.57 | 34.86 |
| Dense ball pass | 4.09 | 8.19 | 4.90 | 8.15 |
| Audio and acoustic features | 0.34 | 0.60 | 0.42 | 0.56 |
| Team inference | 0.006 | 0.005 | 0.021 | 0.020 |
| Complete contact stage including tracking | 0.40 | 0.37 | 1.09 | 0.75 |

The original wide and center pose calls took 27.00 and 19.18 seconds
on the four-player clip. With twelve players they took 64.29 and 22.61
seconds, including the extra wide pass. Input preparation for the two
standard views took 4.11 and 4.50 seconds respectively. On the four-player
clip, tracking and feature generation took 0.35 seconds. On the twelve-player
clip the separate tracking, trajectory and feature calls took 0.32, 0.17
and 0.22 seconds. Pose calls now overlap across workers. Audio and dense
ball detection took longer in parallel but finished before the visual
stage. Scoring reused the requested ball samples.

An additional full CPU run on 3,992 ticks took 796.61 seconds originally
and 262.18 seconds with five workers. Other research jobs shared the
machine during those runs, and the latter included saving intermediate
arrays for verification. This measurement predates the separate trajectory
process. All boxes, crops, grayscale frames, pose points and audio features
were byte-identical. Replaying those measurements with the separate process
also reproduced the original events and arrays.

### CUDA batch job

The two full recordings use the anonymous replay ledger indexes `video-24`
and `video-32`. Times below include all sampled ticks, including the final
short batch. A 360-tick clip warmed the sessions before each run.

| Stage, seconds | 3,992 ticks before | After | 8,851 ticks before | After |
| --- | ---: | ---: | ---: | ---: |
| Visual pipeline including decode | 27.57 | 13.72 | 73.18 | 31.83 |
| Wide pose call | 6.63 | 5.40 | 15.71 | 12.06 |
| Center pose call | 4.89 | 3.78 | 11.39 | 8.55 |
| Ball call | 1.87 | 1.42 | 4.29 | 3.21 |
| Audio and acoustic features | 2.41 | 3.24 | 5.35 | 6.51 |
| Tracking and feature generation | 3.62 | 2.26 | 8.61 | 5.25 |
| Team inference | 0.045 | 0.049 | 0.164 | 0.162 |
| Complete contact stage including tracking | 3.76 | 2.40 | 8.97 | 5.60 |
| **Total** | **33.95** | **16.37** | **87.81** | **38.06** |
| **Speedup** | | **2.07×** | | **2.31×** |

Most savings came from overlapping decode, resize, inference, postprocessing
and audio, dropping redundant host copies and avoiding the handoff through
intermediate files. Audio itself took longer while running concurrently.
The original reader and resizer occupied 26.97 and 71.81 seconds respectively
on the two recordings, overlapping GPU calls. The new pipeline overlaps the
reader with resizing as well. The contact stage overlaps trajectory extraction
with roster assignment and motion features. Capturing the two fixed-shape
pose graphs cut the measured CUDA stage from 12.00 to 10.81 seconds and
from 27.22 to 24.33 seconds. The respective wall times changed by less
than half a second with capture enabled.

Both fresh runs missed the 10× target. On the shorter recording, the measured
CUDA stage alone occupied 10.81 seconds against a 3.39-second budget for the
whole pipeline. The corresponding figures on the longer recording were
24.33 and 8.78 seconds. These are measurements of this implementation on this
machine. Changes to precision, batch size, score ordering or convolution
selection require fresh parity checks. In particular, padding the last ball
batch changed confidence scores even when the contact stream was identical.

The two optimized outputs matched all 66 and 178 published events,
respectively, as well as every track array and every dense ball peak.
Separate checks covered 361 ticks of sixes, including a single-tick tail.
Agreement on this sample does not establish parity for the whole catalog.

An older catalog entry, `video-01`, has a different track schema and 244
archived events. The unmodified batch job produced 245 events on that input.
The optimized runner matched the batch job on all 8,685 ticks, including
all 245 events, tracks and ball peaks. This recording is excluded from the
published-file comparison above.

### Repeated input

With `--cache`, a fresh standalone CUDA invocation on `video-24` took
26.06 seconds including model initialization and cache creation. Three
subsequent invocations all passed `--verify`. The median was 2.84 seconds
per recording, or 3.53 seconds including bundle loading. That is **11.95×**
against the original 33.95-second batch job and **5.76×** against the
optimized 16.37-second fresh pass. A cache hit skips the visual networks,
audio extraction and trajectory fit. This measurement applies only to
rescoring an existing recording.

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
import torch

from analysis.replay_cuda import ReplayCuda
from analysis.replay_inference import _load_release, predict, verify_outputs


def benchmark(bundle, recordings):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    release = _load_release(Path(bundle).resolve(strict=True))
    cuda = ReplayCuda(release.ROOT)
    for video, roster, output, reference in recordings:
        args = SimpleNamespace(
            video=Path(video), roster=Path(roster), output=Path(output),
            device="cuda", workers=4, audio=None, cache=None,
        )
        print(predict(release, args, cuda))
        verify_outputs(Path(reference), args.output)
~~~

# Serving-side recovery with shorter and shifted ball windows

For the next selective recovery test, use **0.5 seconds before to 1 second
after the rally start**, with a classifier refitted for that window. This
cut detector predictions by 61% and reduced manual reviews from 120 to 118
at five total errors. The reduction in computation is much better supported
than the small gain in correct calls. The subsequent
[Pixel benchmark](serving-side-android-timing-2026-12-21.md#full-recovery-with-1-s-and-15-s-windows)
measures full recovery with the 1 s and 1.5 s windows, including video seeking
and decoding. Short-window selective recovery remains untimed.

The [five-video follow-up](serving-side-external-2026-12-22.md) evaluates
the fixed policies on additional indoor and grass footage.
The [standalone joint study](serving-side-joint-windows-2026-12-22.md)
tests these windows without keeping automatic player-only decisions.

## What changed

We kept all 774 automatic player calls fixed (770 correct and four wrong)
and tested 17 window and timing combinations for the 194 deferrals in the
[previous study](serving-side-tracking-2026-12-21.md). The same 968 known
non-beach serves, 26 recordings, eight held-source groups, and 902 rows
eligible for training were used. The protected test set was excluded.
These results measure the side of a known serve. They do not measure serve
detection or end-to-end scoring accuracy.

The first comparison planned before the sweep shortened the window from
−1.5 to +2.5 seconds to −0.5 to +1.5 seconds. The goal was more correct
recoveries without more errors, or the same results with less work.
Other variants are exploratory. The timing origin is the reviewed serve
anchor in the first comparison and an automatically detected rally start
in the second. Detector centers are inclusive at 10 Hz. The input frames
extend another 0.1 s on either end for the three-frame detector. An offset
moves the expected timing of the phases and arc fits by the stated number
of seconds. At zero offset only the sampled interval changes. The trajectory
is solved over the requested interval, with absent phases left empty and
extra context affecting path selection. No detection triplet crosses an
ignored boundary.

- **Selective** tracks the ball for player reviews and ranks its features
  within those reviews in each video. **Full** tracks all starts and ranks
  over all of them. Both preserve player decisions.
- **Frozen** keeps each original held-source fit and confidence cutoff.
  **Refit** trains the same combined classifier on the new window and
  recomputes its cutoff on inner held-source predictions with the original
  80% coverage target. The detector weights and player features stay fixed.
- The additional 23,733 detector predictions cover wider windows and
  automatic starts. The 312 overlap checks matched the original peaks
  exactly. All 968 baseline feature rows and both baseline recovery
  decisions reproduced exactly.

## Selective recovery trade-offs

- The planned two-second refit matched the original 73 correct recoveries
  and one error. It gained four correct calls and deferred four previously
  correct ones while using 49% fewer ball predictions.
- The 1.5-second refit gained 11 correct calls across seven videos and
  lost nine across seven videos. Its one additional error moved from
  13:47.5 to 04:32.75 on the same grass recording. It deferred the
  13:47.5 serve. With the original weights and cutoff,
  that shorter input caused four recovery errors instead of one.
- Using just the first second after the anchor gave 72 correct recoveries,
  zero added errors and 122 reviews with 73% fewer predictions. Both of
  the difficult grass serves went to review. The four original player
  errors remain. Zero errors here does not guarantee zero on new games.
- Extending the window to six seconds added two correct recoveries and
  required 49% more ball predictions. It did not improve the automatic
  timing result.

## All reviewed starts

Each result shows **correct recoveries / wrong recoveries / remaining
reviews** out of the 194 player deferrals. Add 770 to correct and four to
wrong for whole-cohort counts. Work is the number of distinct detector
predictions over all 26 recordings. All timing values are seconds.

| Window | Offset | Selective work | Full work | Selective frozen | Selective refit | Full frozen | Full refit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| -1.5 to 2.5 | 0 | 7954 | 39683 | 73/1/120 | 73/1/120 | 90/2/102 | 90/2/102 |
| -0.5 to 1.5 | 0 | 4074 | 20328 | 79/2/113 | 73/1/120 | 98/2/94 | 91/2/101 |
| -0.5 to 1 | 0 | 3104 | 15488 | 78/4/112 | 75/1/118 | 92/2/100 | 91/1/102 |
| 0 to 1 | 0 | 2134 | 10648 | 64/2/128 | 72/0/122 | 78/2/114 | 85/0/109 |
| 0 to 1.5 | 0 | 3104 | 15488 | 66/1/127 | 72/1/121 | 83/2/109 | 96/1/97 |
| 0 to 2 | 0 | 4074 | 20328 | 61/1/132 | 75/1/118 | 82/1/111 | 95/2/97 |
| -1 to 1 | 0 | 4074 | 20328 | 78/4/112 | 73/1/120 | 96/2/96 | 94/1/99 |
| -1 to 2 | 0 | 6014 | 30008 | 72/1/121 | 72/1/121 | 89/2/103 | 90/2/102 |
| -0.5 to 2.5 | 0 | 6014 | 30008 | 74/2/118 | 72/2/120 | 91/2/101 | 91/2/101 |
| -1.5 to 1.5 | 0 | 6014 | 30008 | 79/2/113 | 70/1/123 | 100/2/92 | 94/2/98 |
| -2.5 to 3.5 | 0 | 11834 | 59022 | 75/1/118 | 75/1/118 | 89/2/103 | 89/2/103 |
| -1 to 1 | -0.5 | 4074 | 20328 | 55/1/138 | 73/1/120 | 82/1/111 | 97/0/97 |
| 0 to 2 | 0.5 | 4074 | 20328 | 51/7/136 | 59/1/134 | 64/4/126 | 73/0/121 |
| -2.5 to 1.5 | -1 | 7954 | 39682 | 25/0/169 | 66/0/128 | 34/0/160 | 93/0/101 |
| -2 to 2 | -0.5 | 7954 | 39683 | 56/0/138 | 74/2/118 | 83/0/111 | 104/0/90 |
| -1 to 3 | 0.5 | 7954 | 39683 | 55/3/136 | 57/0/137 | 62/3/129 | 79/0/115 |
| -0.5 to 3.5 | 1 | 7954 | 39683 | 38/5/151 | 46/0/148 | 38/6/150 | 59/0/135 |

## Automatic-start sensitivity

The ten videos with automatic starts had 390 reviewed references. We kept
420 of 424 automatic candidates in eligible time segments, computed ranks
before matching, and matched 324 references one to one within one second.
Unmatched starts and references are outside this check. This is an
overlapping subset of development data. The two difficult grass errors
above are outside it.

Cells show **total correct / total wrong / reviews** on the same 324 matched
serves with the refitted models. Player-only scoring gave 272/1/51 at both
timings. The original selective recovery made 21 extra correct calls at
automatic starts. Both the planned two-second and the 1.5-second models
made 24, all correct.

| Window | Offset | Selective reviewed | Selective automatic | Full reviewed | Full automatic |
| --- | ---: | ---: | ---: | ---: | ---: |
| -1.5 to 2.5 | 0 | 289/1/34 | 293/1/30 | 295/1/28 | 298/1/25 |
| -0.5 to 1.5 | 0 | 289/1/34 | 296/1/27 | 297/1/26 | 299/1/24 |
| -0.5 to 1 | 0 | 291/1/32 | 296/1/27 | 298/1/25 | 299/1/24 |
| 0 to 1 | 0 | 292/1/31 | 294/1/29 | 293/1/30 | 297/1/26 |
| 0 to 1.5 | 0 | 289/1/34 | 292/2/30 | 296/1/27 | 296/1/27 |
| 0 to 2 | 0 | 290/1/33 | 293/1/30 | 295/1/28 | 298/1/25 |
| -1 to 1 | 0 | 289/1/34 | 295/1/28 | 297/1/26 | 298/1/25 |
| -1 to 2 | 0 | 289/1/34 | 294/1/29 | 294/1/29 | 298/1/25 |
| -0.5 to 2.5 | 0 | 289/2/33 | 293/1/30 | 296/1/27 | 298/1/25 |
| -1.5 to 1.5 | 0 | 288/1/35 | 293/1/30 | 297/1/26 | 298/1/25 |
| -2.5 to 3.5 | 0 | 290/1/33 | 293/1/30 | 294/1/29 | 298/1/25 |
| -1 to 1 | -0.5 | 285/1/38 | 290/1/33 | 297/1/26 | 296/1/27 |
| 0 to 2 | 0.5 | 286/2/36 | 292/2/30 | 288/1/35 | 292/1/31 |
| -2.5 to 1.5 | -1 | 281/1/42 | 285/1/38 | 291/1/32 | 291/1/32 |
| -2 to 2 | -0.5 | 285/1/38 | 290/1/33 | 299/1/24 | 295/1/28 |
| -1 to 3 | 0.5 | 284/1/39 | 289/1/34 | 289/1/34 | 287/1/36 |
| -0.5 to 3.5 | 1 | 285/1/38 | 285/2/37 | 286/1/37 | 285/1/38 |

Moving the four-second scan and phase timing half a second earlier was
strongest for full recovery on all reviewed starts. It recovered 104
correct calls without an extra error, versus 90 correct and two wrong.
It gained 22 correct calls, gave up eight, and deferred both former errors.
On the matched subset it gained four correct calls with reviewed starts,
then lost three relative to baseline with automatic starts. Its apparent
advantage is sensitive to the start time and does not justify switching
to an earlier full scan.

## Reproduction

Prepare the same inputs as the original study. Use its evaluation output
with player and recovery decisions as the reference. Supply the automatic
rally JSON directory for extraction and the corresponding player grid
directory for evaluation. Keep evidence, predictions and results private.

```sh
python scripts/extract-serving-side-tracking.py --prepared "$PREPARED" --graphs "$GRAPHS" --automatic "$RALLY_JSON" --ball-windows --output "$EXPANDED"
python scripts/evaluate-serving-side-windows.py --prepared "$PREPARED" --reference "$REFERENCE" --evidence "$EXPANDED" --automatic "$AUTO_GRIDS" --output "$OUTPUT"
python -m unittest analysis.tests.test_serving_side_ball_peaks analysis.tests.test_serving_side_tracking analysis.tests.test_serving_side_window_replay analysis.tests.test_serving_side_selective_metrics
```

The evaluation writes per-window decisions, near-side scores, cutoffs,
paired changes, pooled and source-level results, and timing comparisons.
Verify new recordings before changing the Android default.

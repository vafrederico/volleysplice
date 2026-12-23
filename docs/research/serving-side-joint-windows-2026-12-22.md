# Serving side with two overlapping ball windows

**On 1,047 independently reviewed serves, two joint classifiers reduced
reviews from 255 to 143 and kept the same two automatic errors.** This
is the next candidate for a full-game trial. The simpler single 2 s model
at an 85% coverage target cut reviews to 193 with those same errors.

## How the policies differ

The original **Players + ball** classifier scores every serve from player
positions and a four-second ball trajectory. Its confidence alone decides
whether the serve needs review. **Full** takes confident player-only calls
first. It uses the joint classifier only for player deferrals, although it
tracks the ball on every start. Both rank ball features over the whole video.

On the 968 development serves the two models agreed on all 625 calls
they both made automatically. Full filled 149 of the joint model's
reviews with 145 correct player calls and four mistakes. The joint model
had two errors of its own. This explains the change from 251 reviews and
two errors to 102 reviews and six errors.

## Candidate for testing

1. Use the same player features and a refitted joint classifier from
   **−0.5 to +1.5 s** around the start. The coverage target for selecting
   its confidence cutoff on other sources is **85%**.
2. When it defers, use another joint classifier spanning **0 to +2 s**,
   with its trajectory phases shifted **0.5 s later**. This second classifier
   uses the original **80%** coverage target. Keep the first answer when
   automatic. A second deferral goes to manual review.

The two windows share the same detector outputs. Compute both trajectories
and their ranks over all starts in each video before routing. Restricting
ranks to the deferrals would change this result. The refit cutoffs for
scoring additional videos are 0.85258979 and 0.87134026, respectively.
The targets set quantiles of confidence on other sources. They are neither
fixed confidence cutoffs nor guarantees about the number of automatic answers.

The two windows together use **26 detector predictions** per untruncated
serve at 10 Hz, down from 41. With overlap and boundaries the development
total falls from 39,683 to 25,168 (36.6% fewer). The detector needs one extra
image on either end for its three-frame input. The second trajectory fit and
ranking add work. The [Pixel measurements](serving-side-android-timing-2026-12-21.md#two-overlapping-windows-on-the-pixel)
include fresh feature generation and both classifiers. The [model package](../../models/serving-side/README.md)
describes the Android default and fallback.

## Independently reviewed directions

There are 1,047 serves in 28 videos. This combines the original 968
source-held-out predictions with a frozen replay on 79 more indoor serves.
It excludes the provisional grass markers and the beach project.
Auto precision uses automatic answers only. After review assumes every
deferral is resolved correctly. Review and error percentages use all serves.

| Policy | Correct | Reviews | Auto errors | Auto precision | After review | Reviews/video |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current Android | 811 | 227 (21.68%) | 9 (0.86%) | 98.90% | 99.14% | 8.11 |
| Players only | 839 | 204 (19.48%) | 4 (0.38%) | 99.53% | 99.62% | 7.29 |
| Players + ball 4 s | 790 | 255 (24.36%) | 2 (0.19%) | 99.75% | 99.81% | 9.11 |
| Players + ball 1 s | 797 | 249 (23.78%) | 1 (0.10%) | 99.87% | 99.90% | 8.89 |
| Players + ball 1.5 s | 784 | 262 (25.02%) | 1 (0.10%) | 99.87% | 99.90% | 9.36 |
| Forward 1.5 s | 806 | 240 (22.92%) | 1 (0.10%) | 99.88% | 99.90% | 8.57 |
| Later 2 s | 815 | 232 (22.16%) | 0 (0.00%) | 100.00% | 100.00% | 8.29 |
| Standard 2 s | 787 | 258 (24.64%) | 2 (0.19%) | 99.75% | 99.81% | 9.21 |
| 2 s at 85% | 852 | 193 (18.43%) | 2 (0.19%) | 99.77% | 99.81% | 6.89 |
| 3 s at 85% | 853 | 192 (18.34%) | 2 (0.19%) | 99.77% | 99.81% | 6.86 |
| 4 s + later | 869 | 176 (16.81%) | 2 (0.19%) | 99.77% | 99.81% | 6.29 |
| 2 s + later | 902 | 143 (13.66%) | 2 (0.19%) | 99.78% | 99.81% | 5.11 |
| 3 s + later | 897 | 148 (14.14%) | 2 (0.19%) | 99.78% | 99.81% | 5.29 |
| Full 4 s | 938 | 103 (9.84%) | 6 (0.57%) | 99.36% | 99.43% | 3.68 |
| Full 1.5 s | 940 | 102 (9.74%) | 5 (0.48%) | 99.47% | 99.52% | 3.64 |
| Full 1 s | 933 | 110 (10.51%) | 4 (0.38%) | 99.57% | 99.62% | 3.93 |

- The two-window candidate newly answered **113** baseline reviews correctly.
  It deferred one previously correct call and changed no automatic side to
  the opposite side. The same two errors occurred in one video. Reviews fell
  in 25 videos, stayed level in two and increased by one in one video.
- The largest source group (373 serves across 11 videos) contributed 75
  of the 112 net reviews saved. Outside it, reviews fell from 78 to 41 on
  674 serves in 17 videos. The median dropped from 4.5 to 2.5 reviews per
  video across all 28. This concentration limits extrapolation to new sources.
- Extending the 2 s model at 85% with the later window resolved 50 more
  reviews on these data, all in development. The two extra indoor videos
  confirmed the single-window improvement. They did not independently
  demonstrate an incremental benefit from the second window.

## Fixed follow-up comparisons

Each cell shows **automatic matches / reviews / mismatches**. The 79
reviewed indoor serves come from a single additional group. The grass
references include drafts, and the beach game has 13 explicit decisions and
20 retained directions. No Astra-only game enters any of these totals.
The 1,177-marker column includes the 968 development serves once.

| Policy | Indoor (79) | Grass (97) | Beach export (33) | All (1,177) |
| --- | ---: | ---: | ---: | ---: |
| Players + ball 4 s | 75/4/0 | 63/32/2 | 28/5/0 | 881/292/4 |
| Players + ball 1 s | 76/3/0 | 59/36/2 | 28/5/0 | 884/290/3 |
| Players + ball 1.5 s | 76/3/0 | 64/31/2 | 29/4/0 | 877/297/3 |
| Forward 1.5 s | 71/8/0 | 61/34/2 | 26/7/0 | 893/281/3 |
| Later 2 s | 74/5/0 | 62/32/3 | 29/4/0 | 906/268/3 |
| Standard 2 s | 74/5/0 | 60/35/2 | 27/6/0 | 874/299/4 |
| 2 s at 85% | 77/2/0 | 72/23/2 | 28/5/0 | 952/221/4 |
| 3 s at 85% | 77/2/0 | 70/25/2 | 28/5/0 | 951/222/4 |
| 4 s + later | 76/3/0 | 70/24/3 | 29/4/0 | 968/204/5 |
| 2 s + later | 77/2/0 | 74/20/3 | 29/4/0 | 1005/167/5 |
| 3 s + later | 77/2/0 | 71/23/3 | 29/4/0 | 997/175/5 |
| Full 1 s | 78/1/0 | 73/18/6 | 30/3/0 | 1036/131/10 |
| Full 1.5 s | 79/0/0 | 77/14/6 | 30/3/0 | 1047/119/11 |

The candidate adds one disagreement with a manually edited grass marker.
An [earlier visual check](serving-side-external-2026-12-22.md#visual-check-of-the-six-disputed-markers)
suggested the predicted side, but the disagreement still counts. Across
all saved references the candidate has 99.50% agreement among automatic
answers versus 99.55% for the original joint model. The single 2 s model at
85% has four mismatches and 221 reviews. See the
[beach follow-up](serving-side-beach-2026-12-22.md) for label quality.

## Timing sensitivity

We ranked all 420 eligible automatic starts in ten development videos
before pairing 324 with reviewed anchors within one second. Only one of
the largest group's 11 videos appears here. Neither original error is in
the matched subset. The remaining 96 automatic starts contribute to the
last column only, with unknown correctness.

| Policy | Same 324 at reviewed times | At automatic starts | Reviews on all 420 |
| --- | ---: | ---: | ---: |
| Players + ball 4 s | 276/48/0 | 275/49/0 | 107 |
| Players + ball 1 s | 274/50/0 | 266/58/0 | 117 |
| Players + ball 1.5 s | 277/47/0 | 275/49/0 | 108 |
| Forward 1.5 s | 274/50/0 | 264/60/0 | 123 |
| Later 2 s | 274/50/0 | 268/56/0 | 111 |
| Standard 2 s | 277/47/0 | 275/49/0 | 111 |
| 2 s at 85% | 284/40/0 | 282/42/0 | 98 |
| 3 s at 85% | 287/37/0 | 284/40/0 | 92 |
| 4 s + later | 290/34/0 | 286/38/0 | 86 |
| 2 s + later | 297/27/0 | 291/33/0 | 82 |
| 3 s + later | 297/27/0 | 293/31/0 | 79 |
| Full 1 s | 293/30/1 | 297/26/1 | 61 |
| Full 1.5 s | 298/25/1 | 299/24/1 | 59 |

No single window at the original calibration target beat 49 reviews on
the matched automatic starts. The later 2 s window by itself made zero
errors on reviewed development starts but increased these reviews to 56.
Keeping its automatic answers only where the first model deferred made
the reduction more consistent at both timings.

## All 17 single-window refits

Each target column shows **reviews / errors** over 968 reviewed starts,
followed by reviews / errors at the 324 matched automatic starts in
parentheses. Times and shifts are in seconds relative to the supplied
start. The shift moves the expected phases within the sampled span.
The standard 1.5 s window begins at −0.5 s and the forward variant at 0 s.
The standard 2 s and 3 s windows shown above both begin at −0.5 s.
Pairs use 85% on these standard windows or 80% on the original 4 s window,
followed by the later 2 s window at 80%.

| Detector span | Phase shift | 80% | 85% | 90% |
| --- | ---: | ---: | ---: | ---: |
| -1.5 to 2.5 | 0 | 251/2 (49/0) | 188/3 (39/0) | 137/6 (32/0) |
| -0.5 to 1.5 | 0 | 253/2 (49/0) | 191/2 (42/0) | 140/6 (32/0) |
| -1 to 2 | 0 | 253/2 (49/0) | 188/3 (38/0) | 141/5 (30/0) |
| -0.5 to 2.5 | 0 | 253/2 (52/0) | 190/2 (40/0) | 140/6 (33/0) |
| -1.5 to 1.5 | 0 | 248/2 (50/0) | 196/3 (37/0) | 130/6 (30/0) |
| -1 to 1 | 0 | 249/2 (53/0) | 198/4 (40/0) | 149/7 (25/1) |
| 0 to 2 | 0 | 228/2 (59/0) | 191/2 (47/0) | 125/7 (34/1) |
| -0.5 to 1 | 0 | 259/1 (49/0) | 200/4 (38/0) | 146/8 (28/1) |
| 0 to 1.5 | 0 | 232/1 (60/0) | 185/3 (45/1) | 122/7 (34/1) |
| 0 to 1 | 0 | 246/1 (58/0) | 185/5 (46/0) | 122/8 (27/1) |
| -1 to 1 | -0.5 | 240/2 (54/0) | 194/4 (38/0) | 144/8 (27/1) |
| 0 to 2 | 0.5 | 227/0 (56/0) | 166/4 (46/1) | 120/6 (33/2) |
| -2.5 to 3.5 | 0 | 252/2 (49/0) | 189/3 (39/0) | 137/6 (32/0) |
| -2.5 to 1.5 | -1 | 211/2 (52/0) | 177/3 (42/0) | 131/4 (33/1) |
| -2 to 2 | -0.5 | 225/2 (50/0) | 193/3 (32/1) | 145/8 (25/1) |
| -1 to 3 | 0.5 | 245/0 (62/0) | 176/3 (45/0) | 124/7 (28/2) |
| -0.5 to 3.5 | 1 | 242/1 (57/0) | 173/1 (42/1) | 119/4 (22/2) |

## Reproduction and limits

Use the [window study inputs](serving-side-ball-windows-2026-12-22.md#reproduction)
and a reference containing the standalone and recovery predictions. Keep
all inputs and outputs private.

```sh
python scripts/evaluate-serving-side-windows.py --standalone --prepared "$PREPARED" --reference "$REFERENCE" --evidence "$EXPANDED" --automatic "$AUTO_GRIDS" --output "$OUTPUT"
```

The evaluator fits each window on other sources, calibrating cutoffs with
an inner held-source loop. Only 902 development rows were eligible for
fitting and calibration. It saves per-window probabilities, refitted weights
and cutoffs, and both reviewed and automatic decision vectors. The selected
pair is `primary-85+shift80`. The 51 single-window policies and three pairs
reproduced the independent replay for all 968 reviewed and 420 automatic
starts. The original recovery path also reproduced the archived calls for
the baseline and both component windows.

We chose the pair on development after exploring the window and coverage
grid. We fixed the candidate before evaluating the six additional videos.
The combined results describe these recordings. They cannot establish an
error ceiling on new games. The comparison scores serving side at known
or matched starts and omits the separate serve gate. No app behavior changed.

# Serving side from player formation and ball flight

A player detector running twice a second was the most useful addition to the
Android serving-side model. On 968 previously reviewed non-beach serves, a
player-only check recovered 36 correct calls that the current model deferred.
The combined check recovered 38. Neither added an error or changed a previous
automatic answer. The [existing Android policy](../../models/serving-side/android-manifest.json)
remains in production. These are development experiments.

## Baseline and success criterion

The default Maximum coverage encoder feeds three centered temporal heads.
All must accept and agree before the system calls near or far. We reproduced
the [original held-source results](serving-side-precision-iterations-results-2026-10-14.md)
from the frozen logits, checking all 24 source and seed policies against the
saved decisions. Running the shipped refit here would give it access to its
own training data.

The main comparison fixes the 968 known serves, 26 videos and eight source
groups. Precision is correct calls divided by automatic calls. Reviews stay in
the workload denominator. The primary check must reduce reviews, preserve or
raise precision, add no wrong calls and clear 98% precision overall, on each
predicted side, and averaged equally across sources with automatic calls.
This evaluates camera-relative near versus far given a serve. It does not
measure whether a serve happened or whether the app detected a rally.

## Results on held sources

The primary verifier keeps every baseline call. On a review it requires all
three heads to lean the same way, two to pass their original cutoffs and a
tracking model to score that side at least 0.95. Scores express strength of
evidence and have no probability calibration guarantee.

| Method | Correct | Wrong | Review | Precision | Near | Far | Source mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current Android default | 736 | 9 | 223 | 98.79% | 98.89% | 98.70% | 98.49% |
| Two votes with unanimous direction | 807 | 16 | 145 | 98.06% | 98.03% | 98.08% | 97.88% |
| Verify with players | 772 | 9 | 187 | 98.85% | 98.95% | 98.75% | 98.57% |
| Verify with ball | 769 | 10 | 189 | 98.72% | 98.67% | 98.76% | 98.53% |
| **Verify with both, primary** | **774** | **9** | **185** | **98.85%** | **98.94%** | **98.77%** | **98.59%** |
| Primary plus strong disagreement veto | 774 | 9 | 185 | 98.85% | 98.94% | 98.77% | 98.59% |
| Both with only one passing vote and unanimous direction | 790 | 9 | 169 | 98.87% | 98.96% | 98.79% | 98.64% |
| Current scores ranked to match primary workload | 773 | 10 | 185 | 98.72% | 98.93% | 98.53% | 98.32% |

The primary rule recovered 38 calls across 16 videos and all eight groups.
It reduced the number of reviews by 17.0%. All nine original errors survived.
The lighter one-vote condition recovered 54 with zero extra errors on this
sample. At the same workload as the primary rule, simply taking the 38
unanimous reviews with the strongest minimum seed evidence got 37 right and
one wrong. The incremental evidence for tracking over that simple approach
is therefore small. Adding ball evidence to players replaced 14 recoveries
with 16 different ones. It adds a 10 Hz detector for a net gain of two here.

## Can tracking replace the serving head?

Each new model is a regularized logistic classifier trained directly on the
reviewed directions. The initial standalone selector maximized coverage at a
98% inner precision target. Every standalone model missed the pooled target on
held sources. The combined classifier made 30 of its 35 errors on a single
source. Treating the three scores as forced guesses gave 42, 101 and 40 wrong
respectively for player, ball and combined, versus 45 for the mean direction
of the existing heads.

| Standalone input | Correct | Wrong | Review | Precision | Near | Far | Source mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Players, precision selector | 882 | 21 | 65 | 97.67% | 97.06% | 98.26% | 96.78% |
| Ball, precision selector | 325 | 28 | 615 | 92.07% | 95.35% | 88.95% | 97.33% |
| Both, precision selector | 917 | 35 | 16 | 96.32% | 97.18% | 95.52% | 98.17% |
| **Players, 80% coverage target** | **770** | **4** | **194** | **99.48%** | **99.22%** | **99.74%** | **99.42%** |
| Ball, 80% coverage target | 694 | 26 | 248 | 96.39% | 97.94% | 95.00% | 96.93% |
| Both, 80% coverage target | 715 | 2 | 251 | 99.72% | 100.00% | 99.46% | 99.85% |

The 80% policy was an exploratory follow-up. It estimates one threshold
at the 20th percentile of confidence on eligible inner held-source predictions.
The threshold for each outer source was set without that source's scores or
labels. The player-only model got 160 previously reviewed serves right and one
wrong. Of the current model's correct calls, 609 remained correct, 125 went to
review and two became errors. Of nine previous errors, seven went to review,
one was corrected and one persisted. Error counts improved on five recordings
and worsened on two. The weakest source achieved 27 correct out of 28 accepted.

On the 902 currently train-eligible serves alone the current policy had
690 correct, five wrong and 207 reviews. The standalone player policy had
728 correct, four wrong and 170 reviews. Four of the five net errors saved on
the overall comparison came from the two inference-only recordings.

## Using players first and ball tracking for recovery

This follow-up uses the same 968 known serves, held-source predictions and
80% target cutoffs. A recovery assigns a **side** to a serve the player
model deferred. No additional serve or rally is detected in this experiment.

| Player decision | Combined correct | Combined wrong | Combined review | Total |
| --- | ---: | ---: | ---: | ---: |
| Correct | 625 | 0 | 145 | 770 |
| Wrong | 0 | 0 | 4 | 4 |
| Review | 90 | 2 | 102 | 194 |
| Total | 715 | 2 | 251 | 968 |

The combined model deferred all four player errors, along with 145 correct
calls. It also made 92 calls the player model declined, with 90 correct and
two wrong. Both errors were near serves called far in one inference-only
video. Across all 625 automatic calls in common, both models agreed and
were correct. No real disagreement was available to test which model
should win. A synthetic disagreement test covers the proposed override.

| Policy | Correct | Wrong | Manual reviews | Automatic coverage | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Players only | 770 | 4 | 194 | 79.96% | 99.48% |
| Players and ball only | 715 | 2 | 251 | 74.07% | 99.72% |
| Keep player calls, fill reviews with the full combined model | 860 | 6 | 102 | 89.46% | 99.31% |
| Same, prefer combined on automatic disagreement | 860 | 6 | 102 | 89.46% | 99.31% |
| Track the ball only on player reviews | 843 | 5 | 120 | 87.60% | 99.41% |

**Full recovery** fills 92 of 194 reviews (47.4%). Precision on just those
92 is 97.83%. This policy keeps the four original errors. It still requires
the full ball scan because each ball feature includes its rank among
all candidate serves in the recording.

**Selective recovery** runs the ball detector on 194 player reviews, keeps
the original player ranks and ranks ball features only within the reviewed
subset of each video. Fits and cutoffs stay fixed. It fills 74 reviews
(73 correct, one wrong), for 98.65% precision on the extra calls. It needs
7,954 out of 39,683 distinct 10 Hz ball predictions (20.0%) for this cohort.
Changing the rank population moves 23 full-recovery calls back to review
and accepts five others. Both approaches recovered sides in 19 videos
across six source groups. On the 902 training-eligible serves, both retained
the four player errors and introduced no additional errors.

As a check on the value of ball evidence, we kept player calls and filled
the same number of reviews in each video using the most confident remaining
player predictions. At 102 reviews this gave 16 errors versus six with full
recovery. At 120 reviews it gave 11 errors versus five with selective
recovery. These matched counts come from the evaluated policies and are
only a diagnostic. This follow-up used the same development examples as
the first comparison. Validate on new videos before making a default change.

## Sensitivity to automatic start times

The [ball-window follow-up](serving-side-ball-windows-2026-12-22.md)
tests the two recovery policies with reviewed and automatic starts.

We also had frozen automatic Maximum coverage rally starts on ten recordings
covering 390 reviewed serves. We retained 420 of 424 candidates within the
eligible time segments and computed formation ranks on those candidates
before matching. Ordered one-to-one matching within one second yielded 324
pairs. Using the same player-only fits and training-derived coverage thresholds,
both the reviewed and automatic timings yielded 272 correct calls, one error
and 51 reviews (99.63% accepted precision). Ten individual decisions changed.
The 66 unmatched references and 96 unmatched eligible starts are outside this
precision estimate. This subset checks timing sensitivity only.

## Other exploratory controls

These checks followed inspection of the first results. Cells give correct
calls, wrong calls and reviews. The equal-budget ranking pools predictions
across all outer sources and is only a diagnostic. The per-recording rule takes
the strongest 80% of each game's calls, rounded to the nearest serve.

| Control | Players | Ball | Both | Mean of three |
| --- | ---: | ---: | ---: | ---: |
| Fixed 0.95 score, 0.90 for mean | 541 / 1 / 426 | 575 / 13 / 380 | 633 / 0 / 335 | 663 / 1 / 304 |
| Best 745 by pooled confidence | 741 / 4 / 223 | 715 / 30 / 223 | 743 / 2 / 223 | 741 / 4 / 223 |
| Per-recording 80% | 757 / 16 / 195 | 727 / 46 / 195 | 764 / 9 / 195 | — |

Requiring players and ball to agree and one of the two scores to reach 0.95
gave 717 / 2 / 249. Requiring the same between players and the combined
classifier gave 724 / 1 / 243. The per-recording quota exposed a weakness
of player-only scoring on one difficult indoor source, with nine wrong among
45 calls there. Letting the trained threshold send half that source to review
reduced errors to one. Avoid a fixed review quota per game.

## Inputs and limitations

- A 2 Hz player grid uses a 224 by 96 BGR crop and absolute change from the
  preceding half-second. The [formation extractor](../../analysis/serving_side_formation.py)
  summarizes anonymous boxes, lateral position, depth, spread, near/far
  occupancy and their changes over four phases. It produces 288 features.
- The [ball tracker](../../analysis/serving_side_ball_peaks.py) uses peaks
  from overlapping triplets at 10 Hz, a second-order trajectory with missing
  observations and perspective-aware arc fitting. It produces 91 features.
  Eight windows lacked usable trajectory support. All remain in the results.
  Sampling used the nearest video presentation time and bilinear resizing to
  512 by 288 before either detector. This differs from Android pixel sampling.
- Each feature has a within-recording rank alongside its absolute value.
  The [training code](../../analysis/serving_side_tracking.py) standardizes
  on permitted training rows, balances feature blocks, weights each observation
  inversely to the square root of source size and uses L2 strength 0.0003.
  Confidence cutoffs are chosen on inner predictions excluding both the outer
  and inner source. Two inference-only recordings contribute 66 evaluation
  rows and zero examples to new fits or threshold selection.
- No score, side schedule or roster enters either detector. The source of
  each evaluated row was excluded from training its player and ball detectors.
  These localization models were cross-fitted once, outside the nested
  direction fits. Models generating other rows could have seen localization
  annotations from the held source. The existing frozen image encoder can
  also have prior footage exposure. The benchmark uses previously examined
  data and reviewed candidate windows. No protected test set was used.
- The full-development player refit uses a confidence cutoff of 0.86617544
  for the exploratory coverage policy. Reported scores use the eight
  independent outer cutoffs, never refit predictions. Validate on new, fully
  reviewed games, including hard indoor and beach footage, before changing
  the app. A [Pixel 10 Pro benchmark](serving-side-android-timing-2026-12-21.md)
  measures processing time and CPU use. Power remains unmeasured.

## Reproduction

Use the configured private ledger and authorized external evidence directories.
The preparation step verifies all 968 row identities and decisions against the
original reviewed data and checks the seed policy replays. The extraction step
accepts the archived detector graphs named `player-0.onnx` to `player-3.onnx`
and `ball-0.onnx` to `ball-3.onnx`. Each hash and source assignment is pinned.
The first three exports hold out detector folds and the fourth is the refit.
Existing verified grids and peaks can be reused.

```sh
python scripts/evaluate-serving-side-tracking.py --prepare --prepared "$PREPARED"
python scripts/extract-serving-side-tracking.py --prepared "$PREPARED" --graphs "$GRAPHS" --output "$EVIDENCE"
python scripts/evaluate-serving-side-tracking.py --prepared "$PREPARED" --evidence "$EVIDENCE" --output "$RESULTS"
python -m unittest analysis.tests.test_serving_side_tracking analysis.tests.test_serving_side_ball_peaks analysis.tests.test_serving_side_selective_metrics
```

For the timing check, rerun extraction with `--automatic` pointing to frozen
rally JSON files named by recording index and a separate output directory.
Pass that output as `--automatic` during evaluation. The evaluation writes
aggregate and source metrics, paired outcome tables, held-source predictions,
thresholds and plain NumPy refit parameters. Keep these artifacts private.

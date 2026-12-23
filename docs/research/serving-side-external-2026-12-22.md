# Serving-side replay on five additional videos

We ran the nine existing policies on 176 additional serve markers. None of the
five recordings were in the [968-serve study](serving-side-tracking-2026-12-21.md)
or in the shipped Maximum coverage encoder's training or calibration lists.
We kept all models and operating points fixed for evaluation. No production
settings or annotations changed.

The [beach follow-up](serving-side-beach-2026-12-22.md) adds a project export
and separately evaluates the three beach matches from the switch study.

## Which recordings qualified

We matched the [source inventory](source-exposure-inventory-2026-09-23.md)
to the encoder fit, the serving-side study and the current labels by source
identity. The 44 catalog videos break down as follows.

- The original 26 videos provided 968 reviewed serving directions. They included
  11 videos with reviewed project exports.
- Two more indoor videos provided 79 separately reviewed directions. The two
  videos share one source group. Indoor 05 has 39 protected test serves.
  Indoor 03 has 40 clear challenge directions and one excluded unclear marker.
  The separate serving-side reviews are usable even though the rally boundaries
  on Indoor 03 are candidates. Duplicate raw feedback revisions of Indoor 05
  do not constitute new recordings.
- One additional grass export, recording 044, provided 36 markers from a new
  serving-side source. Two drafts, Grass 07 and Grass 11, provided 26 and 35
  markers from sources also represented in development. Grass 11 has partial
  review and excludes three further markers in ignored time.
- Seven further project videos (037 through 043) were training inputs for the
  shipped image encoder. Four candidate videos had no human side or reviewed
  project supervision. Both beach videos were outside the authorized analysis
  scope in the inventory. These 13 videos are excluded.

Source novelty refers to the serving-side study. The indoor group was used in
historical rally model evaluation and Indoor 03 in an older suppression
calibration. These are not untouched tests of the entire app. No result here
was used to tune a model or select a threshold.

## Additional videos, 176 markers

Automatic matches, reviews and mismatches partition all markers. Auto precision
divides matches by automatic calls. After review assumes that each manual
review receives the correct label, leaving automatic mismatches as the only
errors. The remaining error rate is the mismatch count divided by all markers.
For provisional grass labels these columns measure agreement with the saved
reference and cannot establish true accuracy.

| Policy | Automatic matches | Reviews | Automatic mismatches | Auto precision | After review | Reviews/video |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current Android | 150 (85.23%) | 25 (14.20%) | 1 (0.57%) | 99.34% | 99.43% | 5.00 |
| Players only | 135 (76.70%) | 36 (20.45%) | 5 (2.84%) | 96.43% | 97.16% | 7.20 |
| Players + ball | 138 (78.41%) | 36 (20.45%) | 2 (1.14%) | 98.57% | 98.86% | 7.20 |
| Full · 4 s | 155 (88.07%) | 15 (8.52%) | 6 (3.41%) | 96.27% | 96.59% | 3.00 |
| Full · 1.5 s | 156 (88.64%) | 14 (7.95%) | 6 (3.41%) | 96.30% | 96.59% | 2.80 |
| Full · 1 s | 151 (85.80%) | 19 (10.80%) | 6 (3.41%) | 96.18% | 96.59% | 3.80 |
| Selective · 4 s | 153 (86.93%) | 18 (10.23%) | 5 (2.84%) | 96.84% | 97.16% | 3.60 |
| Selective · 1.5 s | 152 (86.36%) | 18 (10.23%) | 6 (3.41%) | 96.20% | 96.59% | 3.60 |
| Selective · 1 s | 148 (84.09%) | 22 (12.50%) | 6 (3.41%) | 96.10% | 96.59% | 4.40 |

## Separately reviewed indoor serves, 79 markers

| Policy | Automatic matches | Reviews | Automatic mismatches | Auto precision | After review | Reviews/video |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current Android | 75 (94.94%) | 4 (5.06%) | 0 (0.00%) | 100.00% | 100.00% | 2.00 |
| Players only | 69 (87.34%) | 10 (12.66%) | 0 (0.00%) | 100.00% | 100.00% | 5.00 |
| Players + ball | 75 (94.94%) | 4 (5.06%) | 0 (0.00%) | 100.00% | 100.00% | 2.00 |
| Full · 4 s | 78 (98.73%) | 1 (1.27%) | 0 (0.00%) | 100.00% | 100.00% | 0.50 |
| Full · 1.5 s | 79 (100.00%) | 0 (0.00%) | 0 (0.00%) | 100.00% | 100.00% | 0.00 |
| Full · 1 s | 78 (98.73%) | 1 (1.27%) | 0 (0.00%) | 100.00% | 100.00% | 0.50 |
| Selective · 4 s | 77 (97.47%) | 2 (2.53%) | 0 (0.00%) | 100.00% | 100.00% | 1.00 |
| Selective · 1.5 s | 77 (97.47%) | 2 (2.53%) | 0 (0.00%) | 100.00% | 100.00% | 1.00 |
| Selective · 1 s | 77 (97.47%) | 2 (2.53%) | 0 (0.00%) | 100.00% | 100.00% | 1.00 |

## Grass markers, 97 across three videos

Of 97 retained grass directions, 21 were manually entered or changed from the
previous model. The other 76 retained an earlier model's answer. Retention
does not prove that a person checked that specific direction. The edited
subset is selected and cannot measure accuracy on all serves.

| Policy | Automatic matches | Reviews | Automatic mismatches | Auto precision | After review | Reviews/video |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current Android | 75 (77.32%) | 21 (21.65%) | 1 (1.03%) | 98.68% | 98.97% | 7.00 |
| Players only | 66 (68.04%) | 26 (26.80%) | 5 (5.15%) | 92.96% | 94.85% | 8.67 |
| Players + ball | 63 (64.95%) | 32 (32.99%) | 2 (2.06%) | 96.92% | 97.94% | 10.67 |
| Full · 4 s | 77 (79.38%) | 14 (14.43%) | 6 (6.19%) | 92.77% | 93.81% | 4.67 |
| Full · 1.5 s | 77 (79.38%) | 14 (14.43%) | 6 (6.19%) | 92.77% | 93.81% | 4.67 |
| Full · 1 s | 73 (75.26%) | 18 (18.56%) | 6 (6.19%) | 92.41% | 93.81% | 6.00 |
| Selective · 4 s | 76 (78.35%) | 16 (16.49%) | 5 (5.15%) | 93.83% | 94.85% | 5.33 |
| Selective · 1.5 s | 75 (77.32%) | 16 (16.49%) | 6 (6.19%) | 92.59% | 93.81% | 5.33 |
| Selective · 1 s | 71 (73.20%) | 20 (20.62%) | 6 (6.19%) | 92.21% | 93.81% | 6.67 |

## Per-video breakdown

Cells give automatic matches / reviews / automatic mismatches. All counts
use the saved references. The first three videos come from groups absent
from serving-side development. The two grass drafts share groups with it.

| Policy | Indoor 05 (39) | Indoor 03 (40) | Grass project 044 (36) | Grass 07 (26) | Grass 11 (35) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current Android | 37 / 2 / 0 | 38 / 2 / 0 | 25 / 10 / 1 | 21 / 5 / 0 | 29 / 6 / 0 |
| Players only | 38 / 1 / 0 | 31 / 9 / 0 | 30 / 6 / 0 | 17 / 9 / 0 | 19 / 11 / 5 |
| Players + ball | 37 / 2 / 0 | 38 / 2 / 0 | 28 / 7 / 1 | 18 / 8 / 0 | 17 / 17 / 1 |
| Full · 4 s | 39 / 0 / 0 | 39 / 1 / 0 | 33 / 2 / 1 | 21 / 5 / 0 | 23 / 7 / 5 |
| Full · 1.5 s | 39 / 0 / 0 | 40 / 0 / 0 | 32 / 3 / 1 | 22 / 4 / 0 | 23 / 7 / 5 |
| Full · 1 s | 39 / 0 / 0 | 39 / 1 / 0 | 33 / 2 / 1 | 19 / 7 / 0 | 21 / 9 / 5 |
| Selective · 4 s | 38 / 1 / 0 | 39 / 1 / 0 | 33 / 3 / 0 | 19 / 7 / 0 | 24 / 6 / 5 |
| Selective · 1.5 s | 38 / 1 / 0 | 39 / 1 / 0 | 32 / 3 / 1 | 21 / 5 / 0 | 22 / 8 / 5 |
| Selective · 1 s | 38 / 1 / 0 | 39 / 1 / 0 | 31 / 4 / 1 | 19 / 7 / 0 | 21 / 9 / 5 |

On the 115 markers from new serving-side sources, the Android baseline gave
100 matches, 14 reviews and one mismatch. Four-second selective recovery gave
110 matches, five reviews and zero mismatches. All three full recovery windows
gave 111 matches, three reviews and one mismatch each.

## Visual check of the six disputed markers

Five disagreements originated in the player decision on Grass 11. The recovery
policies keep automatic player decisions. The sixth occurred when players
deferred a project marker and some recovery policies accepted the wrong side.
First-pass reviewers saw sampled frames without existing directions or model
outputs. A wider look at the project marker resolved the initial uncertainty.
These observations are provisional. They do not replace the references, and
checking disagreements alone cannot validate the remaining markers.

| Video and marker | Saved side | What the footage suggests |
| --- | --- | --- |
| Grass 11 at 01:54.750 | Near | Near player tosses and swings around 01:56, later than the marker. |
| Grass 11 at 06:00.983 | Near | The ball approaches the near-left receiver from the far side. |
| Grass 11 at 06:49.983 | Near | The far-right player serves and the near-left receiver slides to the ball. |
| Grass 11 at 09:22.117 | Near | Near player swings around 09:23.6, later than the marker. |
| Grass 11 at 09:43.983 | Near | The far-side player swings and the near-right receiver passes. |
| Grass project 044 at 04:15.618 | Far | The near team receives around 04:20. The four-second ball window ends around 04:18.1, before the visible serve around 04:19. |

## Original and additional separately reviewed directions, 1,047 serves in 28 videos

This descriptive total combines the original held-source predictions with
the frozen external replay. The 97 grass markers are omitted here. The
two cohorts use different trained weights, so the combined figures do not
estimate performance on an entirely new population.

| Policy | Automatic matches | Reviews | Automatic mismatches | Auto precision | After review | Reviews/video |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current Android | 811 (77.46%) | 227 (21.68%) | 9 (0.86%) | 98.90% | 99.14% | 8.11 |
| Players only | 839 (80.13%) | 204 (19.48%) | 4 (0.38%) | 99.53% | 99.62% | 7.29 |
| Players + ball | 790 (75.45%) | 255 (24.36%) | 2 (0.19%) | 99.75% | 99.81% | 9.11 |
| Full · 4 s | 938 (89.59%) | 103 (9.84%) | 6 (0.57%) | 99.36% | 99.43% | 3.68 |
| Full · 1.5 s | 940 (89.78%) | 102 (9.74%) | 5 (0.48%) | 99.47% | 99.52% | 3.64 |
| Full · 1 s | 933 (89.11%) | 110 (10.51%) | 4 (0.38%) | 99.57% | 99.62% | 3.93 |
| Selective · 4 s | 920 (87.87%) | 122 (11.65%) | 5 (0.48%) | 99.46% | 99.52% | 4.36 |
| Selective · 1.5 s | 922 (88.06%) | 120 (11.46%) | 5 (0.48%) | 99.46% | 99.52% | 4.29 |
| Selective · 1 s | 919 (87.77%) | 124 (11.84%) | 4 (0.38%) | 99.57% | 99.62% | 4.43 |

## All saved references, 1,144 markers in 31 videos

This second total includes the 97 provisional grass directions.

| Policy | Automatic matches | Reviews | Automatic mismatches | Auto precision | After review | Reviews/video |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current Android | 886 (77.45%) | 248 (21.68%) | 10 (0.87%) | 98.88% | 99.13% | 8.00 |
| Players only | 905 (79.11%) | 230 (20.10%) | 9 (0.79%) | 99.02% | 99.21% | 7.42 |
| Players + ball | 853 (74.56%) | 287 (25.09%) | 4 (0.35%) | 99.53% | 99.65% | 9.26 |
| Full · 4 s | 1015 (88.72%) | 117 (10.23%) | 12 (1.05%) | 98.83% | 98.95% | 3.77 |
| Full · 1.5 s | 1017 (88.90%) | 116 (10.14%) | 11 (0.96%) | 98.93% | 99.04% | 3.74 |
| Full · 1 s | 1006 (87.94%) | 128 (11.19%) | 10 (0.87%) | 99.02% | 99.13% | 4.13 |
| Selective · 4 s | 996 (87.06%) | 138 (12.06%) | 10 (0.87%) | 99.01% | 99.13% | 4.45 |
| Selective · 1.5 s | 997 (87.15%) | 136 (11.89%) | 11 (0.96%) | 98.91% | 99.04% | 4.39 |
| Selective · 1 s | 990 (86.54%) | 144 (12.59%) | 10 (0.87%) | 99.00% | 99.13% | 4.65 |

## Reproduction and checks

- Use the eight source folds and the three [registered timing windows](serving-side-ball-windows-2026-12-22.md)
  of 4 seconds (−1.5 to +2.5), 1.5 seconds (−0.5 to +1) and one second (0 to +1).
  Fit the four tracking classifiers only on the 902 eligible development rows.
  The confidence cutoff is the 20th percentile of held-source confidence on
  those rows. The player, four-second joint, 1.5-second joint and one-second
  joint cutoffs are 0.86617544, 0.89720525, 0.87970352 and 0.87193245 respectively.
  Each training fold reproduced its archived probabilities within 1e-10.
- Apply the archived player and ball detectors, using the corresponding
  source-excluded detector on the two related grass drafts and the detector
  refit for the new groups. Sample nearest video presentation times at 2 Hz
  for formation and 10 Hz for ball evidence. Use only the contiguous allowed
  interval containing each anchor. Rank within each video. The standalone joint
  model uses four seconds. Full recovery uses all markers for ball ranks.
  Selective recovery uses only player deferrals. Recomputing its features from
  the restricted detector samples exactly matched the corresponding raw rows.
- Replay the shipped Android Maximum coverage head with its own weights, cached
  image embeddings and newly computed optical-flow features. Check the graph
  against its logit fixture, reconstruct 113 archived embedding windows exactly
  and verify the three-way decision rule on all 968 historical inputs.
  Desktop decoding may differ from device sampling. No device timing was taken.
- Use direction-free task lists until all predictions are written, then join
  the corrected human review decisions and current project or draft directions.
  Check every marker ID and every total. Serving direction is evaluated at the
  supplied start. Missed rallies, spurious detections and the serve gate are
  outside this comparison.

# Serving-side replay on the three beach matches

The [side-switch comparison](side-switch-player-change-2026-12-21.md) used
three beach doubles matches from one tournament. They contain 87 annotated
serves. We ran the same nine [serving-side policies](serving-side-external-2026-12-22.md)
on the same 30 fps videos. The original weights and thresholds stayed fixed.

## Label quality and selection

One game has a project export. We imported the source and the matching
feedback as `recording-045` under `source-group-014` on the challenge split.
The original feedback contains 40 markers before exclusions, with 33 retained
directions. Thirteen were explicitly added or resolved and 20 retained an
earlier model's side. The other two games have only Astra contact annotations.
They remain local research inputs, outside the new import and ledger.

For the three-match comparison we used the previously annotated server and
serve-contact frame. We converted the server to near or far using each match's
recorded end changes. That information was withheld from the classifiers.
The 33 directions in the project agree with all 33 derived contact labels.
The project's switch schedule contributed to that check, so agreement does
not establish independent human verification. The two remaining matches
provided 19 and 35 contacts, respectively.

## Three matches at contact time

The full recovery policies each matched all 87 reference directions. Players
alone had already matched 85, leaving only two cases for recovery. A spot check
of the Android discrepancy in the second match was consistent with a near-side
serve, although the server was outside the frame. The references are unchanged.

| Policy | Automatic matches | Reviews | Automatic mismatches | Auto precision | After review | Reviews/video |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current Android | 79 (90.80%) | 7 (8.05%) | 1 (1.15%) | 98.75% | 98.85% | 2.33 |
| Players only | 85 (97.70%) | 2 (2.30%) | 0 (0.00%) | 100.00% | 100.00% | 0.67 |
| Players + ball | 81 (93.10%) | 6 (6.90%) | 0 (0.00%) | 100.00% | 100.00% | 2.00 |
| Full · 4 s | 87 (100.00%) | 0 (0.00%) | 0 (0.00%) | 100.00% | 100.00% | 0.00 |
| Full · 1.5 s | 87 (100.00%) | 0 (0.00%) | 0 (0.00%) | 100.00% | 100.00% | 0.00 |
| Full · 1 s | 87 (100.00%) | 0 (0.00%) | 0 (0.00%) | 100.00% | 100.00% | 0.00 |
| Selective · 4 s | 86 (98.85%) | 1 (1.15%) | 0 (0.00%) | 100.00% | 100.00% | 0.33 |
| Selective · 1.5 s | 87 (100.00%) | 0 (0.00%) | 0 (0.00%) | 100.00% | 100.00% | 0.00 |
| Selective · 1 s | 86 (98.85%) | 1 (1.15%) | 0 (0.00%) | 100.00% | 100.00% | 0.33 |

## Timing sensitivity

Here each cell gives automatic matches / reviews / automatic mismatches.
Project markers occur a median 0.70 s from the annotated serve contact in
absolute time, with a maximum difference of 4.28 s. Eleven of 33 differ by
more than a second. The same 33 reference directions are used at both times.

| Policy | Project game at contact (33) | At project markers (33) | Matched contacts (68) | At automatic starts (68) |
| --- | ---: | ---: | ---: | ---: |
| Current Android | 26 / 7 / 0 | 25 / 7 / 1 | 61 / 6 / 1 | 63 / 4 / 1 |
| Players only | 33 / 0 / 0 | 29 / 4 / 0 | 67 / 1 / 0 | 62 / 6 / 0 |
| Players + ball | 31 / 2 / 0 | 28 / 5 / 0 | 64 / 4 / 0 | 64 / 4 / 0 |
| Full · 4 s | 33 / 0 / 0 | 30 / 3 / 0 | 68 / 0 / 0 | 68 / 0 / 0 |
| Full · 1.5 s | 33 / 0 / 0 | 30 / 3 / 0 | 68 / 0 / 0 | 68 / 0 / 0 |
| Full · 1 s | 33 / 0 / 0 | 30 / 3 / 0 | 68 / 0 / 0 | 68 / 0 / 0 |
| Selective · 4 s | 33 / 0 / 0 | 30 / 3 / 0 | 67 / 1 / 0 | 68 / 0 / 0 |
| Selective · 1.5 s | 33 / 0 / 0 | 30 / 3 / 0 | 68 / 0 / 0 | 68 / 0 / 0 |
| Selective · 1 s | 33 / 0 / 0 | 30 / 3 / 0 | 67 / 1 / 0 | 68 / 0 / 0 |

We also used the same 99 automatic rally starts as the side-switch replay,
computing all recording ranks before pairing starts and contacts. Matching in
order within one second yielded 19, 17 and 32 pairs, respectively. There were
31 unmatched predictions and 19 unmatched contacts. The matched comparison
cannot measure accuracy on them. Across **all 99 starts**, the full 1 s model
flagged 10 for review and the full 1.5 s model flagged 11. The matched rows
alone would give an overly optimistic impression of the actual review workload.

## Combined comparison including the project export

The [original 31-video comparison](serving-side-external-2026-12-22.md)
plus the 33 project markers gives **1,177 markers across 32 videos**.
This view omits both beach games with only Astra references. Each recording
appears once. The previous 97 grass references retain their original caveats.

| Policy | Automatic matches | Reviews | Automatic mismatches | Auto precision | After review | Reviews/video |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current Android | 911 (77.40%) | 255 (21.67%) | 11 (0.93%) | 98.81% | 99.07% | 7.97 |
| Players only | 934 (79.35%) | 234 (19.88%) | 9 (0.76%) | 99.05% | 99.24% | 7.31 |
| Players + ball | 881 (74.85%) | 292 (24.81%) | 4 (0.34%) | 99.55% | 99.66% | 9.13 |
| Full · 4 s | 1045 (88.79%) | 120 (10.20%) | 12 (1.02%) | 98.86% | 98.98% | 3.75 |
| Full · 1.5 s | 1047 (88.95%) | 119 (10.11%) | 11 (0.93%) | 98.96% | 99.07% | 3.72 |
| Full · 1 s | 1036 (88.02%) | 131 (11.13%) | 10 (0.85%) | 99.04% | 99.15% | 4.09 |
| Selective · 4 s | 1026 (87.17%) | 141 (11.98%) | 10 (0.85%) | 99.03% | 99.15% | 4.41 |
| Selective · 1.5 s | 1027 (87.26%) | 139 (11.81%) | 11 (0.93%) | 98.94% | 99.07% | 4.34 |
| Selective · 1 s | 1020 (86.66%) | 147 (12.49%) | 10 (0.85%) | 99.03% | 99.15% | 4.59 |

## Exploratory comparison including all three beach matches

This alternative uses **1,231 markers across 34 videos**, replacing the project
timing above with the contact timing for that game. No project serve is counted
twice. It combines held-source development scores, external replays and
provisional marker agreement. It is not an independent test-set estimate.

| Policy | Automatic matches | Reviews | Automatic mismatches | Auto precision | After review | Reviews/video |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current Android | 965 (78.39%) | 255 (20.71%) | 11 (0.89%) | 98.87% | 99.11% | 7.50 |
| Players only | 990 (80.42%) | 232 (18.85%) | 9 (0.73%) | 99.10% | 99.27% | 6.82 |
| Players + ball | 934 (75.87%) | 293 (23.80%) | 4 (0.32%) | 99.57% | 99.68% | 8.62 |
| Full · 4 s | 1102 (89.52%) | 117 (9.50%) | 12 (0.97%) | 98.92% | 99.03% | 3.44 |
| Full · 1.5 s | 1104 (89.68%) | 116 (9.42%) | 11 (0.89%) | 99.01% | 99.11% | 3.41 |
| Full · 1 s | 1093 (88.79%) | 128 (10.40%) | 10 (0.81%) | 99.09% | 99.19% | 3.76 |
| Selective · 4 s | 1082 (87.90%) | 139 (11.29%) | 10 (0.81%) | 99.08% | 99.19% | 4.09 |
| Selective · 1.5 s | 1084 (88.06%) | 136 (11.05%) | 11 (0.89%) | 99.00% | 99.11% | 4.00 |
| Selective · 1 s | 1076 (87.41%) | 145 (11.78%) | 10 (0.81%) | 99.08% | 99.19% | 4.26 |

Automatic precision measures agreement among automatic answers. After review
assumes every deferred side is resolved correctly. All outcome percentages use
the entire row population. Full recovery computes joint scores across all
anchors and preserves automatic player answers. Selective recovery recomputes
the ball ranks over player deferrals only. The windows are −1.5 to +2.5 s,
−0.5 to +1 s, and 0 to +1 s. The independent serve gate is outside the
comparison, as in the earlier study.

The Android desktop replay regenerated the 2 Hz image embeddings and the
grayscale motion features. The 87 contact anchors used 1,131 embedding samples.
FP16 storage rounding changed zero calls. The trajectory analysis used the
10 Hz detector and fixed classifiers. Each selective calculation was replayed
using only the ball samples for the corresponding deferrals. No external
references were used for fitting or tuning.

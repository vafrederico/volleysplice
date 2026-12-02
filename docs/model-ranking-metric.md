# Model iteration ranking metric

VolleySplice ranks rally-model iterations by **Padded P/Core R F1** (`F1_padP_coreR`), the same hybrid F1 shown in the review timeline. It rewards covering every second of core human rally play while measuring export bloat against an equally padded human cut.

Always write **Padded P/Core R F1** or `F1_padP_coreR` in reports—an unlabeled `F1` is easily confused with IoU event F1 or unpadded frame F1.

## Definition

For one recording:

- `M` = model's core predicted rally intervals.
- `H` = human core rally intervals.
- `M+` = `M` after adding the configured before/after activity padding, clipping to video bounds, merging overlapping or touching intervals, and joining consecutive intervals separated by a positive gap **strictly less than** `G`.
- `H+` = `H` after applying the **exact same** padding, clipping, merging, and gap-joining steps.
- `|X|` = total union duration of interval set `X`, in seconds.

**Ignored intervals & short-gap joining:**

- Default `G` = **3 seconds**. A joined gap counts as export time; a gap of **exactly `G`** stays a cut. Apply the same `G` to `M+` and `H+` and record it in every evaluation artifact.
- Subtract `ignoredIntervals` from `M+`, `H`, and `H+` **after** padding and gap joining, and **before** measuring any intersection or duration. Never rejoin fragments split by an ignored span, and never treat ignored time as dead-time negatives (predictions inside ignored time are neither true nor false positives).

```text
P_pad  = |M+ intersection H+| / |M+|
R_core = |M+ intersection H | / |H|

F1_padP_coreR = 2 * P_pad * R_core / (P_pad + R_core)
```

If a model exports zero seconds on a recording that has labeled rallies, `P_pad`, `R_core`, and `F1_padP_coreR` are `0`. Recordings with zero core human-label time are invalid for ranking.

## Dataset-level aggregation

Pool numerators and denominators across the exact same set of recordings before computing ratios—never average per-video F1 values (and never let intervals cross video boundaries):

```text
P_pad  = sum_i |M_i+ intersection H_i+| / sum_i |M_i+|
R_core = sum_i |M_i+ intersection H_i | / sum_i |H_i|
```

Compute `F1_padP_coreR` from those pooled `P_pad` and `R_core` values. Per-video F1 values in the UI are diagnostics only.

## Required padding sweep

Every evaluation must report all four symmetric padding cases independently (including `pad-0s` through the same clip/merge/join pipeline):

| Case | Before | After |
| --- | ---: | ---: |
| `pad-0s` | 0 s | 0 s |
| `pad-1s` | 1 s | 1 s |
| `pad-2s` | 2 s | 2 s |
| `pad-3s` | 3 s | 3 s |

For each case, report pooled `P_pad`, pooled `R_core`, `F1_padP_coreR`, padded model export duration, padded human export duration, and their difference.

Declare the target product padding **before** running the comparison and rank strictly on that case; report the other three as sensitivity checks. Never cherry-pick each model's best padding case. Changing the target product padding is a separate, validation-only product decision and must never be chosen per model or from protected-test performance.

## Ranking contract

1. Rank comparable iterations by `F1_padP_coreR` descending on the declared development/validation scope only—keep the protected test split closed until the final gate.
2. Hold recording scope, source groups, gold-label revision, `ignoredIntervals` revision, padding, clipping, and short-gap threshold `G` identical across every compared model.
3. Always report `P_pad`, `R_core`, `F1_padP_coreR`, export durations, and `G` together so you can tell whether a gain came from tighter footage or better core recall.
4. Keep reporting event F1, boundary errors, outcome slices, and predeclared guardrails—they can block promotion, even though `F1_padP_coreR` determines the primary ranking.
5. Never pick a model, decoder, threshold, padding, epoch, or seed from a protected-test score.

# Local analysis output

The Python pipeline writes one immutable directory per run under `$VOLLEYCUT_DATA_ROOT/analyses/<analysis-id>/` (falling back to `data/analyses/` when `VOLLEYCUT_DATA_ROOT` is unset). These directories stay outside Git.

```text
$VOLLEYCUT_DATA_ROOT/analyses/<analysis-id>/
  analysis.json
  court-preview.jpg
  proxy.mp4                 # optional; normalization may live separately
```

`analysis.json` is the handoff format between video analysis and the review UI. All timestamps are floating-point seconds on the normalized proxy.

## Schema v1

```json
{
  "schemaVersion": 1,
  "id": "practice-set-20260807-221500",
  "title": "Practice set",
  "createdAt": "2026-08-08T05:15:00Z",
  "source": {
    "filename": "practice-set.mov",
    "duration": 342.1,
    "width": 1920,
    "height": 1080,
    "fps": 59.94,
    "hasAudio": true
  },
  "assets": { "courtPreviewPath": "court-preview.jpg" },
  "analysis": {
    "method": "court-motion-audio-heuristic-v2",
    "analysisFps": 4,
    "rallyDetector": {
      "highThreshold": 0.46,
      "lowThreshold": 0.25,
      "maxGapSeconds": 0.75,
      "minRallySeconds": 3.0,
      "onsetLeadSeconds": 0.75,
      "endingTailSeconds": 0.0
    },
    "warnings": [],
    "court": {
      "confidence": 0.72,
      "source": "detected-lines",
      "roi": { "x": 0.08, "y": 0.22, "width": 0.84, "height": 0.73 },
      "lines": [{ "x1": 0.1, "y1": 0.7, "x2": 0.9, "y2": 0.7 }]
    }
  },
  "rallies": [
    {
      "id": "R01",
      "start": 24.25,
      "end": 37.5,
      "confidence": 0.76,
      "included": true,
      "evidence": { "motionPeak": 0.88, "audioPeak": 0.64 }
    }
  ],
  "signals": [{ "time": 0, "motion": 0.1, "liveProbability": 0.08 }]
}
```

Trained-model runs use the same layout with `analysis.method: "court-motion-temporal-logistic-v0"`, `analysis.modelSha256`, and `signals[].liveProbability`. The review catalog loads both analyzer families and groups runs by recording and version.

The detector emits only core rally intervals (serve contact to end of live play). Pre-roll and post-roll padding belong to the edit list and never alter these timestamps.

## Compatibility rules

- Reject unknown `schemaVersion` values.
- New optional keys (provenance, decoder, feature config, warnings, evidence, signals) are additive and backward-compatible.
- Rally intervals must be sorted, non-negative, non-overlapping, and within `[0, source.duration]`.
- `confidence` is an uncalibrated score, not a true probability.
- The local API only serves known generated assets and never exposes raw source videos.
- `assets.proxyUrl` is optional; `courtPreviewPath` is relative to the analysis directory (an API layer may rewrite it to a URL).

# Source video intake

This directory is the repo-local fallback when `VOLLEYCUT_DATA_ROOT` is not set. Keep durable datasets outside Git under `$VOLLEYCUT_DATA_ROOT/raw/` (on this machine, `/mnt/freenas/volleycut/raw/`).

Git ignores video files because they are large and may contain private or youth footage. Only this README and `.gitkeep` are tracked.

Suggested folder layout:

```text
data/videos/
  indoor/
  grass/
  beach/
  metadata.csv
```

Leave original recordings untouched. Put generated proxies in `data/proxies/`, and track provenance, training consent, capture conditions, and annotations separately.

Use `python -m analysis normalize` to create a constant-frame-rate analysis master and its SHA-256 provenance sidecar. Store rally labels and leakage-safe recording groups in a manifest—start from `analysis/examples/dataset.example.json` or run `python -m analysis init-manifest`. Never label a variable-frame-rate original and then silently train on a transcoded proxy.

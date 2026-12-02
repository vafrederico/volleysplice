# Production editor snapshot for the lab

This folder holds a standalone copy of the `RallyDesk` editor from `prod/src/App.tsx` for use in the local research lab. The production web app never imports files from here. `snapshot.json` lists every copied file, its original and copied hashes, and the intentional lab adaptations.

## How the lab hooks in

- Instead of calling the production project-loading hook, the lab passes in a `ReadyDesignReview` object directly. The copied `project-store.ts` and `useDesignReview.ts` files are stripped down to types only.
- Drafts, undo histories, layout preferences, and tutorials use lab-specific storage keys so they stay separate from production browser data.
- Wrap the editor in `.production-lab-root`. Give each recording/model configuration its own project and analysis ID, and pass that ID as the React `key` on `RallyDesk` so edits stay isolated per configuration. Keep the `review` object and `saveDraft` callback stable while mounted.
- `RallyDesk` accepts a `labTools` render prop receiving a single `RallyDeskLabTools` object (`{ draft, applyDraft, seek, playSourceRange, selectedCutId, currentTime }`). Calling `applyDraft` goes through normal editor state and undo history. `labTools` renders above the video in the review workspace while leaving trim, split, keep/remove, serve, score, and preview controls intact.
- Playback works directly from a NAS video URL without loading the full file as a browser `File`, though production MP4 export still needs an attached local source file.

## Refreshing the snapshot

Run `node scripts/snapshot-production-lab-editor.mjs` to re-copy the editor and its two logo assets. Because this overwrites copied files, update the script's adaptations if you modify the lab editor itself. Dependency discovery follows the type-only stubs, removes stale files from older snapshots, and never edits files under `prod/`.

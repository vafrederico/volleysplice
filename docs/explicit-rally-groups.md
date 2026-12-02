# Explicit rally groups

Feedback/project JSON stays `volleycut-model-feedback` **version 3**, adding an optional field **`corrections.correctedRanges[].editableGroupId`** to track explicit editing identity. It lives on the range itself—separate from `corrections.ui`, reviewed IDs, confidence, scores, suppression touch tracking, and export geometry. Selecting a rally clears cleanup selection so an overlapping cleanup suggestion can't hijack a split part's Keep/Remove button.

- **Android:** local draft version **10** stores `editableGroupId` on `cuts[]`.
- **Web:** local draft version is unchanged; range parsing, persistence, undo/redo, editor reconstruction, and feedback export relay the field.
- **iOS:** local draft version **8** stores the same optional field (absent = legacy grouping; present invalid value including `null` fails decoding).

Shared synthetic fixture: [`tests/fixtures/explicit-rally-groups.json`](../tests/fixtures/explicit-rally-groups.json) (no media). Overlay `correctedRanges` on a synthetic v3 archive: all four ranges must stay independently selectable even when padding merges them into one export clip, and invalid values (including `null`) must fail import.

## Wire and editing rules

- **Legacy compatibility:** Absence means legacy grouping. Never infer explicit groups from touched, reviewed, excluded, trimmed, or manual cuts in old drafts.
- **Token format:** Must match `[A-Za-z0-9][A-Za-z0-9._:-]{0,127}` (1–128 ASCII chars). Treat it as an opaque token—never a cut ID, display number, timestamp, source ID, or path. Android generates `split:<uuid>`, but consumers must not parse that prefix.
- **Limits & ID uniqueness:**
  - At most **2,048** corrected ranges may carry `editableGroupId`.
  - Every participating cut needs a unique, nonblank ID of at most **256 UTF-16 code units**.
  - Range origins stay strictly `cached-label` (mapped to `INFERRED` on Android) or `manual`; mixed-origin members in one group are allowed.
  - Web draft parsing and web/iOS split ID allocation require uniqueness across **all cuts and ignored intervals** (including unassigned/excluded cuts, skipping occupied numbered IDs with no timestamp fallback). Score-marker IDs and tombstones have their own namespace, and opaque group tokens don't reserve cut IDs.
  - Web split preflights member counts and IDs before mutating state/history/storage and explains any rejection. Splitting an assigned cut adds 1 member; splitting an unassigned cut adds 2 (excluded members still count). Unassigned legacy cuts exceeding limits stay untouched until an action assigns them an explicit group—never shorten or renumber legacy IDs to make a split fit.
- **Grouping & selection:** Matching nonempty tokens belong to the same editable group regardless of inclusion, padding, trims, confidence, review state, or score markers. Distinct tokens (or explicit vs. absent) never auto-merge. Unassigned cuts keep legacy connectivity/serve/confidence grouping. While paused, the player keeps the selected explicit group even across overlapping padding; during playback it follows the playhead.
- **Splitting:** Partitions all cuts in the selected group by core start at the split point: left cuts get one fresh token, right cuts get another. The left cut keeps its ID; only the new right cut gets a fresh ID. Repeated splits partition only the selected group, never its siblings.
- **Removing & deleting:** Removing a part from output only toggles inclusion. Deleting a cut removes its inline membership with no stale references—never copy its metadata to another cut or renumber IDs. A singleton group stays explicit even after its sibling is deleted.
- **Full user-confirmed reset (**Reset project changes / Start this review over**):** Restores saved model geometry and order without rerunning inference, clearing explicit groups, trims, keep/remove states, split children, and all manual additions (split or unsplit). Ordinary edits, saves, relinks, and export/import preserve explicit groups. Web undo/redo restores and re-clears split metadata across a reset (Android has no review undo/redo). The `fullReset` fixture checks trimmed `[12, 18]` split parts returning to `[10, 20]`, an unrelated model range staying intact, and a manual explicit addition disappearing.
- **Export independence:** Final export ignores `editableGroupId`—normal padding, overlap merging, ignored-range subtraction, suppression, and joining positive gaps strictly below the configured join-gap threshold (default `3 s`) apply unchanged. Keeping both halves produces the same export clip; removing one exports only the kept half's padded range without clipping padding at group boundaries.

## UI envelope & platform notes

- Because `editableGroupId` sits outside `corrections.ui`, splitting never touches future UI schemas or chapter options. On reset, preserve the opaque `portableUi` envelope (`resetProjectReview` already keeps it) while resetting supported edits—keep unknown UI versions, objects, arrays, and nulls intact (aligns with Android PR19 opaque preservation and web PR14 `1d079cab58607aec3fcaa2456e77727cbf59c872`).
- Older consumers may drop the field. Web preserves it through import/export and editor reconstruction without adopting Android's connectivity-based grouping.
- On iOS, model-range restore clears explicit groups and manual additions while preserving immutable original IDs and score corrections; selecting a rally clears cleanup selection, automatic cleanup suggestions never replace explicit rally Keep/Remove buttons, and **Review cleanup** still opens its dedicated controls. Portable core tests cover all grouping/split/reset/limit cases; Xcode UI and physical-device playback/relink/MP4 checks remain separate integration tests.

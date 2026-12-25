package com.volleycut.nativeanalysis

import android.content.Context
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

internal sealed interface EditorDraftLoadResult {
    data object Missing : EditorDraftLoadResult
    data class Restored(val draft: EditorDraft) : EditorDraftLoadResult
    data object Unreadable : EditorDraftLoadResult
}

internal class UnreadableEditorDraftException : IllegalStateException(
    "Saved edits could not be restored. They have been preserved. Recover or reset the review before replacing them.",
)

internal class EditorDraftSaveException(cause: Throwable) : java.io.IOException(
    "Edits could not be saved. Free device storage and retry, or export a project backup before leaving this review.", cause,
)

internal class EditorDraftStore(filesDir: File, private val seed: EditorSeed) {
    constructor(context: Context, seed: EditorSeed) : this(context.filesDir, seed)

    private val directory = File(filesDir, "editor-drafts")
    private val target = File(directory, "${seed.sourceRevision}.json")
    // Include app storage: debug/release and test stores may share source hashes.
    // Normalizing this identity does no disk IO.
    val sessionKey: String = target.absoluteFile.normalize().path

    @Synchronized
    fun load(): EditorDraftLoadResult = try {
        // notExists fails closed when existence cannot be determined (for example,
        // a permission error). A non-directory parent is not a missing draft.
        if (directory.exists() && !directory.isDirectory) {
            EditorDraftLoadResult.Unreadable
        } else if (Files.notExists(target.toPath())) {
            EditorDraftLoadResult.Missing
        } else {
            decode(JSONObject(target.readText()))
                ?.takeIf { it.sourceRevision == seed.sourceRevision }
                ?.let(EditorDraftLoadResult::Restored)
                ?: EditorDraftLoadResult.Unreadable
        }
    } catch (_: Exception) {
        EditorDraftLoadResult.Unreadable
    }

    @Synchronized
    fun save(draft: EditorDraft) {
        // Check on disk even for a new store instance (imports and relinking also
        // write drafts). Only an explicit reset may discard an unreadable record.
        if (load() == EditorDraftLoadResult.Unreadable) throw UnreadableEditorDraftException()
        runCatching {
            directory.mkdirs()
            val temporary = File(directory, "${target.name}.tmp")
            temporary.writeText(encode(draft).toString())
            try {
                Files.move(
                    temporary.toPath(), target.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE,
                )
            } catch (_: Exception) {
                Files.move(temporary.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
        }.onFailure { throw EditorDraftSaveException(it) }
    }

    fun clear() {
        if (target.exists() && !target.delete()) Log.w(TAG, "Could not delete ${target.name}")
    }

    /** Called only after the user confirms discarding the unreadable review. */
    @Synchronized
    fun resetUnreadable(): EditorDraftLoadResult = try {
        // A retry may now succeed; do not discard edits that can be restored.
        if (load() == EditorDraftLoadResult.Unreadable) Files.deleteIfExists(target.toPath())
        load()
    } catch (_: Exception) {
        EditorDraftLoadResult.Unreadable
    }

    private fun encode(draft: EditorDraft) = JSONObject().apply {
        ExplicitRallyGroups.validate(draft.cuts)
        put("version", draft.version)
        put("sourceRevision", draft.sourceRevision)
        put("updatedAtMs", draft.updatedAtMs)
        put("beforePaddingMs", draft.beforePaddingMs)
        put("afterPaddingMs", draft.afterPaddingMs)
        put("joinGapMs", draft.joinGapMs)
        put("pendingManualStartMs", draft.pendingManualStartMs ?: JSONObject.NULL)
        put("pendingIgnoreStartMs", draft.pendingIgnoreStartMs ?: JSONObject.NULL)
        put("ignoreReason", draft.ignoreReason)
        put("finalPreviewEnabled", draft.finalPreviewEnabled)
        put("playbackRate", draft.playbackRate.toDouble())
        put("confidenceReviewThreshold", draft.confidenceReviewThreshold.toDouble())
        put("reviewedCutIds", JSONArray(draft.reviewedCutIds.sorted()))
        put("selectedSuppressionPolicy", draft.selectedSuppressionPolicy.wireName)
        put("suppressionInitialBehavior", draft.suppressionInitialBehavior.wireName)
        put("suppressionDecisionOverrides", JSONObject().apply {
            draft.suppressionDecisionOverrides.toSortedMap().forEach { (id, decision) ->
                put(id, decision.wireName)
            }
        })
        put("suppressionScopeOverrides", JSONObject().apply {
            draft.suppressionScopeOverrides.toSortedMap().forEach { (id, scope) ->
                put(id, scope.wireName)
            }
        })
        put("userTouchedCutIds", JSONArray(draft.userTouchedCutIds.sorted()))
        put("suppressionContractVersion", draft.suppressionContractVersion)
        put("scoreTracking", ScoreTrackingJson.encode(draft.scoreTracking))
        put("renderScoreOverlay", draft.renderScoreOverlay)
        put("renderScoreTimeline", draft.renderScoreTimeline)
        put("fadeScoreOverlay", draft.fadeScoreOverlay)
        put("fadeScoreOverlayExplicit", draft.fadeScoreOverlayExplicit)
        draft.portableUi?.let { put("portableUi", PortableReviewPreferences.validate(JSONObject(it), draft.cuts, false)) }
        put("cuts", JSONArray().apply {
            draft.cuts.forEach { cut -> put(JSONObject().apply {
                put("id", cut.id)
                put("coreStartMs", cut.coreStartMs)
                put("coreEndMs", cut.coreEndMs)
                put("keepStartMs", cut.keepStartMs)
                put("keepEndMs", cut.keepEndMs)
                put("confidence", cut.confidence.toDouble())
                put("included", cut.included)
                put("origin", cut.origin.name)
                put("agreement", cut.agreement ?: JSONObject.NULL)
                cut.editableGroupId?.let { put("editableGroupId", it) }
            }) }
        })
        put("ignoredIntervals", JSONArray().apply {
            draft.ignoredIntervals.forEach { interval -> put(JSONObject().apply {
                put("id", interval.id)
                put("startMs", interval.startMs)
                put("endMs", interval.endMs)
                put("reason", interval.reason)
            }) }
        })
    }

    private fun decode(json: JSONObject): EditorDraft? {
        val persistedVersion = json.optInt("version")
        if (persistedVersion !in 1..EDITOR_DRAFT_VERSION) return null
        val cutsJson = json.optJSONArray("cuts") ?: return null
        val cuts = buildList {
            for (index in 0 until cutsJson.length()) {
                val item = cutsJson.getJSONObject(index)
                add(EditableCut(
                    id = item.getString("id"),
                    coreStartMs = item.getLong("coreStartMs"),
                    coreEndMs = item.getLong("coreEndMs"),
                    keepStartMs = item.getLong("keepStartMs"),
                    keepEndMs = item.getLong("keepEndMs"),
                    confidence = item.getDouble("confidence").toFloat(),
                    included = item.getBoolean("included"),
                    origin = CutOrigin.valueOf(item.getString("origin")),
                    agreement = item.optNullableString("agreement"),
                    editableGroupId = ExplicitRallyGroups.decode(item),
                ))
            }
        }
        ExplicitRallyGroups.validate(cuts)
        val ignoredJson = json.optJSONArray("ignoredIntervals") ?: JSONArray()
        val ignored = buildList {
            for (index in 0 until ignoredJson.length()) {
                val item = ignoredJson.getJSONObject(index)
                add(IgnoredSourceInterval(
                    id = item.getString("id"),
                    startMs = item.getLong("startMs"),
                    endMs = item.getLong("endMs"),
                    reason = item.getString("reason"),
                ))
            }
        }
        val overridesJson = json.optJSONObject("suppressionDecisionOverrides") ?: JSONObject()
        val overrides = buildMap {
            overridesJson.keys().forEach { id ->
                SuppressionDecision.fromWireName(overridesJson.optString(id))?.let { put(id, it) }
            }
        }
        val scopeOverridesJson = json.optJSONObject("suppressionScopeOverrides") ?: JSONObject()
        val scopeOverrides = buildMap {
            scopeOverridesJson.keys().forEach { id ->
                SuppressionScope.fromWireName(scopeOverridesJson.optString(id))
                    .takeIf { it != SuppressionScope.WHOLE_RALLY }
                    ?.let { put(id, it) }
            }
        }
        val touchedJson = json.optJSONArray("userTouchedCutIds") ?: JSONArray()
        val reviewedJson = json.optJSONArray("reviewedCutIds") ?: JSONArray()
        val restoredScore = if (persistedVersion >= 6 && json.has("scoreTracking")) {
            // A failed decode must not let the next autosave erase the user's matches and scores.
            ScoreTrackingJson.decode(json.getJSONObject("scoreTracking"), seed.durationMs) ?: return null
        } else null
        val scoreTracking = ScoreReducer.seedModelMarkers(
            restoredScore ?: ScoreTracking(enabled = seed.scoreTrackingInitiallyEnabled),
            seed.servingSide,
            seed.sideSwitch,
            seed.sideSwitchEnabled,
        )
        val draft = EditorDraft(
            sourceRevision = json.getString("sourceRevision"),
            updatedAtMs = json.optLong("updatedAtMs"),
            beforePaddingMs = json.optLong("beforePaddingMs", DEFAULT_BEFORE_PADDING_MS),
            afterPaddingMs = json.optLong("afterPaddingMs", DEFAULT_AFTER_PADDING_MS),
            joinGapMs = if (persistedVersion >= 2) {
                json.optLong("joinGapMs", DEFAULT_JOIN_GAP_MS)
            } else DEFAULT_JOIN_GAP_MS,
            pendingManualStartMs = json.optNullableLong("pendingManualStartMs"),
            pendingIgnoreStartMs = json.optNullableLong("pendingIgnoreStartMs"),
            ignoreReason = json.optString("ignoreReason", "non-game-content"),
            finalPreviewEnabled = json.optBoolean("finalPreviewEnabled"),
            playbackRate = json.optDouble("playbackRate", 1.0),
            confidenceReviewThreshold = json.optDouble("confidenceReviewThreshold", .7).toFloat(),
            reviewedCutIds = buildSet {
                for (index in 0 until reviewedJson.length()) add(reviewedJson.getString(index))
            },
            cuts = cuts,
            ignoredIntervals = ignored,
            selectedSuppressionPolicy = SuppressionPolicyEngine.Policy.fromWireName(
                json.optString("selectedSuppressionPolicy", "none"),
            ),
            suppressionInitialBehavior = SuppressionInitialBehavior.fromWireName(
                json.optString("suppressionInitialBehavior", "disable-initially"),
            ),
            suppressionDecisionOverrides = overrides,
            suppressionScopeOverrides = scopeOverrides,
            userTouchedCutIds = buildSet {
                for (index in 0 until touchedJson.length()) add(touchedJson.getString(index))
            },
            suppressionContractVersion = json.optString(
                "suppressionContractVersion",
                FeatureSchema.SUPPRESSION_POLICY_CONTRACT_VERSION,
            ),
            scoreTracking = scoreTracking,
            fadeScoreOverlay = json.optBoolean("fadeScoreOverlay", false),
            fadeScoreOverlayExplicit = json.optBoolean("fadeScoreOverlayExplicit", json.has("fadeScoreOverlay")),
            portableUi = if (json.has("portableUi")) {
                PortableReviewPreferences.validate(json.get("portableUi"), cuts, false).toString()
            } else null,
            renderScoreOverlay = if (persistedVersion >= 6) {
                json.optBoolean("renderScoreOverlay", true)
            } else true,
            renderScoreTimeline = if (persistedVersion >= 7) {
                json.optBoolean("renderScoreTimeline", true)
            } else if (persistedVersion >= 6) {
                json.optBoolean("renderScoreOverlay", true)
            } else true,
        )
        return EditorMath.reconcileTouchedCuts(draft, seed).takeIf { validate(it) }
    }

    private fun validate(draft: EditorDraft): Boolean =
        draft.beforePaddingMs in 0..MAX_PADDING_MS &&
            draft.afterPaddingMs in 0..MAX_PADDING_MS &&
            draft.joinGapMs in 0..MAX_JOIN_GAP_MS &&
            draft.playbackRate.isFinite() && draft.playbackRate in .25..8.0 &&
            draft.confidenceReviewThreshold in 0f..1f &&
            draft.suppressionContractVersion == FeatureSchema.SUPPRESSION_POLICY_CONTRACT_VERSION &&
            ScoreTrackingJson.validate(draft.scoreTracking, seed.durationMs) &&
            draft.userTouchedCutIds.all { id -> draft.cuts.any { it.id == id } } &&
            draft.reviewedCutIds.all { id -> draft.cuts.any { it.id == id } } &&
            draft.cuts.all { cut ->
                cut.keepStartMs in seed.gameStartMs..cut.coreStartMs &&
                    cut.coreStartMs < cut.coreEndMs &&
                    cut.coreEndMs <= cut.keepEndMs &&
                    cut.keepEndMs <= seed.gameEndMs &&
                    (cut.agreement == null || RallyModels.isValidAgreement(cut.agreement))
            } &&
            draft.ignoredIntervals.all { it.startMs in 0 until it.endMs && it.endMs <= seed.durationMs }

    private fun JSONObject.optNullableLong(key: String): Long? =
        if (!has(key) || isNull(key)) null else getLong(key)

    private fun JSONObject.optNullableString(key: String): String? =
        if (!has(key) || isNull(key)) null else getString(key)

    companion object {
        private const val TAG = "VolleySpliceEditor"

        fun relink(context: Context, oldSeed: EditorSeed, newSeed: EditorSeed) {
            relink(context.filesDir, oldSeed, newSeed)
        }

        internal fun relink(filesDir: File, oldSeed: EditorSeed, newSeed: EditorSeed) {
            val oldDraft = when (val restored = EditorDraftStore(filesDir, oldSeed).load()) {
                EditorDraftLoadResult.Missing -> return
                is EditorDraftLoadResult.Restored -> restored.draft
                EditorDraftLoadResult.Unreadable -> error(
                    "Saved edits could not be restored. They have been preserved. Recover or reset the review before re-linking the video.",
                )
            }
            EditorDraftStore(filesDir, newSeed).save(oldDraft.copy(
                sourceRevision = newSeed.sourceRevision,
                updatedAtMs = System.currentTimeMillis(),
            ))
        }
    }
}

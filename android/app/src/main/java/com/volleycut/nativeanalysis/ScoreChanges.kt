package com.volleycut.nativeanalysis

import org.json.JSONArray
import org.json.JSONObject

internal data class BoardStyle(
    val rows: Int = 1, val size: Int = 100, val showSets: Boolean = true,
    val colors: List<String> = listOf("#d9342b","#ffffff","#2367c9","#ffffff","#20292b","#ffffff","#ffffff","#121517"),
) {
    fun color(index: Int): Long = 0xff000000L or colors[index].drop(1).toLong(16)
    fun teamColor(team: ScoreTeamId) = color(if (team == ScoreTeamId.TEAM_1) 0 else 2)
    fun teamText(team: ScoreTeamId) = color(if (team == ScoreTeamId.TEAM_1) 1 else 3)

    fun valid() = rows in 1..2 && size in 75..160 && size % 5 == 0 &&
        colors.size == 8 && colors.all { it.matches(Regex("#[0-9a-fA-F]{6}")) }
}

internal data class ScoreChange(
    val id: String, val timestampMs: Long, val kind: String,
    val rallyId: String? = null,
    val team1Score: Int = 0, val team2Score: Int = 0, val nearTeam: Int = 1,
    val winner: Int = 0, val trackSets: Boolean = false,
    val team1Sets: Int = 0, val team2Sets: Int = 0,
    val team1Name: String = "", val team2Name: String = "",
    val style: BoardStyle = BoardStyle(),
) {
    fun valid(duration: Long) = id.isNotBlank() && timestampMs in 0..duration &&
        (rallyId == null || rallyId.isNotBlank()) &&
        kind in listOf("match","set","correction") && nearTeam in 1..2 && winner in 0..2 &&
        (kind != "match" || (team1Name.isNotBlank() && team2Name.isNotBlank())) &&
        listOf(team1Score,team2Score,team1Sets,team2Sets).all { it in 0..9999 } && style.valid()

    fun label() = when (kind) {
        "correction" -> "Correction · $team1Score–$team2Score"
        "set" -> "New set · $team1Score–$team2Score"
        else -> "$team1Name vs $team2Name · $team1Score–$team2Score"
    }

    fun json() = JSONObject().apply {
        put("id",id); put("kind",kind); put("timestamp",timestampMs / 1000.0); put("rallyId",rallyId)
        put("team1Score",team1Score); put("team2Score",team2Score)
        if (kind != "correction") { put("nearTeam",nearTeam); put("trackSets",trackSets) }
        if (kind == "set") put("winner",winner)
        if (kind == "match") {
            put("team1Name",team1Name); put("team2Name",team2Name)
            put("team1Sets",team1Sets); put("team2Sets",team2Sets)
            put("style",JSONObject().put("size",style.size).put("rows",style.rows)
                .put("showSets",style.showSets).put("colors",JSONArray(style.colors)))
        }
    }
}

internal data class ScoreContext(
    val match: ScoreChange, val latest: ScoreChange?, val sides: ScoreChange?,
    val set: Int, val wins: List<Int>, val trackedByLaterSet: Boolean, val nearTeam: Int,
) {
    val trackSets get() = trackedByLaterSet || sides?.trackSets == true
}
internal fun ScoreTracking.contextAt(time: Long): ScoreContext {
    var match = ScoreChange("start", 0, "match", team1Name = team1Name, team2Name = team2Name)
    var latest: ScoreChange? = null
    var sides: ScoreChange? = null
    var set = 1
    var wins = mutableListOf(0, 0)
    var trackedByLaterSet = false
    for (event in scoreChanges.sortedBy { it.timestampMs }) {
        // Only the decision to track sets reaches back. Wins still start at their boundary.
        if (event.timestampMs > time) {
            if (event.kind == "match") break
            if (event.kind == "set" && event.trackSets) {
                trackedByLaterSet = true
                break
            }
            continue
        }
        latest = event
        if (event.kind == "correction") continue
        sides = event
        if (event.kind == "match") {
            match = event
            wins = mutableListOf(event.team1Sets, event.team2Sets)
            set = 1 + wins.sum()
        } else {
            if (event.winner > 0) wins[event.winner - 1]++
            set++
        }
    }
    val start = sides?.timestampMs ?: -1L
    val flips = sideSwitchMarkers.count { it.timestampMs > start && it.timestampMs <= time }
    return ScoreContext(match, latest, sides, set, wins, trackedByLaterSet,
        1 + ((sides?.nearTeam ?: 1) - 1 + flips) % 2)
}

internal fun ScoreTracking.replacing(change: ScoreChange): ScoreTracking = copy(
    scoreChanges = (scoreChanges.filterNot { it.timestampMs == change.timestampMs || it.id == change.id } + change).sortedBy { it.timestampMs },
    team1Name = if (change.timestampMs == 0L && change.kind == "match") change.team1Name else team1Name,
    team2Name = if (change.timestampMs == 0L && change.kind == "match") change.team2Name else team2Name,
)

internal fun ScoreChange.anchorIn(rallies: List<EditableRallyGroup>): EditableRallyGroup? {
    if (timestampMs == 0L) return rallies.firstOrNull()
    return rallies.singleOrNull { it.coreStartMs == timestampMs && (rallyId == null || rallyId in it.cutIds) }
}

internal fun ScoreTracking.changeAt(rally: EditableRallyGroup, first: Boolean): ScoreChange? =
    scoreChanges.firstOrNull {
        if (it.timestampMs == 0L) first
        else it.timestampMs == rally.coreStartMs && (it.rallyId == null || it.rallyId in rally.cutIds)
    }

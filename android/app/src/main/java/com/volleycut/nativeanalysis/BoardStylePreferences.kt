package com.volleycut.nativeanalysis

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject

/** Device defaults for future matches. Team names and set visibility belong to the match. */
internal object BoardStylePreferences {
    const val KEY = "scoreboard-style"

    private fun storage(context: Context) =
        context.getSharedPreferences(DISPLAY_SETTINGS_PREFERENCES, Context.MODE_PRIVATE)

    fun load(context: Context): BoardStyle = decode(storage(context).getString(KEY, null))

    fun saveChange(context: Context, before: BoardStyle, after: BoardStyle, reset: Boolean = false) {
        val encoded = encodeChange(before, after, reset) ?: return
        storage(context).edit().putString(KEY, encoded).apply()
    }

    fun encodeChange(before: BoardStyle, after: BoardStyle, reset: Boolean = false): String? {
        val explicitReset = reset && after.copy(showSets = true) == BoardStyle()
        if (!after.valid() || (!explicitReset && before.copy(showSets = after.showSets) == after)) return null
        return JSONObject().put("rows", after.rows).put("size", after.size)
            .put("colors", JSONArray(after.colors)).toString()
    }

    fun decode(value: String?): BoardStyle {
        if (value == null) return BoardStyle()
        return runCatching {
            val data = JSONObject(value)
            val colors = data.getJSONArray("colors")
            BoardStyle(
                rows = data.getInt("rows"), size = data.getInt("size"),
                colors = List(colors.length()) { colors.getString(it) },
            ).takeIf { it.valid() }
        }.getOrNull() ?: BoardStyle()
    }
}

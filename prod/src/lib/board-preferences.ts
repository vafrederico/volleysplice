import { defaultBoardStyle, validBoardStyle, type BoardStyle } from "./score-changes.ts";

const key = "volleycut:scoreboard-appearance:v1";

// Copy only presentation fields. Set visibility and team identities belong to the match.
export function preferredBoardStyle(storage: Pick<Storage, "getItem"> | null): BoardStyle | undefined {
  try {
    const raw = storage?.getItem(key);
    if (!raw) return;
    const { rows, size, colors } = JSON.parse(raw);
    const style = { rows, size, colors, showSets: defaultBoardStyle.showSets };
    if (validBoardStyle(style)) return style;
  } catch {
    // Storage may be restricted or contain an unreadable preference.
  }
}

export function rememberBoardStyle(
  storage: Pick<Storage, "setItem"> | null,
  previous: BoardStyle,
  style: BoardStyle,
  reset: boolean,
) {
  const { rows, size, colors } = style;
  if (!reset && rows === previous.rows && size === previous.size &&
      colors.every((color, i) => color === previous.colors[i])) return;
  try {
    storage?.setItem(key, JSON.stringify({ rows, size, colors }));
  } catch {
    // The applied match style still travels with the project.
  }
}

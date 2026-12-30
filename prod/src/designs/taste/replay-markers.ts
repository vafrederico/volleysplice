type Marker = { ratio: number; player: string; action: string; event: { p: string } };

// Keep the stem on the exact contact. Labels can slide along their own
// width, but the stem must still meet the label. Allocate each side separately.
export function placeMarkers(markers: Marker[], width: number, initialNear: readonly string[]) {
  const edges: number[][] = [[], []];
  const placements = markers.map(({ ratio, player, action, event }) => {
    // The original roster includes a placeholder for each team's unknown
    // server. Like named players, they stay on the same row after switches.
    const above = !initialNear.includes(event.p);
    const x = ratio * width;
    const size = Math.min(width, 19 + Math.ceil(action.length * 5.4) + Math.min(52, player.length * 7));
    const centered = Math.max(0, Math.min(width - size, x - size / 2));
    const latest = Math.min(x - 4, width - size);
    const lanes = edges[above ? 0 : 1];
    let lane = lanes.findIndex(edge => edge + 4 <= latest);
    if (lane < 0) lane = lanes.length;
    const left = lane === lanes.length ? centered : Math.max(centered, lanes[lane] + 4);
    lanes[lane] = left + size;
    return { above, lane, offset: left - x, size };
  });
  return { placements, depth: Math.max(1, edges[0].length, edges[1].length) };
}

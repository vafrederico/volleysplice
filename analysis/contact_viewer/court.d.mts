// Both clocks are supported as long as the same unit is used for f and sides.
type Event = { a: string; f: number; p: string };
type Group<T> = { core: boolean; events: T[] };
type Sides = [number, string[]][];
export function rosterKey(game: {
  id?: string; groupId?: string; model?: string; name: string; frames: number;
}): string;
export function readRoster(raw: string | null, players: string[]): Map<string, string>;
export function eventDisagreements<T extends Event & {group: {number?: number}}>(
  left: T[], right: T[], fps: number,
): {frame: number; a: T | null; b: T | null}[];
type ReplayTracks = {
  fps: number;
  frames: number;
  rallies: number[][];
  tracks: {
    players: string[];
    step: number;
    samples: Record<number, (number[] | null)[]>;
  };
};
export function trackingDifferences(left: ReplayTracks, right: ReplayTracks): {
  frame: number;
  player: string;
  kind: "jumpA" | "jumpB" | "missingA" | "missingB" | "position";
}[];
type ServeOutcome = "noTouch" | "touched" | "error" | "freeBall";
type PassOutcome = "dig" | "digError" | "receive" | "receiveError";
export function attackOutcomes<T extends Event>(groups: Group<T>[], sides: Sides): Map<T, "point" | "error">;
export function serveOutcomes<T extends Event>(groups: Group<T>[], sides: Sides): Map<T, ServeOutcome>;
export function passOutcomes<T extends Event>(groups: Group<T>[], sides: Sides): Map<T, PassOutcome>;
export function percentage(n: number, attempts: number): string;
export function serveStats<T>(serves: T[], outcomes: Map<T, ServeOutcome>): Record<ServeOutcome, T[]> & { effectiveness: string };
export function passStats<T>(passes: T[], outcomes: Map<T, PassOutcome>): Record<PassOutcome, T[]> & Record<`${PassOutcome}Rate`, string>;

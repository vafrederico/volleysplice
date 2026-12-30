// Both clocks are supported as long as the same unit is used for f and sides.
type Event = { a: string; f: number; p: string };
type Group<T> = { core: boolean; events: T[] };
type Sides = [number, string[]][];
type ServeOutcome = "noTouch" | "touched" | "error" | "freeBall";
type PassOutcome = "dig" | "digError" | "receive" | "receiveError";
export function attackOutcomes<T extends Event>(groups: Group<T>[], sides: Sides): Map<T, "point" | "error">;
export function serveOutcomes<T extends Event>(groups: Group<T>[], sides: Sides): Map<T, ServeOutcome>;
export function passOutcomes<T extends Event>(groups: Group<T>[], sides: Sides): Map<T, PassOutcome>;
export function percentage(n: number, attempts: number): string;
export function serveStats<T>(serves: T[], outcomes: Map<T, ServeOutcome>): Record<ServeOutcome, T[]> & { effectiveness: string };
export function passStats<T>(passes: T[], outcomes: Map<T, PassOutcome>): Record<PassOutcome, T[]> & Record<`${PassOutcome}Rate`, string>;

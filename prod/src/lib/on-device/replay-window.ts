// Each outstanding eight-frame batch holds up to 16 MB of BGR pixels,
// plus readbacks. Keep one model instance and bound both queue and memory.
const levels = [1, 2, 3, 4, 6, 8];

export class BatchWindow {
  private index: number;
  private readonly last: number;
  private warmup = 8;
  private count = 0;
  private start = 0;
  private baseline = 0;
  private direction = 1;
  private probing = false;
  private hold = 0;
  readonly history: number[] = [];

  constructor(fixed?: number, memoryGB?: number) {
    const cap = memoryGB === undefined ? 4 : memoryGB <= 2 ? 1 : memoryGB <= 4 ? 2 : 8;
    this.last = fixed === undefined ? levels.indexOf(cap) : 0;
    this.index = fixed === undefined ? Math.min(1, this.last) : levels.indexOf(fixed);
    if (this.index < 0) throw new Error("Invalid tracking concurrency.");
    this.history.push(this.limit);
  }

  get limit() { return levels[this.index]; }

  // Measure completed batches, including frame supply and readback. Skip
  // startup and drain/fill after a change. Recheck periodically in case
  // playback, power state or another tab changes the available capacity.
  completed(now: number) {
    if (!this.last) return;
    if (this.warmup > 0) { this.warmup--; this.start = now; return; }
    if (++this.count < 24) return;
    const elapsed = Math.max(1, now - this.start);
    this.count = 0;
    this.start = now;
    if (this.hold > 0) { this.hold--; return; }
    if (this.probing) {
      // More buffers must buy throughput. Prefer fewer on a tie.
      const improved = elapsed < this.baseline * (this.direction > 0 ? .96 : 1.02);
      if (!improved) {
        this.index -= this.direction;
        this.direction *= -1;
        this.probing = false;
        this.hold = 5;
        this.change();
        return;
      }
    }
    if (this.index + this.direction < 0 || this.index + this.direction > this.last) {
      this.direction *= -1;
      if (this.probing) { this.probing = false; this.hold = 5; return; }
    }
    this.baseline = elapsed;
    this.probing = true;
    this.index += this.direction;
    this.change();
  }

  private change() {
    this.history.push(this.limit);
    this.warmup = 8;
  }
}

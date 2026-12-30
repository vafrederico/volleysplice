const priority = ["analysis", "export", "insights"] as const;
type Kind = typeof priority[number];
type Work = { kind: Kind; instanceId: string; run: () => Promise<void> };

/** One media job at a time. Recheck priority between jobs, never interrupt a running encode or analysis. */
export class ProjectQueue {
  private pending: Work[] = [];
  private running?: Work;

  add(work: Work) {
    this.pending.push(work);
    // Stable sort keeps the original submission order within each priority.
    this.pending.sort((a, b) => priority.indexOf(a.kind) - priority.indexOf(b.kind));
    void this.drain();
  }

  has(kind: Kind) {
    return this.running?.kind === kind || this.pending.some(item => item.kind === kind);
  }

  remove(instanceId: string, kind?: Kind) {
    this.pending = this.pending.filter(item =>
      item.instanceId !== instanceId || (kind !== undefined && item.kind !== kind));
  }

  clear() {
    this.pending = [];
  }

  private async drain() {
    if (this.running) return;
    for (let work = this.pending.shift(); work; work = this.pending.shift()) {
      this.running = work;
      try {
        await work.run();
      } catch (error) {
        // Jobs report their own errors. An unexpected cleanup failure must not stall other projects.
        console.error("Project job failed", error);
      } finally {
        this.running = undefined;
      }
    }
  }
}

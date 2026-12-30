import { createContext } from "react";
import type { ProjectQueue } from "@/lib/project-queue";
import { updateReplay } from "@/lib/project-store";
import { prepareAnalysisDownload } from "@/lib/offline-app";
import type { ReplayData, ReplayPlan } from "@/lib/on-device/replay";
import { replayAdapter } from "@/lib/on-device/replay-support";
import { replayTimer, replayWork, type ReplayJob } from "@/lib/on-device/replay-estimate";
import { saveTimings, timingsFor } from "@/lib/on-device/replay-history";
import type { DesignWorkActivity } from "./useDesignReview";

type Settings = { key: string; size: number; sizes: Record<number, number> };
export type SavedInsights = Omit<Settings, "sizes"> & { sizes?: Settings["sizes"]; data: ReplayData; runId?: string };
type Source = { id: string; instanceId: string; sourceFile: File };
type Request = Settings & Source & { plan: ReplayPlan; timingKey: string };
type Job = {
  instanceId: string;
  status: "preparing" | "queued" | "running" | "error" | "done";
  duration: number;
  notice?: string;
  progress?: ReplayJob;
  error?: string;
  runId?: string;
  unsaved?: SavedInsights;
};

type Update = (job: Omit<Job, "instanceId" | "duration">) => void;

export const precision = (adapter: GPUAdapter) => adapter.features.has("shader-f16") ? "fp16" : "fp32";
export const InsightContext = createContext<InsightJobs | null>(null);

type Activity = Omit<DesignWorkActivity, "projectId" | "name">;
function insightActivity(job?: Job): Activity | undefined {
  if (!job || job.status === "error" || job.status === "done") return;
  const step = job.progress?.steps.find(s => s.status === "running");
  const match = job.progress?.match;
  const label = match ? `Match ${match.index} of ${match.total} · ` : "";
  return { kind: "insights", status: job.status === "queued" ? "queued" : "analyzing",
    progress: job.status === "queued" ? null : Math.floor((step?.fraction ?? 0) * 100),
    detail: "Match Insights · " + label + (step?.label ?? job.notice ?? "Queued") };
}

// Owned by the app, not the editor. Keep only a completion ID after a successful
// save so browsing other projects doesn't pin full tracking arrays in memory.
export class InsightJobs {
  private queue: ProjectQueue;
  private validate?: (source: Source, signal: AbortSignal) => Promise<void>;
  private controllers = new Map<string, AbortController>();
  private jobs = new Map<string, Job>();
  private activity = new Map<string, Activity>();
  private listeners = new Set<() => void>();

  constructor(queue: ProjectQueue, validate?: InsightJobs["validate"]) {
    this.queue = queue;
    this.validate = validate;
  }

  get(id: string) { return this.jobs.get(id); }
  activitySnapshot = () => this.activity;
  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  };

  private publish(id: string, job?: Job) {
    if (job) this.jobs.set(id, job);
    else this.jobs.delete(id);
    // Only refresh the whole workspace when the activity indicator changes.
    // The selected project's countdown still gets every progress sample.
    const current = this.activity.get(id);
    const next = insightActivity(job);
    if (current?.detail !== next?.detail || current?.progress !== next?.progress || current?.status !== next?.status) {
      this.activity = new Map(this.activity);
      if (next) this.activity.set(id, next);
      else this.activity.delete(id);
    }
    for (const listener of this.listeners) listener();
  }

  cancel(id: string) {
    this.controllers.get(id)?.abort();
    this.controllers.delete(id);
    this.queue.remove(id, "insights");
    if (this.jobs.has(id)) this.publish(id);
  }

  clear() {
    for (const id of this.controllers.keys()) this.cancel(id);
  }

  async enqueue(request: Request) {
    const { instanceId, plan } = request;
    if (this.controllers.has(instanceId)) return;
    const controller = new AbortController();
    this.controllers.set(instanceId, controller);
    const { signal } = controller;
    const duration = plan.end - plan.start;
    const update: Update = job => {
      if (!signal.aborted) this.publish(instanceId, { ...job, instanceId, duration });
    };
    const fail = (cause: unknown) => {
      if (signal.aborted) return;
      this.controllers.delete(instanceId);
      update({ status: "error", error: cause instanceof Error ? cause.message : "Processing failed. Try again." });
    };
    // Ask about the model download when the user clicks Generate, even if
    // another video is occupying the media queue.
    try {
      const notify = (notice: string) => update({ status: "preparing", notice });
      notify("Checking device support…");
      const adapter = await replayAdapter();
      signal.throwIfAborted();
      if (import.meta.env.PROD && !await prepareAnalysisDownload(signal, notify)) {
        if (!signal.aborted) this.cancel(instanceId);
        return;
      }
      signal.throwIfAborted();
      const timingKey = request.timingKey + precision(adapter);
      update({ status: "queued" });
      this.queue.add({ kind: "insights", instanceId, run: async () => {
        try {
          await this.run(request, timingKey, signal, update);
        } catch (cause) { fail(cause); }
      } });
    } catch (cause) { fail(cause); }
  }

  private async run(request: Request, timingKey: string, signal: AbortSignal, update: Update) {
    const { instanceId, plan, size, sizes, sourceFile, key } = request;
    update({ status: "running", notice: "Checking the source video…" });
    await this.validate?.(request, signal);
    signal.throwIfAborted();
    const timer = replayTimer(replayWork(plan, size, sizes), timingsFor(timingKey), performance.now());
    update({ status: "running", progress: timer.initial });
    const { processReplay } = await import("@/lib/on-device/replay-processing");
    signal.throwIfAborted();
    const data = await processReplay(sourceFile, instanceId, plan, signal, (...args) => {
      if (!signal.aborted) update({ status: "running", progress: timer.update(performance.now(), ...args) });
    }, undefined, plan.matches ? sizes : size || undefined);
    signal.throwIfAborted();
    const saved = { key, size, sizes, data, runId: crypto.randomUUID() };
    update({ status: "running", progress: timer.update(performance.now(), "save", .5) });
    const stored = await updateReplay(instanceId, "result", () => saved).then(() => true, () => false);
    signal.throwIfAborted();
    const timings = timer.finish(performance.now());
    saveTimings((data.matches ?? [data]).flatMap((item, i) => {
      const actual = item.inference?.profile.posePrecision;
      return actual && timings[i] ? [{ key: request.timingKey + actual, timing: timings[i] }] : [];
    }));
    this.controllers.delete(instanceId);
    update({ status: "done", runId: saved.runId, ...(!stored && {
      unsaved: saved, error: "Results are visible but could not be saved. Check your browser storage.",
    }) });
  }
}

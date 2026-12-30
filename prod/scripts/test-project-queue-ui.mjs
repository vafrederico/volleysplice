import assert from "node:assert/strict";
import test from "node:test";
import { ProjectQueue } from "../src/lib/project-queue.ts";

test("media jobs run serially, preserve FIFO within priorities and recheck priority after each job", async () => {
  const queue = new ProjectQueue();
  const log = [];
  const gate = Promise.withResolvers();
  const finished = Promise.withResolvers();
  function add(kind, instanceId, run) {
    queue.add({ kind, instanceId, run: async () => {
      log.push(kind + "-" + instanceId);
      await run?.();
    } });
  }
  add("insights", "active", () => gate.promise);
  add("insights", "deleted");
  add("export", "deleted");
  add("insights", "first");
  add("export", "first", () => add("analysis", "late"));
  add("analysis", "first");
  add("analysis", "second");
  add("insights", "second");
  add("export", "second");
  add("insights", "last", finished.resolve);
  queue.remove("deleted");
  queue.remove("second", "insights");
  assert.deepEqual(log, ["insights-active"]);
  gate.resolve();
  await finished.promise;
  assert.deepEqual(log, [
    "insights-active", "analysis-first", "analysis-second", "export-first",
    "analysis-late", "export-second", "insights-first", "insights-last",
  ]);
});

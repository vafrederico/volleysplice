/** Wall times are exclusive at the stage level. Per-worker totals overlap decoding
 * and other workers, so they are diagnostic counters, not additional wall time. */
export function detectorProfile() {
  return { frames: 0, jobs: 0, decodeWaitMs: 0, preprocessMs: 0, appearanceMs: 0,
    workerSetupMs: 0, workerInferenceMs: 0, wallMs: 0 };
}
export type DetectorProfile = ReturnType<typeof detectorProfile>;

export function replayProfile() {
  return { pose: detectorProfile(), farMs: 0, audioDecodeMs: 0, provider: "", posePrecision: "", fallbackMs: 0, poseBatch: 1,
    batches: [] as number[], peakBatches: 0, queueWaitMs: 0, ballProvider: "", stages: {} as Record<string, number>,
    ball: detectorProfile(), cacheReadMs: 0, openMs: 0,
    cacheWriteMs: 0, reusedPeaks: 0, trackingMs: 0, trajectoryMs: 0, contactsMs: 0, totalMs: 0 };
}
export type ReplayProfile = ReturnType<typeof replayProfile>;

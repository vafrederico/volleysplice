import { useEffect, useState } from "react";
import { inferenceStepElapsedSeconds, inferenceStepEtaSeconds } from "@/lib/inference-progress";
import type { ReplayJob } from "@/lib/on-device/replay-estimate";

function time(seconds: number) {
  return Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
}

export function ReplayProgress({ steps, duration, finishAt }: ReplayJob & { duration: number }) {
  const [, setTick] = useState(0);
  useEffect(() => {
    const timer = window.setInterval(() => setTick(tick => tick + 1), 500);
    return () => window.clearInterval(timer);
  }, []);
  const now = performance.now();
  const current = steps.findIndex(s => s.status === "running");
  const remaining = finishAt === undefined ? undefined : Math.round((finishAt - now) / 1000);
  return <section className="da-progress" aria-label="Match Insights progress">
    <div className="da-progress-header da-total">
      <strong>{remaining === undefined ? "Estimating total time…" : remaining > 0
        ? `About ${time(remaining)} left overall` : steps[current]?.id === "save" ? "Finishing up…" : "Updating estimate…"}</strong>
      <span>{time(Math.floor((now - (steps[0].startedAtMs ?? now)) / 1000))} elapsed</span>
    </div>
    <div className="da-progress-header">
      <strong role="status">{current >= 0 && <>Step {current + 1} of {steps.length} · {steps[current].label}</>}</strong>
    </div>
    <table>
      <thead><tr><th>Step</th><th>Done</th><th title="Video seconds processed per second">Speed</th><th title="Estimated time left in this step">ETA</th></tr></thead>
      <tbody>{steps.map(step => {
        const { id, label, status, fraction, timed } = step;
        const active = status === "running";
        const elapsed = inferenceStepElapsedSeconds(step, now);
        const pace = active && step.pace;
        const eta = pace ? Math.max(0, pace.fullSeconds * (1 - fraction) - (now - pace.time) / 1000)
          : active ? inferenceStepEtaSeconds({ ...step, status }, now) : null;
        const rate = pace ? duration / pace.fullSeconds : timed && elapsed > 0 && (status === "complete" || elapsed >= 0.5)
          ? duration * fraction / elapsed : 0;
        const percent = active ? Math.min(99, Math.floor(fraction * 100)) : fraction * 100;
        return <tr key={id} data-status={status} aria-current={active ? "step" : undefined}>
          <th scope="row">{label}
            {active && <progress aria-label={label} value={fraction || undefined} max={1} />}
          </th>
          {status === "cached" || status === "skipped"
            ? <td colSpan={3}>{status === "cached" ? "Cached" : "Skipped"}</td>
            : <>
              <td>{percent}%</td>
              <td>{rate > 0 ? rate.toFixed(rate < 10 ? 2 : rate < 100 ? 1 : 0) + "×" : active && timed ? "…" : "—"}</td>
              <td>{active ? eta === null ? "…" : time(Math.max(1, Math.round(eta))) : status === "complete" ? "Done" : "—"}</td>
            </>}
        </tr>;
      })}</tbody>
    </table>
  </section>;
}

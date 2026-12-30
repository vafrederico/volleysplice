import { useEffect, useState, type RefObject } from "react";
import { position } from "@/lib/on-device/recording-player";
import { boxesAt, type Group, type Point } from "@/lib/on-device/replay";
import { useReplay } from "./DeepAnalysis";
import { playerName } from "./replay-model";

function path(group: Group, start: number, end: number) {
  let d = "", previous: Point | null = null;
  for (let k = Math.max(group.first, Math.round(start * 10)); k <= Math.round(end * 10); k++) {
    const p = group.ball[k - group.first];
    if (p) d += (previous && Math.hypot(p.x - previous.x, p.y - previous.y) < 165 ? "L" : "M") + p.x + "," + p.y;
    previous = p;
  }
  return d;
}
const color = (side: string) => side === "near" ? "#36e0c3" : "#ffcf59";
const pointStyle = (p: Point) => ({ left: p.x / 960 * 100 + "%", top: p.y / 540 * 100 + "%" });

export function ReplayOverlay({ videoRef }: { videoRef: RefObject<HTMLVideoElement | null> }) {
  const analysis = useReplay();
  const [frame, setFrame] = useState<number>();
  const enabled = !!analysis?.game;
  useEffect(() => {
    const video = videoRef.current;
    if (!enabled || !video) return;
    let id = 0;
    const sample = () => {
      setFrame(Math.round(position(video) * 30) / 30);
      if (!video.paused) id = requestAnimationFrame(sample);
    };
    const sync = () => { cancelAnimationFrame(id); sample(); };
    sync();
    video.addEventListener("play", sync);
    video.addEventListener("seeked", sync);
    return () => {
      cancelAnimationFrame(id);
      video.removeEventListener("play", sync);
      video.removeEventListener("seeked", sync);
    };
  }, [videoRef, enabled]);
  if (!analysis?.game) return null;
  const { game, directory, identities, options, seek } = analysis;
  const time = frame !== undefined && !videoRef.current?.paused ? frame : analysis.time;
  const names = directory.at(time).names;
  const group = game.groups.find(g => time >= g.start && time < g.end);
  const ball = group?.ball[Math.round(time * 10) - group.first];
  const boxes = options.boxes ? boxesAt(game, time, options.boxVisibility) : [];
  const traceUntil = options.wholeGameTraces ? Infinity : time;
  const traces = options.traces ? game.sets.filter(({ event, attack }) =>
    event.f <= traceUntil && (!options.side || options.side === event.side) &&
    (!options.setter || options.setter === identities.key(event)) &&
    (!options.attacker || options.attacker === (attack ? identities.key(attack) : "-"))) : [];
  return <>
    <svg className="da-overlay" viewBox="0 0 960 540" aria-label="Match Insights overlay">
      {traces.map(({ event, group: rally }, i) => {
        const next = rally.events[rally.events.indexOf(event) + 1];
        const end = Math.min(traceUntil, next?.f ?? rally.end);
        return <path key={i} d={path(rally, event.f, end)} fill="none" stroke={color(event.side)}
          strokeWidth="1.25" vectorEffect="non-scaling-stroke" opacity=".8" />;
      })}
      {boxes.map(b => <rect key={b.p} x={b.left} y={b.top} width={b.right-b.left} height={b.bottom-b.top}
        fill="none" stroke={color(b.side)} strokeWidth="1" vectorEffect="non-scaling-stroke" />)}
      {options.ball && group && <path d={path(group, time - .5, time)} fill="none" stroke="white"
        strokeWidth="1.5" vectorEffect="non-scaling-stroke" opacity=".85" />}
    </svg>
    <div className="da-overlay da-detail-layer">
      <div className="da-detail-frame">
        {traces.map(({ event, attack, group: rally }, i) => {
          const dot = attack && attack.f <= traceUntil && rally.ball[Math.round(attack.f * 10) - rally.first];
          return dot && <button key={i} type="button" className="da-target" style={pointStyle(dot)}
            aria-label={"Replay set by " + playerName(directory.at(event.f).names, event.p)} onClick={() => seek(event, 2)} />;
        })}
        {options.ball && ball && <i className="da-ball" data-filled={ball.filled || undefined} style={pointStyle(ball)} />}
        {boxes.map(b => <span key={b.p} style={{
          background: color(b.side),
          top: `max(0px, calc(${b.top / 540 * 100}% - var(--tag-height)))`,
          ...(b.left > 720
            ? { right: Math.max(0, 1 - b.right / 960) * 100 + "%" }
            : { left: Math.max(0, b.left / 960) * 100 + "%" }),
        }}>{playerName(names, b.p)}</span>)}
      </div>
    </div>
  </>;
}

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
  const { game, names, options, seek } = analysis;
  const time = frame !== undefined && !videoRef.current?.paused ? frame : analysis.time;
  const group = game.groups.find(g => time >= g.start && time < g.end);
  const ball = group?.ball[Math.round(time * 10) - group.first];
  const boxes = options.boxes && group ? boxesAt(game.frames, time).filter(b => !options.contactOnly ||
    group.events.some(e => e.p === b.p && Math.abs(e.f - time) <= .35)) : [];
  return <svg className="da-overlay" viewBox="0 0 960 540" aria-label="Deep analysis overlay">
    {options.traces && game.sets.map(({ event, attack, group: rally }, i) => {
      if (event.f > time || (options.side && options.side !== event.side) ||
        (options.setter && options.setter !== event.p) ||
        (options.attacker && options.attacker !== (attack?.p ?? "-"))) return null;
      const next = rally.events[rally.events.indexOf(event) + 1];
      const end = Math.min(time, next?.f ?? rally.end);
      const dot = attack && attack.f <= time && rally.ball[Math.round(attack.f * 10) - rally.first];
      const jump = () => seek(event.f - 2);
      return <g key={i}>
        <path d={path(rally, event.f, end)} fill="none" stroke={color(event.side)} strokeWidth="3" opacity=".85" />
        {dot && <circle className="da-target" cx={dot.x} cy={dot.y} r="7" fill="#ff7058" stroke="#161a19" strokeWidth="2"
          role="button" tabIndex={0} aria-label={"Replay set by " + playerName(names, event.p)}
          onClick={jump} onKeyDown={e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); jump(); } }} />}
      </g>;
    })}
    {boxes.map(b => {
      const text = playerName(names, b.p);
      const width = Math.min(220, 16 + text.length * 11);
      const x = Math.min(960 - width, b.left), y = Math.max(0, b.top - 23);
      return <g key={b.p}>
        <rect x={b.left} y={b.top} width={b.right-b.left} height={b.bottom-b.top} fill="none" stroke={color(b.side)} strokeWidth="2" />
        <rect x={x} y={y} width={width} height="23" rx="3" fill={color(b.side)} />
        <text x={x + 6} y={y + 17} fill="#102120" fontSize="18" fontWeight="700">{text.length > 18 ? text.slice(0,17) + "…" : text}</text>
      </g>;
    })}
    {options.ball && group && <>
      <path d={path(group, time - .5, time)} fill="none" stroke="white" strokeWidth="3" opacity=".85" />
      {ball && <circle cx={ball.x} cy={ball.y} r="13" fill="none" stroke="white" strokeWidth="3"
        strokeDasharray={ball.filled ? "5 4" : undefined} />}
    </>}
  </svg>;
}

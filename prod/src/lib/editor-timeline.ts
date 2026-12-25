import type { ExportInterval } from "./on-device/export-math.ts";

export type TimelineFormat = "xml" | "fcpxml";
export type TimelineSource = {
  name: string;
  duration: number;
  fps: number;
  width: number;
  height: number;
  channels: number;
  sampleRate: number;
};

const header = '<?xml version="1.0" encoding="UTF-8"?>\n';

function escapeXml(value: string) {
  return value.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&apos;");
}

function prepareSource(source: TimelineSource, index: number) {
  const { fps, width, height, channels, sampleRate, duration } = source;
  if (![width, height, channels, sampleRate].every(Number.isSafeInteger) ||
      channels < 0 || channels > 32 || (channels > 0 && sampleRate <= 0)) {
    throw new Error("Could not read the recording’s track metadata.");
  }
  const name = source.name.split(/[\\/]/).pop() ?? "";
  if (!name || /[^\u0020-\uD7FF\uE000-\uFFFD\u{10000}-\u{10FFFF}]/u.test(name)) {
    throw new Error("Rename the recording before exporting its timeline.");
  }
  if (!Number.isFinite(fps) || fps < 1 || fps > 240 || !Number.isFinite(duration) || duration <= 0 || width <= 0 || height <= 0) {
    throw new Error("Could not read the recording’s frame rate or dimensions.");
  }
  const base = Math.round(fps);
  const ntsc = [24, 30, 60, 120, 240].includes(base) && Math.abs(fps - base * 1000 / 1001) < Math.abs(fps - base);
  const numerator = ntsc ? base * 1000 : base;
  const denominator = ntsc ? 1001 : 1;
  const frame = (seconds: number) => Math.round(seconds * numerator / denominator);
  const time = (frames: number) => frames === 0 ? "0s" : `${frames * denominator}/${numerator}s`;
  const length = frame(duration);
  const file = escapeXml(name);
  const url = "file://localhost/" + encodeURIComponent(name).replaceAll("'", "%27");
  const rate = `<rate><timebase>${base}</timebase><ntsc>${ntsc ? "TRUE" : "FALSE"}</ntsc></rate>`;
  const video = `<samplecharacteristics>${rate}<width>${width}</width><height>${height}</height><anamorphic>FALSE</anamorphic><pixelaspectratio>square</pixelaspectratio><fielddominance>none</fielddominance></samplecharacteristics>`;
  const audio = `<samplecharacteristics><samplerate>${sampleRate}</samplerate></samplecharacteristics>`;
  const media = `<file id="file-${index + 1}"><name>${file}</name><pathurl>${url}</pathurl>${rate}<duration>${length}</duration>
<media><video>${video}</video>${channels ? `<audio>${audio}<channelcount>${channels}</channelcount></audio>` : ""}</media></file>`;
  const assetId = "r" + (2 * index + 2);
  const formatId = "r" + (2 * index + 1);
  const sound = channels ? ` hasAudio="1" audioSources="1" audioChannels="${channels}" audioRate="${sampleRate}"` : "";
  const resource = `<format id="${formatId}" frameDuration="${time(1)}" width="${width}" height="${height}"/>
<asset id="${assetId}" name="${file}" start="0s" duration="${time(length)}" hasVideo="1" format="${formatId}"${sound}>
<media-rep kind="original-media" src="${url}"/>
</asset>`;
  return { name, file, duration, channels, length, rate, video, audio, media, resource, assetId, frame, time,
    seconds: (frames: number) => frames * denominator / numerator };
}

export function editorTimeline(format: TimelineFormat, input: TimelineSource | readonly TimelineSource[], intervals: readonly ExportInterval[]) {
  const sources = ("name" in input ? [input] : input).map(prepareSource);
  const sequence = sources[0];
  if (!sequence || !intervals.length) throw new Error("Include at least one clip to export a timeline.");
  if (new Set(sources.map(s => s.name.toLowerCase())).size !== sources.length) {
    throw new Error("Give each recording a unique filename and reconnect the originals before exporting a timeline.");
  }

  // Trims are in source frames. Output offsets use the first recording's timebase.
  // Round cumulative elapsed time so mixed rates never introduce gaps between clips.
  let elapsed = 0, cursor = 0, last = 0;
  const positions = Array<number>(33).fill(0);
  const clips: {
    source: ReturnType<typeof prepareSource>;
    first: number;
    limit: number;
    offset: number;
    stop: number;
    indices: number[];
  }[] = [];
  for (const { start, end } of intervals) {
    if (!(start >= last && Number.isFinite(end) && end > start)) throw new Error("Check for overlapping or invalid clips.");
    last = end;
    let origin = 0;
    const before = cursor;
    for (const source of sources) {
      const first = source.frame(Math.max(0, start - origin));
      const limit = Math.min(source.length, source.frame(end - origin));
      origin += source.duration;
      if (limit <= first) continue;
      elapsed += source.seconds(limit - first);
      const stop = sequence.frame(elapsed);
      if (stop <= cursor) throw new Error("A clip is shorter than one timeline frame.");
      const indices = Array.from({ length: source.channels + 1 }, (_, i) => ++positions[i]);
      clips.push({ source, first, limit, offset: cursor, stop, indices });
      cursor = stop;
    }
    if (cursor === before) throw new Error("A clip is outside the recordings or shorter than one frame.");
  }

  const title = escapeXml(sequence.name.replace(/\.[^.]+$/, "") + " - Highlights");
  if (format === "fcpxml") {
    const spine = clips.map(({ source, first, offset, stop }) =>
      `<asset-clip ref="${source.assetId}" name="${source.file}" offset="${sequence.time(offset)}" start="${source.time(first)}" duration="${sequence.time(stop - offset)}"/>`
    ).join("\n");
    return header + `<!DOCTYPE fcpxml>
<fcpxml version="1.9">
<resources>
${sources.map(s => s.resource).join("\n")}
</resources>
<library><event name="VolleySplice"><project name="${title}">
<sequence format="r1" duration="${sequence.time(cursor)}" tcStart="0s" tcFormat="NDF"><spine>
${spine}
</spine></sequence>
</project></event></library>
</fcpxml>\n`;
  }

  // OpenShot needs the full file definition on every clip. Silent recordings
  // leave gaps on the audio tracks, so each track has its own clip indices.
  const kind = (i: number) => `<mediatype>${i ? "audio" : "video"}</mediatype><trackindex>${i || 1}</trackindex>`;
  const track = (i: number) => "<track>\n" + clips.map(({ source, first, limit, offset, stop, indices }, index) => {
    if (i > source.channels) return "";
    const id = (t: number) => `clip-${index + 1}-${t}`;
    const links = source.channels ? indices.map((position, t) =>
      `<link><linkclipref>${id(t)}</linkclipref>${kind(t)}<clipindex>${position}</clipindex></link>`
    ).join("") : "";
    return `<clipitem id="${id(i)}"><name>${source.file}</name><duration>${source.length}</duration>${source.rate}
<start>${offset}</start><end>${stop}</end><in>${first}</in><out>${limit}</out>
${source.media}<sourcetrack>${kind(i)}</sourcetrack>${links}</clipitem>`;
  }).join("\n") + "\n</track>";
  const channels = Math.max(...clips.map(c => c.source.channels));
  const audio = clips.find(c => c.source.channels)?.source.audio;
  return header + `<!DOCTYPE xmeml>
<xmeml version="4"><sequence><name>${title}</name><duration>${cursor}</duration>${sequence.rate}
<media><video><format>${sequence.video}</format>${track(0)}</video>
${channels ? `<audio><format>${audio}</format>${Array.from({ length: channels }, (_, i) => track(i + 1)).join("\n")}</audio>` : ""}
</media></sequence></xmeml>\n`;
}

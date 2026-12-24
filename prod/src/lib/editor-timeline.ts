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

// Both dialects use the same frame boundaries. Quantize each source edge once,
// then accumulate the kept frame counts so a long match never develops gaps.
export function editorTimeline(format: TimelineFormat, source: TimelineSource, intervals: readonly ExportInterval[]) {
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
  const length = frame(duration);
  let cursor = 0;
  let last = 0;
  const clips = intervals.map(({ start, end }) => {
    const first = frame(start);
    const limit = Math.min(length, frame(end));
    if (!(Number.isFinite(end) && start >= 0 && first >= last && limit > first)) {
      throw new Error("Check for overlapping clips or clips shorter than one frame.");
    }
    const offset = cursor;
    cursor += limit - first;
    last = limit;
    return { first, limit, offset, stop: cursor };
  });
  if (!clips.length) throw new Error("Include at least one clip to export a timeline.");

  // Browser and phone paths are not portable. Editors can relink all cuts to one file.
  const url = "file://localhost/" + encodeURIComponent(name).replaceAll("'", "%27");
  const file = escapeXml(name);
  const title = escapeXml(name.replace(/\.[^.]+$/, "") + " - Highlights");
  if (format === "fcpxml") {
    const time = (frames: number) => frames === 0 ? "0s" : `${frames * denominator}/${numerator}s`;
    const audio = channels ? ` hasAudio="1" audioSources="1" audioChannels="${channels}" audioRate="${sampleRate}"` : "";
    const spine = clips.map(({ first, limit, offset }) =>
      `<asset-clip ref="r2" name="${file}" offset="${time(offset)}" start="${time(first)}" duration="${time(limit - first)}"/>`
    ).join("\n");
    return header + `<!DOCTYPE fcpxml>
<fcpxml version="1.9">
<resources>
<format id="r1" frameDuration="${time(1)}" width="${width}" height="${height}"/>
<asset id="r2" name="${file}" start="0s" duration="${time(length)}" hasVideo="1" format="r1"${audio}>
<media-rep kind="original-media" src="${url}"/>
</asset>
</resources>
<library><event name="VolleySplice"><project name="${title}">
<sequence format="r1" duration="${time(cursor)}" tcStart="0s" tcFormat="NDF"><spine>
${spine}
</spine></sequence>
</project></event></library>
</fcpxml>\n`;
  }

  const rate = `<rate><timebase>${base}</timebase><ntsc>${ntsc ? "TRUE" : "FALSE"}</ntsc></rate>`;
  const video = `<samplecharacteristics>${rate}<width>${width}</width><height>${height}</height><anamorphic>FALSE</anamorphic><pixelaspectratio>square</pixelaspectratio><fielddominance>none</fielddominance></samplecharacteristics>`;
  const audio = `<samplecharacteristics><samplerate>${sampleRate}</samplerate></samplecharacteristics>`;
  // OpenShot 4.3 indexes the last file element for each ID. Keep the same
  // media ID but include its definition on every clip so all cuts relink.
  const media = `<file id="file-1"><name>${file}</name><pathurl>${url}</pathurl>${rate}<duration>${length}</duration>
<media><video>${video}</video>${channels ? `<audio>${audio}<channelcount>${channels}</channelcount></audio>` : ""}</media></file>`;
  // Track zero is video. Each audio channel has a source track and shares
  // the same link group as the corresponding video clip.
  const tracks = Array.from({ length: channels + 1 }, (_, i) => i);
  const kind = (i: number) => `<mediatype>${i ? "audio" : "video"}</mediatype><trackindex>${i || 1}</trackindex>`;
  const track = (i: number) => "<track>\n" + clips.map(({ first, limit, offset, stop }, index) => {
    const id = (t: number) => `clip-${index + 1}-${t}`;
    const links = channels ? tracks.map(t =>
      `<link><linkclipref>${id(t)}</linkclipref>${kind(t)}<clipindex>${index + 1}</clipindex></link>`
    ).join("") : "";
    return `<clipitem id="${id(i)}"><name>${file}</name><duration>${length}</duration>${rate}
<start>${offset}</start><end>${stop}</end><in>${first}</in><out>${limit}</out>
${media}<sourcetrack>${kind(i)}</sourcetrack>${links}</clipitem>`;
  }).join("\n") + "\n</track>";
  return header + `<!DOCTYPE xmeml>
<xmeml version="4"><sequence><name>${title}</name><duration>${cursor}</duration>${rate}
<media><video><format>${video}</format>${track(0)}</video>
${channels ? `<audio><format>${audio}</format>${tracks.slice(1).map(track).join("\n")}</audio>` : ""}
</media></sequence></xmeml>\n`;
}

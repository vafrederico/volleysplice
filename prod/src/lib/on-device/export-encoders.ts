import { canEncodeAudio, canEncodeVideo, Quality } from "mediabunny";
import type { OnDeviceMediaInfo } from "./types";

async function selectVideoEncoder(width: number, height: number) {
  const settings = { quality: new Quality("very-high"), latencyMode: "quality" } as const;
  for (const hardwareAcceleration of ["prefer-hardware", "prefer-software", "no-preference"] as const) {
    const config = { ...settings, hardwareAcceleration };
    if (await canEncodeVideo("avc", { width, height, ...config })) return config;
  }
  return null;
}

async function checkAudioEncoder(info: OnDeviceMediaInfo, quality: Quality) {
  if (!info.hasAudio) return null;
  if (!info.canDecodeAudio) return "This browser cannot decode the source audio.";

  const numberOfChannels = info.channels ?? 2;
  const sampleRate = info.sampleRate ?? 48_000;
  const config = { quality, numberOfChannels, sampleRate };
  if (await canEncodeAudio("aac", config)) return null;

  try {
    // Registration is idempotent and clears Mediabunny's cached support checks.
    const { registerAacEncoder } = await import("@mediabunny/aac-encoder");
    registerAacEncoder();
  } catch {
    return "Could not load the AAC audio encoder. Reload the page and try again.";
  }
  if (await canEncodeAudio("aac", config)) return null;
  const channels = numberOfChannels === 1 ? "1 channel" : `${numberOfChannels} channels`;
  return `Cannot encode AAC audio at ${sampleRate} Hz with ${channels}.`;
}

export async function selectExportEncoders(info: OnDeviceMediaInfo) {
  const audioQuality = new Quality("high");
  const [video, audioError] = await Promise.all([
    selectVideoEncoder(info.width, info.height),
    checkAudioEncoder(info, audioQuality),
  ]);
  if (!video || audioError) {
    const videoError = video ? null
      : `This browser has no hardware or software H.264 encoder for ${info.width}×${info.height} video. Try another browser or device.`;
    throw new Error([videoError, audioError].filter(Boolean).join(" "));
  }
  return { video, audioQuality };
}

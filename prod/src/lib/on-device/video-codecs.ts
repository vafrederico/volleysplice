import type { InputVideoTrack } from "mediabunny";
import type { VideoDecoderAcceleration } from "./types";

function codecName(codec: string) {
  if (codec === "avc") return "H.264";
  if (codec === "hevc") return "HEVC (H.265)";
  return codec === "unknown" ? "this video format" : codec.toUpperCase();
}

export async function selectVideoDecoder(
  track: InputVideoTrack,
  codec: string,
): Promise<VideoDecoderAcceleration> {
  // VideoSampleSink requires canDecode() even when given an explicit preference.
  if (!(await track.canDecode())) {
    const action = codec === "avc" ? "Try another browser or device."
      : "Try an H.264 MP4 or another browser or device.";
    throw new Error(`This browser cannot decode ${codecName(codec)} with hardware or software. ${action}`);
  }
  const config = await track.getDecoderConfig();
  if (config && typeof VideoDecoder !== "undefined") {
    for (const hardwareAcceleration of ["prefer-hardware", "prefer-software"] as const) {
      try {
        const support = await VideoDecoder.isConfigSupported({ ...config, hardwareAcceleration });
        if (support.supported) return hardwareAcceleration;
      } catch {
        // Some browsers reject explicit preferences but accept the default.
      }
    }
  }
  return "no-preference";
}

export function videoProcessingWarning(
  codec: string,
  decoder: VideoDecoderAcceleration,
  encoder?: HardwareAcceleration,
) {
  const decoding = decoder === "prefer-software" || decoder === "no-preference";
  const encoding = encoder === "prefer-software" || encoder === "no-preference";
  if (!decoding && !encoding) return;
  const operation = decoding && encoding && codec === "avc"
    ? "H.264 decoding and encoding"
    : [decoding && `${codecName(codec)} decoding`, encoding && "H.264 encoding"].filter(Boolean).join(" and ");
  const task = encoder ? "Export" : "Analysis";
  if (decoder === "no-preference" || encoder === "no-preference") {
    return `Hardware acceleration could not be confirmed for ${operation}. ${task} will be significantly slower if the browser uses software.`;
  }
  return `Using software ${operation} because hardware acceleration is unavailable. ${task} will be significantly slower.`;
}

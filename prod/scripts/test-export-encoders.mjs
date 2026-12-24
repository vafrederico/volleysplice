import assert from "node:assert/strict";
import {
  AudioSample, AudioSampleSource, BufferSource, BufferTarget, EncodedPacketSink,
  Input, MP4, Mp4OutputFormat, Output,
} from "mediabunny";
import { selectExportEncoders } from "../src/lib/on-device/export-encoders.ts";
import { selectVideoDecoder, videoProcessingWarning } from "../src/lib/on-device/video-codecs.ts";

const sourceConfig = { codec: "avc1.64002a", codedWidth: 1920, codedHeight: 1080, description: new Uint8Array([1, 2]) };
const track = { canDecode: async () => true, getDecoderConfig: async () => sourceConfig };
const decoderChecks = [];
let supportedPreference = "prefer-hardware";
globalThis.VideoDecoder = {
  async isConfigSupported({ hardwareAcceleration, ...config }) {
    assert.deepEqual(config, sourceConfig);
    decoderChecks.push(hardwareAcceleration);
    if (!supportedPreference) throw new TypeError("Preferences unsupported");
    return { supported: hardwareAcceleration === supportedPreference };
  },
};
const hardware = await selectVideoDecoder(track, "avc");
assert.equal(hardware, "prefer-hardware");
assert.deepEqual(decoderChecks, [hardware]);
supportedPreference = "prefer-software";
const software = await selectVideoDecoder(track, "avc");
assert.equal(software, "prefer-software");
assert.deepEqual(decoderChecks.slice(1), [hardware, software]);
supportedPreference = null;
assert.equal(await selectVideoDecoder(track, "avc"), "no-preference");
const unsupported = { canDecode: async () => false };
await assert.rejects(selectVideoDecoder(unsupported, "avc"), /cannot decode H\.264 with hardware or software/);
await assert.rejects(selectVideoDecoder(unsupported, "hevc"), /HEVC .*Try an H\.264 MP4/);
assert.equal(videoProcessingWarning("avc", hardware), undefined);
assert.equal(videoProcessingWarning("avc", hardware, hardware), undefined);
assert.match(videoProcessingWarning("avc", hardware, "no-preference"), /could not be confirmed for H\.264 encoding/);
assert.match(videoProcessingWarning("avc", software), /software H\.264 decoding .*Analysis will be significantly slower/);
assert.match(videoProcessingWarning("avc", software, hardware), /software H\.264 decoding because .*Export will be significantly slower/);
assert.match(videoProcessingWarning("avc", hardware, software), /software H\.264 encoding because .*Export will be significantly slower/);
assert.match(videoProcessingWarning("avc", software, software), /software H\.264 decoding and encoding/);
assert.match(videoProcessingWarning("hevc", hardware, software), /software H\.264 encoding/);

// Different dimensions and sample rates keep Mediabunny's support cache realistic.
const videoChecks = [];
const audioChecks = [];
globalThis.VideoEncoder = {
  async isConfigSupported(config) {
    videoChecks.push(config.hardwareAcceleration);
    return { supported: config.width === 1280 ||
      (config.width === 640 && config.hardwareAcceleration === "prefer-software") ||
      (config.width === 1920 && config.hardwareAcceleration === "no-preference") };
  },
};
globalThis.AudioEncoder = {
  async isConfigSupported(config) {
    audioChecks.push([config.sampleRate, config.numberOfChannels]);
    return { supported: config.sampleRate === 44100 };
  },
};

const info = {
  width: 1280, height: 720, hasAudio: true, canDecodeAudio: true,
  sampleRate: 44100, channels: 1,
};
const native = await selectExportEncoders(info);
assert.equal(native.video.hardwareAcceleration, "prefer-hardware");
assert.deepEqual(videoChecks, ["prefer-hardware"]);
const softwareEncoder = await selectExportEncoders({ ...info, width: 640, height: 360, hasAudio: false });
assert.equal(softwareEncoder.video.hardwareAcceleration, "prefer-software");
assert.deepEqual(audioChecks, [[44100, 1]]);
await selectExportEncoders({ ...info, hasAudio: false, canDecodeAudio: false, sampleRate: null });
assert.equal(audioChecks.length, 1, "Silent inputs need no AAC encoder");
await assert.rejects(selectExportEncoders({ ...info, canDecodeAudio: false }),
  /cannot decode the source audio/);
await assert.rejects(selectExportEncoders({ ...info, width: 3840, height: 2160 }),
  /no hardware or software H\.264 encoder for 3840×2160 video\. Try another browser or device/);

const linux = { ...info, width: 1920, height: 1080, sampleRate: 48000, channels: 2 };
const fallback = await selectExportEncoders(linux);
assert.equal(fallback.video.hardwareAcceleration, "no-preference");
assert.deepEqual(audioChecks.at(-1), [48000, 2], "Try native AAC before registering WASM");
await selectExportEncoders(linux);
await assert.rejects(selectExportEncoders({ ...linux, sampleRate: 12345 }),
  /^Error: Cannot encode AAC audio at 12345 Hz/);
await assert.rejects(selectExportEncoders({ ...linux, width: 3840, sampleRate: 12345 }),
  /H\.264 .*3840×1080.*AAC audio/);

// Run the actual WASM worker, mux its output, and read back an AAC packet.
const target = new BufferTarget();
const output = new Output({ format: new Mp4OutputFormat(), target });
const audio = new AudioSampleSource({ codec: "aac", quality: fallback.audioQuality });
output.addAudioTrack(audio);
await output.start();
const sample = new AudioSample({
  data: Float32Array.from({ length: 8192 }, (_, i) => 0.2 * Math.sin(i / 32)),
  format: "f32", numberOfChannels: 2, sampleRate: 48000, timestamp: 0,
});
try {
  await audio.add(sample);
  audio.close();
  await output.finalize();
} finally {
  sample.close();
  if (output.state !== "finalized") await output.cancel();
}
const input = new Input({ formats: [MP4], source: new BufferSource(target.buffer) });
try {
  const track = await input.getPrimaryAudioTrack();
  assert.equal(await track.getCodec(), "aac");
  assert.equal(await track.getSampleRate(), 48000);
  assert.equal(await track.getNumberOfChannels(), 2);
  assert.ok((await new EncodedPacketSink(track).getFirstPacket()).data.length > 0);
} finally {
  input.dispose();
}
console.log("Export checks passed for hardware and software AVC selection, native and WASM AAC, and silent inputs.");

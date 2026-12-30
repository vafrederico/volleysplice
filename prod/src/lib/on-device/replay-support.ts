/// <reference types="@webgpu/types" />

export const unavailable = "Match Insights is not supported on this browser or device. Try enabling hardware acceleration or using a different device. You can still edit rallies.";

// FP32 is part of core WebGPU. Only FP16 needs an optional adapter feature.
// Check before the offline download, and again in the worker that runs inference.
export async function replayAdapter(gpu = navigator.gpu) {
  const adapter = await gpu?.requestAdapter({ powerPreference: "high-performance" }).catch(() => null);
  if (!adapter) throw new Error(unavailable);
  return adapter;
}

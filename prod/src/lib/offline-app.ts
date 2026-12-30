import { waitForActivation } from "./on-device/stream-download";

type OfflineStatus = "ready" | "missing" | "changed";

function offlineRequest(worker: ServiceWorker, save: boolean, progress?: (fraction: number) => void) {
  return new Promise<OfflineStatus>((resolve, reject) => {
    const channel = new MessageChannel();
    const timeout = () => { channel.port1.close(); reject(new Error("Offline storage timed out.")); };
    let timer = setTimeout(timeout, 120_000);
    channel.port1.onmessage = ({ data }) => {
      clearTimeout(timer);
      if (typeof data.progress === "number") {
        progress?.(data.progress);
        timer = setTimeout(timeout, 120_000);
        return;
      }
      channel.port1.close();
      if (data.error) reject(new Error("Offline storage unavailable."));
      // Older workers did not verify the requesting tab's build.
      else if (data.changed || (data.ready && !data.version)) resolve("changed");
      else resolve(data.ready ? "ready" : "missing");
    };
    worker.postMessage({ protocol: "volleysplice-offline", save, localOnly: !save, clientAsset: import.meta.url },
      [channel.port2]);
  });
}

export async function prepareAnalysisDownload(signal: AbortSignal, status: (value: string) => void) {
  if (!("serviceWorker" in navigator) || !("caches" in window))
    throw new Error("Use a secure connection and allow site storage to load models and dependencies.");
  status("Checking models and dependencies…");
  let result: OfflineStatus;
  try {
    const url = new URL("volleycut-export-sw.js", window.location.href);
    const existing = await navigator.serviceWorker.getRegistration(url);
    const reuse = existing?.active?.scriptURL === url.href;
    const registration = reuse ? existing : await navigator.serviceWorker.register(url);
    let worker = await waitForActivation(registration);
    // Reuse verified local files without fetching missing models before consent.
    result = await offlineRequest(worker, false);
    if (reuse && result !== "ready") {
      // The worker URL stays constant across builds. Refresh its inventory
      // before downloading anything for an incomplete or older installation.
      signal.throwIfAborted();
      await registration.update().catch(() => undefined);
      const current = await waitForActivation(registration);
      if (current !== worker) {
        worker = current;
        result = await offlineRequest(worker, false);
      }
    }
    signal.throwIfAborted();
    if (result === "missing") {
      if (!window.confirm("Download models and dependencies?\n\nThe full download is about 100 MB. Saved files will be reused. Match Insights will start after the download is verified.")) return false;
      const update = (fraction: number) => status("Downloading models and dependencies · " + Math.floor(fraction * 100) + "%");
      update(0);
      result = await offlineRequest(worker, true, update);
    }
  } catch (cause) {
    signal.throwIfAborted();
    throw new Error("Couldn’t load models and dependencies. Check your connection and browser storage, then try again.", { cause });
  }
  if (result === "changed")
    throw new Error("VolleySplice was updated. Refresh this tab and reconnect the video before generating match insights.");
  return result === "ready";
}

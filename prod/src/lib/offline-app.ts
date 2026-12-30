import { waitForActivation } from "./on-device/stream-download";

function offlineRequest(worker: ServiceWorker, save: boolean, progress?: (fraction: number) => void) {
  return new Promise<boolean>((resolve, reject) => {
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
      else resolve(data.ready);
    };
    worker.postMessage({ protocol: "volleysplice-offline", save, localOnly: !save }, [channel.port2]);
  });
}

export async function prepareAnalysisDownload(signal: AbortSignal, status: (value: string) => void) {
  if (!("serviceWorker" in navigator) || !("caches" in window))
    throw new Error("Use a secure connection and allow site storage to load models and dependencies.");
  status("Checking models and dependencies…");
  try {
    const url = new URL("volleycut-export-sw.js", window.location.href);
    const registration = await navigator.serviceWorker.getRegistration(url);
    const worker = await waitForActivation(registration?.active?.scriptURL === url.href
      ? registration : await navigator.serviceWorker.register(url));
    // Reuse verified local files without fetching missing models before consent.
    if (await offlineRequest(worker, false)) return true;
    signal.throwIfAborted();
    if (!window.confirm("Download models and dependencies?\n\nThe full download is about 100 MB. Saved files will be reused. Deep analysis starts after the download is verified.")) return false;
    const update = (fraction: number) => status("Downloading models and dependencies · " + Math.floor(fraction * 100) + "%");
    update(0);
    if (await offlineRequest(worker, true, update)) return true;
  } catch {
    signal.throwIfAborted();
  }
  throw new Error("Couldn’t load models and dependencies. Check your connection and browser storage, then try again.");
}

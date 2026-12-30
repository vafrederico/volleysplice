import { useEffect, useState } from "react";

function offlineRequest(worker: ServiceWorker, save: boolean, progress: (value: number) => void) {
  return new Promise<boolean>((resolve, reject) => {
    const channel = new MessageChannel();
    const timeout = () => { channel.port1.close(); reject(new Error("Offline download timed out.")); };
    let timer = setTimeout(timeout, 120_000);
    channel.port1.onmessage = ({ data }) => {
      clearTimeout(timer);
      if (typeof data.progress === "number") {
        progress(data.progress);
        timer = setTimeout(timeout, 120_000);
        return;
      }
      channel.port1.close();
      if (data.error) reject(new Error("Offline download failed."));
      else resolve(data.ready);
    };
    worker.postMessage({ protocol: "volleysplice-offline", save }, [channel.port2]);
  });
}

export function OfflineApp() {
  const [progress, setProgress] = useState<number>();
  const [ready, setReady] = useState(false);
  const [error, setError] = useState(false);
  const supported = import.meta.env.PROD && "serviceWorker" in navigator && "caches" in window;
  useEffect(() => {
    if (!supported) return;
    const worker = navigator.serviceWorker.controller;
    if (worker) void offlineRequest(worker, false, setProgress).then(setReady).catch(() => {});
  }, [supported]);

  async function save() {
    setError(false);
    setProgress(0);
    try {
      const script = new URL("volleycut-export-sw.js", window.location.href);
      await navigator.serviceWorker.register(script);
      const registration = await navigator.serviceWorker.ready;
      setReady(await offlineRequest(registration.active!, true, setProgress));
    } catch {
      setError(true);
    } finally { setProgress(undefined); }
  }

  if (!supported) return null;
  return <div className="da-offline">
    {ready ? <span role="status">App and models saved for offline use</span> :
      <button type="button" disabled={progress !== undefined} onClick={save}>
        {progress === undefined ? "Save app and models offline (about 100 MB)" :
          "Saving offline · " + Math.floor(progress * 100) + "%"}
      </button>}
    {error && <p role="alert">Couldn’t save offline. Check your connection and browser storage, then try again.</p>}
  </div>;
}

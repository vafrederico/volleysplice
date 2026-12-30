const PROTOCOL = "volleycut-export-v3";
const CONSUMER_SETTLE_MS = 500;
const PREPARE_TIMEOUT_MS = 15_000;
const PULL_TIMEOUT_MS = 60_000;
const CLOSE_TIMEOUT_MS = 15_000;
const KEEPALIVE_INTERVAL_MS = 10_000;
const IFRAME_CLEANUP_MS = 60_000;

type ReadyRegistration = {
  registration: ServiceWorkerRegistration;
  worker: ServiceWorker;
};

export type StreamDownload = {
  writable: WritableStream<Uint8Array>;
  cancel(reason?: unknown): Promise<void>;
};

let readyRegistration: ReadyRegistration | null = null;

export function supportsServiceWorkerStreamDownload(): boolean {
  return (
    typeof window !== "undefined" &&
    window.isSecureContext &&
    "serviceWorker" in navigator &&
    typeof MessageChannel !== "undefined" &&
    typeof WritableStream !== "undefined"
  );
}

export function waitForActivation(
  registration: ServiceWorkerRegistration,
): Promise<ServiceWorker> {
  const candidate = registration.installing ?? registration.waiting ?? registration.active;
  if (!candidate) {
    return Promise.reject(
      new Error("The export service worker did not install."),
    );
  }

  return new Promise((resolve, reject) => {
    const timeout = window.setTimeout(() => {
      candidate.removeEventListener("statechange", onStateChange);
      reject(
        new Error("The export service worker did not become active in time."),
      );
    }, 15_000);
    const onStateChange = () => {
      if (candidate.state === "activated") {
        window.clearTimeout(timeout);
        candidate.removeEventListener("statechange", onStateChange);
        resolve(candidate);
      } else if (candidate.state === "redundant") {
        window.clearTimeout(timeout);
        candidate.removeEventListener("statechange", onStateChange);
        reject(
          new Error("The export service worker installation was replaced."),
        );
      }
    };
    candidate.addEventListener("statechange", onStateChange);
    onStateChange();
  });
}

async function prepareServiceWorkerStreamDownload(): Promise<ReadyRegistration | null> {
  if (!supportsServiceWorkerStreamDownload()) return null;
  if (readyRegistration?.worker.state === "activated") return readyRegistration;
  try {
    const scriptUrl = new URL(
      `${import.meta.env.BASE_URL}volleycut-export-sw.js`,
      window.location.href,
    );
    const registration = await navigator.serviceWorker.register(scriptUrl);
    const worker = await waitForActivation(registration);
    readyRegistration = { registration, worker };
    return readyRegistration;
  } catch {
    // Registration may be blocked. Allow another attempt on the next export.
    return null;
  }
}

function randomToken(): string {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join(
    "",
  );
}

function exactTransferBuffer(chunk: Uint8Array): ArrayBuffer {
  if (
    chunk.buffer instanceof ArrayBuffer &&
    chunk.byteOffset === 0 &&
    chunk.byteLength === chunk.buffer.byteLength
  ) {
    return chunk.buffer;
  }
  return chunk.slice().buffer;
}

export async function startServiceWorkerStreamDownload(
  fileName: string,
): Promise<StreamDownload | null> {
  const ready = await prepareServiceWorkerStreamDownload();
  if (ready?.worker.state !== "activated") return null;

  const token = randomToken();
  const channel = new MessageChannel();
  const pullCredits: number[] = [];
  let failed: Error | null = null;
  let downloadFrame: HTMLIFrameElement | null = null;
  let consumerSettleTimer: number | null = null;
  let prepareTimer: number | null = null;
  let keepAliveTimer: number | null = null;
  let pendingPull: {
    resolve: (attempt: number) => void;
    reject: (error: Error) => void;
    timeout: number;
  } | null = null;
  let pendingClose: {
    resolve: () => void;
    reject: (error: Error) => void;
    timeout: number;
  } | null = null;

  const clearKeepAlive = () => {
    if (keepAliveTimer !== null) {
      window.clearInterval(keepAliveTimer);
      keepAliveTimer = null;
    }
  };

  const fail = (error: Error) => {
    failed = error;
    if (consumerSettleTimer !== null) window.clearTimeout(consumerSettleTimer);
    if (prepareTimer !== null) window.clearTimeout(prepareTimer);
    if (pendingPull) {
      window.clearTimeout(pendingPull.timeout);
      pendingPull.reject(error);
      pendingPull = null;
    }
    if (pendingClose) {
      window.clearTimeout(pendingClose.timeout);
      pendingClose.reject(error);
      pendingClose = null;
    }
    clearKeepAlive();
  };

  channel.port1.onmessage = (event: MessageEvent) => {
    const message = event.data as {
      protocol?: string;
      type?: string;
      reason?: string;
      attempt?: number;
    };
    if (message?.protocol !== PROTOCOL) return;
    if (message.type === "prepared") {
      if (prepareTimer !== null) {
        window.clearTimeout(prepareTimer);
        prepareTimer = null;
      }
      if (downloadFrame) return;
      const downloadUrl = new URL(
        `__volleycut_export_download__/${token}`,
        ready.registration.scope,
      );
      // A retained iframe is intentional: removing the navigation target can cancel an active
      // browser download, especially while WebKit converts it into a native download task.
      downloadFrame = document.createElement("iframe");
      downloadFrame.hidden = true;
      downloadFrame.setAttribute("aria-hidden", "true");
      downloadFrame.src = downloadUrl.href;
      document.body.append(downloadFrame);
    } else if (
      message.type === "consumer-attached" &&
      Number.isInteger(message.attempt)
    ) {
      if (consumerSettleTimer !== null)
        window.clearTimeout(consumerSettleTimer);
      const attempt = message.attempt;
      consumerSettleTimer = window.setTimeout(() => {
        consumerSettleTimer = null;
        channel.port1.postMessage({
          protocol: PROTOCOL,
          type: "start",
          attempt,
        });
      }, CONSUMER_SETTLE_MS);
    } else if (message.type === "consumer-detached") {
      if (consumerSettleTimer !== null) {
        window.clearTimeout(consumerSettleTimer);
        consumerSettleTimer = null;
      }
    } else if (message.type === "pull") {
      if (!Number.isInteger(message.attempt)) return;
      const attempt = message.attempt as number;
      if (pendingPull) {
        const waiter = pendingPull;
        pendingPull = null;
        window.clearTimeout(waiter.timeout);
        waiter.resolve(attempt);
      } else {
        pullCredits.push(attempt);
      }
    } else if (message.type === "closed") {
      if (pendingClose) {
        const waiter = pendingClose;
        pendingClose = null;
        window.clearTimeout(waiter.timeout);
        waiter.resolve();
      }
    } else if (message.type === "cancel") {
      fail(
        new Error(
          message.reason || "The browser canceled the streamed download.",
        ),
      );
    }
  };
  channel.port1.start();
  prepareTimer = window.setTimeout(() => {
    fail(
      new Error(
        "The browser did not prepare the streamed download. Retry compatible export.",
      ),
    );
  }, PREPARE_TIMEOUT_MS);

  const waitForPull = () => {
    if (failed) return Promise.reject(failed);
    const attempt = pullCredits.shift();
    if (attempt !== undefined) {
      return Promise.resolve(attempt);
    }
    return new Promise<number>((resolve, reject) => {
      const timeout = window.setTimeout(() => {
        pendingPull = null;
        const error = new Error(
          "The browser did not begin the streamed download. Retry with compatible export.",
        );
        failed = error;
        reject(error);
      }, PULL_TIMEOUT_MS);
      pendingPull = { resolve, reject, timeout };
    });
  };

  const writable = new WritableStream<Uint8Array>({
    async write(chunk) {
      const attempt = await waitForPull();
      if (failed) throw failed;
      const buffer = exactTransferBuffer(chunk);
      channel.port1.postMessage(
        { protocol: PROTOCOL, type: "chunk", attempt, buffer },
        [buffer],
      );
    },
    async close() {
      if (consumerSettleTimer !== null)
        window.clearTimeout(consumerSettleTimer);
      if (prepareTimer !== null) window.clearTimeout(prepareTimer);
      if (failed) throw failed;
      const closed = new Promise<void>((resolve, reject) => {
        const timeout = window.setTimeout(() => {
          pendingClose = null;
          const error = new Error(
            "The browser did not finish the streamed response. Retry compatible export.",
          );
          failed = error;
          clearKeepAlive();
          reject(error);
        }, CLOSE_TIMEOUT_MS);
        pendingClose = { resolve, reject, timeout };
      });
      channel.port1.postMessage({ protocol: PROTOCOL, type: "close" });
      await closed;
      clearKeepAlive();
      channel.port1.close();
      const frame = downloadFrame;
      if (frame) window.setTimeout(() => frame.remove(), IFRAME_CLEANUP_MS);
    },
    abort(reason) {
      if (consumerSettleTimer !== null)
        window.clearTimeout(consumerSettleTimer);
      if (prepareTimer !== null) window.clearTimeout(prepareTimer);
      clearKeepAlive();
      channel.port1.postMessage({
        protocol: PROTOCOL,
        type: "error",
        reason:
          reason instanceof Error
            ? reason.message
            : String(reason ?? "Export canceled"),
      });
      channel.port1.close();
      downloadFrame?.remove();
      downloadFrame = null;
    },
  });

  ready.worker.postMessage(
    { protocol: PROTOCOL, type: "prepare", token, fileName },
    [channel.port2],
  );
  // Keep the port active for WebKit. Firefox needs a message event on the
  // service worker itself, even while MP4 fragments are flowing over the port.
  keepAliveTimer = window.setInterval(() => {
    const heartbeat = { protocol: PROTOCOL, type: "heartbeat" };
    channel.port1.postMessage(heartbeat);
    if (ready.worker.state === "activated") ready.worker.postMessage(heartbeat);
  }, KEEPALIVE_INTERVAL_MS);

  return {
    writable,
    async cancel(reason) {
      await writable.abort(reason).catch(() => undefined);
    },
  };
}

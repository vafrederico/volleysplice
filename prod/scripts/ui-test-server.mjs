import { fileURLToPath } from "node:url";
import { createServer } from "vite";

// Headless tests load modules through SSR only. There is no browser to watch,
// prebundle dependencies for, or connect to a shared WebSocket port.
export function createTestServer(options = {}) {
  return createServer({
    root: fileURLToPath(new URL("..", import.meta.url)),
    // The React dev plugin forces client prebundling even with noDiscovery.
    // Use tsconfig's automatic JSX transform and the same source alias as Vite.
    configFile: false,
    base: "./",
    appType: "custom",
    resolve: { alias: { "@": fileURLToPath(new URL("../src", import.meta.url)) }, dedupe: ["react", "react-dom"] },
    server: { middlewareMode: true, hmr: false, ws: false, watch: null },
    optimizeDeps: { noDiscovery: true, include: [] },
    ...options,
  });
}

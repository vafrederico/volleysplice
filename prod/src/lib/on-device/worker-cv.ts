type CvRuntime = typeof import("@techstark/opencv-js");
export async function loadCv(url: string): Promise<CvRuntime> {
  await import(/* @vite-ignore */ url);
  const candidate = (globalThis as unknown as { cv?: CvRuntime & { then?: (callback: () => void) => void } })
    .cv;
  if (!candidate) throw new Error("Image preprocessing could not load.");
  return new Promise((resolve) => {
    const ready = () =>
      resolve(
        new Proxy(candidate, {
          get(target, key, receiver) {
            return key === "then" ? undefined : Reflect.get(target, key, receiver);
          },
        }),
      );
    if (typeof candidate.then === "function") candidate.then(ready);
    else ready();
  });
}

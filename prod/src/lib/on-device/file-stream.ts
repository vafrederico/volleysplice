// Keep forward reads on the same Blob stream. Opening another file range can
// cost more than reading through a small gap between interleaved AAC packets.
const MAX_SKIP = 2 * 1024 * 1024;

type Cursor = {
  reader: ReadableStreamDefaultReader<Uint8Array>;
  position: number;
  pending?: Uint8Array;
  busy: boolean;
};

export function createFileStreamReader(file: Blob) {
  // CustomSource issues at most two concurrent requests. Keep the start of
  // the movie available while its metadata is probed near the end.
  const cursors = new Set<Cursor>();
  let disposed = false;

  function checkActive() {
    if (disposed) throw new DOMException("File reader disposed.", "AbortError");
  }

  function close(cursor: Cursor) {
    if (cursors.delete(cursor)) void cursor.reader.cancel().catch(() => {});
  }

  function acquire(start: number) {
    let oldest: Cursor | undefined;
    let nearest: Cursor | undefined;
    for (const cursor of cursors) {
      if (cursor.busy) continue;
      oldest ??= cursor;
      const gap = start - cursor.position;
      if (gap >= 0 && gap <= MAX_SKIP && (!nearest || cursor.position > nearest.position)) nearest = cursor;
    }
    if (nearest) {
      cursors.delete(nearest);
      cursors.add(nearest);
      return nearest;
    }
    if (cursors.size >= 2) {
      if (!oldest) return;
      close(oldest);
    }
    const reader = file.slice(start).stream().getReader();
    const cursor: Cursor = { reader, position: start, busy: false };
    cursors.add(cursor);
    return cursor;
  }

  async function fill(cursor: Cursor, start: number, end: number) {
    // Browser chunks can straddle the requested range. Only keep the unused
    // tail on this cursor, and give the media cache exactly the bytes it owns.
    const bytes = new Uint8Array(end - start);
    while (cursor.position < end) {
      const chunk = cursor.pending ?? (await cursor.reader.read()).value;
      checkActive();
      if (!chunk?.length) throw new Error("File stream ended early.");
      const count = Math.min(chunk.length, end - cursor.position);
      const from = Math.max(start - cursor.position, 0);
      if (from < count) bytes.set(chunk.subarray(from, count), cursor.position + from - start);
      cursor.position += count;
      cursor.pending = count < chunk.length ? chunk.subarray(count) : undefined;
    }
    return bytes;
  }

  async function read(start: number, end: number) {
    checkActive();
    let cursor: Cursor | undefined;
    try {
      cursor = acquire(start);
      if (cursor) {
        cursor.busy = true;
        return await fill(cursor, start, end);
      }
    } catch {
      if (cursor) close(cursor);
      checkActive();
    } finally {
      if (cursor) cursor.busy = false;
    }
    // A failed stream may have delivered only part of a packet. Retry the
    // whole range from the same File and propagate any file access error.
    const buffer = await file.slice(start, end).arrayBuffer();
    checkActive();
    return new Uint8Array(buffer);
  }

  function dispose() {
    disposed = true;
    for (const cursor of cursors) close(cursor);
  }

  return { read, dispose };
}

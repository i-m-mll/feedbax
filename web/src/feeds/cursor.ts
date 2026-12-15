import type { StudioCursor } from '@/generated/studioContracts';

/**
 * The backend's cursors as the page follows them. A cursor comes from a read or a stream frame's id; the page stores
 * it and passes it back, and only these functions compare two, and only of one instance (one backend process).
 */

/** The cursor a stream frame's id names, written `<instance>:<position>`. */
export function frameCursor(id: string): StudioCursor | null {
  const split = id.lastIndexOf(':');
  const position = Number(id.slice(split + 1));
  return split > 0 && Number.isSafeInteger(position) && position >= 0
    ? { instance: id.slice(0, split), position }
    : null;
}

/** The stream's `after` for a cursor: the form of a frame's id. */
export const streamAfter = (cursor: StudioCursor) => `${cursor.instance}:${cursor.position}`;

/** Whether `cursor` comes after `held`, of the same backend process; a cursor of another process never does. */
export const isAfter = (cursor: StudioCursor, held: StudioCursor) =>
  cursor.instance === held.instance && cursor.position > held.position;

/** The earlier of two cursors of one process, `held` itself when they are equal; of two processes, `next`, which a
 * newer read gave. */
export const earlier = (held: StudioCursor | null, next: StudioCursor) =>
  held && held.instance === next.instance && held.position <= next.position ? held : next;

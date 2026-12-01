import { useEffect, useRef } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { projectRead, type ProjectEditController } from './projectEditController';

/** A read of a step's editor, made when the step is shown and kept as `useKeptStepReads` says. */
export const stepRead = <T>(editor: ProjectEditController, revision: string, read: (signal: AbortSignal) => Promise<T>) => ({
  ...projectRead(editor, revision, read),
  staleTime: Infinity,
  meta: { stepRead: true },
});

/**
 * Keeps the steps' reads until the window reconnects, as it does after the project's source changes, or the revision
 * changes; each is then made again when its step is shown. The revision counts because Undo returns to an earlier one,
 * whose reads must again be the newest for `newestRead` to draw.
 */
export function useKeptStepReads(revision: string, connected: boolean) {
  const queries = useQueryClient();
  const kept = useRef(false);
  useEffect(() => {
    if (!connected) return;
    if (kept.current) void queries.invalidateQueries({ predicate: ({ meta }) => meta?.stepRead === true });
    kept.current = true;
  }, [queries, revision, connected]);
}

import type {
  StudioCursor, StudioPlanCheckFailed, StudioPlanStepChecked, StudioPlanStepCompiled, StudioProjectDocumentsChanged, StudioProjectPlanChanged,
} from '@/generated/studioContracts';
import { isAfter } from '@/feeds/cursor';
import type { StudioJobCommand, StudioJobPort } from './studioJobConnection';
import { openJobPort } from './studioJobStream';

/**
 * Follows the folder `id` on the window's stream from `cursor`, the cursor of the read the window holds: the stream
 * opens there, and plan frames at or before it are ignored. When the stream must be read again, `readAgain` reads the
 * project for a new cursor; when the folder became readable or unreadable, `projectReadAgain` reads the project.
 */
export function watchProjectFolder(
  id: string,
  cursor: StudioCursor,
  handlers: {
    readAgain: () => Promise<StudioCursor>;
    documents: (change: StudioProjectDocumentsChanged, frame: StudioCursor | null) => void;
    projectReadAgain: () => void;
    planChanged?: (event: StudioProjectPlanChanged) => void;
    planStep?: (event: StudioPlanStepCompiled) => void;
    planStepChecked?: (event: StudioPlanStepChecked) => void;
    planCheckFailed?: (event: StudioPlanCheckFailed) => void;
  },
): () => void {
  let port: StudioJobPort | null = null;
  let through = cursor;
  const fresh = (frame: StudioCursor | null) => {
    if (!frame) return true;
    if (!isAfter(frame, through)) return false;
    through = frame;
    return true;
  };

  function open() {
    if (port) return;
    const opened = openJobPort();
    port = opened;
    opened.onmessage = ({ data }) => {
      if (port !== opened) return;
      if (data.type === 'documents' && data.change.project_id === id) handlers.documents(data.change, data.frame);
      if (data.type === 'project-read-again' && data.change.project_id === id) handlers.projectReadAgain();
      if (data.type === 'project-plan-changed' && data.change.project_id === id) handlers.planChanged?.(data.change);
      if (data.type === 'plan-step' && data.compiled.project_id === id && fresh(data.frame)) handlers.planStep?.(data.compiled);
      if (data.type === 'plan-step-checked' && data.checked.project_id === id && fresh(data.frame)) {
        handlers.planStepChecked?.(data.checked);
      }
      if (data.type === 'plan-check-failed' && data.failed.project_id === id && fresh(data.frame)) {
        handlers.planCheckFailed?.(data.failed);
      }
      if (data.type === 'read-again') {
        void handlers.readAgain().then((read) => {
          if (port !== opened) return;
          through = read;
          opened.postMessage({ type: 'read', cursor: read } satisfies StudioJobCommand);
          // A read that fails leaves the stream closed and the window's connection shown as connecting.
        }, () => {});
      }
    };
    opened.postMessage({ type: 'subscribe-folder', folderId: id } satisfies StudioJobCommand);
    opened.postMessage({ type: 'read', cursor: through } satisfies StudioJobCommand);
  }

  function close() {
    if (!port) return;
    const closing = port;
    port = null;
    closing.onmessage = null;
    closing.postMessage({ type: 'release' } satisfies StudioJobCommand);
    closing.close();
  }

  open();
  window.addEventListener('pagehide', close);
  window.addEventListener('pageshow', open);
  return () => {
    window.removeEventListener('pagehide', close);
    window.removeEventListener('pageshow', open);
    close();
  };
}

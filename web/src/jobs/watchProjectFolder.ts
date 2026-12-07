import type {
  StudioPlanCheckFailed, StudioPlanStepChecked, StudioPlanStepCompiled, StudioProjectPlanChanged, StudioProjectRevision,
} from '@/generated/studioContracts';
import type { StudioJobCommand, StudioJobPort } from './studioJobConnection';
import { openJobPort } from './studioJobStream';

export function watchProjectFolder(
  id: StudioProjectRevision['project_id'],
  handlers: {
    revision: (event: StudioProjectRevision) => void;
    connected: () => void;
    planChanged?: (event: StudioProjectPlanChanged) => void;
    planStep?: (event: StudioPlanStepCompiled) => void;
    planStepChecked?: (event: StudioPlanStepChecked) => void;
    planCheckFailed?: (event: StudioPlanCheckFailed) => void;
  },
): () => void {
  let port: StudioJobPort | null = null;

  function open() {
    if (port) return;
    const opened = openJobPort();
    port = opened;
    opened.onmessage = ({ data }) => {
      if (port !== opened) return;
      if (data.type === 'folder-connected') handlers.connected();
      if (data.type === 'folder-revision' && data.revision.project_id === id) handlers.revision(data.revision);
      if (data.type === 'project-plan-changed' && data.change.project_id === id) handlers.planChanged?.(data.change);
      if (data.type === 'plan-step' && data.compiled.project_id === id) handlers.planStep?.(data.compiled);
      if (data.type === 'plan-step-checked' && data.checked.project_id === id) handlers.planStepChecked?.(data.checked);
      if (data.type === 'plan-check-failed' && data.failed.project_id === id) handlers.planCheckFailed?.(data.failed);
    };
    opened.postMessage({ type: 'subscribe-folder', folderId: id } satisfies StudioJobCommand);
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

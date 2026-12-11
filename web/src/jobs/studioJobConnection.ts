import type {
  StudioCursor, StudioJobEvent, StudioPlanCheckFailed, StudioPlanStepChecked, StudioPlanStepCompiled, StudioProjectPlanChanged, StudioProjectRevision,
} from '@/generated/studioContracts';

export type StudioJobConnection = 'connecting' | 'connected' | 'disconnected';

export type StudioJobCommand =
  | { type: 'subscribe'; projectId: string | null }
  | { type: 'subscribe-folder'; folderId: StudioProjectRevision['project_id'] }
  | { type: 'release' }
  | { type: 'retry' }
  | { type: 'read'; cursor: StudioCursor }
  | { type: 'seen'; jobId: string };

export type StudioJobMessage =
  | { type: 'attached' }
  | { type: 'read-again' }
  | { type: 'machines-changed' }
  | { type: 'state'; state: StudioJobConnection }
  | { type: 'event'; event: StudioJobEvent; frame: StudioCursor | null }
  | { type: 'seen'; jobId: string }
  | { type: 'folder-connected' }
  | { type: 'project-plan-changed'; change: StudioProjectPlanChanged }
  | { type: 'plan-step'; compiled: StudioPlanStepCompiled }
  | { type: 'plan-step-checked'; checked: StudioPlanStepChecked }
  | { type: 'plan-check-failed'; failed: StudioPlanCheckFailed }
  | { type: 'folder-revision'; revision: StudioProjectRevision };

/** A subscriber's end of the window's job stream, shaped like a MessagePort. */
export interface StudioJobPort {
  onmessage: ((event: { data: StudioJobMessage }) => void) | null;
  postMessage(command: StudioJobCommand): void;
  close(): void;
}

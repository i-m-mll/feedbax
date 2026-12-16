import type {
  StudioCursor, StudioEarlierJobs, StudioJobEvent, StudioPlanCheckFailed, StudioPlanStepChecked, StudioPlanStepCompiled, StudioProjectDocumentsChanged,
  StudioProjectReadAgain,
} from '@/generated/studioContracts';

export type StudioJobConnection = 'connecting' | 'connected' | 'disconnected';

export type StudioJobCommand =
  | { type: 'subscribe'; projectId: string | null }
  /** Whether the subscriber shows what reads the machines, which the stream then follows. */
  | { type: 'machines'; shown: boolean }
  | { type: 'subscribe-folder'; folderId: string }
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
  /** Ended, seen jobs the window's read counted but did not hold. */
  | { type: 'earlier-jobs'; read: StudioEarlierJobs; frame: StudioCursor | null }
  | { type: 'seen'; jobId: string }
  | { type: 'plan-step'; compiled: StudioPlanStepCompiled; frame: StudioCursor | null }
  | { type: 'plan-step-checked'; checked: StudioPlanStepChecked; frame: StudioCursor | null }
  | { type: 'plan-check-failed'; failed: StudioPlanCheckFailed; frame: StudioCursor | null }
  | { type: 'documents'; change: StudioProjectDocumentsChanged; frame: StudioCursor | null }
  | { type: 'project-read-again'; change: StudioProjectReadAgain };

/** A subscriber's end of the window's job stream, shaped like a MessagePort. */
export interface StudioJobPort {
  onmessage: ((event: { data: StudioJobMessage }) => void) | null;
  postMessage(command: StudioJobCommand): void;
  close(): void;
}

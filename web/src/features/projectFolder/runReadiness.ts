import { studioFormat, studioReason, studioRunReason, studioRunStatus } from '@/components/activity/studioVocabulary';
import type { PlanRunView } from '@/features/pipeline/planView';

/** What keeps Run from running the runs it targets now. */
export type RunBlock =
  | { readonly kind: 'approval' }
  | { readonly kind: 'machine'; readonly machine: string }
  /** The target run whose state stands for why none of them can run. */
  | { readonly kind: 'run'; readonly run: PlanRunView };

const inProgress = new Set<PlanRunView['state']>([
  'queued', 'awaiting_authorization', 'blocked', 'waiting', 'starting', 'running', 'stopping', 'collecting', 'checking',
]);

/**
 * Why Run is disabled, or nothing when it can run. `targets` are the runs Run acts on and `runnable` counts those it
 * would submit; a quote waiting for approval, then an unready machine, come before the runs' own states.
 */
export function runBlock({ targets, runnable, quoted, unreadyMachine }: {
  readonly targets: readonly PlanRunView[];
  readonly runnable: number;
  readonly quoted: boolean;
  /** The chosen machine's name, when it is not ready. */
  readonly unreadyMachine?: string;
}): RunBlock | undefined {
  if (quoted) return { kind: 'approval' };
  if (unreadyMachine !== undefined) return { kind: 'machine', machine: unreadyMachine };
  if (runnable > 0) return undefined;
  const run = targets.find(({ state }) => state === 'cannot_run') ??
    targets.find(({ state }) => inProgress.has(state)) ?? targets[0];
  return run && { kind: 'run', run };
}

export function runBlockReason(block: RunBlock) {
  switch (block.kind) {
    case 'approval': return studioRunStatus('awaiting_authorization');
    case 'machine': return studioReason('unavailable', block.machine);
    case 'run': {
      const status = studioRunStatus(block.run.state);
      const reason = block.run.state === 'cannot_run' ? studioRunReason(block.run) ?? block.run.blockedBy?.label : undefined;
      return reason ? studioFormat('reasonedName', { name: status, reason }) : status;
    }
  }
}

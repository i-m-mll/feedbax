import { studioFormat, studioReason, studioRunReason, studioRunStatus } from '@/components/activity/studioVocabulary';
import type { PlanRunView, PlanStepView, PlanView, RunAddress } from '@/features/pipeline/planView';

/** A run Run brings up to date: one of its targets, or a run upstream of one. */
export interface PlannedRun {
  readonly step: PlanStepView;
  readonly run: PlanRunView;
  readonly target: boolean;
}

/** What keeps Run from running the runs it targets now. */
export type RunBlock =
  | { readonly kind: 'approval' }
  | { readonly kind: 'machine'; readonly machine: string }
  /** A run of the expansion that cannot run; `step` names its step when it is not a target. */
  | { readonly kind: 'cannot'; readonly run: PlanRunView; readonly step?: string }
  /** A run of the expansion live on a machine other than the Run's. */
  | { readonly kind: 'elsewhere'; readonly step: string; readonly machine: string }
  /** Nothing to start: the first live target, or none when every target is Done. */
  | { readonly kind: 'settled'; readonly run?: PlanRunView };

export interface RunReadiness {
  /** The runs Run would start, producers first. */
  readonly start: readonly PlannedRun[];
  /** The Trains Run would start that are not targets, which the user confirms first. */
  readonly confirm: readonly PlannedRun[];
  readonly block?: RunBlock;
}

/** The targets and every run upstream of them, producers first. */
export function runExpansion(plan: PlanView, targets: readonly RunAddress[]): PlannedRun[] {
  const runs = new Map(plan.steps.flatMap((step) => step.runs.map((run) => [run.id, { step, run }] as const)));
  const producers = new Map<string, string[]>();
  for (const { from, to } of plan.edges) producers.set(to.runId, [...producers.get(to.runId) ?? [], from.runId]);
  const targeted = new Set(targets.map(({ runId }) => runId));
  const ordered: PlannedRun[] = [];
  const seen = new Set<string>();
  const visit = (id: string) => {
    if (seen.has(id)) return;
    seen.add(id);
    for (const producer of producers.get(id) ?? []) visit(producer);
    const found = runs.get(id);
    if (found) ordered.push({ ...found, target: targeted.has(id) });
  };
  for (const { runId } of targets) visit(runId);
  return ordered;
}

/**
 * What Run would do with the runs `planned` expands its targets to, on its machine, `rented` when that is not This
 * Mac. Each run is started, joined or kept as the plan's `onRun` says; Run is enabled exactly when nothing blocks it.
 */
export function runReadiness({ planned, rented, quoted, unreadyMachine, machineLabel }: {
  readonly planned: readonly PlannedRun[];
  /** The Run's machine when it is rented. */
  readonly rented?: string;
  readonly quoted: boolean;
  /** The chosen machine's name, when it is not ready. */
  readonly unreadyMachine?: string;
  /** The name of the machine a run is live on, This Mac's when `id` is undefined. */
  readonly machineLabel: (id: string | undefined) => string;
}): RunReadiness {
  const start = planned.filter(({ run }) => run.onRun === 'submit');
  const confirm = rented ? [] : start.filter(({ step, target }) => step.kind === 'train' && !target);
  return { start, confirm, block: block() };

  function block(): RunBlock | undefined {
    if (quoted) return { kind: 'approval' };
    if (unreadyMachine !== undefined) return { kind: 'machine', machine: unreadyMachine };
    const cannot = planned.find(({ run }) => run.onRun === 'cannot');
    if (cannot) return { kind: 'cannot', run: cannot.run, step: cannot.target ? undefined : cannot.step.label };
    const elsewhere = planned.find(({ run }) => run.onRun === 'live' && run.liveTarget !== rented);
    if (elsewhere) return { kind: 'elsewhere', step: elsewhere.step.label, machine: machineLabel(elsewhere.run.liveTarget) };
    if (start.length) return undefined;
    return { kind: 'settled', run: planned.find(({ run, target }) => target && run.onRun === 'live')?.run };
  }
}

export function runBlockReason(block: RunBlock) {
  switch (block.kind) {
    case 'approval': return studioRunStatus('awaiting_authorization');
    case 'machine': return studioReason('unavailable', block.machine);
    case 'cannot': {
      const status = studioRunStatus('cannot_run');
      const reason = studioRunReason(block.run) ?? block.run.blockedBy?.label;
      const named = reason && block.step ? studioFormat('stepReason', { step: block.step, reason }) : reason;
      return named ? studioFormat('reasonedName', { name: status, reason: named }) : status;
    }
    case 'elsewhere': return studioFormat('waitingOnMachine', { step: block.step, machine: block.machine });
    case 'settled': return studioRunStatus(block.run?.state ?? 'succeeded');
  }
}

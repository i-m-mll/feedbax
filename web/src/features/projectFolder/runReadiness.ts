import { studioFormat, studioReason, studioRunReason, studioRunStatus } from '@/components/activity/studioVocabulary';
import { stepName } from '@/components/pipeline/mapGroups';
import type { PlanRunView, PlanStepView, PlanView, RunAddress } from '@/features/pipeline/planView';

/** A run Run brings up to date: one of its targets, or a run upstream of one. */
/** Where a step's statuses are in the saved revision's check: read, still to come, or failed. */
export type StepCheck = 'checked' | 'pending' | 'failed';

/**
 * How a Run made now is held, from the checks of the steps it reads: at once once all are checked; held until they
 * are while any is to come; dropped when one failed, since that wait cannot end.
 */
export function runHold(checks: readonly StepCheck[]): 'wait' | 'never' | undefined {
  return checks.includes('failed') ? 'never' : checks.includes('pending') ? 'wait' : undefined;
}

export interface PlannedRun {
  readonly step: PlanStepView;
  readonly run: PlanRunView;
  readonly target: boolean;
  /** The IDs of the runs it reads. */
  readonly producers: readonly string[];
}

/** What keeps Run from running the runs it targets now. */
export type RunBlock =
  | { readonly kind: 'approval' }
  | { readonly kind: 'machine'; readonly machine: string }
  /** Nothing to start, as a run left out cannot run; `step` names its step when it is not a target. */
  | { readonly kind: 'cannot'; readonly run: PlanRunView; readonly step?: string }
  /** Nothing to start, as a run left out is live where the Run cannot join it; `machine` is undefined for This Mac. */
  | { readonly kind: 'elsewhere'; readonly step: string; readonly machine?: string }
  /** Nothing to start: the first live target, or none when every target is Done. */
  | { readonly kind: 'settled'; readonly run?: PlanRunView };

export interface RunReadiness {
  /** The runs that cannot run or are live where the Run cannot join them, and every run downstream of one, producers first. */
  readonly leftOut: readonly PlannedRun[];
  /** The other runs Run would start, producers first. */
  readonly start: readonly PlannedRun[];
  /** The Trains Run would start that are not targets, which the user confirms first; the Service names other long runs. */
  readonly confirm: readonly PlannedRun[];
  readonly block?: RunBlock;
}

/** The targets and every run upstream of them across edges that are not settled, producers first. */
export function runExpansion(plan: PlanView, targets: readonly RunAddress[]): PlannedRun[] {
  const runs = new Map(plan.steps.flatMap((step) => step.runs.map((run) => [run.id, { step, run }] as const)));
  const producers = new Map<string, string[]>();
  for (const { from, to, settled } of plan.edges) {
    if (!settled) producers.set(to.runId, [...producers.get(to.runId) ?? [], from.runId]);
  }
  const targeted = new Set(targets.map(({ runId }) => runId));
  const ordered: PlannedRun[] = [];
  const seen = new Set<string>();
  const visit = (id: string) => {
    if (seen.has(id)) return;
    seen.add(id);
    for (const producer of producers.get(id) ?? []) visit(producer);
    const found = runs.get(id);
    if (found) ordered.push({ ...found, target: targeted.has(id), producers: producers.get(id) ?? [] });
  };
  for (const { runId } of targets) visit(runId);
  return ordered;
}

/**
 * What Run would do with the runs `planned` expands its targets to, on its machine, `rented` when that is not This
 * Mac. A target runs only with its whole upstream: a run that cannot run, or is live where the Run cannot join it, is
 * left out with everything downstream of it, and the rest is started, joined or kept as the plan's `onRun` says. Run is
 * enabled exactly when nothing blocks it.
 */
export function runReadiness({ planned, rented, quoted, unreadyMachine, machineLabel }: {
  readonly planned: readonly PlannedRun[];
  /** The Run's machine when it is rented. */
  readonly rented?: string;
  readonly quoted: boolean;
  /** The chosen machine's name, when it is not ready. */
  readonly unreadyMachine?: string;
  /** The name of the rented machine a run is live on. */
  readonly machineLabel: (id: string) => string;
}): RunReadiness {
  /** Only a run live on This Mac is joined, and only by a Run on This Mac: each rented session has its own Host. */
  const cause = ({ run }: PlannedRun) => run.onRun === 'cannot' ||
    run.onRun === 'live' && (run.liveTarget !== undefined || rented !== undefined);
  const left = new Set<string>();
  for (const entry of planned) {
    if (cause(entry) || entry.producers.some((id) => left.has(id))) left.add(entry.run.id);
  }
  const leftOut = planned.filter(({ run }) => left.has(run.id));
  const start = planned.filter(({ run }) => !left.has(run.id) && run.onRun === 'submit');
  const confirm = rented ? [] : start.filter(({ step, target }) => step.kind === 'train' && !target);
  return { leftOut, start, confirm, block: block() };

  function block(): RunBlock | undefined {
    if (quoted) return { kind: 'approval' };
    if (unreadyMachine !== undefined) return { kind: 'machine', machine: unreadyMachine };
    if (start.length) return undefined;
    const first = leftOut[0];
    if (first?.run.onRun === 'cannot') return { kind: 'cannot', run: first.run, step: first.target ? undefined : stepName(first.step) };
    const live = first?.run.liveTarget;
    if (first) return { kind: 'elsewhere', step: stepName(first.step), machine: live === undefined ? undefined : machineLabel(live) };
    return { kind: 'settled', run: planned.find(({ run, target }) => target && run.onRun === 'live')?.run };
  }
}

/** What keeps Run Again from running its targets: what keeps Run, except that every target is Done. */
export function againBlock(block: RunBlock | undefined): RunBlock | undefined {
  return block?.kind === 'settled' && !block.run ? undefined : block;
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
    case 'elsewhere': return block.machine === undefined ? studioFormat('waitingForStep', { step: block.step })
      : studioFormat('waitingOnMachine', { step: block.step, machine: block.machine });
    case 'settled': return studioRunStatus(block.run?.state ?? 'succeeded');
  }
}

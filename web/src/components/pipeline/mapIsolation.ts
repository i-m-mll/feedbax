import { useState } from 'react';
import { groupText, mapFoldId, stepName, type MapFold, type MapFoldReach } from './mapGroups';
import type { PlanView } from '@/features/pipeline/planView';
import { bindStudioCommand, type StudioCommand } from '@/features/projectWindow/studioCommands';
import { mapStepLineage, type MapLayout } from './pipelineMapLayout';

type MapIsolationReach = 'lineage' | MapFoldReach;

/** The map drawn with only one step and the steps it reaches. It is a state of the window, never stored. */
export interface MapIsolation {
  readonly stepId: string;
  readonly reach: MapIsolationReach;
  /** The folds opened, by id: each draws its steps. */
  readonly unfolded: readonly string[];
}

const reachCommands = {
  lineage: 'isolate', upstream: 'isolateUpstream', downstream: 'isolateDownstream',
} as const satisfies Record<MapIsolationReach, string>;

/** The plan restricted to the isolated step's reach, or null when the plan no longer has the step. */
export function isolatePlan(
  plan: PlanView, isolation: Pick<MapIsolation, 'stepId' | 'reach'>, { upstream, downstream }: Pick<MapLayout, 'upstream' | 'downstream'>,
): PlanView | null {
  if (!upstream.has(isolation.stepId)) return null;
  const lineage = mapStepLineage([isolation.stepId], upstream, downstream);
  const shown = isolation.reach === 'lineage' ? new Set([...lineage.upstream, ...lineage.downstream])
    : lineage[isolation.reach];
  return {
    steps: plan.steps.filter(({ id }) => shown.has(id)),
    edges: plan.edges.filter(({ from, to }) => shown.has(from.stepId) && shown.has(to.stepId)),
  };
}

/**
 * The isolated map's folds. The step, the steps it reads and that read it, the steps of each opened fold and the
 * `selected` steps are drawn as cards; every other step of `isolated` is folded with the others of its group on its
 * side of the step.
 */
export function isolationFolds(
  isolated: Pick<MapLayout, 'steps' | 'upstream' | 'downstream'>, isolation: MapIsolation, selected: Iterable<string>,
): MapFold[] {
  const { stepId } = isolation;
  const before = mapStepLineage([stepId], isolated.upstream, isolated.downstream).upstream;
  const drawn = new Set([stepId, ...isolated.upstream.get(stepId) ?? [], ...isolated.downstream.get(stepId) ?? [], ...selected]);
  const opened = new Set(isolation.unfolded);
  const folds = new Map<string, MapFold & { steps: MapFold['steps'][number][] }>();
  for (const step of isolated.steps) {
    if (drawn.has(step.id)) continue;
    const path = step.group ?? [];
    const reach = before.has(step.id) ? 'upstream' : 'downstream';
    const id = mapFoldId(path, reach);
    if (opened.has(id)) continue;
    let fold = folds.get(id);
    if (!fold) folds.set(id, fold = { id, path, reach, steps: [] });
    fold.steps.push(step);
  }
  return [...folds.values()];
}

/** The window's isolation of the map: the commands that select and isolate a step, and the one that shows every step again. */
export function useMapIsolation(select: (stepId: string) => void) {
  const [view, setView] = useState<MapIsolation | null>(null);
  const leave = bindStudioCommand('showAllSteps', () => setView(null), { enabled: !!view });
  const unfold = (fold: MapFold): StudioCommand => bindStudioCommand('unfold', () => setView((shown) =>
    shown && !shown.unfolded.includes(fold.id) ? { ...shown, unfolded: [...shown.unfolded, fold.id] } : shown), {
    subject: groupText(fold.path) || undefined, instance: fold.id,
  });
  return {
    shown: view && { view, leave, unfold },
    leave,
    commands: (step: { readonly id: string; readonly label: string }) =>
      (Object.keys(reachCommands) as MapIsolationReach[]).map((reach) =>
        bindStudioCommand(reachCommands[reach], () => {
          select(step.id);
          setView({ stepId: step.id, reach, unfolded: [] });
        }, {
          subject: stepName(step), instance: step.id,
        })),
  };
}

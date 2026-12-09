import { useState } from 'react';
import { stepName } from './mapGroups';
import type { PlanView } from '@/features/pipeline/planView';
import { bindStudioCommand } from '@/features/projectWindow/studioCommands';
import { mapStepLineage, type MapLayout } from './pipelineMapLayout';

type MapIsolationReach = 'lineage' | 'upstream' | 'downstream';

/** The map drawn with only one step and the steps it reaches. It is a state of the window, never stored. */
export interface MapIsolation {
  readonly stepId: string;
  readonly reach: MapIsolationReach;
}

const reachCommands = {
  lineage: 'isolate', upstream: 'isolateUpstream', downstream: 'isolateDownstream',
} as const satisfies Record<MapIsolationReach, string>;

/** The plan restricted to the isolated step's reach, or null when the plan no longer has the step. */
export function isolatePlan(
  plan: PlanView, isolation: MapIsolation, { upstream, downstream }: Pick<MapLayout, 'upstream' | 'downstream'>,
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

/** The window's isolation of the map: the commands that select and isolate a step, and the one that shows every step again. */
export function useMapIsolation(select: (stepId: string) => void) {
  const [view, setView] = useState<MapIsolation | null>(null);
  const leave = bindStudioCommand('showAllSteps', () => setView(null), { enabled: !!view });
  return {
    shown: view && { view, leave },
    leave,
    commands: (step: { readonly id: string; readonly label: string }) =>
      (Object.keys(reachCommands) as MapIsolationReach[]).map((reach) =>
        bindStudioCommand(reachCommands[reach], () => {
          select(step.id);
          setView({ stepId: step.id, reach });
        }, {
          subject: stepName(step), instance: step.id,
        })),
  };
}

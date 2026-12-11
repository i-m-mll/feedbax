import type { PlanStepView } from '@/features/pipeline/planView';
import { stepKinds } from '@/generated/studioContracts';
import type { ProjectEditController } from '../projectEditController';
import { UseSetItems, type SetAuthoring } from '../setAuthoring';
import type { TaskSetUses } from './TaskSets';
import type { TrialSetEdits } from './trialTask';

/**
 * How the Task view of `step` names, edits and uses the Sets of its trials, for its selected runs. `open` shows the Set
 * view on a Set.
 */
export function taskSetUses({ sets, editor, step, setName, open }: {
  sets: SetAuthoring; editor: ProjectEditController; step?: PlanStepView; setName(set: string): string;
  open(set: string): void;
}): { edits: TrialSetEdits; uses: TaskSetUses } {
  if (!step) return { edits: { setName }, uses: { open } };
  const id = step.id;
  const trials = stepKinds[step.kind].sets_in_trials;
  return {
    edits: { setName, weigh: (axis) => sets.fieldWeight(id, axis), sample: (axis) => sets.fieldSampling(id, axis) },
    uses: {
      open,
      toSweep: (axis) => sets.toSweep(id, axis),
      remove: sets.removeField(id),
      add: trials ? <UseSetItems editor={editor} step={id} choose={(set) => sets.useInTrials(id, set)} create={() => sets.newTrialSet(id, open)} /> : undefined,
    },
  };
}

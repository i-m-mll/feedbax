import { MenuItem, MenuSeparator } from '@/components/ui/Menu';
import type { PlanStepView } from '@/features/pipeline/planView';
import { StudioName } from '@/help/StudioName';
import type { ProjectEditController } from '../projectEditController';
import { UseSetItems, type SetAuthoring } from '../setAuthoring';
import type { TaskSetUses } from './TaskSets';
import type { TrialSetEdits } from './trialTask';

/**
 * How the Task view of `step` names, edits and uses the Sets of its trials. `open` shows the Set view on a Set;
 * `someRuns` is whether only some of the step's runs are selected, which an edit here does not narrow.
 */
export function taskSetUses({ sets, editor, step, setName, open, someRuns }: {
  sets: SetAuthoring; editor: ProjectEditController; step?: PlanStepView; setName(set: string): string;
  open(set: string): void; someRuns: boolean;
}): { edits: TrialSetEdits; uses: TaskSetUses } {
  if (!step) return { edits: { setName }, uses: { open } };
  const id = step.id;
  const trials = step.kind === 'train' || step.kind === 'evaluate';
  return {
    edits: { setName, weigh: (axis) => sets.fieldWeight(id, axis), sample: (axis) => sets.fieldSampling(id, axis) },
    uses: {
      open,
      toSweep: (axis) => sets.toSweep(id, axis),
      remove: sets.removeField(id),
      every: someRuns ? step.label : undefined,
      add: trials ? <>
        <UseSetItems editor={editor} step={id} choose={(set) => sets.useInTrials(id, set)} />
        <MenuSeparator />
        <MenuItem onClick={() => sets.newTrialSet(id, open)}><StudioName id="newSet" /></MenuItem>
      </> : undefined,
    },
  };
}

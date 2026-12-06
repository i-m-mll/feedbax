import type { PlanInputView, PlanStepView } from '@/features/pipeline/planView';

type Subset = NonNullable<PlanInputView['subset']>;

/** A row on a card: the runs of one step that one or more of the card's inputs read through the same subset. */
export interface MapInputRow {
  readonly id: string;
  readonly sourceStepId: string;
  readonly sourceLabel: string;
  readonly subset: Subset;
}

/** The row an input's edge ends at: its source step and subset's, or none for an input that reads a whole step. */
export function mapInputRowId({ sourceStepId, subset }: PlanInputView): string | null {
  return sourceStepId && subset ? JSON.stringify([sourceStepId, subset.terms]) : null;
}

/** A card's rows, one per source step and subset its inputs read, in the order of their first input. */
export function mapInputRows(step: PlanStepView): MapInputRow[] {
  const rows = new Map<string, MapInputRow>();
  for (const input of step.inputs) {
    const id = mapInputRowId(input);
    if (id === null || rows.has(id)) continue;
    rows.set(id, { id, sourceStepId: input.sourceStepId!, sourceLabel: input.sourceLabel!, subset: input.subset! });
  }
  return [...rows.values()];
}

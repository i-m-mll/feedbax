import type { StudioPlanStepAddress, StudioPlanStructure, StudioSavedTrainRuns } from '@/generated/studioContracts';

let last = 0;

/**
 * A fixture's `reply`, or a step's share, as the backend states it: its steps in `order`, when it names none the one it
 * lists them in, and the parts it names, else a new part for each step it holds, as to a reader that holds nothing.
 */
export function withParts<R extends StudioPlanStructure | StudioSavedTrainRuns>(reply: R): R {
  const held: StudioPlanStepAddress[] = reply.window_map!.steps.map(({ variant, step_id }) => ({ variant, step_id }));
  return {
    ...reply, order: reply.order ?? [...held, ...reply.pending ?? []],
    parts: reply.parts ?? held.map((address) => ({ ...address, part: ++last })),
  };
}

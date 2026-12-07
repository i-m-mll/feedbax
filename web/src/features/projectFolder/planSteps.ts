import type { StudioPlanStepAddress, StudioPlanStepCompiled, StudioPlanStructure, StudioSavedTrainKey } from '@/generated/studioContracts';
import type { ShownMap, ShownPlan } from './shownPlan';

/** One value per step of a variant, the same for its address and for its runs' keys. */
export const stepAddressId = (variant: string, step: string) => JSON.stringify([variant, step]);

const addressId = ({ variant, step_id }: StudioPlanStepAddress) => stepAddressId(variant, step_id);

/** `base` with every list of `more` appended to its own. */
function extended<T extends object>(base: T, more: T): T {
  const joined = { ...base } as Record<string, unknown>;
  for (const [name, value] of Object.entries(more)) {
    if (Array.isArray(value)) joined[name] = [...(joined[name] as unknown[] | undefined) ?? [], ...value];
  }
  return joined as T;
}

/**
 * `structure` with one compiled step's share merged in: every list extended by the share's, and the step no longer
 * pending. An event of another revision, or of a step `structure` does not hold pending, leaves it as it is.
 */
export function withStepCompiled(structure: StudioPlanStructure, { step, structure: share }: StudioPlanStepCompiled): StudioPlanStructure {
  const id = addressId(step);
  const pending = structure.pending ?? [];
  if (share.revision !== structure.revision || !pending.some((address) => addressId(address) === id)) return structure;
  return {
    ...structure,
    rows: [...structure.rows, ...share.rows],
    window_map: extended(structure.window_map, share.window_map),
    pending: pending.filter((address) => addressId(address) !== id),
  };
}

/** The part of `map` that belongs to the steps `holds` accepts: what each step's `plan_step` event carries. */
function mapShare(map: ShownMap, holds: (variant: string, step: string) => boolean): Partial<ShownMap> {
  const keyed = <T extends { key: StudioSavedTrainKey }>(items: readonly T[] | undefined) =>
    items?.filter(({ key }) => holds(key.variant, key.step));
  return {
    steps: map.steps.filter(({ variant, step_id }) => holds(variant, step_id)),
    rows: keyed(map.rows),
    edges: map.edges.filter(({ to_key }) => holds(to_key.variant, to_key.step)),
    problems: map.problems.filter(({ variant, step }) => variant != null && step != null && holds(variant, step)),
    requests: keyed(map.requests),
    evaluations: keyed(map.evaluations),
    analysis_elements: keyed(map.analysis_elements),
    analysis_figures: keyed(map.analysis_figures),
  };
}

/** The steps of `plan` that hold their place in the plan the window draws. */
const heldSteps = (plan: ShownPlan | undefined) =>
  new Set(plan?.window_map?.steps.map(({ variant, step_id }) => stepAddressId(variant, step_id)));

/**
 * `plan`, which lacks its `pending` steps, with what each of them is drawn from until it compiles: its share of the
 * first of `sources` that holds it. Gives the addresses each source supplied, by the source's index.
 */
export function withPendingShares(
  plan: ShownPlan, pending: readonly StudioPlanStepAddress[], sources: readonly (ShownPlan | undefined)[],
): { plan: ShownPlan; from: ReadonlyMap<string, number> } {
  const map = plan.window_map;
  const from = new Map<string, number>();
  if (!map) return { plan, from };
  let rows = plan.rows;
  let window_map = map;
  const wanted = new Set(pending.map(addressId));
  sources.forEach((source, index) => {
    const held = heldSteps(source);
    const taken = [...wanted].filter((id) => held.has(id));
    if (!source?.window_map || !taken.length) return;
    const takes = new Set(taken);
    const holds = (variant: string, step: string) => takes.has(stepAddressId(variant, step));
    rows = [...rows, ...source.rows.filter(({ key }) => holds(key.variant, key.step))];
    window_map = extended(window_map, mapShare(source.window_map, holds) as ShownMap);
    for (const id of taken) {
      from.set(id, index);
      wanted.delete(id);
    }
  });
  return { plan: from.size ? { ...plan, rows, window_map } : plan, from };
}

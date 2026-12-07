import type {
  StudioPlanCheckFailed, StudioPlanStepAddress, StudioPlanStepChecked, StudioPlanStepCompiled, StudioPlanStructure, StudioProjectWindowMap,
  StudioSavedTrainKey, StudioSavedTrainRuns,
} from '@/generated/studioContracts';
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

/** The latest check `runs` holds of a step, a share or a failure, if any. */
const heldCheck = (runs: StudioSavedTrainRuns, id: string) => Math.max(
  0, ...[...runs.step_checks ?? [], ...runs.failed ?? []].filter((held) => addressId(held) === id).map(({ check }) => check),
);

/** `runs` with nothing of step `id`: neither its share nor its place among the pending, checked or failed steps. */
function withoutStep(runs: StudioSavedTrainRuns, id: string): StudioSavedTrainRuns {
  const mine = ({ variant, step }: { variant?: string | null; step?: string | null }) =>
    variant != null && step != null && stepAddressId(variant, step) === id;
  const others = <T extends { key: StudioSavedTrainKey }>(items: T[]) => items.filter(({ key }) => !mine(key));
  const map = runs.window_map;
  const listed = <T extends StudioPlanStepAddress>(items: T[] | undefined) => items?.filter((address) => addressId(address) !== id);
  return {
    ...runs,
    rows: others(runs.rows),
    window_map: map && {
      ...map,
      steps: map.steps.filter(({ variant, step_id }) => !mine({ variant, step: step_id })),
      rows: others(map.rows),
      edges: map.edges.filter(({ to_key }) => !mine(to_key)),
      problems: map.problems.filter((problem) => !mine(problem)),
      requests: map.requests && others(map.requests),
      evaluations: map.evaluations && others(map.evaluations),
      analysis_elements: map.analysis_elements && others(map.analysis_elements),
      analysis_figures: map.analysis_figures && others(map.analysis_figures),
    },
    pending: listed(runs.pending),
    step_checks: listed(runs.step_checks),
    failed: listed(runs.failed),
  };
}

/**
 * `runs` with the share of a step checked as `event` says in place of what it holds of the step, unless it holds the
 * step from the same check or a later one, a share or a failure. An event of another revision leaves `runs` as it is.
 */
export function withStepChecked(runs: StudioSavedTrainRuns, event: StudioPlanStepChecked): StudioSavedTrainRuns {
  const id = addressId(event.step);
  if (event.revision !== runs.revision || heldCheck(runs, id) >= event.check || !runs.window_map) return runs;
  const kept = withoutStep(runs, id);
  const share = event.runs;
  return {
    ...kept,
    host_answered: runs.host_answered && share.host_answered,
    rows: [...kept.rows, ...share.rows],
    window_map: share.window_map ? extended(kept.window_map!, share.window_map) : kept.window_map,
    step_checks: [...kept.step_checks ?? [], { variant: event.step.variant, step_id: event.step.step_id, check: event.check }],
  };
}

/**
 * `runs` with each step of `event` failed, unless it holds the step from the same check or a later one: the step's
 * share leaves the reply, and what the window drew of it stays, unchecked.
 */
export function withCheckFailed(runs: StudioSavedTrainRuns, event: StudioPlanCheckFailed): StudioSavedTrainRuns {
  if (event.revision !== runs.revision) return runs;
  return event.steps.reduce((held, step) => {
    const id = addressId(step);
    if (heldCheck(held, id) >= event.check) return held;
    const kept = withoutStep(held, id);
    return { ...kept, failed: [...kept.failed ?? [], { ...step, check: event.check, code: event.code }] };
  }, runs);
}

/** The steps `runs` holds failed, by their ids. */
export const failedSteps = (runs: StudioSavedTrainRuns | undefined) => new Set(runs?.failed?.map(addressId));

export function withCheckedSteps(plan: ShownPlan, runs: StudioSavedTrainRuns): ShownPlan {
  const map = plan.window_map;
  const checked = new Set(runs.step_checks?.map(addressId));
  if (!map || !runs.window_map || !checked.size) return plan;
  const mine = ({ variant, step }: { variant?: string | null; step?: string | null }) =>
    variant != null && step != null && checked.has(stepAddressId(variant, step));
  const others = <T extends { key: StudioSavedTrainKey }>(items: T[]) => items.filter(({ key }) => !mine(key));
  const { variants: _variants, regroup_refused: _refused, ...shares } = runs.window_map;
  const kept: ShownMap = {
    ...map,
    steps: map.steps.filter(({ variant, step_id }) => !mine({ variant, step: step_id })),
    rows: others(map.rows),
    edges: map.edges.filter(({ to_key }) => !mine(to_key)),
    problems: map.problems.filter((problem) => !mine(problem)),
    requests: map.requests && others(map.requests),
    evaluations: map.evaluations && others(map.evaluations),
    analysis_elements: map.analysis_elements && others(map.analysis_elements),
    analysis_figures: map.analysis_figures && others(map.analysis_figures),
  };
  return {
    revision: plan.revision,
    rows: [...others(plan.rows), ...runs.rows],
    window_map: extended(kept, shares as unknown as ShownMap),
  };
}

import type { StudioPlanStepAddress, StudioSavedTrainKey, StudioSavedTrainRuns } from '@/generated/studioContracts';
import type { ShownMap, ShownPlan, ShownTrainRow } from './shownPlan';

/** One value per step of a variant, the same for its address and for its runs' keys. */
export const stepAddressId = (variant: string, step: string) => JSON.stringify([variant, step]);

export const addressId = ({ variant, step_id }: StudioPlanStepAddress) => stepAddressId(variant, step_id);

/** Each step's place in `order`, the revision's steps in pipeline order, by `stepAddressId`. */
type Places = ReadonlyMap<string, number>;

const places = (order: StudioPlanStepAddress[] | undefined): Places => new Map(order?.map((address, place) => [addressId(address), place]));

type Stepped = { variant?: string | null; step?: string | null };

/** The step an item of a plan list belongs to: its key's, an edge's reader's, a step's own; none for a revision's. */
function itemStep(item: unknown): Stepped {
  const held = item as { key?: Stepped; to_key?: Stepped; step_id?: string } & Stepped;
  if (held.to_key) return held.to_key;
  if (held.key) return held.key;
  return held.step_id !== undefined ? { variant: held.variant, step: held.step_id } : held;
}

/** An item's place in pipeline order: before every step if it belongs to none, after them if `places` lacks its step. */
function itemPlace(item: unknown, at: Places) {
  const { variant, step } = itemStep(item);
  if (variant == null || step == null) return -1;
  return at.get(stepAddressId(variant, step)) ?? Infinity;
}

/** `held` and `more`, each in pipeline order, merged in that order; `held` first among items of one place. */
function merged<T>(held: readonly T[], more: readonly T[], at: Places): T[] {
  if (!more.length) return [...held];
  const joined: T[] = [];
  let next = 0;
  for (const item of more) {
    const place = itemPlace(item, at);
    while (next < held.length && itemPlace(held[next], at) <= place) joined.push(held[next++]);
    joined.push(item);
  }
  return [...joined, ...held.slice(next)];
}

/** `more` without what belongs to no step and `held` has, as a package's Problem that several steps' shares carry. */
function unheld<T>(held: readonly T[], more: readonly T[], at: Places): readonly T[] {
  const whole = new Set(held.filter((item) => itemPlace(item, at) === -1).map((item) => JSON.stringify(item)));
  return whole.size ? more.filter((item) => itemPlace(item, at) !== -1 || !whole.has(JSON.stringify(item))) : more;
}

/** `base` with every list of `more` merged into its own in pipeline order. */
function extended<T extends object>(base: T, more: T, at: Places): T {
  const joined = { ...base } as Record<string, unknown>;
  for (const [name, value] of Object.entries(more)) {
    if (!Array.isArray(value)) continue;
    const held = (joined[name] as unknown[] | undefined) ?? [];
    joined[name] = merged(held, unheld(held, value, at), at);
  }
  return joined as T;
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
    problems: map.problems.filter((problem) => !mine(problem.at ?? {})),
    requests: map.requests && others(map.requests),
    evaluations: map.evaluations && others(map.evaluations),
    analysis_elements: map.analysis_elements && others(map.analysis_elements),
    analysis_figures: map.analysis_figures && others(map.analysis_figures),
  };
  const at = places(runs.order);
  return {
    revision: plan.revision,
    rows: merged<ShownTrainRow>(others(plan.rows), runs.rows, at),
    window_map: extended(kept, shares as unknown as ShownMap, at),
  };
}

import type { Refusal, StudioSavedTrainKey } from '@/generated/studioContracts';
import { itemsByStep, listNames } from './planItems';
import { stepAddressId } from './planSteps';
import type { ShownMap, ShownPlan } from './shownPlan';

/** One step's share of a shown plan: what belongs to its runs, its own record, and the Problems on it. */
export interface ShownShare {
  readonly rows: ShownPlan['rows'];
  readonly map: Required<Omit<ShownMap, 'variants' | 'regroup_refused'>>;
}

/**
 * A shown plan by step. A step that no edit, event or check changed keeps its share, the same object, from one plan to
 * the next, so what is made from a share alone is made once.
 */
export interface PlanShares {
  /** What belongs to no step of one variant. */
  readonly header: Pick<ShownMap, 'variants' | 'regroup_refused'> & { readonly problems: readonly Refusal[] };
  /** Each step's share by its `stepAddressId`, in pipeline order. */
  readonly steps: ReadonlyMap<string, ShownShare>;
}

const known = new WeakMap<ShownPlan, PlanShares>();

/** Notes that `plan` is made of `shares`. */
export function sharedPlan<P extends ShownPlan>(plan: P, shares: PlanShares): P {
  known.set(plan, shares);
  return plan;
}

/** The shares of `plan`: those it was made of, or the plan split. */
export function sharesOf(plan: ShownPlan): PlanShares {
  let shares = known.get(plan);
  if (!shares) {
    const { steps, loose } = itemsByStep(plan);
    const order = new Set([
      ...plan.window_map?.steps.map(({ variant, step_id }) => stepAddressId(variant, step_id)) ?? [], ...steps.keys(),
    ]);
    shares = {
      header: { variants: plan.window_map?.variants ?? [], regroup_refused: plan.window_map?.regroup_refused, problems: loose },
      steps: new Map([...order].map((id) => [id, shareOf(steps.get(id) ?? {})])),
    };
    known.set(plan, shares);
  }
  return shares;
}

const shareOf = (lists: Record<string, readonly unknown[]>) => ({
  rows: lists[''] ?? [], map: Object.fromEntries(listNames.map((name) => [name, lists[name] ?? []])),
}) as unknown as ShownShare;

/** `shares` as one plan of `revision`, each list in pipeline order. */
export function planOf(revision: string, shares: PlanShares, notices?: ShownPlan['notices']): ShownPlan {
  const all = [...shares.steps.values()];
  const { variants, regroup_refused, problems } = shares.header;
  const lists = Object.fromEntries(listNames.map((name) =>
    [name, [...name === 'problems' ? problems : [], ...all.flatMap(({ map }) => map[name] as readonly unknown[])]]));
  return sharedPlan({
    revision, rows: all.flatMap(({ rows }) => rows), ...notices && { notices },
    window_map: { variants, ...regroup_refused !== undefined && { regroup_refused }, ...lists } as unknown as ShownMap,
  }, shares);
}

/** `plan` with `change` made to each step's share; a plan none of whose shares change is the same plan. */
export function withShares(
  plan: ShownPlan, change: (share: ShownShare, id: string) => ShownShare, notices = plan.notices,
): ShownPlan {
  const shares = sharesOf(plan);
  let changed = notices !== plan.notices;
  const steps = new Map<string, ShownShare>();
  for (const [id, share] of shares.steps) {
    const now = change(share, id);
    changed ||= now !== share;
    steps.set(id, now);
  }
  return changed ? planOf(plan.revision, { header: shares.header, steps }, notices) : plan;
}

/** A value made from a share alone, made once for each share. */
export function ofShare<T>(make: (share: ShownShare) => T): (share: ShownShare) => T {
  const made = new WeakMap<ShownShare, { readonly value: T }>();
  return (share) => {
    let held = made.get(share);
    if (!held) made.set(share, held = { value: make(share) });
    return held.value;
  };
}

const runIds = new WeakMap<object, string>();

/** One value per run, the same for every key that names it. */
export function savedRunId(key: StudioSavedTrainKey): string {
  let id = runIds.get(key);
  if (id === undefined) runIds.set(key, id = JSON.stringify([key.variant, key.step, key.row]));
  return id;
}

const rowsById = ofShare(({ map }) => new Map(map.rows.map((row) => [savedRunId(row.key), row])));

/** The plan's rows of the step whose `stepAddressId` is `step`, by `savedRunId`. */
export function planRows(plan: ShownPlan, step: string) {
  const share = sharesOf(plan).steps.get(step);
  return share && rowsById(share);
}

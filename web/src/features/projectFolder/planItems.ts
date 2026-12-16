import type { Refusal, StudioPlanMap, StudioPlanStepAddress, StudioSavedTrainKey } from '@/generated/studioContracts';
import { stepAddressId } from './planSteps';

export type Items = readonly unknown[];
export type Lists = Record<string, Items>;

/** The lists of a window map: one item or more per step. */
export const listNames = [
  'steps', 'rows', 'edges', 'problems', 'requests', 'evaluations', 'analysis_elements', 'analysis_figures',
] as const satisfies readonly Exclude<keyof StudioPlanMap, 'variants' | 'regroup_refused'>[];
export type ListName = typeof listNames[number];

/** The run an item of a list is of; none for a step's own record or for a Problem of no run. */
export function itemRun(name: ListName, item: unknown): Partial<StudioSavedTrainKey> {
  if (name === 'steps') {
    const { variant, step_id: step } = item as StudioPlanStepAddress;
    return { variant, step };
  }
  if (name === 'edges') return (item as { to_key: StudioSavedTrainKey }).to_key;
  if (name !== 'problems') return (item as { key: StudioSavedTrainKey }).key;
  const { variant, step, row } = (item as Refusal).at ?? {};
  return variant == null || step == null ? {} : { variant, step, ...row != null && { row } };
}

export const noItems: Items = [];
export const listsOf = (map: object | null | undefined) => (map ?? {}) as Partial<Lists>;

/** `message`'s items by the id of their step: the share's own `rows`, under `''`, and each list of its map. */
export function itemsByStep(message: { readonly rows: readonly { readonly key: StudioSavedTrainKey }[]; readonly window_map?: object | null }) {
  const steps = new Map<string, Record<string, unknown[]>>();
  const loose: Refusal[] = [];
  const add = (name: ListName | '', { variant, step }: Partial<StudioSavedTrainKey>, item: unknown) => {
    if (variant === undefined || step === undefined) {
      loose.push(item as Refusal);
      return;
    }
    const id = stepAddressId(variant, step);
    let lists = steps.get(id);
    if (!lists) steps.set(id, lists = {});
    (lists[name] ??= []).push(item);
  };
  for (const row of message.rows) add('', row.key, row);
  const map = listsOf(message.window_map);
  for (const name of listNames) for (const item of map[name] ?? noItems) add(name, itemRun(name, item), item);
  return { steps, loose };
}

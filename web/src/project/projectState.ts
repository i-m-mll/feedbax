import { useCallback, useMemo, useSyncExternalStore } from 'react';
import type { StudioCursor, StudioPlanStepAddress, StudioSavedTrainKey, StudioSavedTrainRuns } from '@/generated/studioContracts';
import { isAfter } from '@/feeds/cursor';
import { itemRun, listNames, type Items, type ListName, type Lists } from '@/features/projectFolder/planItems';
import {
  type CompiledStep, type HeldPlan, type PlanReply, type StepChecked,
} from '@/features/projectFolder/planParts';
import { addressId } from '@/features/projectFolder/planSteps';

/**
 * The page's state of a project: one entry for each step and part (what was compiled, what a check found), and one for
 * each of its runs, by key. Each entry holds the position of the backend's feed it was set at. A value from a position
 * before the entry's is dropped, so replies and events may arrive in any order, and a subscriber is told once for an
 * event that changes its entry and for nothing else.
 */

/** Which of a step's two parts: the compiled one (what it plans), or the checked one (what its check found). */
export type Part = 'compiled' | 'checked';

/** What an entry is of: a step, or one run of it. */
export type Name =
  | { readonly of: 'step'; readonly part: Part; readonly address: StudioPlanStepAddress }
  | { readonly of: 'run'; readonly part: Part; readonly key: StudioSavedTrainKey };

export const stepName = (part: Part, address: StudioPlanStepAddress): Name => ({ of: 'step', part, address });
export const runName = (part: Part, key: StudioSavedTrainKey): Name => ({ of: 'run', part, key });
export const nameId = (name: Name) => name.of === 'step'
  ? `step:${name.part}:${addressId(name.address)}`
  : `run:${name.part}:${JSON.stringify([name.key.variant, name.key.step, name.key.row])}`;

/** A step entry: the part's number, its runs' rows in order, and the items that belong to no run; or the failure of its check. */
export type StepValue =
  | { readonly kind: 'part'; readonly part: number; readonly runs: readonly string[]; readonly own: Lists }
  | { readonly kind: 'failed'; readonly runs: readonly string[]; readonly refusals: unknown; readonly defect: unknown };

/** A run entry: the items of each list of the part that belong to the run, the run's own row under `''`. */
export type RunValue = Lists;

/** An entry as a component reads it. `pending` is a value that may be out of date and is being read again. */
export interface Entry<V> {
  readonly value: V;
  readonly pending: boolean;
}
const absent: Entry<undefined> = { value: undefined, pending: false };

/** A step's part as completed from what was sent: `HeldPart` of `planParts.ts`. */
export interface PartLike {
  readonly part: number;
  readonly rows: Items;
  readonly map: object;
}
export type Incoming =
  | { readonly kind: 'part'; readonly held: PartLike }
  | { readonly kind: 'failed'; readonly refusals?: unknown; readonly defect?: unknown };

/** `read` is a reply, which may come from another backend process and then replaces what is held; `event` is a frame of the connected one. */
export type Source = 'read' | 'event';

interface Slot {
  readonly name: Name;
  readonly entry: Entry<StepValue | RunValue>;
  readonly position: StudioCursor;
}

function sameJson(left: unknown, right: unknown): boolean {
  if (Object.is(left, right)) return true;
  if (typeof left !== 'object' || typeof right !== 'object' || !left || !right) return false;
  if (Array.isArray(left) !== Array.isArray(right)) return false;
  const [a, b] = [left as Record<string, unknown>, right as Record<string, unknown>];
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every((key) => key in b && sameJson(a[key], b[key]));
}

/** Whether a value set at `position` is newer than what `held` holds: a read of another backend process always is. */
const supersedes = (position: StudioCursor, held: Slot | undefined, source: Source) =>
  !held || isAfter(position, held.position) || (source === 'read' && position.instance !== held.position.instance);

const sameStep = (held: StepValue, next: StepValue) =>
  held.kind === 'part' ? next.kind === 'part' && held.part === next.part : next.kind === 'failed' && sameJson(held, next);
const sameRun = (held: RunValue, next: RunValue) => {
  const names = Object.keys(held);
  return names.length === Object.keys(next).length && names.every((name) => name in next && sameJson(held[name], next[name]));
};

/** `part` cut by run: the rows in order, the items of no run, and each run's items. */
function split({ rows, map }: PartLike) {
  const order = rows.map((row) => itemRun('rows', row).row!);
  const known = new Set(order);
  const own: Record<string, unknown[]> = {};
  const byRun = new Map<string, Record<string, unknown[]>>(order.map((row) => [row, {}]));
  const add = (name: ListName | '', item: unknown) => {
    const { row } = itemRun(name || 'rows', item);
    const into = row !== undefined && known.has(row) ? byRun.get(row)! : own;
    (into[name] ??= []).push(item);
  };
  for (const row of rows) add('', row);
  const lists = map as Partial<Lists>;
  for (const name of listNames) for (const item of lists[name] ?? []) add(name, item);
  return { order, own, byRun };
}

/**
 * The page's keyed store. `readAgain` makes every entry pending and calls `request` once with the names that have a
 * subscriber.
 */
export class ProjectState {
  private readonly slots = new Map<string, Slot>();
  private readonly listeners = new Map<string, Set<() => void>>();

  constructor(private readonly request: (names: readonly Name[]) => void) {}

  get = <V extends StepValue | RunValue>(name: Name): Entry<V | undefined> =>
    (this.slots.get(nameId(name))?.entry as Entry<V> | undefined) ?? absent;

  subscribe(name: Name, listener: () => void): () => void {
    const id = nameId(name);
    let held = this.listeners.get(id);
    if (!held) this.listeners.set(id, held = new Set());
    held.add(listener);
    return () => {
      held.delete(listener);
      if (!held.size) this.listeners.delete(id);
    };
  }

  /** `incoming` for one step, from a frame or a reply at `position`. */
  setStep(part: Part, address: StudioPlanStepAddress, incoming: Incoming, position: StudioCursor, source: Source) {
    const changed = new Set<string>();
    this.putStep(changed, part, address, incoming, position, source);
    this.tell(changed);
  }

  /**
   * A reply of `part` read at `position`: `steps`, the ones it gives, and `order`, every step the project has; a step
   * of `part` that is no longer in the project, and was set before `position`, is removed.
   */
  read(part: Part, steps: readonly { readonly address: StudioPlanStepAddress; readonly incoming: Incoming }[],
    order: readonly StudioPlanStepAddress[], position: StudioCursor) {
    const changed = new Set<string>();
    for (const { address, incoming } of steps) this.putStep(changed, part, address, incoming, position, 'read');
    const present = new Set(order.map(addressId));
    for (const slot of [...this.slots.values()]) {
      const { name } = slot;
      if (name.of === 'step' && name.part === part && !present.has(addressId(name.address))) {
        this.putStep(changed, part, name.address, undefined, position, 'read');
      }
    }
    this.tell(changed);
  }

  /** Every entry is pending: what is drawn stays drawn. Those with a subscriber are read, once. */
  readAgain() {
    const changed = new Set<string>();
    const names: Name[] = [];
    for (const [id, slot] of this.slots) {
      if (!slot.entry.pending) {
        this.slots.set(id, { ...slot, entry: { value: slot.entry.value, pending: true } });
        changed.add(id);
      }
      if (this.listeners.has(id)) {
        names.push(slot.name);
      }
    }
    this.tell(changed);
    if (names.length) this.request(names);
  }

  private tell(changed: ReadonlySet<string>) {
    for (const id of changed) for (const listener of [...this.listeners.get(id) ?? []]) listener();
  }

  private settle(changed: Set<string>, id: string) {
    const held = this.slots.get(id);
    if (held?.entry.pending) {
      this.slots.set(id, { ...held, entry: { value: held.entry.value, pending: false } });
      changed.add(id);
    }
  }

  /** Sets one entry, or removes it for `undefined`; `same` says whether the value held is the one given. */
  private put<V extends StepValue | RunValue>(
    changed: Set<string>, name: Name, value: V | undefined, same: (held: V) => boolean, position: StudioCursor, source: Source,
  ) {
    const id = nameId(name);
    const held = this.slots.get(id);
    if (!supersedes(position, held, source)) return;
    if (value === undefined) {
      if (this.slots.delete(id)) changed.add(id);
    } else if (held && same(held.entry.value as V)) {
      this.slots.set(id, { ...held, position });
      this.settle(changed, id);
    } else {
      this.slots.set(id, { name, entry: { value, pending: false }, position });
      changed.add(id);
    }
  }

  private putStep(
    changed: Set<string>, part: Part, address: StudioPlanStepAddress, incoming: Incoming | undefined, position: StudioCursor, source: Source,
  ) {
    const name = stepName(part, address);
    const held = this.slots.get(nameId(name));
    const prior = held?.entry.value as StepValue | undefined;
    const keyOf = (row: string) => runName(part, { variant: address.variant, step: address.step_id, row });
    if (!supersedes(position, held, source)) {
      // A read at the position the entry was set at says it is current.
      if (held && source === 'read' && position.instance === held.position.instance && position.position === held.position.position) {
        this.settle(changed, nameId(name));
        for (const row of prior?.runs ?? []) this.settle(changed, nameId(keyOf(row)));
      }
      return;
    }
    if (incoming === undefined) {
      this.put<StepValue>(changed, name, undefined, () => false, position, source);
      for (const row of prior?.runs ?? []) this.put<RunValue>(changed, keyOf(row), undefined, () => false, position, source);
      return;
    }
    const cut = incoming.kind === 'part' ? split(incoming.held) : undefined;
    const next: StepValue = cut
      ? { kind: 'part', part: (incoming as { held: PartLike }).held.part, runs: cut.order, own: cut.own }
      : { kind: 'failed', runs: prior?.runs ?? [], refusals: (incoming as { refusals?: unknown }).refusals, defect: (incoming as { defect?: unknown }).defect };
    const unchanged = !!prior && sameStep(prior, next);
    this.put<StepValue>(changed, name, next, () => unchanged, position, source);
    if (unchanged) {
      for (const row of prior!.runs) this.settle(changed, nameId(keyOf(row)));
    } else if (cut) {
      for (const row of cut.order) {
        const items = cut.byRun.get(row)!;
        this.put<RunValue>(changed, keyOf(row), items, (held) => sameRun(held, items), position, source);
      }
      const kept = new Set(cut.order);
      for (const row of prior?.runs ?? []) if (!kept.has(row)) this.put<RunValue>(changed, keyOf(row), undefined, () => false, position, source);
    }
  }
}

function useEntry<V extends StepValue | RunValue>(state: ProjectState, name: Name): Entry<V | undefined> {
  const id = nameId(name);
  // The name is a function of its id.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const stable = useMemo(() => name, [id]);
  const subscribe = useCallback((listener: () => void) => state.subscribe(stable, listener), [state, stable]);
  return useSyncExternalStore(subscribe, () => state.get<V>(stable));
}

/** A step's compiled part: its runs as planned. */
export const useStep = (state: ProjectState, address: StudioPlanStepAddress) => useEntry<StepValue>(state, stepName('compiled', address));
/** A step's checked part: what its check found. */
export const useStepStatus = (state: ProjectState, address: StudioPlanStepAddress) => useEntry<StepValue>(state, stepName('checked', address));
/** One run of a step's part. */
export const useRun = (state: ProjectState, part: Part, key: StudioSavedTrainKey) => useEntry<RunValue>(state, runName(part, key));

/** The steps of a reply `held` of `part` at `cursor`, and the checks that failed in it. */
export function readReply<R extends PlanReply>(state: ProjectState, part: Part, held: HeldPlan<R>, cursor: StudioCursor) {
  const { order = [] } = held.reply;
  const steps = order.flatMap((address) => {
    const have = held.parts.get(addressId(address));
    return have ? [{ address, incoming: { kind: 'part', held: have } as const }] : [];
  });
  const failed = ((held.reply as Partial<StudioSavedTrainRuns>).failed ?? []).map(({ variant, step_id, refusals, defect }) => (
    { address: { variant, step_id }, incoming: { kind: 'failed', refusals, defect } as const }
  ));
  state.read(part, [...steps, ...failed], order, cursor);
}

/** A compiled step an event gave, at the cursor of its frame. */
export const feedCompiled = (state: ProjectState, { step, part }: CompiledStep, cursor: StudioCursor) =>
  state.setStep('compiled', step, { kind: 'part', held: part }, cursor, 'event');

/** A step's check an event gave, at the cursor of its frame. */
export const feedChecked = (state: ProjectState, check: StepChecked, cursor: StudioCursor) =>
  state.setStep('checked', check.step, 'failure' in check
    ? { kind: 'failed', ...check.failure }
    : { kind: 'part', held: check.taken.part }, cursor, 'event');

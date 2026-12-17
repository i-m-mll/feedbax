import { createContext, useCallback, useContext, useEffect, useMemo, useSyncExternalStore } from 'react';
import type {
  Refusal, StudioCursor, StudioPlanCheckFailed, StudioPlanStepAddress, StudioPlanStepChecked, StudioPlanStepCompiled,
  StudioPlanStepFailure, StudioPlanStructure, StudioSavedTrainKey, StudioSavedTrainRuns,
} from '@/generated/studioContracts';
import { itemRun, itemsByStep, listNames, noItems, type Items, type ListName, type Lists } from '@/features/projectFolder/planItems';
import { PlanParts, type HeldPart, type HeldPlan, type PlanReply } from '@/features/projectFolder/planParts';
import { addressId } from '@/features/projectFolder/planSteps';

/**
 * The page's state of a project, and the one holder of its plan: for each of a step's two parts, the header of the
 * last reply read (its revision, its steps in order, what belongs to no step) and one entry per step, and one entry
 * for each of its runs, by key. Each entry holds the position it was set at: a compiled part's number or a check's
 * number, of the backend process the event connection last reached. A value of the entry's revision from a position
 * before the entry's is dropped, so replies and events may arrive in any order, and a subscriber is told once for an
 * event that changes its entry and for nothing else. A value of the saved revision replaces one held from another
 * revision whatever their positions: a step an edit leaves as it was keeps its part's number in the next revision.
 *
 * Until each reply and event carries the backend's cursor ([issue:3274399], B1c), two rules stand in for its order:
 * a reply or an event of a revision other than the saved one is dropped, and a run keeps the results of an earlier
 * revision only while it makes the same requests (`planWithKeptResults`).
 */

/** Which of a step's two parts: the compiled one (what it plans), or the checked one (what its check found). */
export type Part = 'compiled' | 'checked';
interface Replies {
  readonly compiled: StudioPlanStructure;
  readonly checked: StudioSavedTrainRuns;
}

/** What an entry is of: a step, or one run of it. */
export type Name =
  | { readonly of: 'step'; readonly part: Part; readonly address: StudioPlanStepAddress }
  | { readonly of: 'run'; readonly part: Part; readonly key: StudioSavedTrainKey };

export const stepName = (part: Part, address: StudioPlanStepAddress): Name => ({ of: 'step', part, address });
export const runName = (part: Part, key: StudioSavedTrainKey): Name => ({ of: 'run', part, key });
export const nameId = (name: Name) => name.of === 'step'
  ? `step:${name.part}:${addressId(name.address)}`
  : `run:${name.part}:${JSON.stringify([name.key.variant, name.key.step, name.key.row])}`;

/** A step's whole part as completed from what was sent: `HeldPart` of `planParts.ts`. */
export interface PartLike {
  readonly part: number;
  readonly rows: Items;
  readonly map: object;
}

/**
 * A step entry, of the revision it was read in: the part, its runs' rows in order and the items that belong to no run;
 * or the failure of its check, with the part it replaced.
 */
export type StepValue =
  | { readonly kind: 'part'; readonly revision: string; readonly part: number; readonly held: PartLike; readonly runs: readonly string[]; readonly own: Lists }
  | {
    readonly kind: 'failed'; readonly revision: string; readonly runs: readonly string[]; readonly held?: PartLike;
    readonly refusals?: Refusal[] | null; readonly defect?: string | null;
  };

/** A run entry: the items of each list of the part that belong to the run, the run's own row under `''`. */
export type RunValue = Lists;

/** An entry as a component reads it. `pending` is a value that may be out of date and is being read again. */
export interface Entry<V> {
  readonly value: V;
  readonly pending: boolean;
}
const absent: Entry<undefined> = { value: undefined, pending: false };

export type Incoming =
  | { readonly kind: 'part'; readonly revision: string; readonly held: PartLike }
  | { readonly kind: 'failed'; readonly revision: string; readonly refusals?: Refusal[] | null; readonly defect?: string | null };

/** A step a reply gives, at the position it gives it at. */
interface Given {
  readonly address: StudioPlanStepAddress;
  readonly incoming: Incoming;
  readonly position: StudioCursor;
}

/** `read` is a reply; `event` is a frame of the connected backend process. */
export type Source = 'read' | 'event';

interface Slot {
  readonly name: Name;
  readonly entry: Entry<StepValue | RunValue>;
  readonly position: StudioCursor;
}

/** The instance of the entries a project window last drew, read from its last-seen record: older than any read. */
const seenInstance = 'seen';

function sameJson(left: unknown, right: unknown): boolean {
  if (Object.is(left, right)) return true;
  if (typeof left !== 'object' || typeof right !== 'object' || !left || !right) return false;
  if (Array.isArray(left) !== Array.isArray(right)) return false;
  const [a, b] = [left as Record<string, unknown>, right as Record<string, unknown>];
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every((key) => key in b && sameJson(a[key], b[key]));
}

const sameStep = (held: StepValue, next: StepValue) => held.revision === next.revision && (held.kind === 'part'
  ? next.kind === 'part' && held.part === next.part
  : next.kind === 'failed' && sameJson(held.refusals, next.refusals) && held.defect === next.defect);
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

/** One part of the plan as held: the last reply's header with what the entries say of each step, and each step's part. */
export interface HeldPartPlan<R extends PlanReply> {
  readonly held: HeldPlan<R>;
  /** The part each step whose check failed had before it, by `addressId`: what the window drew of it. */
  readonly earlier: ReadonlyMap<string, HeldPart<R>>;
  /** The revision of each step's part that `held` holds, by `addressId`. */
  readonly revisions: ReadonlyMap<string, string>;
}

/**
 * The page's keyed store. `revision` is the saved revision, the only one whose replies and events are taken; `demand`
 * reads one step that a component asks for while the saved revision's reply names it pending.
 */
export class ProjectState {
  private readonly slots = new Map<string, Slot>();
  private readonly listeners = new Map<string, Set<() => void>>();
  private readonly everyListener = new Set<() => void>();
  private readonly headers: { compiled?: StudioPlanStructure; checked?: StudioSavedTrainRuns } = {};
  private readonly decoders = { compiled: new PlanParts<StudioPlanStructure>(), checked: new PlanParts<StudioSavedTrainRuns>() };
  private readonly versions = { compiled: 0, checked: 0 };
  private changes = 0;
  /** The parts whose plan changed only by a step's position: a value held again at a later check. */
  private moved = new Set<Part>();
  private readonly made: { compiled?: { version: number; plan: HeldPartPlan<StudioPlanStructure> }; checked?: { version: number; plan: HeldPartPlan<StudioSavedTrainRuns> } } = {};
  private connections = 1;
  /** The backend process the event connection last reached: its values supersede those of any other. */
  private instance = '1';

  constructor(
    private readonly revision: () => string = () => '',
    private readonly demand: (address: StudioPlanStepAddress) => void = () => {},
  ) {}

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

  /** Listens to every change of either part: the adapter that builds the whole plan for the regions that draw it. */
  subscribeEvery = (listener: () => void) => {
    this.everyListener.add(listener);
    return () => { this.everyListener.delete(listener); };
  };

  /** A number that changes with every change of either part. */
  version = () => this.changes;

  /** The parts held of `part`, by number, which a read names so that its reply states only what differs. */
  heldParts<P extends Part>(part: P): ReadonlyMap<number, HeldPart<Replies[P]>> {
    return (this.decoders[part] as PlanParts<Replies[P]>).latest();
  }

  /** `incoming` for one step, at `position`. */
  setStep(part: Part, address: StudioPlanStepAddress, incoming: Incoming, position: StudioCursor, source: Source) {
    const changed = new Set<string>();
    this.putStep(changed, part, address, incoming, position, source);
    this.tell(part, changed);
  }

  /** A reply of `part`: `steps`, the ones it gives, each at its position, and `order`, every step; any other step of `part` is removed. */
  read(part: Part, steps: readonly Given[], order: readonly StudioPlanStepAddress[]) {
    this.tell(part, this.apply(part, steps, order));
  }

  private apply(part: Part, steps: readonly Given[], order: readonly StudioPlanStepAddress[]) {
    const changed = new Set<string>();
    for (const { address, incoming, position } of steps) this.putStep(changed, part, address, incoming, position, 'read');
    const present = new Set(order.map(addressId));
    for (const { name } of [...this.slots.values()]) {
      if (name.of === 'step' && name.part === part && !present.has(addressId(name.address))) this.remove(changed, part, name.address);
    }
    return changed;
  }

  /**
   * The event connection opened again, perhaps on another backend process: every entry is pending, what is drawn stays
   * drawn, and values of the process it reaches now supersede what is held. Returns the names with a subscriber.
   */
  connected(): Name[] {
    this.instance = String(++this.connections);
    return this.readAgain();
  }

  /** Every entry is pending: what is drawn stays drawn. Returns the names that have a subscriber, to be read. */
  readAgain(): Name[] {
    const changed: Record<Part, Set<string>> = { compiled: new Set(), checked: new Set() };
    const names: Name[] = [];
    for (const [id, slot] of this.slots) {
      if (!slot.entry.pending) {
        this.slots.set(id, { ...slot, entry: { value: slot.entry.value, pending: true } });
        changed[slot.name.part].add(id);
      }
      if (this.listeners.has(id)) names.push(slot.name);
    }
    this.tell('compiled', changed.compiled);
    this.tell('checked', changed.checked);
    return names;
  }

  /** A reply of `part`, asked for naming the parts `held`. One of a revision other than the saved one is dropped. */
  readReply<P extends Part>(part: P, reply: Replies[P], held: ReadonlyMap<number, HeldPart<Replies[P]>>) {
    if (reply.revision !== this.revision()) return;
    const { reply: header, parts } = (this.decoders[part] as PlanParts<Replies[P]>).read(reply, held);
    const at = (position: number): StudioCursor => ({ instance: this.instance, position });
    const checks = new Map((reply as Partial<StudioSavedTrainRuns>).step_checks?.map((check) => [addressId(check), check.check]));
    const { revision } = reply;
    const steps = (reply.parts ?? []).map((stated) => {
      const part_ = parts.get(addressId(stated))!;
      return {
        address: { variant: stated.variant, step_id: stated.step_id }, incoming: { kind: 'part', revision, held: part_ } as const,
        position: at(part === 'compiled' ? part_.part : checks.get(addressId(stated)) ?? 0),
      };
    });
    const failed = ((reply as Partial<StudioSavedTrainRuns>).failed ?? []).map(({ variant, step_id, check, refusals, defect }) => (
      { address: { variant, step_id }, incoming: { kind: 'failed', revision, refusals, defect } as const, position: at(check) }
    ));
    (this.headers as Record<Part, PlanReply>)[part] = header;
    const changed = this.apply(part, [...steps, ...failed], reply.order ?? []);
    this.versions[part] += 1;
    this.tell(part, changed, true);
  }

  /** A step compiled; false when it completes a part not held, so that the reply is to be read again. */
  stepCompiled({ step, structure }: StudioPlanStepCompiled): boolean {
    if (structure.revision !== this.revision()) return true;
    const taken = this.decoders.compiled.take(structure);
    if (!taken) return false;
    this.withLoose('compiled', taken.loose);
    this.setStep('compiled', step, { kind: 'part', revision: structure.revision, held: taken.part },
      { instance: this.instance, position: taken.part.part }, 'event');
    return true;
  }

  /** A step checked; false when it completes a part not held, so that the reply is to be read again. */
  stepChecked({ revision, step, check, runs }: StudioPlanStepChecked): boolean {
    if (revision !== this.revision()) return true;
    const taken = this.decoders.checked.take(runs);
    if (!taken) return false;
    const header = this.headers.checked;
    if (header?.revision === revision && header.host_answered && !runs.host_answered) {
      this.headers.checked = { ...header, host_answered: false };
      this.tell('checked', new Set(), true);
    }
    this.withLoose('checked', taken.loose);
    this.setStep('checked', step, { kind: 'part', revision, held: taken.part }, { instance: this.instance, position: check }, 'event');
    return true;
  }

  /** A check of some steps failed. */
  checkFailed({ revision, steps, check, refusals, defect }: StudioPlanCheckFailed) {
    if (revision !== this.revision()) return;
    const changed = new Set<string>();
    for (const step of steps) {
      this.putStep(changed, 'checked', step, { kind: 'failed', revision, refusals, defect }, { instance: this.instance, position: check }, 'event');
    }
    this.tell('checked', changed);
  }

  /**
   * The structure a project window last drew, read from its record: each step it holds and the store does not, at a
   * position every read supersedes.
   */
  seed(structure: StudioPlanStructure) {
    const changed = new Set<string>();
    for (const [id, lists] of itemsByStep(structure).steps) {
      const [variant, step_id] = JSON.parse(id) as [string, string];
      const address = { variant, step_id };
      if (this.slots.has(nameId(stepName('compiled', address)))) continue;
      const held = { part: 0, rows: lists[''] ?? noItems, map: Object.fromEntries(listNames.map((name) => [name, lists[name] ?? noItems])) };
      this.putStep(changed, 'compiled', address, { kind: 'part', revision: structure.revision, held }, { instance: seenInstance, position: 0 }, 'read');
    }
    this.tell('compiled', changed);
  }

  /**
   * Reads `address` if the saved revision's reply names it pending and nothing of it is held from that revision: a
   * component that draws it has mounted.
   */
  mounted(address: StudioPlanStepAddress) {
    const header = this.headers.compiled;
    if (header?.revision !== this.revision()) return;
    const slot = this.slots.get(nameId(stepName('compiled', address)));
    if (slot && slot.position.instance !== seenInstance && (slot.entry.value as StepValue).revision === header.revision) return;
    if (header.pending?.some((pending) => addressId(pending) === addressId(address))) this.demand(address);
  }

  /** What is held of `part`: the last reply's header with the state each entry gives its step, and each step's part. */
  plan<P extends Part>(part: P): HeldPartPlan<Replies[P]> | undefined {
    const header = this.headers[part] as Replies[P] | undefined;
    if (!header) return undefined;
    const made = this.made[part] as { version: number; plan: HeldPartPlan<Replies[P]> } | undefined;
    const version = this.versions[part];
    if (made?.version === version) return made.plan;
    const parts = new Map<string, HeldPart<Replies[P]>>();
    const earlier = new Map<string, HeldPart<Replies[P]>>();
    const revisions = new Map<string, string>();
    const pending: StudioPlanStepAddress[] = [];
    const checks: { variant: string; step_id: string; check: number }[] = [];
    const failed: StudioPlanStepFailure[] = [];
    for (const address of header.order ?? []) {
      const id = addressId(address);
      const slot = this.slots.get(nameId(stepName(part, address)));
      const value = slot?.entry.value as StepValue | undefined;
      if (value?.kind === 'part') {
        parts.set(id, value.held as HeldPart<Replies[P]>);
        revisions.set(id, value.revision);
      } else if (value?.held) earlier.set(id, value.held as HeldPart<Replies[P]>);
      const current = !!value && value.revision === header.revision && slot!.position.instance !== seenInstance &&
        (part === 'compiled' || !slot!.entry.pending);
      if (!current) pending.push(address);
      else if (part === 'checked') {
        const check = slot!.position.position;
        if (value.kind === 'part') checks.push({ ...address, check });
        else failed.push({ ...address, check, ...value.refusals ? { refusals: value.refusals } : { defect: value.defect ?? '' } });
      }
    }
    const reply = { ...header, pending, ...part === 'checked' && { step_checks: checks, failed } } as Replies[P];
    const plan: HeldPartPlan<Replies[P]> = { held: { reply, parts }, earlier, revisions };
    (this.made as Record<Part, unknown>)[part] = { version, plan };
    return plan;
  }

  private withLoose(part: Part, loose: readonly Refusal[]) {
    const header = this.headers[part];
    const map = header?.window_map;
    if (!header || !map || !loose.length) return;
    const stated = new Set(map.problems.map((problem) => JSON.stringify(problem)));
    const more = loose.filter((problem) => !stated.has(JSON.stringify(problem)));
    if (!more.length) return;
    (this.headers as Record<Part, PlanReply>)[part] = { ...header, window_map: { ...map, problems: [...map.problems, ...more] } } as PlanReply;
    this.tell(part, new Set(), true);
  }

  /** Tells the subscribers of `changed`, and every subscriber of the plan if anything of `part` changed. */
  private tell(part: Part, changed: ReadonlySet<string>, header = false) {
    if (!this.moved.delete(part) && !changed.size && !header) return;
    this.versions[part] += 1;
    this.changes += 1;
    for (const id of changed) for (const listener of [...this.listeners.get(id) ?? []]) listener();
    for (const listener of [...this.everyListener]) listener();
  }

  /** Whether a value at `position` is newer than what `held` holds: within one process by position, else by process. */
  private supersedes(position: StudioCursor, held: Slot | undefined) {
    if (!held) return true;
    if (position.instance === held.position.instance) return position.position > held.position.position;
    return position.instance === this.instance || held.position.instance === seenInstance;
  }

  private settle(changed: Set<string>, id: string) {
    const held = this.slots.get(id);
    if (held?.entry.pending) {
      this.slots.set(id, { ...held, entry: { value: held.entry.value, pending: false } });
      changed.add(id);
    }
  }

  /** Sets one entry, which `putStep` has found superseded; `same` says whether the value held is the one given. */
  private put<V extends StepValue | RunValue>(changed: Set<string>, name: Name, value: V, same: (held: V) => boolean, position: StudioCursor) {
    const id = nameId(name);
    const held = this.slots.get(id);
    if (held && same(held.entry.value as V)) {
      if (name.of === 'step') this.moved.add(name.part);
      this.slots.set(id, { ...held, position });
      this.settle(changed, id);
    } else {
      this.slots.set(id, { name, entry: { value, pending: false }, position });
      changed.add(id);
    }
  }

  private remove(changed: Set<string>, part: Part, address: StudioPlanStepAddress) {
    const id = nameId(stepName(part, address));
    const prior = this.slots.get(id)?.entry.value as StepValue | undefined;
    if (this.slots.delete(id)) changed.add(id);
    for (const row of prior?.runs ?? []) {
      const run = nameId(runName(part, { variant: address.variant, step: address.step_id, row }));
      if (this.slots.delete(run)) changed.add(run);
    }
  }

  private putStep(changed: Set<string>, part: Part, address: StudioPlanStepAddress, incoming: Incoming, position: StudioCursor, source: Source) {
    const name = stepName(part, address);
    const held = this.slots.get(nameId(name));
    const prior = held?.entry.value as StepValue | undefined;
    const keyOf = (row: string) => runName(part, { variant: address.variant, step: address.step_id, row });
    if (prior?.revision === incoming.revision && !this.supersedes(position, held)) {
      // A read at the position the entry was set at says it is current.
      if (held && source === 'read' && position.instance === held.position.instance && position.position === held.position.position) {
        this.settle(changed, nameId(name));
        for (const row of prior?.runs ?? []) this.settle(changed, nameId(keyOf(row)));
      }
      return;
    }
    const cut = incoming.kind === 'part' ? split(incoming.held) : undefined;
    const next: StepValue = incoming.kind === 'part'
      ? { kind: 'part', revision: incoming.revision, part: incoming.held.part, held: incoming.held, runs: cut!.order, own: cut!.own }
      : {
        kind: 'failed', revision: incoming.revision, runs: prior?.runs ?? [], refusals: incoming.refusals, defect: incoming.defect,
        ...(prior?.kind === 'part' ? { held: prior.held } : prior?.held && { held: prior.held }),
      };
    const unchanged = !!prior && sameStep(prior, next);
    this.put<StepValue>(changed, name, next, () => unchanged, position);
    if (unchanged) {
      for (const row of prior.runs) this.settle(changed, nameId(keyOf(row)));
    } else if (cut) {
      for (const row of cut.order) {
        const items = cut.byRun.get(row)!;
        this.put<RunValue>(changed, keyOf(row), items, (held) => sameRun(held, items), position);
      }
      const kept = new Set(cut.order);
      for (const row of prior?.runs ?? []) {
        const id = nameId(keyOf(row));
        if (!kept.has(row) && this.slots.delete(id)) changed.add(id);
      }
    }
  }
}

/** The project's store, which the window provides to the components that read it. */
export const ProjectStateContext = createContext<ProjectState | null>(null);

export function useProjectState(): ProjectState {
  const state = useContext(ProjectStateContext);
  if (!state) throw new Error('No project window provides a ProjectState.');
  return state;
}

function useEntry<V extends StepValue | RunValue>(name: Name): Entry<V | undefined> {
  const state = useProjectState();
  const id = nameId(name);
  // The name is a function of its id.
  const stable = useMemo(() => name, [id]);
  const subscribe = useCallback((listener: () => void) => state.subscribe(stable, listener), [state, stable]);
  return useSyncExternalStore(subscribe, () => state.get<V>(stable));
}

/** A step's compiled part: its runs as planned. Mounting reads it when the saved revision names it pending. */
export function useStep(address: StudioPlanStepAddress) {
  useStepMounted(address);
  return useEntry<StepValue>(stepName('compiled', address));
}

/** A step's checked part: what its check found. Its check's event brings it; nothing reads one step's check. */
export const useStepStatus = (address: StudioPlanStepAddress) => useEntry<StepValue>(stepName('checked', address));
/** One run of a step's part. */
export const useRun = (part: Part, key: StudioSavedTrainKey) => useEntry<RunValue>(runName(part, key));

/** Marks a component that draws step `address`: mounting reads it when the saved revision names it pending. */
export function useStepMounted(address: StudioPlanStepAddress) {
  const state = useContext(ProjectStateContext);
  const id = addressId(address);
  useEffect(() => state?.mounted(address), [state, id]);
}

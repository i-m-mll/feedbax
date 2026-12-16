import type {
  Refusal, StudioPlanCheckFailed, StudioPlanStepAddress, StudioPlanStepChecked, StudioPlanStepCompiled, StudioPlanStepPart,
  StudioPlanStructure, StudioSavedTrainKey, StudioSavedTrainRuns,
} from '@/generated/studioContracts';
import { addressId, stepAddressId } from './planSteps';

/** One of the two replies a revision's plan is read as: its structure, or its statuses. */
export type PlanReply = StudioPlanStructure | StudioSavedTrainRuns;
type PlanMap<R extends PlanReply> = NonNullable<R['window_map']>;

/** A step's whole share of a reply, under the number the backend gave it: see `StudioPlanStepPart`. */
export interface HeldPart<R extends PlanReply> {
  readonly part: number;
  readonly rows: R['rows'];
  readonly map: Omit<PlanMap<R>, 'variants' | 'regroup_refused'>;
}

/** A reply as the window holds it: `reply` with only the items that belong to no step, and each step's part by its id. */
export interface HeldPlan<R extends PlanReply> {
  readonly reply: R;
  readonly parts: ReadonlyMap<string, HeldPart<R>>;
}

type Items = readonly unknown[];
type Lists = Record<string, Items>;

/** The lists of a window map: one item or more per step. */
const listNames = [
  'steps', 'rows', 'edges', 'problems', 'requests', 'evaluations', 'analysis_elements', 'analysis_figures',
] as const satisfies readonly Exclude<keyof PlanMap<PlanReply>, 'variants' | 'regroup_refused'>[];
type ListName = typeof listNames[number];

/** The run an item of a list is of; none for a step's own record or for a Problem of no run. */
function itemRun(name: ListName, item: unknown): Partial<StudioSavedTrainKey> {
  if (name === 'steps') {
    const { variant, step_id: step } = item as StudioPlanStepAddress;
    return { variant, step };
  }
  if (name === 'edges') return (item as { to_key: StudioSavedTrainKey }).to_key;
  if (name !== 'problems') return (item as { key: StudioSavedTrainKey }).key;
  const { variant, step, row } = (item as Refusal).at ?? {};
  return variant == null || step == null ? {} : { variant, step, ...row != null && { row } };
}

const noItems: Items = [];
const listsOf = (map: object | null | undefined) => (map ?? {}) as Partial<Lists>;

/** `message`'s items by the id of their step: the share's own `rows`, under `''`, and each list of its map. */
function itemsByStep(message: PlanReply) {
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

/**
 * The part `stated` describes, from the items `sent` with it and, when it completes another, that part: the runs not
 * sent keep the objects they are held as.
 */
function completed<R extends PlanReply>(stated: StudioPlanStepPart, sent: Lists, since: HeldPart<R> | undefined): HeldPart<R> {
  const { part } = stated;
  if (!since) {
    return { part, rows: (sent[''] ?? noItems) as R['rows'], map: Object.fromEntries(listNames.map((name) => [name, sent[name] ?? noItems])) } as HeldPart<R>;
  }
  if (since.part === part) return since;
  const before = since.map as unknown as Lists;
  const changed = new Set((sent.rows ?? noItems).map((row) => itemRun('rows', row).row!));
  const held = before.rows.map((row) => itemRun('rows', row).row!);
  const order = stated.rows ?? held;
  const [runsBefore, runs] = [new Set(held), new Set(order)];
  const sameEdges = new Set(stated.same_edges);
  const stepSent = !!sent.steps?.length;
  const joined = (name: ListName | '', had: Items, has: Items): Items => {
    const list = name || 'rows';
    const byRun = new Map<string, unknown[]>();
    const own: unknown[] = [];
    // A Problem can name a row that is no run of the step, and is then the step's own.
    const take = (items: Items, of: ReadonlySet<string>, wants: (run: string | undefined) => boolean) => {
      for (const item of items) {
        const { row } = itemRun(list, item);
        const run = row !== undefined && of.has(row) ? row : undefined;
        if (!wants(run)) continue;
        const items = run === undefined ? own : byRun.get(run);
        if (items) items.push(item);
        else byRun.set(run!, [item]);
      }
    };
    const taken = (run: string) => changed.has(run) && !(name === 'edges' && sameEdges.has(run));
    take(had, runsBefore, (run) => run === undefined ? !stepSent : !taken(run));
    take(has, runs, (run) => run === undefined ? stepSent : taken(run));
    return [...own, ...order.flatMap((run) => byRun.get(run) ?? noItems)];
  };
  return {
    part, rows: joined('', since.rows, sent[''] ?? noItems) as R['rows'],
    map: Object.fromEntries(listNames.map((name) => [name, joined(name, before[name], sent[name] ?? noItems)])),
  } as HeldPart<R>;
}

/** How many of a step's latest parts are kept: an event completes one of the last, whichever revision is drawn. */
const keptParts = 3;

/**
 * The parts a window holds of one reply of a project, over its revisions: what its requests name as held, and what
 * the replies and events that state only what differs complete. The steps of the last reply read are kept.
 */
export class PlanParts<R extends PlanReply> {
  private steps = new Map<string, readonly HeldPart<R>[]>();

  /** The latest part of each step, by its number. */
  latest(): ReadonlyMap<number, HeldPart<R>> {
    return new Map([...this.steps.values()].map(([part]) => [part.part, part]));
  }

  private keep(id: string, part: HeldPart<R>) {
    const held = this.steps.get(id) ?? [];
    if (held.some((other) => other.part === part.part)) return;
    this.steps.set(id, [...held, part].sort((left, right) => right.part - left.part).slice(0, keptParts));
  }

  /** `reply`, asked for with the parts `held`, whole. */
  read(reply: R, held: ReadonlyMap<number, HeldPart<R>>): HeldPlan<R> {
    const { steps, loose } = itemsByStep(reply);
    const parts = new Map(reply.parts?.map((stated) => {
      const id = addressId(stated);
      const since = stated.since == null ? undefined : held.get(stated.since);
      if (stated.since != null && !since) throw new Error(`The reply completes part ${stated.since}, which the request did not name.`);
      return [id, completed(stated, steps.get(id) ?? {}, since)] as const;
    }));
    const known = new Set(reply.order?.map(addressId));
    for (const id of this.steps.keys()) if (!known.has(id)) this.steps.delete(id);
    for (const [id, part] of parts) this.keep(id, part);
    const map = reply.window_map;
    return { parts, reply: { ...reply, parts: undefined, rows: [], window_map: map && {
      variants: map.variants, regroup_refused: map.regroup_refused, ...Object.fromEntries(listNames.map((name) => [name, noItems])), problems: loose,
    } } as R };
  }

  /** The part `share`, one step's, gives, and its Problems of no step; nothing when it completes a part not held. */
  take(share: R): StepPart<R> | undefined {
    const [stated] = share.parts!;
    const id = addressId(stated);
    const since = stated.since == null ? undefined : this.steps.get(id)?.find(({ part }) => part === stated.since);
    if (stated.since != null && !since) return undefined;
    const { steps, loose } = itemsByStep(share);
    const part = completed(stated, steps.get(id) ?? {}, since);
    this.keep(id, part);
    return { part, loose };
  }
}

/** A step's part as an event gives it, with the Problems it states of no step, such as an unavailable package's. */
export interface StepPart<R extends PlanReply> {
  readonly part: HeldPart<R>;
  readonly loose: readonly Refusal[];
}

const joinedReplies = new WeakMap<HeldPlan<PlanReply>, PlanReply>();

/** The whole reply `held` holds, each list in pipeline order. */
export function joinedReply<R extends PlanReply>(held: HeldPlan<R>): R {
  let joined = joinedReplies.get(held) as R | undefined;
  if (!joined) {
    const { reply, parts } = held;
    const shares = (reply.order ?? []).flatMap((address) => parts.get(addressId(address)) ?? []);
    const header = listsOf(reply.window_map);
    joined = { ...reply, rows: shares.flatMap(({ rows }) => rows as Items), window_map: { ...reply.window_map, ...Object.fromEntries(
      listNames.map((name) => [name, [...header[name] ?? noItems, ...shares.flatMap(({ map }) => (map as unknown as Lists)[name])]]),
    ) } } as R;
    joinedReplies.set(held, joined);
  }
  return joined;
}

/** `held` with `step` as `taken` gives it, and each Problem of no step it lacks. */
function withPart<R extends PlanReply>(held: HeldPlan<R>, id: string, { part, loose }: StepPart<R>): HeldPlan<R> {
  const map = held.reply.window_map!;
  const stated = new Set(map.problems.map((problem) => JSON.stringify(problem)));
  const more = loose.filter((problem) => !stated.has(JSON.stringify(problem)));
  return {
    parts: held.parts.get(id) === part ? held.parts : new Map(held.parts).set(id, part),
    reply: more.length ? { ...held.reply, window_map: { ...map, problems: [...map.problems, ...more] } } : held.reply,
  };
}

/** A compiled step of revision `revision`, as its event gave it. */
export interface CompiledStep extends StepPart<StudioPlanStructure> {
  readonly revision: string;
  readonly step: StudioPlanStepAddress;
}

export const compiledStep = (parts: PlanParts<StudioPlanStructure>, { step, structure }: StudioPlanStepCompiled): CompiledStep | undefined => {
  const taken = parts.take(structure);
  return taken && { ...taken, revision: structure.revision, step };
};

/**
 * `held` with a compiled step no longer pending. A step of another revision, or one `held` does not hold pending,
 * leaves it as it is.
 */
export function withStepCompiled(held: HeldPlan<StudioPlanStructure>, compiled: CompiledStep): HeldPlan<StudioPlanStructure> {
  const id = addressId(compiled.step);
  const pending = held.reply.pending ?? [];
  if (compiled.revision !== held.reply.revision || !pending.some((address) => addressId(address) === id)) return held;
  const { parts, reply } = withPart(held, id, compiled);
  return { parts, reply: { ...reply, pending: pending.filter((address) => addressId(address) !== id) } };
}

/** One step's check, as an event gave it: its part, or a failure. */
export type StepChecked = Pick<StudioPlanStepChecked, 'revision' | 'step' | 'check'>
  & ({ readonly taken: StepPart<StudioSavedTrainRuns>; readonly host_answered: boolean } | { readonly failure: Pick<StudioPlanCheckFailed, 'refusals' | 'defect'> });

export const checkedStep = (parts: PlanParts<StudioSavedTrainRuns>, { revision, step, check, runs }: StudioPlanStepChecked): StepChecked | undefined => {
  const taken = parts.take(runs);
  return taken && { revision, step, check, taken, host_answered: runs.host_answered };
};

export const failedCheck = ({ revision, steps, check, refusals, defect }: StudioPlanCheckFailed): StepChecked[] =>
  steps.map((step) => ({ revision, step, check, failure: { refusals, defect } }));

/** The latest check `runs` holds of step `id`, a share or a failure; 0 for none. */
const heldCheck = ({ reply }: HeldPlan<StudioSavedTrainRuns>, id: string) => Math.max(
  0, ...[...reply.step_checks ?? [], ...reply.failed ?? []].filter((held) => addressId(held) === id).map(({ check }) => check),
);

/**
 * `runs` with a step's check in place of what it holds of the step, unless that is of the same check or a later one. A
 * failed step's part leaves the reply, and what the window drew of it stays, unchecked. A check of another revision
 * leaves `runs` as it is.
 */
export function withStepChecked(runs: HeldPlan<StudioSavedTrainRuns>, event: StepChecked): HeldPlan<StudioSavedTrainRuns> {
  const id = addressId(event.step);
  if (event.revision !== runs.reply.revision || heldCheck(runs, id) >= event.check) return runs;
  const others = <T extends StudioPlanStepAddress>(items: T[] | undefined) => items?.filter((address) => addressId(address) !== id) ?? [];
  const { variant, step_id } = event.step;
  const { reply: before } = runs;
  const reply: StudioSavedTrainRuns = {
    ...before, pending: others(before.pending), step_checks: others(before.step_checks), failed: others(before.failed),
  };
  if ('failure' in event) {
    const parts = new Map(runs.parts);
    parts.delete(id);
    return { parts, reply: { ...reply, failed: [...reply.failed!, { variant, step_id, check: event.check, ...event.failure }] } };
  }
  return withPart({ parts: runs.parts, reply: {
    ...reply, host_answered: before.host_answered && event.host_answered,
    step_checks: [...reply.step_checks!, { variant, step_id, check: event.check }],
  } }, id, event.taken);
}

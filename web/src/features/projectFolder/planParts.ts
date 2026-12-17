import type { Refusal, StudioPlanStepPart, StudioPlanStructure, StudioSavedTrainRuns } from '@/generated/studioContracts';
import { itemRun, itemsByStep, listNames, listsOf, noItems, type Items, type ListName, type Lists } from './planItems';
import { sharedPlan, type ShownShare } from './planShares';
import { addressId } from './planSteps';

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
    const steps = new Map((reply.order ?? []).flatMap((address) => {
      const part = parts.get(addressId(address));
      return part ? [[addressId(address), part] as const] : [];
    }));
    const shares = [...steps.values()];
    const header = listsOf(reply.window_map);
    joined = { ...reply, rows: shares.flatMap(({ rows }) => rows as Items), window_map: { ...reply.window_map, ...Object.fromEntries(
      listNames.map((name) => [name, [...header[name] ?? noItems, ...shares.flatMap(({ map }) => (map as unknown as Lists)[name])]]),
    ) } } as R;
    const { variants = [], regroup_refused, problems = [] } = reply.window_map ?? {};
    sharedPlan(joined, { header: { variants, regroup_refused, problems }, steps: steps as ReadonlyMap<string, unknown> as ReadonlyMap<string, ShownShare> });
    joinedReplies.set(held, joined);
  }
  return joined;
}

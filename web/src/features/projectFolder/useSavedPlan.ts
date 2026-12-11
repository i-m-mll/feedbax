import { useCallback, useEffect, useMemo, useRef, useSyncExternalStore } from 'react';
import { keepPreviousData, useQuery, useQueryClient } from '@tanstack/react-query';
import { fetchPlanStep, fetchPlanStructure, fetchSavedTrainRuns } from '@/api/jobs';
import { ApiRequestError, refusalMessage } from '@/api/request';
import { useFollowingQuery } from '@/hooks/useFollowingQuery';
import type {
  Project, Refusal, StudioPlanCheckFailed, StudioPlanStepAddress, StudioPlanStepChecked, StudioPlanStepCompiled, StudioPlanStructure, StudioSavedTrainRuns,
} from '@/generated/studioContracts';
import type { ProjectEditController } from './projectEditController';
import { useLastSeen } from './lastSeen';
import type { VariantNames } from './memberLabels';
import {
  failedSteps, stepAddressId, withCheckFailed, withCheckedSteps, withStepChecked, withStepCompiled,
} from './planSteps';
import type { DrawnPlan, PendingStep, PlanSource } from './projectWindowPlan';
import { useRunDetails } from './runDetails';
import { planWithKeptResults, planWithLastSeen, planWithUnchecked, type ShownPlan } from './shownPlan';
import type { StepCheck } from './runReadiness';

const planKey = (project: string, revision: string) => ['saved-train-runs', project, revision] as const;
const structureKey = (project: string, revision: string) => ['saved-plan-structure', project, revision] as const;
/** How many revisions' compiled steps are kept for a structure reply still to arrive: the shown one and the next. */
const keptRevisions = 2;
const noSteps: readonly StudioPlanStepAddress[] = [];
const nonePending: ReadonlyMap<string, PendingStep> = new Map();

/** A step's check as an event gives it: its share, or the failure of a check of it and others. */
type PlanCheck = StudioPlanStepChecked | StudioPlanCheckFailed;

const withCheck = (runs: StudioSavedTrainRuns, event: PlanCheck) =>
  'steps' in event ? withCheckFailed(runs, event) : withStepChecked(runs, event);

/** Whether every step of `runs` is checked: none is pending, and no step's latest check failed. */
const checkedWhole = (runs: StudioSavedTrainRuns) => !runs.pending?.length && !runs.failed?.length;

/** The Problem of a step whose check failed for a defect of Studio's backend, which the log holds under its ref. */
const checkFailed = 'check_failed' as const;

const placed = ({ at }: Refusal) => !!at && Object.keys(at).length > 0;

/** The refusals the checks of `runs` met, each once; those that name a place, and those that do not. */
function checkRefusals(runs: StudioSavedTrainRuns | undefined) {
  const found = new Map<string, Refusal>();
  for (const refusal of runs?.failed?.flatMap(({ refusals }) => refusals ?? []) ?? []) found.set(JSON.stringify(refusal), refusal);
  const refusals = [...found.values()];
  return { placed: refusals.filter(placed), unplaced: refusals.filter((refusal) => !placed(refusal)) };
}

/**
 * `plan` with the Problems of the checks of `runs` that failed: a refusal that names a place, on that place, and a
 * defect's `check_failed` on each step it failed.
 */
function withCheckProblems(plan: ShownPlan, runs: StudioSavedTrainRuns): ShownPlan {
  const defects = runs.failed?.filter(({ defect }) => defect != null) ?? [];
  const problems = [
    ...checkRefusals(runs).placed,
    ...defects.map(({ variant, step_id }) => ({ code: checkFailed, at: { step: step_id, variant } })),
  ];
  if (!problems.length || !plan.window_map) return plan;
  return { ...plan, window_map: { ...plan.window_map, problems: [...plan.window_map.problems, ...problems] } };
}

/** Whether `plan` holds `id`, a step's `stepAddressId`, compiled. */
const holds = (plan: ShownPlan | undefined, id: string) =>
  !!plan?.window_map?.steps.some(({ variant, step_id }) => stepAddressId(variant, step_id) === id);

/** Whether `names` has every variant and step `structure` draws; another version may have expanded the project otherwise. */
function namesAll(names: VariantNames, { window_map: { variants, steps } }: StudioPlanStructure) {
  return variants.every(({ id }) => names[id]) && steps.every(({ variant, step_id: step }) => names[variant]?.steps[step] !== undefined);
}

/**
 * The plan of a project window, read as two replies: the structure, then the full reply with every result.
 *
 * The structure reply holds the steps compiled when it was read and names the others `pending`. Each of those arrives
 * as a `plan_step` event and is merged into the same reply, so a step's runs appear when it compiles. Until then the
 * drawing draws the step from another revision's drawing: the one it was drawn from while pending before, else the
 * drawing before, else the record below, each with the project and names it was compiled from; a step none holds is
 * drawn from its files by the caller.
 *
 * The full reply likewise holds each step checked when it was read, lists those whose latest check failed, and names
 * the others `pending`. Each step's checked share arrives as a `plan_step_checked` event, and a failed check as a
 * `plan_check_failed` event naming its steps, each numbered by its check; the reply keeps, per step, what has the
 * highest number seen, whether from a reply or an event. Until a step is checked its runs are drawn as below, from the
 * structure. A step whose check failed keeps the statuses the window drew, as last seen; a refusal that names a place is a
 * Problem on that place, one that names none is stated once as a failed read of the results, and a defect is a Problem on
 * the step. A new event connection may reach another backend process, whose numbers start again: the reply is read
 * again and the events held so far are dropped.
 *
 * What is shown reads `shown`, with `project`, the project it was compiled from, and `names`, the labels that
 * revision's variants give its members. While a newer revision is planned all three stay as they were, and they switch
 * together when its structure or its full reply arrives, whichever is first. With only the structure, a run has the
 * results of the last full reply while its requests are the same, and otherwise none.
 *
 * Until the window's first full reply, the map and the runs also draw what a window on this computer last showed:
 * `drawn` holds `shown`, or while there is none, the structure recorded for the same revision. While the full reply is
 * awaited, each of its unread runs that makes the requests recorded for it has its recorded status as `seen`. Nothing
 * but those drawings reads `drawn`.
 *
 * What a gesture does waits for the shown revision's structure: `whenCurrent` runs it once that is drawn, and once the
 * step it acts on has compiled. `read()`
 * gives the full reply of the latest saved revision once every step of it has been checked.
 */
export interface SavedPlan {
  readonly shown: ShownPlan | undefined;
  readonly drawn: DrawnPlan;
  readonly project: Project;
  readonly names: VariantNames;
  /** Whether `shown` is the plan of the shown revision, with or without its results, though some steps may be pending. */
  readonly current: boolean;
  /** Whether `shown` is the plan of the shown revision with every step compiled. */
  readonly whole: boolean;
  /** Whether `shown` is the shown revision's full reply, with every step checked. */
  readonly complete: boolean;
  /** Where `step` of `variant` is in the saved revision's check: before that revision's reply is read, pending. */
  stepCheck(variant: string, step: string): StepCheck;
  /** Whether a reply of any revision with every step checked is held, so commands that need results can apply. */
  readonly opened: boolean;
  /**
   * Names runs the window shows, by run ID, whose Evaluate results' detail `shown` then holds once read; returns what
   * ends their showing.
   */
  showDetails(runs: readonly string[]): () => void;
  /** Whether the shown revision's plan is still to be read, so a gesture waits: until it is current or has failed. */
  readonly waiting: boolean;
  /** Why the shown revision has no plan. */
  readonly error: Error | null;
  /** Why the shown revision's results could not be read, when its structure could. */
  readonly resultsError: Error | null;
  read(): Promise<StudioSavedTrainRuns>;
  /**
   * Runs `gesture` now if the shown plan is current and `step`, when given, has compiled in it, else after the render
   * that draws them, in the order made. A gesture runs then against the state of that render, so it reads it through
   * refs, not its closure.
   */
  whenCurrent(gesture: () => void, step?: string): void;
  /** Runs `change` now unless gestures wait for the plan, else after them, so they act on what they were made on. */
  inTurn(change: () => void): void;
  /**
   * Asks for pending `step` of the shown revision before the compile session's other steps, and draws it when it
   * arrives, as its event would. A step whose request fails is left to the session's own order and its event.
   */
  demand(variant: string, step: string, signal: AbortSignal): void;
  refetch(): Promise<unknown>;
}

export function useSavedPlan(editor: ProjectEditController): SavedPlan {
  const { saved, planVersion } = useSyncExternalStore(editor.subscribe, editor.getSnapshot);
  const queries = useQueryClient();
  /**
   * Each kept revision's latest check of each step that arrived as an event, a share or a failure, by `stepAddressId`.
   * A reply read after some of them keeps those from a later check than its own.
   */
  const checks = useRef(new Map<string, Map<string, PlanCheck>>());
  const readChecked = useCallback(async (project: string, revision: string, signal: AbortSignal) => {
    const reply = await fetchSavedTrainRuns(project, revision, signal);
    return [...checks.current.get(revision)?.values() ?? []].reduce(withCheck, reply);
  }, []);
  const query = useFollowingQuery({
    queryKey: planKey(saved.project_id, saved.revision),
    queryFn: ({ signal }) => readChecked(saved.project_id, saved.revision, signal),
    placeholderData: keepPreviousData,
    gcTime: 0,
  }, String(planVersion));
  const { project_id: projectId, revision, project, variant_names: names } = saved;
  /** How many times the event connection has opened. */
  const connections = useRef(0);
  /** Each kept revision's compiled steps, as they arrived; a reply read after some of them is merged with them. */
  const compiled = useRef(new Map<string, StudioPlanStepCompiled[]>());
  const structure = useQuery({
    queryKey: structureKey(projectId, revision),
    queryFn: async ({ signal }) => {
      const read = async () => {
        const reply = await fetchPlanStructure(projectId, revision, signal);
        return (compiled.current.get(revision) ?? []).reduce(withStepCompiled, reply);
      };
      const since = connections.current;
      const reply = await read();
      // A reply built before the event connection opened can name steps whose events were sent before it did.
      return connections.current !== since && reply.pending?.length ? read() : reply;
    },
    staleTime: Infinity,
    gcTime: 0,
  });
  /** Keeps `event`, a step's share of its revision's structure, and merges it into the structure held of that revision. */
  const stepCompiled = useCallback((event: StudioPlanStepCompiled) => {
    const log = compiled.current;
    const { revision: of } = event.structure;
    const events = log.get(of);
    if (events) events.push(event);
    else log.set(of, [event]);
    while (log.size > keptRevisions) log.delete(log.keys().next().value!);
    queries.setQueryData<StudioPlanStructure>(structureKey(projectId, of), (held) => held && withStepCompiled(held, event));
  }, [queries, projectId]);
  const demand = useCallback((variant: string, step: string, signal: AbortSignal) => {
    void fetchPlanStep(projectId, revision, variant, step, signal).then(stepCompiled, () => undefined);
  }, [projectId, revision, stepCompiled]);
  useEffect(() => {
    /** Logs `event`, a check of `steps`, and merges it into the reply held of its revision. */
    const checked = (event: PlanCheck, steps: readonly StudioPlanStepAddress[]) => {
      const log = checks.current;
      const events = log.get(event.revision) ?? new Map<string, PlanCheck>();
      log.delete(event.revision);
      log.set(event.revision, events);
      while (log.size > keptRevisions) log.delete(log.keys().next().value!);
      for (const { variant, step_id } of steps) {
        const id = stepAddressId(variant, step_id);
        if ((events.get(id)?.check ?? 0) < event.check) events.set(id, event);
      }
      queries.setQueryData<StudioSavedTrainRuns>(planKey(projectId, event.revision), (held) => held && withCheck(held, event));
    };
    return editor.subscribePlanSteps({
    step: stepCompiled,
    checked: (event) => checked(event, [event.step]),
    failed: (event) => checked(event, event.steps),
    connected: () => {
      connections.current += 1;
      const { revision: shown } = editor.getSnapshot().saved;
      const key = structureKey(projectId, shown);
      if (queries.getQueryData<StudioPlanStructure>(key)?.pending?.length) void queries.refetchQueries({ queryKey: key, exact: true });
      // The check numbers belong to the backend process the connection reached; its checks' events start now.
      checks.current.clear();
      void queries.refetchQueries({ queryKey: planKey(projectId, shown), exact: true });
    },
    });
  }, [editor, queries, projectId, stepCompiled]);
  const full = query.error ? undefined : query.data;
  const planned = structure.data;
  /** The latest reply of another revision, whose results a run keeps while its requests are the same. */
  const other = useRef<StudioSavedTrainRuns>(undefined);
  if (full && full.revision !== revision) other.current = full;
  const checked = full?.revision === revision ? full : undefined;
  const complete = !!checked && checkedWhole(checked);
  const stepCheck = useCallback((variant: string, step: string): StepCheck => {
    const id = stepAddressId(variant, step);
    if (!checked) return 'pending';
    if (failedSteps(checked).has(id)) return 'failed';
    return checked.pending?.some((address) => stepAddressId(address.variant, address.step_id) === id) ? 'pending' : 'checked';
  }, [checked]);
  const pending = complete ? noSteps : planned?.pending ?? noSteps;
  const results = useMemo(() => {
    if (complete) return full;
    if (!planned) return undefined;
    const kept = planWithKeptResults(planned, checked ? other.current : full);
    return checked ? withCheckProblems(withCheckedSteps(kept, checked), checked) : kept;
  }, [complete, full, checked, planned]);
  const { detailed: now, show: showDetails } = useRunDetails(projectId, results);
  /** The refusals that a step's check met without naming a place: about the Host, so stated once, as a failed read of the results is. */
  const unplacedKey = useMemo(() => JSON.stringify(checkRefusals(checked).unplaced), [checked]);
  const hostFailure = useMemo(() => {
    const refusals = JSON.parse(unplacedKey) as Refusal[];
    return refusals.length ? new ApiRequestError('http', '/api/events', refusalMessage(refusals), { refusals }) : null;
  }, [unplacedKey]);
  const latest = useRef<{ shown: ShownPlan; project: Project; names: VariantNames }>(undefined);
  if (now) latest.current = { shown: now, project, names };
  const error = now || structure.isPending ? null : query.error;
  const earlier = now || error ? undefined : latest.current;
  const pair = useMemo(() => earlier ?? { project, names, shown: now }, [earlier, project, names, now]);
  const recorded = useLastSeen(projectId, planned?.pending?.length ? undefined : planned, complete ? full : undefined);
  /** Whether the window has drawn a reply with every step checked, after which it draws no last-seen status. */
  const opened = useRef(false);
  if (full && checkedWhole(full)) opened.current = true;
  const lastSeen = opened.current ? undefined : recorded;
  const { shown } = pair;
  const awaited = !query.error;
  const before = useRef<DrawnPlan>(undefined);
  const drawing = useMemo((): DrawnPlan => {
    const seen = lastSeen?.structure;
    const record = seen && !error && seen.revision === revision && namesAll(names, seen) ? seen : undefined;
    const earlier = before.current;
    const marked = (plan: ShownPlan | undefined) => plan && lastSeen && awaited ? planWithLastSeen(plan, lastSeen) : plan;
    if (!now) {
      if (!shown) return { plan: marked(record), project, names, pending: nonePending };
      return earlier?.pending.size && earlier.plan?.revision === shown.revision
        ? earlier : { plan: marked(shown), project: pair.project, names: pair.names, pending: nonePending };
    }
    const failed = failedSteps(checked);
    const plan = failed.size && earlier?.plan?.revision === revision
      ? planWithUnchecked(now, (variant, step) => failed.has(stepAddressId(variant, step)), earlier.plan, Date.now())
      : now;
    if (!pending.length) return { plan: marked(plan), project, names, pending: nonePending };
    let recorded: PlanSource | undefined;
    const sourceOf = (id: string): PlanSource | undefined => {
      const kept = earlier?.pending.get(id)?.source;
      if (kept) return kept;
      if (earlier && holds(earlier.plan, id)) return earlier;
      if (holds(record, id)) return recorded ??= { plan: marked(record), project, names };
      return undefined;
    };
    const step = (id: string): PendingStep => {
      const source = sourceOf(id);
      return { mark: source && source.plan?.revision !== revision ? 'earlier' : 'first', ...source && { source } };
    };
    return {
      plan: marked(plan), project, names,
      pending: new Map(pending.map(({ variant, step_id }) => stepAddressId(variant, step_id)).map((id) => [id, step(id)])),
    };
  }, [now, shown, pair, project, pending, lastSeen, error, revision, names, awaited, checked]);
  before.current = drawing;
  const readCurrent = useCallback(async () => {
    const { project_id: project, revision } = editor.getSnapshot().saved;
    const key = planKey(project, revision);
    const read = await queries.fetchQuery({
      queryKey: key, queryFn: ({ signal }) => readChecked(project, revision, signal), staleTime: Infinity,
    });
    const whole = (held: StudioSavedTrainRuns | undefined) => held && checkedWhole(held) ? held : undefined;
    return whole(read) ?? new Promise<StudioSavedTrainRuns>((resolve) => {
      const stop = queries.getQueryCache().subscribe(() => {
        const held = whole(queries.getQueryData<StudioSavedTrainRuns>(key));
        if (held) {
          stop();
          resolve(held);
        }
      });
    });
  }, [editor, queries, readChecked]);
  const current = !!now;
  const held = useRef<{ gesture: () => void; step?: string }[]>([]);
  const pendingIds = useMemo(() => new Set(pending.map(({ step_id }) => step_id)), [pending]);
  const ready = useRef<(step?: string) => boolean>(undefined);
  ready.current = (step) => current && (step === undefined || !pendingIds.has(step));
  const whenCurrent = useCallback((gesture: () => void, step?: string) => {
    if (ready.current!(step) && !held.current.length) gesture();
    else held.current.push({ gesture, step });
  }, []);
  const inTurn = useCallback((change: () => void) => {
    if (held.current.length) held.current.push({ gesture: change });
    else change();
  }, []);
  useEffect(() => {
    const waiting = held.current.findIndex(({ step }) => !ready.current!(step));
    const due = held.current.splice(0, waiting < 0 ? held.current.length : waiting);
    due.forEach(({ gesture }) => gesture());
  });
  const { refetch: refetchFull } = query;
  const { refetch: refetchStructure, isError: unplanned } = structure;
  const refetch = useCallback(
    () => Promise.all([refetchFull(), unplanned && refetchStructure()]), [refetchFull, refetchStructure, unplanned],
  );
  return {
    ...pair, drawn: drawing, showDetails, current, whole: current && !pending.length, complete, stepCheck, opened: opened.current, error, resultsError: now ? query.error ?? hostFailure : null, read: readCurrent, whenCurrent, inTurn, demand, refetch,
    waiting: !current && !error,
  };
}

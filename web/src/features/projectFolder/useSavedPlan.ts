import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { fetchPlanStep, fetchPlanStructure, fetchSavedTrainRuns } from '@/api/jobs';
import { ApiRequestError, refusalMessage } from '@/api/request';
import type { Project, Refusal, StudioPlanStepAddress, StudioPlanStructure, StudioSavedTrainRuns } from '@/generated/studioContracts';
import { ProjectState, type HeldPartPlan } from '@/project/projectState';
import type { ProjectEditController } from './projectEditController';
import { useLastSeen } from './lastSeen';
import type { VariantNames } from './memberLabels';
import { joinedReply, type HeldPlan } from './planParts';
import { planOf, sharesOf, type ShownShare } from './planShares';
import { addressId, failedSteps, stepAddressId } from './planSteps';
import type { DrawnPlan, PendingStep } from './projectWindowPlan';
import { useRunDetails } from './runDetails';
import { planWithKeptResults, planWithLastSeen, planWithUnchecked, withCheckedSteps, type ShownPlan } from './shownPlan';
import type { StepCheck } from './runReadiness';

const planKey = (project: string, revision: string) => ['saved-train-runs', project, revision] as const;
const structureKey = (project: string, revision: string) => ['saved-plan-structure', project, revision] as const;
const noSteps: readonly StudioPlanStepAddress[] = [];
const nonePending: ReadonlyMap<string, PendingStep> = new Map();

/** Whether every step of `runs` is checked: none is pending, and no step's latest check failed. */
const checkedWhole = (runs: Pick<StudioSavedTrainRuns, 'pending' | 'failed'>) => !runs.pending?.length && !runs.failed?.length;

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
  if (!problems.length) return plan;
  const { header, steps } = sharesOf(plan);
  const on = new Map(steps);
  const loose: Refusal[] = [];
  for (const problem of problems) {
    const { variant, step } = problem.at ?? {};
    const id = variant != null && step != null ? stepAddressId(variant, step) : undefined;
    const share = id !== undefined ? on.get(id) : undefined;
    if (share) on.set(id!, { ...share, map: { ...share.map, problems: [...share.map.problems, problem] } } satisfies ShownShare);
    else loose.push(problem);
  }
  return planOf(plan.revision, { header: loose.length ? { ...header, problems: [...header.problems, ...loose] } : header, steps: on });
}

/** Whether `names` has every variant and step `structure` draws; another version may have expanded the project otherwise. */
function namesAll(names: VariantNames, { window_map: { variants, steps } }: StudioPlanStructure) {
  return variants.every(({ id }) => names[id]) && steps.every(({ variant, step_id: step }) => names[variant]?.steps[step] !== undefined);
}

const earlierPlans = new WeakMap<HeldPartPlan<StudioSavedTrainRuns>, ShownPlan | undefined>();

/** The plan each step whose check failed had before it, from what `checked` holds. */
function earlierChecks(checked: HeldPartPlan<StudioSavedTrainRuns>): ShownPlan | undefined {
  if (!earlierPlans.has(checked)) {
    const { held, earlier } = checked;
    earlierPlans.set(checked, earlier.size ? joinedReply({ reply: held.reply, parts: earlier } satisfies HeldPlan<StudioSavedTrainRuns>) : undefined);
  }
  return earlierPlans.get(checked);
}

/**
 * The plan of a project window, held by the project's store (`state`) and read as two replies: the structure, then the
 * full reply with every result. Neither reply is kept but in the store; each read writes its steps there.
 *
 * Each step's share of a reply is a numbered part. A request names the latest part held of each step, and a reply or an
 * event states only the runs that differ from a part held, which the store completes; the others keep their objects.
 * An event that completes a part the store does not hold, because it missed the one before, has the reply read again.
 *
 * The structure reply holds the steps compiled when it was read and names the others pending. Each of those arrives
 * as a `plan_step` event. Until then the drawing draws the step as the store holds it, from an earlier revision (marked
 * `earlier`) or from what a window on this computer last drew (marked `first`); a step none holds is drawn from its
 * files by the caller. Every step is drawn with the shown revision's names.
 *
 * The full reply likewise holds each step checked when it was read, lists those whose latest check failed, and names
 * the others pending. Each step's checked share arrives as a `plan_step_checked` event, and a failed check as a
 * `plan_check_failed` event naming its steps, each numbered by its check; the store keeps, per step, what has the
 * highest number. Until a step is checked its runs are drawn from the structure, each with the results its step's last
 * check gave it while it makes the same requests. A step whose check failed keeps the statuses the window drew, as last
 * seen; a refusal that names a place is a Problem on that place, one that names none is stated once as a failed read of
 * the results, and a defect is a Problem on the step. A new event connection may reach another backend process, whose
 * numbers start again: every entry is pending until both replies are read again.
 *
 * What is shown reads `shown`, with `project` and `names`, the saved revision's. Until the window's first full reply,
 * the map and the runs also draw what a window on this computer last showed: `drawn` holds `shown`, or while there is
 * none, the structure recorded for the same revision. While the full reply is awaited, each of its unread runs that
 * makes the requests recorded for it has its recorded status as `seen`. Nothing but those drawings reads `drawn`.
 *
 * What a gesture does waits for the shown revision's structure: `whenCurrent` runs it once that is drawn, and once the
 * step it acts on has compiled. `read()` gives the full reply of the latest saved revision once every step of it has
 * been checked.
 */
export interface SavedPlan {
  /** The store that holds the plan, which the window provides to the components that read it. */
  readonly state: ProjectState;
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
  const { saved } = useSyncExternalStore(editor.subscribe, editor.getSnapshot);
  const queries = useQueryClient();
  const { project_id: projectId, revision, project, variant_names: names } = saved;
  const stepRead = useRef<(address: StudioPlanStepAddress) => void>(undefined);
  const [state] = useState(() => new ProjectState(
    () => editor.getSnapshot().saved.revision, (address) => stepRead.current?.(address),
  ));
  /**
   * The revisions of which an event completed a part the store does not hold, whose next read starts no check; and
   * those whose structure was on its way when the event connection opened, which is read again if it names steps pending.
   */
  const unread = useRef({ steps: new Set<string>(), checks: new Set<string>(), opened: new Set<string>() });
  const query = useQuery({
    queryKey: planKey(projectId, revision),
    queryFn: async ({ signal }) => {
      for (let first = true; ; first = false) {
        const start = !unread.current.checks.delete(revision) && first;
        const held = state.heldParts('checked');
        const reply = await fetchSavedTrainRuns(projectId, revision, { held: held.keys(), start }, signal);
        signal.throwIfAborted();
        state.readReply('checked', reply, held);
        if (!unread.current.checks.has(revision)) return revision;
      }
    },
    gcTime: 0,
  });
  const structure = useQuery({
    queryKey: structureKey(projectId, revision),
    queryFn: async ({ signal }) => {
      for (;;) {
        unread.current.steps.delete(revision);
        unread.current.opened.delete(revision);
        const held = state.heldParts('compiled');
        const reply = await fetchPlanStructure(projectId, revision, held.keys(), signal);
        signal.throwIfAborted();
        state.readReply('compiled', reply, held);
        const missed = unread.current.steps.has(revision) || unread.current.opened.delete(revision) && !!reply.pending?.length;
        if (!missed) return revision;
      }
    },
    staleTime: Infinity,
    gcTime: 0,
  });
  const readStep = useCallback((variant: string, step: string, signal: AbortSignal) => {
    void fetchPlanStep(projectId, revision, variant, step, signal).then((compiled) => {
      if (!state.stepCompiled(compiled)) void queries.refetchQueries({ queryKey: structureKey(projectId, revision), exact: true });
    }, () => undefined);
  }, [projectId, revision, state, queries]);
  stepRead.current = ({ variant, step_id }) => readStep(variant, step_id, new AbortController().signal);
  useEffect(() => editor.subscribePlanSteps({
    step: (event) => {
      if (state.stepCompiled(event)) return;
      unread.current.steps.add(event.structure.revision);
      void queries.refetchQueries({ queryKey: structureKey(projectId, event.structure.revision), exact: true }, { cancelRefetch: false });
    },
    checked: (event) => {
      if (state.stepChecked(event)) return;
      unread.current.checks.add(event.revision);
      void queries.refetchQueries({ queryKey: planKey(projectId, event.revision), exact: true }, { cancelRefetch: false });
    },
    failed: (event) => state.checkFailed(event),
    connected: () => {
      state.connected();
      const { revision: shown } = editor.getSnapshot().saved;
      // A structure on its way may name steps whose events were sent before the connection opened: it is read again.
      if (queries.isFetching({ queryKey: structureKey(projectId, shown), exact: true })) unread.current.opened.add(shown);
      else void queries.refetchQueries({ queryKey: structureKey(projectId, shown), exact: true });
      void queries.refetchQueries({ queryKey: planKey(projectId, shown), exact: true });
    },
  }), [editor, queries, projectId, state]);
  useSyncExternalStore(state.subscribeEvery, state.version);
  const compiledHeld = state.plan('compiled');
  const checkedHeld = state.plan('checked');
  const planned = compiledHeld && joinedReply(compiledHeld.held);
  const full = checkedHeld && joinedReply(checkedHeld.held);
  const current = compiledHeld?.held.reply.revision === revision;
  const checked = full?.revision === revision ? full : undefined;
  const complete = !!checked && checkedWhole(checked);
  const stepCheck = useCallback((variant: string, step: string): StepCheck => {
    const id = stepAddressId(variant, step);
    if (!checked) return 'pending';
    if (failedSteps(checked).has(id)) return 'failed';
    return checked.pending?.some((address) => addressId(address) === id) ? 'pending' : 'checked';
  }, [checked]);
  const pending = current ? planned!.pending ?? noSteps : noSteps;
  const results = useMemo(() => {
    if (complete) return full;
    if (!planned) return undefined;
    const kept = planWithKeptResults(planned, full && { runs: full });
    return checked ? withCheckProblems(withCheckedSteps(kept, checked), checked) : kept;
  }, [complete, full, checked, planned]);
  const { detailed: now, show: showDetails } = useRunDetails(projectId, results);
  /** The refusals that a step's check met without naming a place: about the Host, so stated once, as a failed read of the results is. */
  const unplacedKey = useMemo(() => JSON.stringify(checkRefusals(checked).unplaced), [checked]);
  const hostFailure = useMemo(() => {
    const refusals = JSON.parse(unplacedKey) as Refusal[];
    return refusals.length ? new ApiRequestError('http', '/api/events', refusalMessage(refusals), { refusals }) : null;
  }, [unplacedKey]);
  const shownNow = current ? now : undefined;
  const error = shownNow || structure.isPending ? null : query.error;
  const recorded = useLastSeen(projectId, current && !pending.length ? planned : undefined, complete ? full : undefined);
  /** Whether the window has drawn a reply with every step checked, after which it draws no last-seen status. */
  const opened = useRef(false);
  if (full && checkedWhole(full)) opened.current = true;
  const lastSeen = opened.current ? undefined : recorded;
  const seen = lastSeen?.structure;
  const record = seen && !error && seen.revision === revision && namesAll(names, seen) ? seen : undefined;
  useEffect(() => { if (record) state.seed(record); }, [record, state]);
  const awaited = !query.error;
  const earlier = checkedHeld && earlierChecks(checkedHeld);
  const revisions = compiledHeld?.revisions;
  const drawing = useMemo((): DrawnPlan => {
    const marked = (plan: ShownPlan | undefined) => plan && lastSeen && awaited ? planWithLastSeen(plan, lastSeen) : plan;
    if (!now) return { plan: marked(record), project, names, pending: nonePending };
    const failed = failedSteps(checked);
    const plan = failed.size ? planWithUnchecked(now, (step) => failed.has(step), earlier, Date.now()) : now;
    if (!pending.length) return { plan: marked(plan), project, names, pending: nonePending };
    return {
      plan: marked(plan), project, names,
      pending: new Map(pending.map((address) => {
        const held = revisions?.get(addressId(address));
        return [addressId(address), { mark: held !== undefined && held !== revision ? 'earlier' : 'first' }];
      })),
    };
  }, [now, record, project, pending, lastSeen, revision, names, awaited, checked, earlier, revisions]);
  const readCurrent = useCallback(() => new Promise<StudioSavedTrainRuns>((resolve) => {
    const whole = () => {
      const held = state.plan('checked');
      return held?.held.reply.revision === editor.getSnapshot().saved.revision && checkedWhole(held.held.reply)
        ? joinedReply(held.held) : undefined;
    };
    const runs = whole();
    if (runs) return resolve(runs);
    const stop = state.subscribeEvery(() => {
      const runs = whole();
      if (!runs) return;
      stop();
      resolve(runs);
    });
  }), [editor, state]);
  const gestures = useRef<{ gesture: () => void; step?: string }[]>([]);
  const pendingIds = useMemo(() => new Set(pending.map(({ step_id }) => step_id)), [pending]);
  const ready = useRef<(step?: string) => boolean>(undefined);
  ready.current = (step) => current && (step === undefined || !pendingIds.has(step));
  const whenCurrent = useCallback((gesture: () => void, step?: string) => {
    if (ready.current!(step) && !gestures.current.length) gesture();
    else gestures.current.push({ gesture, step });
  }, []);
  const inTurn = useCallback((change: () => void) => {
    if (gestures.current.length) gestures.current.push({ gesture: change });
    else change();
  }, []);
  useEffect(() => {
    const waiting = gestures.current.findIndex(({ step }) => !ready.current!(step));
    const due = gestures.current.splice(0, waiting < 0 ? gestures.current.length : waiting);
    due.forEach(({ gesture }) => gesture());
  });
  const { refetch: refetchFull } = query;
  const { refetch: refetchStructure, isError: unplanned } = structure;
  const refetch = useCallback(
    () => Promise.all([refetchFull(), unplanned && refetchStructure()]), [refetchFull, refetchStructure, unplanned],
  );
  return {
    state, project, names, shown: now, drawn: drawing, showDetails, current, whole: current && !pending.length, complete,
    stepCheck, opened: opened.current, error, resultsError: shownNow ? query.error ?? hostFailure : null, read: readCurrent,
    whenCurrent, inTurn, demand: readStep, refetch, waiting: !current && !error,
  };
}

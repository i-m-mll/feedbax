import type { ResultStatus, SeenRun } from '@/components/ui/StatusMark';
import type {
  StudioBoundBestSubject, StudioEvaluationResultDetail, StudioRunDetail, StudioLastSeen, StudioSavedEvaluationResult, StudioPlanEdge, StudioPlanElement, StudioPlanElementRequest, StudioPlanEvaluationRow, StudioPlanInput, StudioPlanMap, StudioPlanMapRow,
  StudioPlanStep, StudioPlanTrainRow, StudioProjectWindowMapElement, StudioProjectWindowMapRequest,
  StudioProjectWindowMapRow, StudioSavedEvaluationRow, StudioSavedTrainKey, StudioSavedTrainRow, StudioSavedTrainRuns,
  StudioSeenRun, VersionNotice,
} from '@/generated/studioContracts';
import { ofShare, planOf, savedRunId, sharesOf, withShares, type PlanShares, type ShownShare } from './planShares';
import { addressId, stepAddressId } from './planSteps';

/** What was planned, with its results or, while they are unread, with none of their members. */
type Shown<Planned, Read extends Planned> = Read | Planned & { [Member in Exclude<keyof Read, keyof Planned>]?: undefined };

export type ShownTrainRow = Shown<StudioPlanTrainRow, StudioSavedTrainRow>;
/** A run on the map; only one whose results are unread can have the status it was last seen with. */
export type ShownMapRow = StudioProjectWindowMapRow & { seen?: undefined }
  | Exclude<Shown<StudioPlanMapRow, StudioProjectWindowMapRow>, StudioProjectWindowMapRow> & { seen?: SeenRun };
/** A saved Evaluate result: its standing, and what it recorded once a window that shows its run has read that. */
export type EvaluationResult = StudioSavedEvaluationResult & Partial<StudioEvaluationResultDetail>;
/** An Evaluate run's row: its status and its results, with their detail and its bound Best subject once read. */
export type EvaluationRow = Omit<StudioSavedEvaluationRow, 'result' | 'previous'> & {
  result: EvaluationResult | null;
  previous?: EvaluationResult | null;
  bound_subject?: StudioBoundBestSubject | null;
};
export type ShownEvaluationRow = Shown<StudioPlanEvaluationRow, EvaluationRow>;
export type ShownRequest = Shown<StudioPlanElementRequest, StudioProjectWindowMapRequest>;
/** An Analyze element, whose own status is read only when each of its requests' is. */
export type ShownElement = Omit<StudioPlanElement, 'requests'>
  & Partial<Pick<StudioProjectWindowMapElement, 'status' | 'reason'>> & { requests: ShownRequest[] };
export type ShownEdge = StudioPlanEdge & { settled?: boolean };

export type ShownMap = Omit<StudioPlanMap, 'rows' | 'edges' | 'evaluations' | 'analysis_elements'> & {
  rows: ShownMapRow[];
  edges: ShownEdge[];
  evaluations?: ShownEvaluationRow[];
  analysis_elements?: ShownElement[];
};

/** A revision's plan as the window draws it: a full reply, or the structure with the results known to apply to it. */
export interface ShownPlan {
  revision: string;
  rows: ShownTrainRow[];
  window_map?: ShownMap | null;
  /** The notices of the shown runs' results that were made differently from now, by job ID, once read. */
  notices?: ReadonlyMap<string, VersionNotice>;
}

/** The detail of one run, with the notices of the reply that stated it, which its results name by index. */
export interface RunDetail {
  readonly run: StudioRunDetail;
  readonly notices: readonly VersionNotice[];
}

/** Whether the results of a planned row or request have been read. */
export function resultsRead<T extends { status?: unknown }>(planned: T): planned is Extract<T, { status: unknown }> {
  return planned.status !== undefined;
}

/** The codes of the Problems a run's results raise. A run that makes a request has no planned Problem with either. */
const resultProblems: ReadonlySet<string> = new Set(['undeclared_metric', 'cannot_run', 'not_reproducible', 'object_in_trash']);

const detailShares = new WeakMap<ShownShare, { readonly details: readonly StudioRunDetail[]; readonly share: ShownShare }>();

/** `share` with the detail of its Evaluate runs, the same share while they are the same. */
function withDetails(share: ShownShare, details: readonly StudioRunDetail[]): ShownShare {
  const held = detailShares.get(share);
  if (held && sameItems(held.details, details)) return held.share;
  const byRun = new Map(details.map((detail) => [savedRunId(detail.key), detail]));
  const evaluations = share.map.evaluations.map((row) => {
    const detail = byRun.get(savedRunId(row.key));
    if (!detail || !resultsRead(row)) return row;
    return {
      ...row,
      result: row.result && detail.result ? { ...row.result, ...detail.result } : row.result,
      previous: row.previous && detail.previous ? { ...row.previous, ...detail.previous } : row.previous,
      bound_subject: detail.bound_subject,
    };
  });
  const detailed = { ...share, map: { ...share.map, evaluations } };
  detailShares.set(share, { details, share: detailed });
  return detailed;
}

const sameItems = (left: readonly unknown[], right: readonly unknown[]) =>
  left.length === right.length && left.every((item, index) => item === right[index]);

/**
 * `plan` with the detail of each run `details` holds, by run ID: its results' notices, and an Evaluate run's detail
 * merged into its row.
 */
export function withRunDetails(plan: ShownPlan, details: ReadonlyMap<string, RunDetail>): ShownPlan {
  if (!details.size) return plan;
  const notices = new Map<string, VersionNotice>();
  const byStep = new Map<string, StudioRunDetail[]>();
  for (const { run: detail, notices: stated } of details.values()) {
    for (const { job_id, notice } of detail.notices ?? []) notices.set(job_id, stated[notice]);
    const step = stepAddressId(detail.key.variant, detail.key.step);
    const held = byStep.get(step);
    if (held) held.push(detail);
    else byStep.set(step, [detail]);
  }
  return withShares(plan, (share, id) => {
    const own = byStep.get(id);
    return own && share.map.evaluations.length ? withDetails(share, own) : share;
  }, notices);
}

/** The requests each run of a step makes, as one value that differs when any of them does. */
const runRequests = ofShare(({ map }) => {
  const requests = new Map<string, string[]>();
  for (const { key, element, member, request_id } of map.requests) {
    const id = savedRunId(key);
    const made = JSON.stringify([element ?? null, member ?? null, request_id]);
    const held = requests.get(id);
    if (held) held.push(made);
    else requests.set(id, [made]);
  }
  return new Map([...requests].map(([id, made]) => [id, made.sort().join('\n')]));
});

function byKey<T extends { key: StudioSavedTrainKey }>(rows: readonly T[] | undefined) {
  return new Map(rows?.map((row) => [savedRunId(row.key), row]));
}

/** Whether a run makes the same requests in both plans. One that makes none is not the same computation in both. */
function keptRuns(last: Pick<PlanShares, 'steps'> | undefined, planned: Pick<PlanShares, 'steps'>) {
  return (key: StudioSavedTrainKey) => {
    const step = stepAddressId(key.variant, key.step);
    const [before, now] = [last?.steps.get(step), planned.steps.get(step)];
    const made = now && runRequests(now).get(savedRunId(key));
    return made !== undefined && !!before && made === runRequests(before).get(savedRunId(key));
  };
}

const seenStatuses = {
  succeeded: true, stale: true, failed: true, stopped: true, interrupted: true, corrupt: true, not_run: true, not_chosen: true,
} satisfies Record<StudioSeenRun['status'], true>;

/** `status` if it is a checked one of a run at rest, which a reopened window can show as last seen. */
export function seenStatus(status: ResultStatus): StudioSeenRun['status'] | undefined {
  return status in seenStatuses ? status as StudioSeenRun['status'] : undefined;
}

/** `share` with each unread row `seen` gives a status marked as last seen with it; the same share when it gives none. */
function withSeenRows(share: ShownShare, seen: (row: ShownMapRow) => SeenRun | undefined): ShownShare {
  let marked = false;
  const rows = share.map.rows.map((row): ShownMapRow => {
    const run = row.status === undefined ? seen(row) : undefined;
    marked ||= !!run;
    return run ? { ...row, seen: run } as ShownMapRow : row;
  });
  return marked ? { ...share, map: { ...share.map, rows } } : share;
}

/**
 * `plan` with each unread run of the steps `unchecked` accepts, by `stepAddressId`, marked with the status it had in
 * `earlier`, the plan the window drew before, as last seen at `at`: a step whose check failed keeps what was drawn,
 * unchecked.
 */
export function planWithUnchecked(
  plan: ShownPlan, unchecked: (step: string) => boolean, earlier: ShownPlan | undefined, at: number,
): ShownPlan {
  const before = earlier && sharesOf(earlier);
  if (!before) return plan;
  const kept = keptRuns(before, sharesOf(plan));
  return withShares(plan, (share, id) => {
    if (!unchecked(id)) return share;
    const drawn = byKey(before.steps.get(id)?.map.rows);
    return withSeenRows(share, (row) => {
      const was = drawn.get(savedRunId(row.key));
      if (!was || !kept(row.key)) return undefined;
      if (was.status === undefined) return was.seen;
      const status = seenStatus(was.status);
      return status && { status, at };
    });
  });
}

/** `plan` with the status `record` has for each run that is unread and makes the same requests in both. */
export function planWithLastSeen(plan: ShownPlan, record: StudioLastSeen): ShownPlan {
  const kept = keptRuns(sharesOf(record.structure), sharesOf(plan));
  const at = Date.parse(record.seen_at);
  const statuses = new Map(record.runs.map(({ key, status }) => [savedRunId(key), status]));
  return withShares(plan, (share) => withSeenRows(share, ({ key }) => {
    const status = statuses.get(savedRunId(key));
    return status && kept(key) ? { status, at } : undefined;
  }));
}

/** An earlier revision's full reply, and its structure where the window held that too. */
export interface LastResults {
  readonly runs: ShownPlan;
  readonly structure?: ShownPlan;
}

/** The steps whose runs a step's own read. */
const sourceSteps = ofShare(({ map }) => new Set([
  ...map.edges.map(({ from_key }) => stepAddressId(from_key.variant, from_key.step)),
  ...map.steps.flatMap(({ variant, inputs }) => inputs.map(({ source_step_id }) => stepAddressId(variant, source_step_id))),
]));

const keptShares = new WeakMap<ShownShare, { readonly read: readonly unknown[]; readonly share: ShownShare }>();

/**
 * `structure` with the results of `last` for every run whose requests are the same in both: its results are those it
 * had. A run that makes no request, or another one, has none until they are read. A step whose structure and whose
 * sources' are the ones `last` was drawn with has the share it had.
 */
export function planWithKeptResults(structure: ShownPlan, last: LastResults | undefined): ShownPlan {
  if (!last) return structure;
  const planned = sharesOf(structure);
  const read = sharesOf(last.runs);
  const drawn = last.structure && sharesOf(last.structure);
  const kept = keptRuns(read, planned);
  return planOf(structure.revision, { header: planned.header, steps: new Map([...planned.steps].map(([id, share]) => {
    const was = read.steps.get(id);
    if (!was) return [id, share];
    const steps = [id, ...sourceSteps(share)];
    const reads = steps.flatMap((step) => [planned.steps.get(step), read.steps.get(step), drawn?.steps.get(step)]);
    const held = keptShares.get(share);
    if (held && sameItems(held.read, reads)) return [id, held.share];
    const same = drawn && steps.every((step) => drawn.steps.get(step) === planned.steps.get(step) && read.steps.has(step) === planned.steps.has(step));
    const made = same ? was : withResultsOf(share, was, kept, (step) => wholeStep(planned.steps.get(step), read.steps.get(step), kept));
    keptShares.set(share, { read: reads, share: made });
    return [id, made];
  })) });
}

/** Whether a step's runs are the ones it had, each with its results. */
const wholeStep = (planned: ShownShare | undefined, read: ShownShare | undefined, kept: (key: StudioSavedTrainKey) => boolean) =>
  planned?.map.rows.length === read?.map.rows.length && !!planned?.map.rows.every(({ key }) => kept(key));

/** `planned`, a step's share of a structure, with the results `read` has for the runs `kept` accepts. */
function withResultsOf(
  planned: ShownShare, read: ShownShare, kept: (key: StudioSavedTrainKey) => boolean, whole: (step: string) => boolean,
): ShownShare {
  const trains = byKey(read.rows);
  const rows = byKey(read.map.rows);
  const evaluations = byKey(read.map.evaluations);
  const elementId = ({ key, name }: Pick<StudioPlanElement, 'key' | 'name'>) => JSON.stringify([savedRunId(key), name]);
  const elements = new Map(read.map.analysis_elements.map((element) => [elementId(element), element]));
  const edgeId = ({ from_key, to_key }: StudioPlanEdge) => savedRunId(from_key) + savedRunId(to_key);
  const edges = new Map(read.map.edges.map((edge) => [edgeId(edge), edge]));
  const steps = new Map(read.map.steps.map((step) => [addressId(step), step]));
  /** A selection whose producer's results decide its runs, which are the same while the selection and the results are. */
  const withMembers = (step: StudioPlanStep, input: StudioPlanInput): StudioPlanInput => {
    if (!input.subset || input.subset.count != null) return input;
    const was = steps.get(addressId(step))?.inputs.find(({ id }) => id === input.id);
    if (!was?.subset || was.source_step_id !== input.source_step_id
      || JSON.stringify(was.subset.terms) !== JSON.stringify(input.subset.terms)
      || !whole(stepAddressId(step.variant, input.source_step_id))) return input;
    return { ...input, subset: { ...input.subset, count: was.subset.count, members: was.subset.members } };
  };
  return {
    rows: planned.rows.map((row) => {
      const was = trains.get(savedRunId(row.key));
      return was && kept(row.key) ? { ...was, ...row } : row;
    }),
    map: {
      ...planned.map,
      steps: planned.map.steps.map((step) => ({ ...step, inputs: step.inputs.map((input) => withMembers(step, input)) })),
      rows: planned.map.rows.map((row) => {
        const was = rows.get(savedRunId(row.key));
        if (!was || !kept(row.key) || was.status === undefined) return row;
        const { status, on_run, live_target, reason, opening_step, collection_progress, light, phase, progress, running_since_ms } = was;
        return { ...row, status, on_run, live_target, reason, opening_step, collection_progress, light, phase, progress, running_since_ms } as ShownMapRow;
      }),
      edges: planned.map.edges.map((edge) => kept(edge.from_key) && kept(edge.to_key)
        ? { ...edge, settled: edges.get(edgeId(edge))?.settled } : edge),
      evaluations: planned.map.evaluations.map((row) => {
        const was = evaluations.get(savedRunId(row.key));
        if (!was || !kept(row.key) || !resultsRead(was)) return row;
        const { status, reason, can_run, result, previous, checkpoint_attempt, attempt } = was;
        return { ...row, status, reason, can_run, result, previous, checkpoint_attempt, attempt };
      }),
      analysis_elements: planned.map.analysis_elements.map((element) => {
        const was = elements.get(elementId(element));
        if (!was) return element;
        const results = new Map(was.requests.map((request) => [request.request_id, request]));
        const requests = element.requests.map((request): ShownRequest => {
          const { status, reason, result, previous, changed } = results.get(request.request_id) ?? {};
          return status === undefined ? request : { ...request, status, reason, result, previous, changed } as ShownRequest;
        });
        const whole = requests.length === was.requests.length && requests.every(resultsRead);
        return whole ? { ...element, requests, status: was.status, reason: was.reason } : { ...element, requests };
      }),
      problems: [
        ...planned.map.problems,
        ...read.map.problems.filter(({ code, at: { variant, step, row } = {} }) => resultProblems.has(code) &&
          variant != null && step != null && row != null && kept({ variant, step, row })),
      ],
    },
  };
}

/**
 * `plan` with the checked steps of `runs`, its revision's full reply, in place of its own, in the order of that
 * revision's steps.
 */
export function withCheckedSteps(plan: ShownPlan, runs: StudioSavedTrainRuns): ShownPlan {
  const checked = new Set(runs.step_checks?.map(addressId));
  if (!checked.size) return plan;
  const [own, read] = [sharesOf(plan), sharesOf(runs)];
  const order = new Set([...runs.order?.map(addressId) ?? [], ...own.steps.keys()]);
  const stated = new Set(own.header.problems.map((problem) => JSON.stringify(problem)));
  const more = read.header.problems.filter((problem) => !stated.has(JSON.stringify(problem)));
  return planOf(plan.revision, {
    header: more.length ? { ...own.header, problems: [...own.header.problems, ...more] } : own.header,
    steps: new Map([...order].flatMap((id) => {
      const share = checked.has(id) ? read.steps.get(id) : own.steps.get(id);
      return share ? [[id, share] as const] : [];
    })),
  });
}

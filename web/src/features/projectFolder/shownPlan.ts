import type { ResultStatus, SeenRun } from '@/components/ui/StatusMark';
import type {
  StudioBoundBestSubject, StudioEvaluationResultDetail, StudioRunDetail, StudioLastSeen, StudioSavedEvaluationResult, StudioPlanEdge, StudioPlanElement, StudioPlanElementRequest, StudioPlanEvaluationRow, StudioPlanInput, StudioPlanMap, StudioPlanMapRow,
  StudioPlanStep, StudioPlanStructure, StudioPlanTrainRow, StudioProjectWindowMapElement, StudioProjectWindowMapRequest,
  StudioProjectWindowMapRow, StudioSavedEvaluationRow, StudioSavedTrainKey, StudioSavedTrainRow, StudioSavedTrainRuns,
  StudioSeenRun, VersionNotice,
} from '@/generated/studioContracts';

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

/** Whether the results of a planned row or request have been read. */
export function resultsRead<T extends { status?: unknown }>(planned: T): planned is Extract<T, { status: unknown }> {
  return planned.status !== undefined;
}

/** The codes of the Problems a run's results raise. A run that makes a request has no planned Problem with either. */
const resultProblems: ReadonlySet<string> = new Set(['undeclared_metric', 'cannot_run', 'not_reproducible', 'object_in_trash']);

const keyId = ({ variant, step, row }: StudioSavedTrainKey) => JSON.stringify([variant, step, row]);

/**
 * `plan` with the detail of each run `details` holds, by run ID: its results' notices, and an Evaluate run's detail
 * merged into its row.
 */
export function withRunDetails(plan: ShownPlan, details: ReadonlyMap<string, StudioRunDetail>): ShownPlan {
  if (!details.size) return plan;
  const notices = new Map([...details.values()].flatMap(({ notices = [] }) => notices.map(({ job_id, notice }) => [job_id, notice] as const)));
  const map = plan.window_map;
  return { ...plan, notices, window_map: map?.evaluations ? { ...map, evaluations: map.evaluations.map((row) => {
    const detail = details.get(keyId(row.key));
    if (!detail || !resultsRead(row)) return row;
    return {
      ...row,
      result: row.result && detail.result ? { ...row.result, ...detail.result } : row.result,
      previous: row.previous && detail.previous ? { ...row.previous, ...detail.previous } : row.previous,
      bound_subject: detail.bound_subject,
    };
  }) } : map };
}

type PlannedRequests = Pick<StudioPlanMap, 'requests'> | null | undefined;

/** The requests each run makes, as one value that differs when any of them does. */
function runRequests(map: PlannedRequests) {
  const requests = new Map<string, string[]>();
  for (const { key, element, member, request_id } of map?.requests ?? []) {
    const id = keyId(key);
    requests.set(id, [...requests.get(id) ?? [], JSON.stringify([element ?? null, member ?? null, request_id])]);
  }
  return new Map([...requests].map(([id, made]) => [id, made.sort().join('\n')]));
}

function byKey<T extends { key: StudioSavedTrainKey }>(rows: readonly T[] | undefined) {
  return new Map(rows?.map((row) => [keyId(row.key), row]));
}

/** Whether a run makes the same requests in both plans. One that makes none is not the same computation in both. */
function keptRuns(last: PlannedRequests, planned: PlannedRequests) {
  const before = runRequests(last);
  const now = runRequests(planned);
  return (key: StudioSavedTrainKey) => {
    const id = keyId(key);
    return now.has(id) && now.get(id) === before.get(id);
  };
}

const seenStatuses = {
  succeeded: true, stale: true, failed: true, stopped: true, interrupted: true, corrupt: true, not_run: true, not_chosen: true,
} satisfies Record<StudioSeenRun['status'], true>;

/** `status` if it is a checked one of a run at rest, which a reopened window can show as last seen. */
export function seenStatus(status: ResultStatus): StudioSeenRun['status'] | undefined {
  return status in seenStatuses ? status as StudioSeenRun['status'] : undefined;
}

/**
 * `plan` with each unread run of the steps `unchecked` accepts marked with the status it had in `earlier`, the plan the
 * window drew before, as last seen at `at`: a step whose check failed keeps what was drawn, unchecked.
 */
export function planWithUnchecked(
  plan: ShownPlan, unchecked: (variant: string, step: string) => boolean, earlier: ShownPlan | undefined, at: number,
): ShownPlan {
  const { window_map: map } = plan;
  const drawn = byKey(earlier?.window_map?.rows);
  if (!map || !drawn.size) return plan;
  const kept = keptRuns(earlier?.window_map, map);
  return { ...plan, window_map: { ...map, rows: map.rows.map((row): ShownMapRow => {
    const was = drawn.get(keyId(row.key));
    if (row.status !== undefined || !was || !kept(row.key) || !unchecked(row.key.variant, row.key.step)) return row;
    const status = was.status === undefined ? was.seen?.status : seenStatus(was.status);
    return status ? { ...row, seen: was.status === undefined && was.seen ? was.seen : { status, at } } : row;
  }) } };
}

/** `plan` with the status `record` has for each run that is unread and makes the same requests in both. */
export function planWithLastSeen(plan: ShownPlan, record: StudioLastSeen): ShownPlan {
  const { window_map: map } = plan;
  if (!map) return plan;
  const kept = keptRuns(record.structure.window_map, map);
  const at = Date.parse(record.seen_at);
  const statuses = new Map(record.runs.map(({ key, status }) => [keyId(key), status]));
  return { ...plan, window_map: { ...map, rows: map.rows.map((row): ShownMapRow => {
    const status = statuses.get(keyId(row.key));
    return !status || row.status !== undefined || !kept(row.key) ? row : { ...row, seen: { status, at } };
  }) } };
}

/**
 * `structure` with the results of `last`, an earlier revision's full reply, for every run whose requests are the same
 * in both: its results are those it had. A run that makes no request, or another one, has none until they are read.
 */
export function planWithKeptResults(structure: StudioPlanStructure, last: StudioSavedTrainRuns | undefined): ShownPlan {
  const read = last?.window_map;
  const { window_map: planned } = structure;
  if (!last || !read) return structure;
  const kept = keptRuns(read, planned);
  const trains = byKey(last.rows);
  const rows = byKey(read.rows);
  const evaluations = byKey(read.evaluations);
  const elementId = ({ key, name }: StudioPlanElement) => JSON.stringify([keyId(key), name]);
  const elements = new Map(read.analysis_elements?.map((element) => [elementId(element), element]));
  const edgeId = ({ from_key, to_key }: StudioPlanEdge) => keyId(from_key) + keyId(to_key);
  const edges = new Map(read.edges.map((edge) => [edgeId(edge), edge]));
  const steps = new Map(read.steps.map((step) => [JSON.stringify([step.variant, step.step_id]), step]));
  /** Whether a step's runs are the ones it had, each with its results. */
  const wholeStep = (variant: string, step: string) => {
    const of = <T extends { key: StudioSavedTrainKey }>(all: readonly T[]) =>
      all.filter(({ key }) => key.variant === variant && key.step === step);
    const members = of(planned.rows);
    return members.length === of(read.rows).length && members.every(({ key }) => kept(key));
  };
  /** A selection whose producer's results decide its runs, which are the same while the selection and the results are. */
  const withMembers = (step: StudioPlanStep, input: StudioPlanInput): StudioPlanInput => {
    if (!input.subset || input.subset.count != null) return input;
    const was = steps.get(JSON.stringify([step.variant, step.step_id]))?.inputs.find(({ id }) => id === input.id);
    if (!was?.subset || was.source_step_id !== input.source_step_id
      || JSON.stringify(was.subset.terms) !== JSON.stringify(input.subset.terms)
      || !wholeStep(step.variant, input.source_step_id)) return input;
    return { ...input, subset: { ...input.subset, count: was.subset.count, members: was.subset.members } };
  };
  return {
    revision: structure.revision,
    rows: structure.rows.map((row) => {
      const was = trains.get(keyId(row.key));
      return was && kept(row.key) ? { ...was, ...row } : row;
    }),
    window_map: {
      ...planned,
      steps: planned.steps.map((step) => ({ ...step, inputs: step.inputs.map((input) => withMembers(step, input)) })),
      rows: planned.rows.map((row) => {
        const was = rows.get(keyId(row.key));
        if (!was || !kept(row.key)) return row;
        const { status, on_run, live_target, reason, opening_step, collection_progress, light } = was;
        return { ...row, status, on_run, live_target, reason, opening_step, collection_progress, light };
      }),
      edges: planned.edges.map((edge) => kept(edge.from_key) && kept(edge.to_key)
        ? { ...edge, settled: edges.get(edgeId(edge))?.settled } : edge),
      evaluations: planned.evaluations?.map((row) => {
        const was = evaluations.get(keyId(row.key));
        if (!was || !kept(row.key)) return row;
        const { status, reason, can_run, result, previous, checkpoint_attempt, attempt } = was;
        return { ...row, status, reason, can_run, result, previous, checkpoint_attempt, attempt };
      }),
      analysis_elements: planned.analysis_elements?.map((element) => {
        const was = elements.get(elementId(element));
        if (!was) return element;
        const results = new Map(was.requests.map((request) => [request.request_id, request]));
        const requests = element.requests.map((request): ShownRequest => {
          const { status, reason, result, previous, changed } = results.get(request.request_id) ?? {};
          return status === undefined ? request : { ...request, status, reason, result, previous, changed };
        });
        const whole = requests.length === was.requests.length && requests.every(resultsRead);
        return whole ? { ...element, requests, status: was.status, reason: was.reason } : { ...element, requests };
      }),
      problems: [
        ...planned.problems,
        ...read.problems.filter(({ code, at: { variant, step, row } = {} }) => resultProblems.has(code) &&
          variant != null && step != null && row != null && kept({ variant, step, row })),
      ],
    },
  };
}

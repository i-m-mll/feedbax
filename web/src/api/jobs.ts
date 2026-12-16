import { ApiRequestError, asApiRequestError, requestDone, requestJson, sentBody } from '@/api/request';
import {
  parseContract,
  type StudioActivityAfter,
  type StudioSideRunLaunch,
  type StudioSideRunRerun,
  type ContractName,
  type ContractTypeMap,
  type RunPodMachine,
  type RunMemory,
  type StudioMachineApproval,
  type StudioRunDetailsRead,
  type StudioSavedEvaluationRead,
  type StudioSavedEvaluationReplayRequest,
  type StudioSavedMachineQuoteRequest,
  type Refusal,
  type RunsUnconfirmed,
  type StudioSavedTrainRunRequest,
  type StudioSavedTrainKey,
  type RunPodEmailCodeMethod,
  type RunPodKeyMethod,
  type StudioSpendingBudget,
  type StudioSpendingEveryRun,
  type StudioTrialReplayResponse,
  type TrialRecord,
  TrialRecordSchema,
  type TrialRecords,
  type TargetOption,
} from '@/generated/studioContracts';

interface Sent<S extends ContractName> { contract: S; body: ContractTypeMap[S] }

/** Reads `path` until `signal` aborts, with a POST when the read is stated by a body. */
async function readContract<K extends ContractName, S extends ContractName>(path: string, contract: K, signal: AbortSignal, sent?: Sent<S>) {
  try {
    const body = sent && sentBody(sent.contract, sent.body, path);
    return parseContract(contract, await requestJson(path, { cache: 'no-store', signal, ...sent && { method: 'POST', body } }));
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

async function writeContract<K extends ContractName, S extends ContractName>(path: string, contract: K, sent?: Sent<S>) {
  try {
    const body = sent && sentBody(sent.contract, sent.body, path);
    return parseContract(contract, await requestJson(path, { cache: 'no-store', writes: true, method: 'POST', body }));
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

function savedTrainRunsPath(project: string) {
  return `/api/projects/${encodeURIComponent(project)}/train-runs`;
}

/** What a plan's reply is asked for: a revision, and the parts the window holds, which it is sent what differs from. */
function heldQuery(revision: string, held: Iterable<number>) {
  const numbers = [...held].join();
  return numbers ? `revision=${revision}&held=${numbers}` : `revision=${revision}`;
}

/** A revision's plan before its results are read, with what differs from the parts numbered `held`. */
export function fetchPlanStructure(project: string, revision: string, held: Iterable<number>, signal: AbortSignal) {
  const query = heldQuery(revision, held);
  return readContract(`/api/projects/${encodeURIComponent(project)}/plan-structure?${query}`, 'StudioPlanStructure', signal);
}

/** One step's share of a revision's plan structure, as its `plan_step` event carries it; the compile session compiles that step first. */
export function fetchPlanStep(project: string, revision: string, variant: string, step: string, signal: AbortSignal) {
  const query = new URLSearchParams({ revision, variant, step });
  return readContract(`/api/projects/${encodeURIComponent(project)}/plan-step?${query}`, 'StudioPlanStepCompiled', signal);
}

/** What run `row` of `step` follows: each followed or patched role's producer runs, and each followed value. */
export function fetchRunFollowed(project: string, revision: string, variant: string, step: string, row: string, signal: AbortSignal) {
  const query = new URLSearchParams({ revision, variant, step, row });
  return readContract(`/api/projects/${encodeURIComponent(project)}/run-followed?${query}`, 'StudioRunFollowed', signal);
}

/**
 * A revision's statuses, with what differs from the parts numbered `held`: each step checked so far, and the others
 * pending, which arrive as `plan_step_checked` events. Starts a check of every step, or with `start` false none.
 */
export function fetchSavedTrainRuns(
  project: string, revision: string, { held, start }: { held: Iterable<number>; start: boolean }, signal: AbortSignal,
) {
  const query = heldQuery(revision, held);
  return readContract(`${savedTrainRunsPath(project)}?${query}${start ? '' : '&start=false'}`, 'StudioSavedTrainRuns', signal);
}

/** The detail of the saved results of the runs `keys`, which the window reads for the runs it shows. */
export function fetchRunDetails(project: string, read: StudioRunDetailsRead, signal: AbortSignal) {
  return readContract(`/api/projects/${encodeURIComponent(project)}/run-details`, 'StudioRunDetails', signal,
    { contract: 'StudioRunDetailsRead', body: read });
}

/** The update a stopped Train job's checkpoint holds, which an Evaluate can start from. */
export function fetchStoppedCheckpoint(project: string, revision: string, job: string, signal: AbortSignal) {
  const query = new URLSearchParams({ revision });
  const path = `/api/projects/${encodeURIComponent(project)}/jobs/${encodeURIComponent(job)}/stopped-checkpoint`;
  return readContract(`${path}?${query}`, 'StudioStoppedCheckpoint', signal);
}

/** The trials a step's Task states, and those that the result shown of its run `row` recorded. */
export function fetchStepTrials(project: string, revision: string,
  { variant, step, row }: { readonly variant: string; readonly step: string; readonly row?: string }, signal: AbortSignal) {
  const query = new URLSearchParams({ revision, variant, step, ...row === undefined ? {} : { row } });
  return readContract(`/api/projects/${encodeURIComponent(project)}/step-trials?${query}`, 'StudioStepTrials', signal);
}

/** What the Service did with a Run: its answer, or the refusal for which it admitted nothing. */
export type RunAnswer<T> =
  | { readonly refused: false; readonly answer: T }
  | { readonly refused: true; readonly refusal: RunsUnconfirmed };

async function runAnswer<T>(read: Promise<T>): Promise<RunAnswer<T>> {
  try {
    return { refused: false, answer: await read };
  } catch (error) {
    const refusal = error instanceof ApiRequestError
      ? error.refusals.find((refused): refused is RunsUnconfirmed => refused.code === 'runs_unconfirmed') : undefined;
    if (refusal) return { refused: true, refusal };
    throw error;
  }
}

export function runSavedTrain(project: string, input: StudioSavedTrainRunRequest) {
  return runAnswer(writeContract(savedTrainRunsPath(project), 'StudioJobSubmission',
    { contract: 'StudioSavedTrainRunRequest', body: input }));
}

function sideRunsPath(project: string, sideRun?: string) {
  const path = `/api/projects/${encodeURIComponent(project)}/side-runs`;
  return sideRun === undefined ? path : `${path}/${encodeURIComponent(sideRun)}`;
}

const sideRunCodes: ReadonlySet<Refusal['code']> = new Set([
  'unknown_run', 'ambiguous_run', 'side_run_kind', 'side_run_path', 'side_run_is_a_row', 'step_changed', 'side_run_live',
  'unknown_side_run',
]);

/** Why the Service refused to launch or change a side run, stated on its path, when `error` is that refusal. */
export function sideRunRefusal(error: unknown): Refusal | undefined {
  return error instanceof ApiRequestError ? error.refusals.find((refusal) => sideRunCodes.has(refusal.code)) : undefined;
}

/** The side runs of `step`, with the status of each one's latest attempt. */
export function fetchSideRuns(project: string, step: string, signal: AbortSignal) {
  return readContract(`${sideRunsPath(project)}?${new URLSearchParams({ step })}`, 'StudioSideRuns', signal);
}

/** Launches a side run: one run of a step with changes, recorded beside the step's runs. */
export function launchSideRun(project: string, body: StudioSideRunLaunch) {
  return runAnswer(writeContract(sideRunsPath(project), 'StudioSideRunLaunched',
    { contract: 'StudioSideRunLaunch', body }));
}

/** Runs a side run's request again. */
export function rerunSideRun(project: string, sideRun: string, body: StudioSideRunRerun) {
  return runAnswer(writeContract(`${sideRunsPath(project, sideRun)}/rerun`, 'StudioSideRunLaunched',
    { contract: 'StudioSideRunRerun', body }));
}

/** Makes a side run a copy of the run it was launched from, writing the project. */
/** Saves the side run as a copy of its run, against `revision`, the revision the window holds. */
export function promoteSideRun(project: string, sideRun: string, revision: string) {
  const query = new URLSearchParams({ revision });
  return writeContract(`${sideRunsPath(project, sideRun)}/promote?${query}`, 'StudioSideRunPromoted');
}

/** Removes a side run from the list; its result stays under its request. */
export async function dismissSideRun(project: string, sideRun: string) {
  const path = sideRunsPath(project, sideRun);
  await requestDone(path, { method: 'DELETE', writes: true }).catch((error: unknown) => { throw asApiRequestError(error, path); });
}

export function fetchExecutionTargets(kinds: readonly TargetOption['run_kinds'][number][], signal: AbortSignal) {
  const query = new URLSearchParams(kinds.map((kind) => ['kind', kind]));
  return readContract(`/api/orchestration/targets?${query}`, 'ExecutionTargets', signal);
}

/** The memory runs on This Mac may use, with its default and the machine's memory. */
export function fetchRunMemory(signal: AbortSignal) {
  return readContract('/api/run-memory', 'RunMemory', signal);
}

/** Sets the memory runs on This Mac may use, in bytes; null returns it to the default. */
export async function changeRunMemory(limit: number | null): Promise<RunMemory> {
  const path = '/api/run-memory';
  try {
    const reply = await requestJson(path, { method: 'PUT', writes: true, body: sentBody('RunMemoryChange', { limit }, path, 'PUT') });
    return parseContract('RunMemory', reply);
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

export function quoteSavedRun(project: string, input: StudioSavedMachineQuoteRequest) {
  return writeContract(`${savedTrainRunsPath(project)}/quote`, 'StudioMachineQuote',
    { contract: 'StudioSavedMachineQuoteRequest', body: input });
}

export function approveSavedRun(project: string, input: StudioMachineApproval) {
  return writeContract(`${savedTrainRunsPath(project)}/approve`, 'StudioMachineApprovalReceipt', { contract: 'StudioMachineApproval', body: input });
}

/** Trial records as the readers use them: each one whole. */
export interface ComposedTrialRecords {
  readonly kind: 'trials';
  readonly trials: TrialRecord[];
}

/** `drawn` with its trial records composed, when it carries them. */
export type Composed<Drawn extends { kind: string }> = Exclude<Drawn, TrialRecords> | (Drawn extends TrialRecords ? ComposedTrialRecords : never);

const isBranch = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value) && Object.keys(value).length > 0;

function disjointUnion(shared: Record<string, unknown>, own: Record<string, unknown>, path: string): Record<string, unknown> {
  const union: Record<string, unknown> = { ...shared, ...own };
  for (const key of Object.keys(own)) {
    if (!(key in shared)) continue;
    const [first, second] = [shared[key], own[key]];
    if (!isBranch(first) || !isBranch(second)) throw new Error(`A trial record and the shared leaves both hold ${path}${key}.`);
    union[key] = disjointUnion(first, second, `${path}${key}.`);
  }
  return union;
}

/**
 * The records `wire` sends: each record is the disjoint union of the shared leaves and its own, and references the
 * shared values rather than copying them.
 */
export function composeTrialRecords(wire: TrialRecords): ComposedTrialRecords {
  return {
    kind: 'trials',
    trials: wire.trials.map((own, index) => {
      const record = disjointUnion(wire.shared, own, '');
      const checked = TrialRecordSchema.safeParse(record);
      if (!checked.success) throw new Error(`Trial record ${index}: ${checked.error.message}`);
      return record as unknown as TrialRecord;
    }),
  };
}

/** `drawn` as its readers use it, its trial records composed. */
export function composedDrawn<Drawn extends { kind: string }>(drawn: Drawn): Composed<Drawn> {
  return (drawn.kind === 'trials' ? composeTrialRecords(drawn as unknown as TrialRecords) : drawn) as Composed<Drawn>;
}

/** A replay reply as its readers use it, its trial records composed. */
export type TrialReplay = Omit<StudioTrialReplayResponse, 'drawn'> & { readonly drawn: Composed<StudioTrialReplayResponse['drawn']> };

export async function fetchSavedEvaluationReplay(project: string, input: StudioSavedEvaluationReplayRequest, signal: AbortSignal): Promise<TrialReplay> {
  const reply = await readContract(`/api/projects/${encodeURIComponent(project)}/evaluate-replay`, 'StudioTrialReplayResponse', signal, { contract: 'StudioSavedEvaluationReplayRequest', body: input });
  return { ...reply, drawn: composedDrawn(reply.drawn) };
}

export function fetchSavedEvaluationObjective(project: string, input: StudioSavedEvaluationRead, signal: AbortSignal) {
  return readContract(`/api/projects/${encodeURIComponent(project)}/evaluate-objective`, 'StudioEvaluationObjectiveSeries', signal,
    { contract: 'StudioSavedEvaluationRead', body: input });
}

export function fetchTrainMetricHistory(project: string, jobId: string, intervals: number, signal: AbortSignal) {
  const query = new URLSearchParams({ project, intervals: String(intervals) });
  return readContract(`/api/jobs/${encodeURIComponent(jobId)}/training-metrics?${query}`, 'StudioTrainMetricHistory', signal);
}

/**
 * Part of a job's log: its last lines, or with `start` at most `limit` bytes after it, waiting up to `wait` seconds for
 * them to be written.
 */
export function fetchStudioJobLog(
  jobId: string, { start, limit, wait }: { start?: number; limit?: number; wait?: number }, signal: AbortSignal,
) {
  const query = new URLSearchParams();
  if (start !== undefined) query.set('start', String(start));
  if (limit !== undefined) query.set('limit', String(limit));
  if (wait !== undefined) query.set('wait', String(wait));
  return readContract(`/api/jobs/${encodeURIComponent(jobId)}/log?${query}`, 'StudioJobLog', signal);
}

/** A Train attempt's latest frame, or that of the nearest attempt it continues; none before the first. */
export function fetchStudioJobFrame(jobId: string, signal: AbortSignal) {
  return readContract(`/api/jobs/${encodeURIComponent(jobId)}/frame`, 'StudioRunFrame', signal);
}

/** The Activity of this Mac, and with `machines` that of the machines, read only while a window shows them. */
export function fetchStudioJobs(signal: AbortSignal, machines = false) {
  return readContract(machines ? '/api/jobs?machines=true' : '/api/jobs', 'StudioJobSnapshot', signal);
}

/** The ended runs not yet seen that are older than `after`, as Activity shows them when it is scrolled to them. */
export function fetchMoreStudioJobs(after: StudioActivityAfter, signal: AbortSignal, machines = false) {
  const query = new URLSearchParams({ ended_at_ms: String(after.ended_at_ms), position: String(after.position) });
  if (machines) query.set('machines', 'true');
  return readContract(`/api/jobs/more?${query}`, 'StudioActivityRuns', signal);
}

/** The run `jobId` and the attempts it continues, oldest first. */
export async function fetchStudioJobAttempts(jobId: string, signal: AbortSignal) {
  const path = `/api/jobs/${encodeURIComponent(jobId)}/attempts`;
  try {
    const result = await requestJson(path, { cache: 'no-store', signal });
    if (!Array.isArray(result)) throw new Error('Attempts must be a list');
    return result.map((item) => parseContract('StudioActivityJob', item));
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** Dismiss All Runs: every ended run not yet seen, of every project. */
export function dismissAllStudioJobs() {
  return writeContract('/api/jobs/dismiss-all', 'StudioRunsDismissed');
}

export async function warmStudioWorkers() {
  await requestDone('/api/jobs/warm', { method: 'POST', writes: true });
}

export async function closeStudioMachine(id: string) {
  await requestDone(`/api/sessions/${encodeURIComponent(id)}/close`, { method: 'POST', writes: true });
}

/** Changes how machine spending is approved; the backend asks the owner for Touch ID first. */
export async function changeStudioMachineSpending(change: StudioSpendingEveryRun | StudioSpendingBudget) {
  const path = '/api/machine-spending';
  const body = change.mode === 'budget'
    ? sentBody('StudioSpendingBudget', change, path, 'PUT')
    : sentBody('StudioSpendingEveryRun', change, path, 'PUT');
  await requestDone(path, { method: 'PUT', writes: true, body });
}

/** Asks RunPod to email a sign-in code; the service holds the attempt until its code is checked. */
export async function sendRunPodEmailCode(email: string) {
  const path = '/api/runpod-account/email-code';
  try {
    const reply = await requestJson(path, { method: 'POST', writes: true, body: sentBody('RunPodEmailCode', { email }, path) });
    return typeof reply === 'object' && reply !== null && 'attempt' in reply
      ? parseContract('RunPodEmailCodeSent', reply)
      : parseContract('RunPodAccountProblem', reply);
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** Reads the RunPod account a method reaches; the service holds its key unkept as a candidate. */
export async function checkRunPodAccount(method: RunPodKeyMethod | RunPodEmailCodeMethod) {
  const path = '/api/runpod-account/check';
  try {
    // The key or code is not echoed into an error: the body is checked by the service, not by `sentBody`.
    const reply = await requestJson(path, { method: 'POST', writes: true, body: JSON.stringify(method) });
    return typeof reply === 'object' && reply !== null && 'candidate' in reply
      ? parseContract('RunPodAccountCandidate', reply)
      : parseContract('RunPodAccountProblem', reply);
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

export function connectRunPodAccount(candidate: string) {
  return writeContract('/api/runpod-account/connect', 'RunPodAccountOutcome', {
    contract: 'RunPodAccountConnect', body: { candidate },
  });
}

export function disconnectRunPodAccount() {
  return writeContract('/api/runpod-account/disconnect', 'RunPodAccountOutcome');
}

/** The GPU types RunPod offers for a machine on the release's CUDA version, read from RunPod now. */
/** The GPU types RunPod offers for a machine, or `no_account` when no account is connected to read them from. */
export async function fetchRunPodMachineOffers(signal: AbortSignal) {
  const path = '/api/runpod-machines/offers';
  try {
    const reply = await requestJson(path, { cache: 'no-store', signal });
    return typeof reply === 'object' && reply !== null && 'state' in reply
      ? parseContract('RunPodNoAccount', reply)
      : parseContract('RunPodMachineOffers', reply);
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

export function addRunPodMachine(machine: RunPodMachine) {
  return writeContract('/api/runpod-machines', 'RunPodMachineAdded', { contract: 'RunPodMachine', body: machine });
}

/** One run's events, with the backend's cursor taken before they were read. */
export function fetchStudioRunEvents(jobId: string, signal: AbortSignal) {
  return readContract(`/api/jobs/${encodeURIComponent(jobId)}/events`, 'StudioRunEvents', signal);
}

export async function stopStudioJobs(jobIds: string[], mode: 'checkpoint' | 'force') {
  const path = '/api/jobs/stop';
  try {
    const body = sentBody('StudioJobStopRequest', { job_ids: jobIds, mode }, path);
    const result = await requestJson(path, { method: 'POST', writes: true, body });
    if (!Array.isArray(result)) throw new Error('Stop results must be a list');
    return result.map((item) => parseContract('StudioJobStopItem', item));
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** Resume a stopped Train attempt of `project`'s saved row `run`, to update `until` when given, else to its end. */
export function resumeStudioJob(project: string, jobId: string, run: StudioSavedTrainKey, token: string, until?: number) {
  return writeContract(`/api/projects/${encodeURIComponent(project)}/jobs/${encodeURIComponent(jobId)}/resume`, 'StudioActivityJob', {
    contract: 'StudioJobResumeRequest', body: { run, token, ...until !== undefined && { until } },
  });
}

/** Dismiss on `project`'s saved row `run` whose machine opening failed: its row of that opening ends. */
export async function dismissFailedOpening(project: string, run: StudioSavedTrainKey) {
  const path = `/api/projects/${encodeURIComponent(project)}/runs/dismiss`;
  await requestDone(path, {
    method: 'POST', writes: true, body: JSON.stringify(run),
  }).catch((error: unknown) => { throw asApiRequestError(error, path); });
}

export function acknowledgeStudioJob(jobId: string) {
  return writeContract(`/api/jobs/${encodeURIComponent(jobId)}/seen`, 'StudioActivityJob');
}

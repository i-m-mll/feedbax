// @vitest-environment jsdom

import { act, renderHook, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import type { ReactNode } from 'react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { refusalTexts } from '@/generated/studioContracts';
import type {
  StudioLastSeen, StudioPlanCheckFailed, StudioPlanStructure, StudioProjectSnapshot, StudioProjectWindowMapRow, StudioSavedTrainRuns,
} from '@/generated/studioContracts';
import { lastSeenQuery, recordAfterMs } from './lastSeen';
import { ProjectEditController, type ProjectEditTransport } from './projectEditController';
import { drawnPlanView, type DrawnPlan } from './projectWindowPlan';
import { joinedReply } from './planParts';
import { ProjectState } from '@/project/projectState';
import { withParts } from '@/test/planReplies';
import { useSavedPlan } from './useSavedPlan';
import { addressId } from './planSteps';

const fetchSavedTrainRuns = vi.hoisted(() => vi.fn());
const fetchPlanStructure = vi.hoisted(() => vi.fn());
vi.mock('@/api/jobs', () => ({
  fetchPlanStructure: (...asked: unknown[]) => fetchPlanStructure(...asked).then(withParts),
  fetchSavedTrainRuns: (...asked: unknown[]) => fetchSavedTrainRuns(...asked).then(withParts),
}));

const hex = (number: number) => number.toString(16).padStart(64, '0');
const snapshot: StudioProjectSnapshot = {
  variant_names: {},
  report_values: {},
  project_id: 'reach', revision: hex(1), presentation_revision: hex(2), presentation: null,
  declaration: { revision: hex(3), authored_revision: hex(3) }, file_revisions: [], project: {},
};

let client: QueryClient;
beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
});

function wrapper({ children }: { children: ReactNode }) {
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}

type Status = StudioProjectWindowMapRow['status'];
const runKey = (row: string) => ({ variant: 'base', step: 'train', row });
const names = { base: { documents: {}, steps: { train: 'Train' } } };
const project: StudioProjectSnapshot['project'] = { steps: { train: { kind: 'train', label: 'Train', base: { inline: {} } } } };

/** A revision whose one step has `requests`: the request each of its runs makes. */
function structureOf(revision: string, requests: Readonly<Record<string, string>>): StudioPlanStructure {
  const rows = Object.keys(requests).map((row) => ({ key: runKey(row), name: row, label: null, coordinates: {} }));
  return { revision, rows: [], window_map: {
    variants: [{ id: 'base', label: 'Base' }], rows, edges: [], problems: [],
    steps: [{ variant: 'base', step_id: 'train', label: 'Train', kind: 'train', inputs: [], document_ids: {} }],
    requests: Object.entries(requests).map(([row, request_id]) => ({ key: runKey(row), request_id })),
  } };
}

function fullOf({ revision, window_map: map }: StudioPlanStructure, statuses: Readonly<Record<string, Status>>): StudioSavedTrainRuns {
  return { revision, host_answered: true, rows: [], window_map: {
    ...map, steps: map.steps.map((step) => ({ ...step, status_counts: {} })), analysis_elements: [], evaluations: [],
    rows: map.rows.map((row) => ({ ...row, status: statuses[row.key.row], on_run: 'submit' })),
  } as StudioSavedTrainRuns['window_map'] };
}

const recordKey = 'feedbax.studio.last-seen.reach';
const seenAt = '2026-11-30T09:00:00Z';
function keep(structure: StudioPlanStructure, statuses: Readonly<Record<string, StudioLastSeen['runs'][number]['status']>>) {
  const record: StudioLastSeen = {
    seen_at: seenAt, structure, runs: Object.entries(statuses).map(([row, status]) => ({ key: runKey(row), status })),
  };
  localStorage.setItem(recordKey, JSON.stringify(record));
}

function held<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: Error) => void;
  const promise = new Promise<T>((...settle) => { [resolve, reject] = settle; });
  return { promise, resolve, reject };
}

/** A window reopened on the project with its record read, and both replies of its plan held until the test sends them. */
async function reopen() {
  const structure = held<StudioPlanStructure>();
  const full = held<StudioSavedTrainRuns>();
  fetchPlanStructure.mockReturnValue(structure.promise);
  fetchSavedTrainRuns.mockReturnValue(full.promise);
  const editor = new ProjectEditController({
    configuration: { project: 'reach', store: 'results' }, snapshot: { ...snapshot, project, variant_names: names },
  }, {} as ProjectEditTransport);
  const { result } = renderHook(() => useSavedPlan(editor), { wrapper });
  await waitFor(() => expect(client.getQueryState(lastSeenQuery('reach').queryKey)?.status).not.toBe('pending'));
  await act(async () => {});
  return {
    editor, plans: result, structure, full,
    /** Each run the window draws, with its checked status or the one it was last seen with. */
    runs: () => Object.fromEntries((result.current.drawn.plan
      ? drawnPlanView(result.current.drawn, null).steps[0].runs : [])
      .map(({ label, state, seen }) => [label, state ? { state } : { seen: seen?.status }])),
  };
}

beforeEach(() => localStorage.clear());

/** Each pending step of `drawn` with how it is marked. */
const marks = (drawn: DrawnPlan) => [...drawn.pending].map(([id, { mark }]) => [id, mark]);
afterEach(() => vi.useRealTimers());

// Catches: a project that reopens with no runs, and a command that acts on a status nobody checked.
it('draws the runs last seen until the plan is read, and gives nothing else their statuses', async () => {
  keep(structureOf(hex(1), { a: 'request-a', b: 'request-b' }), { a: 'succeeded' });
  const { plans, runs } = await reopen();
  await waitFor(() => expect(runs()).toEqual({ a: { seen: 'succeeded' }, b: { seen: undefined } }));
  expect(plans.current.drawn.plan?.window_map?.rows[0]).toMatchObject({ seen: { status: 'succeeded', at: Date.parse(seenAt) } });
  expect(plans.current.drawn.plan?.window_map?.rows.some((row) => 'status' in row)).toBe(false);
  expect(plans.current).toMatchObject({ shown: undefined, current: false, complete: false, opened: false, waiting: true });
});

// Catches: the mark of an old computation on a run that is now another, and runs that no longer exist.
it('keeps a last-seen mark only on a run that makes the same requests once the structure is read', async () => {
  keep(structureOf(hex(1), { a: 'request-a', b: 'request-b', c: 'request-c' }), { a: 'succeeded', b: 'failed', c: 'stopped' });
  const { structure, runs } = await reopen();
  await waitFor(() => expect(Object.keys(runs())).toEqual(['a', 'b', 'c']));
  act(() => structure.resolve(structureOf(hex(1), { a: 'request-a', b: 'another' })));
  await waitFor(() => expect(runs()).toEqual({ a: { seen: 'succeeded' }, b: { seen: undefined } }));
});

// Catches: the runs of another revision's steps drawn as this one's, and unchanged runs left without their marks.
it('draws no run of another revision, and marks the unchanged ones once the structure is read', async () => {
  keep(structureOf(hex(9), { a: 'request-a', b: 'request-b' }), { a: 'succeeded', b: 'failed' });
  const { plans, structure, runs } = await reopen();
  expect(plans.current.drawn.plan).toBeUndefined();
  act(() => structure.resolve(structureOf(hex(1), { a: 'request-a', b: 'another' })));
  await waitFor(() => expect(runs()).toEqual({ a: { seen: 'succeeded' }, b: { seen: undefined } }));
});

// Catches: a window that cannot open because a newer version expands the project into other variants or steps.
it('draws no recorded structure with a step the project does not name', async () => {
  const structure = structureOf(hex(1), { a: 'request-a' });
  structure.window_map.steps.push({ ...structure.window_map.steps[0], step_id: 'gone' });
  keep(structure, { a: 'succeeded' });
  const { plans, structure: read, runs } = await reopen();
  expect(plans.current.drawn.plan).toBeUndefined();
  act(() => read.resolve(structureOf(hex(1), { a: 'request-a' })));
  await waitFor(() => expect(runs()).toEqual({ a: { seen: 'succeeded' } }));
});

// Catches: Done still shown for a run that is out of date, and a run that ended overnight reopening as running.
it('replaces a last-seen status with the checked one, and records it but no run in progress', async () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'], shouldAdvanceTime: true });
  const planned = structureOf(hex(1), { a: 'request-a', b: 'request-b' });
  keep(planned, { a: 'succeeded', b: 'succeeded' });
  const { structure, full, runs } = await reopen();
  await waitFor(() => expect(runs()).toMatchObject({ a: { seen: 'succeeded' } }));
  act(() => {
    structure.resolve(planned);
    full.resolve(fullOf(planned, { a: 'stale', b: 'running' }));
  });
  await waitFor(() => expect(runs()).toEqual({ a: { state: 'stale' }, b: { state: 'running' } }));
  await act(() => vi.advanceTimersByTimeAsync(recordAfterMs));
  const { runs: recorded, seen_at } = JSON.parse(localStorage.getItem(recordKey)!) as StudioLastSeen;
  expect(recorded).toEqual([{ key: runKey('a'), status: 'stale' }]);
  expect(Date.parse(seen_at)).toBeGreaterThan(Date.parse(seenAt));
});

/** What a window records once it has shown `full` for long enough. */
async function recordedFrom(planned: StudioPlanStructure, reply: StudioSavedTrainRuns) {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'], shouldAdvanceTime: true });
  const { plans, structure, full } = await reopen();
  act(() => {
    structure.resolve(planned);
    full.resolve(reply);
  });
  await waitFor(() => expect(plans.current.complete).toBe(true));
  await act(() => vi.advanceTimersByTimeAsync(recordAfterMs));
  return (JSON.parse(localStorage.getItem(recordKey)!) as StudioLastSeen).runs;
}

// Catches: a failed run that comes back as Not run, because the Host that knows its attempts did not answer.
it('records no status while the Host does not answer', async () => {
  const planned = structureOf(hex(1), { a: 'request-a' });
  expect(await recordedFrom(planned, { ...fullOf(planned, { a: 'not_run' }), host_answered: false })).toEqual([]);
});

// Catches: marks that still look as if they are being checked after the check failed.
it('draws no last-seen mark once the results cannot be read', async () => {
  const planned = structureOf(hex(1), { a: 'request-a' });
  keep(planned, { a: 'succeeded' });
  const { plans, structure, full, runs } = await reopen();
  act(() => structure.resolve(planned));
  await waitFor(() => expect(plans.current.current).toBe(true));
  expect(runs()).toEqual({ a: { seen: 'succeeded' } });
  act(() => full.reject(new Error('unread')));
  await waitFor(() => expect(plans.current.resultsError).not.toBeNull());
  expect(runs()).toEqual({ a: { seen: undefined } });
});

// Catches: a window that cannot open after an update, because another version wrote its record.
it.each(['{', '{"seen_at":1,"structure":{},"runs":[]}'])('opens as with no record when its record is %s', async (stored) => {
  localStorage.setItem(recordKey, stored);
  const { plans, structure, runs } = await reopen();
  expect(plans.current.drawn.plan).toBeUndefined();
  act(() => structure.resolve(structureOf(hex(1), { a: 'request-a' })));
  await waitFor(() => expect(runs()).toEqual({ a: { seen: undefined } }));
});

/** The share of a revision's structure that step `step` makes: its one run, which makes `request`. */
function shareOf(revision: string, step: string, request: string): StudioPlanStructure {
  const key = { variant: 'base', step, row: 'r' };
  return { revision, rows: [], window_map: {
    variants: [], edges: [], problems: [],
    steps: [{ variant: 'base', step_id: step, label: step, kind: 'train', inputs: [], document_ids: {} }],
    rows: [{ key, name: `${step}-r`, label: null, coordinates: {} }],
    requests: [{ key, request_id: request }],
  } };
}

const twoSteps: StudioProjectSnapshot['project'] = { steps: {
  first: { kind: 'train', label: 'First', base: { inline: {} } },
  second: { kind: 'train', label: 'Second', base: { inline: {} } },
} };
const twoNames = { base: { documents: {}, steps: { first: 'First', second: 'Second' } } };

/** A reply that holds `first` and names `second` pending. */
function partial(revision: string): StudioPlanStructure {
  const { window_map: map } = shareOf(revision, 'first', 'request-first');
  return { revision, rows: [], window_map: { ...map, variants: [{ id: 'base', label: 'Base' }] }, pending: [{ variant: 'base', step_id: 'second' }] };
}

async function openTwoSteps() {
  const structure = held<StudioPlanStructure>();
  fetchPlanStructure.mockReturnValue(structure.promise);
  fetchSavedTrainRuns.mockReturnValue(new Promise(() => {}));
  const opened: StudioProjectSnapshot = { ...snapshot, project: twoSteps, variant_names: twoNames };
  let saved = { configuration: { project: 'reach', store: 'results' }, snapshot: opened };
  const editor = new ProjectEditController(saved, { read: async () => saved } as unknown as ProjectEditTransport);
  const { result } = renderHook(() => useSavedPlan(editor), { wrapper });
  await waitFor(() => expect(client.getQueryState(lastSeenQuery('reach').queryKey)?.status).not.toBe('pending'));
  return {
    editor, plans: result, structure,
    compile: (request: string, revision = hex(1)) => act(() => editor.planStep({
      project_id: 'reach', step: { variant: 'base', step_id: 'second' }, structure: withParts(shareOf(revision, 'second', request)),
    })),
    /** Saves the project as an edit elsewhere would, at `revision`, with `changes` to it. */
    edit: (revision = hex(5), changes: Partial<StudioProjectSnapshot> = {}) => act(() => {
      saved = { configuration: { project: 'reach', store: 'results' }, snapshot: { ...opened, ...changes, revision } };
      editor.observe({ project_id: 'reach', revision, presentation_revision: hex(2) });
    }),
    /** Each step the window draws, with the request of each of its runs. */
    steps: () => Object.fromEntries(drawnPlanView(result.current.drawn, null).steps.map(({ id, runs }) =>
      [id, runs.map(({ id: run }) => result.current.drawn.plan?.window_map?.requests
        ?.find(({ key }) => JSON.stringify([key.variant, key.step, key.row]) === run)?.request_id)])),
  };
}

// Catches: a step drawn only when every step has compiled, or a compiled step left drawn from the record.
it('draws a pending step from the record until its event arrives, then from the event', async () => {
  keep({ ...shareOf(hex(1), 'second', 'request-seen'), window_map: {
    ...shareOf(hex(1), 'second', 'request-seen').window_map, variants: [{ id: 'base', label: 'Base' }],
  } }, {});
  const { plans, structure, compile, steps } = await openTwoSteps();
  act(() => structure.resolve(partial(hex(1))));
  await waitFor(() => expect(plans.current.current).toBe(true));
  expect(steps()).toEqual({ first: ['request-first'], second: ['request-seen'] });
  expect(marks(plans.current.drawn)).toEqual([[JSON.stringify(['base', 'second']), 'first']]);
  expect(plans.current.whole).toBe(false);
  compile('request-second');
  await waitFor(() => expect(plans.current.whole).toBe(true));
  expect(steps()).toEqual({ first: ['request-first'], second: ['request-second'] });
  expect(plans.current.drawn.pending.size).toBe(0);
});

// Catches: a step that compiles while its reply, or a reply read again, is on the way staying pending.
it('merges a step compiled before its reply arrived', async () => {
  const { plans, structure, compile, steps } = await openTwoSteps();
  compile('request-early');
  act(() => structure.resolve(partial(hex(1))));
  await waitFor(() => expect(plans.current.whole).toBe(true));
  expect(steps()).toEqual({ first: ['request-first'], second: ['request-early'] });

  fetchPlanStructure.mockResolvedValue(partial(hex(1)));
  await act(() => client.refetchQueries({ queryKey: ['saved-plan-structure'] }));
  expect(plans.current.whole).toBe(true);
});

// Catches: a gesture on a pending step acting before it has runs, or one on a compiled step waiting for the others.
it('says a step has compiled once it has in the shown revision, and not before', async () => {
  const { plans, structure, compile } = await openTwoSteps();
  expect(plans.current.stepCompiled('first')).toBe(false);
  act(() => structure.resolve(partial(hex(1))));
  await waitFor(() => expect(plans.current.current).toBe(true));
  expect([plans.current.stepCompiled('first'), plans.current.stepCompiled('second')]).toEqual([true, false]);
  compile('request-second');
  await waitFor(() => expect(plans.current.stepCompiled('second')).toBe(true));
});

// Catches: every card of an edited project falling back to its files until its step compiles again.
it('after an edit, draws a pending step with the runs the earlier revision gave it until it compiles', async () => {
  const { plans, structure, compile, edit, steps } = await openTwoSteps();
  act(() => structure.resolve(partial(hex(1))));
  compile('request-before');
  await waitFor(() => expect(plans.current.whole).toBe(true));

  fetchPlanStructure.mockResolvedValue(partial(hex(5)));
  edit();
  await waitFor(() => expect(plans.current.drawn.plan?.revision).toBe(hex(5)));
  expect(steps()).toEqual({ first: ['request-first'], second: ['request-before'] });
  expect(marks(plans.current.drawn)).toEqual([[JSON.stringify(['base', 'second']), 'earlier']]);
  compile('request-after', hex(5));
  await waitFor(() => expect(plans.current.whole).toBe(true));
  expect(steps()).toEqual({ first: ['request-first'], second: ['request-after'] });
});

// Catches: a step an edit left as it was, which the backend states again under the part the window holds, waiting in
// the new revision for a compile that never comes, so that every gesture on it is held.
it('takes a step an edit left as it was, stated under the part the window holds, as compiled in the new revision', async () => {
  const { plans, structure, compile, edit } = await openTwoSteps();
  act(() => structure.resolve(partial(hex(1))));
  compile('request-second');
  await waitFor(() => expect(plans.current.whole).toBe(true));
  const { part } = plans.current.state.plan('compiled')!.held.parts.get(addressId({ variant: 'base', step_id: 'first' }))!;
  fetchPlanStructure.mockResolvedValue({ ...partial(hex(5)), parts: [{ variant: 'base', step_id: 'first', part, since: part }] });
  edit();
  await waitFor(() => expect(plans.current.drawn.plan?.revision).toBe(hex(5)));
  expect([plans.current.stepCompiled('first'), plans.current.stepCompiled('second')]).toEqual([true, false]);
  compile('request-after', hex(5));
  await waitFor(() => expect(plans.current.whole).toBe(true));
});

/**
 * Revision `revision` with `first` compiled, its run named `run`, and `second` reading it: compiled, with a Problem
 * that it waits on that run, when `second` is true, else pending.
 */
function reading(revision: string, run: string, second: boolean): StudioPlanStructure {
  const key = (step: string) => ({ variant: 'base', step, row: run });
  const step = (step_id: string, inputs: StudioPlanStructure['window_map']['steps'][number]['inputs']) =>
    ({ variant: 'base', step_id, label: step_id, kind: 'train' as const, inputs, document_ids: {} });
  return { revision, rows: [], window_map: {
    variants: [{ id: 'base', label: 'Base' }], edges: [],
    steps: [step('first', []), ...second ? [step('second', [{ id: 'subject', source_step_id: 'first', subset: null }])] : []],
    rows: [{ key: key('first'), name: run, label: null, coordinates: {} },
      ...second ? [{ key: { variant: 'base', step: 'second', row: 'r' }, name: 'second-r', label: null, coordinates: {} }] : []],
    problems: second ? [{
      code: 'blocked_input', detail: '', at: { variant: 'base', step: 'second' }, blocked_by: key('first'),
    }] : [],
  }, ...!second && { pending: [{ variant: 'base', step_id: 'second' }] } };
}

/** The step `id` of the window's view. */
const viewStep = (drawn: DrawnPlan, id: string) => drawnPlanView(drawn, null).steps.find((step) => step.id === id);

// Catches: a window that fails to draw when a pending step's earlier Problem names a run the new revision renamed.
it('draws a pending step with the runs of the revision it was compiled in, and no run the shown revision lacks', async () => {
  const { plans, structure, edit } = await openTwoSteps();
  act(() => structure.resolve(reading(hex(1), 'before', true)));
  await waitFor(() => expect(plans.current.whole).toBe(true));

  fetchPlanStructure.mockResolvedValue(reading(hex(5), 'after', false));
  edit();
  await waitFor(() => expect(plans.current.drawn.plan?.revision).toBe(hex(5)));
  const drawn = plans.current.drawn;
  expect(viewStep(drawn, 'first')?.runs.map(({ label }) => label)).toEqual(['after']);
  expect(marks(drawn)).toEqual([[JSON.stringify(['base', 'second']), 'earlier']]);
  const [run] = viewStep(drawn, 'second')!.runs;
  expect([run.label, run.blockedBy]).toEqual(['second-r', undefined]);
});

// Catches: a window that fails to draw when a pending step reads a step the new revision removed.
it('draws a pending step that reads a removed step without that input', async () => {
  const { plans, structure, edit } = await openTwoSteps();
  act(() => structure.resolve(reading(hex(1), 'before', true)));
  await waitFor(() => expect(plans.current.whole).toBe(true));

  const removed = reading(hex(5), 'after', false);
  fetchPlanStructure.mockResolvedValue({ ...removed, window_map: { ...removed.window_map, steps: [], rows: [] } });
  edit(hex(5), {
    project: { steps: { second: twoSteps.steps!.second } },
    variant_names: { base: { documents: {}, steps: { second: 'Second' } } },
  });
  await waitFor(() => expect(plans.current.drawn.plan?.revision).toBe(hex(5)));
  const second = viewStep(plans.current.drawn, 'second');
  expect(second?.inputs).toEqual([]);
  expect(second?.runs.map(({ label }) => label)).toEqual(['second-r']);
});

// Catches: a step pending through two edits drawn from its files once the drawing before no longer holds it.
it('keeps drawing a step pending through two edits from the revision it was compiled in', async () => {
  const { plans, structure, edit } = await openTwoSteps();
  act(() => structure.resolve(reading(hex(1), 'before', true)));
  await waitFor(() => expect(plans.current.whole).toBe(true));

  fetchPlanStructure.mockResolvedValue(reading(hex(5), 'after', false));
  edit();
  await waitFor(() => expect(plans.current.drawn.plan?.revision).toBe(hex(5)));
  fetchPlanStructure.mockResolvedValue(reading(hex(6), 'later', false));
  edit(hex(6));
  await waitFor(() => expect(plans.current.drawn.plan?.revision).toBe(hex(6)));
  const drawn = plans.current.drawn;
  expect(viewStep(drawn, 'first')?.runs.map(({ label }) => label)).toEqual(['later']);
  expect(marks(drawn)).toEqual([[JSON.stringify(['base', 'second']), 'earlier']]);
  const [run] = viewStep(drawn, 'second')!.runs;
  expect([run.label, run.blockedBy]).toEqual(['second-r', undefined]);
});

// Catches: a step left pending for good because its event was sent before the event connection opened, while the
// reply that lists it was on its way.
it('reads a reply again when the event connection opened while it was on its way and it lists pending steps', async () => {
  const { editor, plans, structure, steps } = await openTwoSteps();
  act(() => { void editor.readAgain().catch(() => {}); });
  const reads = fetchPlanStructure.mock.calls.length;
  fetchPlanStructure.mockResolvedValue(bothSteps(hex(1)));
  act(() => structure.resolve(partial(hex(1))));
  await waitFor(() => expect(plans.current.whole).toBe(true));
  expect(steps()).toEqual({ first: ['request-first'], second: ['request-second'] });
  expect(fetchPlanStructure.mock.calls.length - reads).toBe(1);
});

/** Both steps of `twoSteps` compiled, each with its one run. */
function bothSteps(revision: string): StudioPlanStructure {
  const [first, second] = ['first', 'second'].map((step) => shareOf(revision, step, `request-${step}`).window_map);
  return { revision, rows: [], window_map: {
    variants: [{ id: 'base', label: 'Base' }], edges: [], problems: [],
    steps: [...first.steps, ...second.steps], rows: [...first.rows, ...second.rows],
    requests: [...first.requests ?? [], ...second.requests ?? []],
  } };
}

/** `step`'s checked share of revision `revision`, whose one run has `status`. */
function checkedOf(revision: string, step: string, status: Status): StudioSavedTrainRuns {
  const share = fullOf(shareOf(revision, step, `request-${step}`), { r: status });
  return { ...share, window_map: { ...share.window_map!, variants: [] } };
}

/** A reply of revision 1 holding each step of `checked` from its check, and naming the others pending. */
function checkedReply(checked: Readonly<Record<string, [number, Status]>>): StudioSavedTrainRuns {
  const steps = Object.entries(checked);
  const shares = steps.map(([step, [, status]]) => checkedOf(hex(1), step, status));
  return {
    revision: hex(1), host_answered: true, rows: [],
    window_map: { ...fullOf(bothSteps(hex(1)), {}).window_map!, ...Object.fromEntries(
      (['steps', 'rows', 'edges', 'problems', 'requests', 'evaluations', 'analysis_elements'] as const)
        .map((name) => [name, shares.flatMap((share): unknown[] => share.window_map![name] ?? [])]),
    ) as Partial<NonNullable<StudioSavedTrainRuns['window_map']>> },
    pending: ['first', 'second'].filter((step) => !checked[step]).map((step_id) => ({ variant: 'base', step_id })),
    step_checks: steps.map(([step_id, [check]]) => ({ variant: 'base', step_id, check })),
    order: ['first', 'second'].map((step_id) => ({ variant: 'base', step_id })),
  };
}

/** The reply `first` with each of `events` merged, as the window's store merges them. */
function mergedChecks(first: StudioSavedTrainRuns, ...events: readonly { step: string; check: number; runs: StudioSavedTrainRuns }[]) {
  const state = new ProjectState(() => hex(1));
  state.readReply('checked', withParts(first), new Map());
  for (const { step, check, runs } of events) {
    state.stepChecked({ project_id: 'reach', revision: hex(1), step: { variant: 'base', step_id: step }, check, runs: withParts(runs) });
  }
  return joinedReply(state.plan('checked')!.held).window_map!;
}

// Catches: a plan whose lists follow the order its steps' checks arrived in rather than the pipeline's.
it('holds each step of a checked reply in pipeline order whichever step is checked first', () => {
  const event = (step: string, check: number) => ({ step, check, runs: checkedOf(hex(1), step, 'succeeded') });
  const merged = (...events: ReturnType<typeof event>[]) =>
    mergedChecks(checkedReply({ second: [1, 'succeeded'] }), ...events).requests!.map(({ request_id }) => request_id);
  expect(merged(event('first', 2))).toEqual(['request-first', 'request-second']);
  expect(merged(event('first', 2), event('second', 3))).toEqual(['request-first', 'request-second']);
});

// Catches: a step checked again with the same runs still listed at its older check, so a wait for the newer one never ends.
it('lists a step at its latest check when that check finds the same runs', () => {
  const state = new ProjectState(() => hex(1));
  const reply = withParts(checkedReply({ first: [1, 'succeeded'], second: [1, 'succeeded'] }));
  state.readReply('checked', reply, new Map());
  expect(state.plan('checked')!.held.reply.step_checks!.map(({ check }) => check)).toEqual([1, 1]);
  const runs = withParts(checkedOf(hex(1), 'first', 'succeeded'));
  state.stepChecked({ project_id: 'reach', revision: hex(1), step: { variant: 'base', step_id: 'first' }, check: 2,
    runs: { ...runs, parts: reply.parts!.filter(({ step_id }) => step_id === 'first') } });
  expect(state.plan('checked')!.held.reply.step_checks!.map(({ check }) => check)).toEqual([2, 1]);
});

it('states an unavailable package once, though the share of each step that needs it carries its Problem', () => {
  const unavailable = { code: 'package_unavailable' as const, detail: 'Not installed.', package: 'absent' };
  const needing = (step: string) => ({ code: 'missing_package' as const, detail: '', package: 'absent', at: { variant: 'base', step } });
  const event = (step: string) => {
    const runs = checkedOf(hex(1), step, 'succeeded');
    return { step, check: 2, runs: { ...runs, window_map: { ...runs.window_map!, problems: [unavailable, needing(step)] } } };
  };
  expect(mergedChecks(checkedReply({}), event('first'), event('second')).problems)
    .toEqual([unavailable, needing('first'), needing('second')]);
});

async function openChecked() {
  const reply = held<StudioSavedTrainRuns>();
  fetchPlanStructure.mockResolvedValue(bothSteps(hex(1)));
  fetchSavedTrainRuns.mockReturnValue(reply.promise);
  const opened = {
    configuration: { project: 'reach', store: 'results' }, snapshot: { ...snapshot, project: twoSteps, variant_names: twoNames },
    cursor: { instance: 'service', position: 0 },
  };
  const editor = new ProjectEditController(opened, { read: async () => opened } as unknown as ProjectEditTransport);
  const { result } = renderHook(() => useSavedPlan(editor), { wrapper });
  await waitFor(() => expect(result.current.current).toBe(true));
  return {
    editor, plans: result, reply,
    check: (step: string, check: number, status: Status) => act(() => editor.planStepChecked({
      project_id: 'reach', revision: hex(1), step: { variant: 'base', step_id: step }, check, runs: withParts(checkedOf(hex(1), step, status)),
    })),
    fail: (step: string, check: number, failure: CheckFailure) => act(() => editor.planCheckFailed({
      project_id: 'reach', revision: hex(1), steps: [{ variant: 'base', step_id: step }], check, ...failure,
    })),
    /** The steps with a Problem of a failed check. */
    unchecked: () => result.current.shown?.window_map?.problems.filter(({ code }) => code === 'check_failed').map(({ at }) => at?.step),
    /** Each step's run as drawn: its checked status, or the status it was last seen with. */
    statuses: () => Object.fromEntries(drawnPlanView(result.current.drawn, null).steps
      .map(({ id, runs: [run] }) => [id, run.state ? { state: run.state } : { seen: run.seen?.status }])),
  };
}

// Catches: a step's remembered status replaced only when every step is checked, or one that looks checked before it is.
it('replaces a step\'s last-seen status with its checked one when that step is checked', async () => {
  localStorage.setItem(recordKey, JSON.stringify({ seen_at: seenAt, structure: bothSteps(hex(1)), runs: ['first', 'second']
    .map((step) => ({ key: { variant: 'base', step, row: 'r' }, status: 'succeeded' })) } satisfies StudioLastSeen));
  const { plans, reply, check, statuses } = await openChecked();
  act(() => reply.resolve(checkedReply({ first: [1, 'failed'] })));
  await waitFor(() => expect(statuses()).toEqual({ first: { state: 'failed' }, second: { seen: 'succeeded' } }));
  expect(plans.current.complete).toBe(false);
  check('second', 1, 'stale');
  await waitFor(() => expect(statuses()).toEqual({ first: { state: 'failed' }, second: { state: 'stale' } }));
  expect(plans.current.complete).toBe(true);
});

// Catches: a step checked while an earlier reply is on the way lost when that reply arrives with the step pending.
it('keeps a step checked by an event that arrived before a reply that lists it pending', async () => {
  const { plans, reply, check, statuses } = await openChecked();
  check('second', 7, 'succeeded');
  act(() => reply.resolve(checkedReply({ first: [6, 'failed'] })));
  await waitFor(() => expect(plans.current.complete).toBe(true));
  expect(statuses()).toEqual({ first: { state: 'failed' }, second: { state: 'succeeded' } });
});

// Catches: an older check's share, arriving late, replacing a newer one.
it('ignores a step\'s share from a check older than the one it holds', async () => {
  const { plans, reply, check, statuses } = await openChecked();
  act(() => reply.resolve(checkedReply({ first: [9, 'failed'], second: [9, 'succeeded'] })));
  await waitFor(() => expect(plans.current.complete).toBe(true));
  check('second', 8, 'running');
  expect(statuses()).toEqual({ first: { state: 'failed' }, second: { state: 'succeeded' } });
});

// Catches: a restarted backend's checks, numbered from 1 again, ignored because the old process's numbers are higher.
it('after the event connection reconnects, takes the new process\'s shares whatever their numbers', async () => {
  const { editor, plans, reply, check, statuses } = await openChecked();
  act(() => reply.resolve(checkedReply({ first: [9, 'failed'], second: [9, 'succeeded'] })));
  await waitFor(() => expect(plans.current.complete).toBe(true));
  fetchSavedTrainRuns.mockResolvedValue(checkedReply({ first: [1, 'failed'] }));
  act(() => { void editor.readAgain().catch(() => {}); });
  await waitFor(() => expect(plans.current.complete).toBe(false));
  check('second', 1, 'stale');
  await waitFor(() => expect(statuses()).toEqual({ first: { state: 'failed' }, second: { state: 'stale' } }));
});

// Catches: a step whose check failed left looking checked, losing what it showed, or with no Problem to say so; or a
// later check that does not clear it.
it('keeps a step whose check failed drawn as last seen with a Problem, until a later check of it', async () => {
  const { plans, reply, check, fail, statuses, unchecked } = await openChecked();
  act(() => reply.resolve(checkedReply({ first: [1, 'failed'], second: [1, 'succeeded'] })));
  await waitFor(() => expect(plans.current.complete).toBe(true));
  fail('second', 2, { defect: 'a1b2c3d4' });
  await waitFor(() => expect(statuses()).toEqual({ first: { state: 'failed' }, second: { seen: 'succeeded' } }));
  expect(unchecked()).toEqual(['second']);
  expect([plans.current.complete, plans.current.resultsError]).toEqual([false, null]);
  check('second', 3, 'stale');
  await waitFor(() => expect(statuses()).toEqual({ first: { state: 'failed' }, second: { state: 'stale' } }));
  expect([plans.current.complete, unchecked()]).toEqual([true, []]);
});

// Catches: a remembered status overwritten, or stamped as seen again, by a window whose check of its step failed.
it('records nothing for a step whose check failed, so its earlier entry stays as it was', async () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'], shouldAdvanceTime: true });
  const kept = JSON.stringify({ seen_at: seenAt, structure: bothSteps(hex(1)), runs: ['first', 'second']
    .map((step) => ({ key: { variant: 'base', step, row: 'r' }, status: 'succeeded' })) } satisfies StudioLastSeen);
  localStorage.setItem(recordKey, kept);
  const { reply, fail, statuses } = await openChecked();
  act(() => reply.resolve(checkedReply({ first: [1, 'stale'] })));
  fail('second', 1, hostDisconnected);
  await waitFor(() => expect(statuses()).toEqual({ first: { state: 'stale' }, second: { seen: 'succeeded' } }));
  await act(() => vi.advanceTimersByTimeAsync(recordAfterMs));
  expect(localStorage.getItem(recordKey)).toBe(kept);
});

type CheckFailure = Pick<StudioPlanCheckFailed, 'refusals' | 'defect'>;
const hostDisconnected: CheckFailure = { refusals: [{ code: 'host_disconnected' }] };

// Catches: a Host error stated on each step it reached rather than once, or still stated once the Host answers.
it('states a check the Host failed as a failed read of the results, until a later check succeeds', async () => {
  const { plans, reply, check, fail, statuses, unchecked } = await openChecked();
  act(() => reply.resolve(checkedReply({ first: [1, 'failed'], second: [1, 'succeeded'] })));
  await waitFor(() => expect(plans.current.complete).toBe(true));
  fail('first', 2, hostDisconnected);
  fail('second', 2, hostDisconnected);
  await waitFor(() => expect(plans.current.resultsError).not.toBeNull());
  expect(plans.current.resultsError).toMatchObject({ message: refusalTexts.host_disconnected.template, refusals: [{ code: 'host_disconnected' }] });
  expect([statuses(), unchecked()]).toEqual([{ first: { seen: 'failed' }, second: { seen: 'succeeded' } }, []]);
  check('first', 3, 'failed');
  check('second', 3, 'succeeded');
  await waitFor(() => expect(plans.current.resultsError).toBeNull());
  expect(plans.current.complete).toBe(true);
});

// Catches: a refusal that names its step stated as a failure of the whole window's results, rather than on its step.
it('shows a refusal that names a place on that place and not as a failed read of the results', async () => {
  const { plans, reply, fail } = await openChecked();
  act(() => reply.resolve(checkedReply({ first: [1, 'failed'], second: [1, 'succeeded'] })));
  await waitFor(() => expect(plans.current.complete).toBe(true));
  fail('second', 2, { refusals: [{ code: 'host_disconnected', at: { step: 'second', variant: 'base' } }] });
  await waitFor(() => expect(plans.current.shown?.window_map?.problems.map(({ code, at }) => [code, at?.step])).toEqual([['host_disconnected', 'second']]));
  expect(plans.current.resultsError).toBeNull();
});

// Catches: a window that missed a step's part draws the step without the runs that did not change since, or leaves it
// pending for good; or one whose read again starts another check of every step.
it('reads a reply again when an event completes a part it does not hold, and starts no check', async () => {
  const { editor, plans, reply, statuses } = await openChecked();
  act(() => reply.resolve(checkedReply({ first: [1, 'failed'], second: [1, 'running'] })));
  await waitFor(() => expect(plans.current.complete).toBe(true));
  expect(fetchSavedTrainRuns.mock.calls.at(-1)![2]).toMatchObject({ start: true });
  const reads = fetchSavedTrainRuns.mock.calls.length;
  fetchSavedTrainRuns.mockResolvedValue(checkedReply({ first: [1, 'failed'], second: [3, 'succeeded'] }));
  const unchanged = checkedOf(hex(1), 'second', 'succeeded');
  act(() => editor.planStepChecked({
    project_id: 'reach', revision: hex(1), step: { variant: 'base', step_id: 'second' }, check: 3,
    runs: { ...unchanged, window_map: { ...unchanged.window_map!, steps: [], rows: [], requests: [] }, parts: [{ variant: 'base', step_id: 'second', part: 10 ** 9 + 1, since: 10 ** 9 }] },
  }));
  await waitFor(() => expect(statuses()).toEqual({ first: { state: 'failed' }, second: { state: 'succeeded' } }));
  expect(fetchSavedTrainRuns.mock.calls.slice(reads).map(([, , asked]) => asked.start)).toEqual([false]);
});

// Catches: a window that reads a whole plan again at each edit, because it does not say what it holds.
it('after an edit, names the part it holds of each step', async () => {
  const { plans, structure, compile, edit } = await openTwoSteps();
  act(() => structure.resolve(partial(hex(1))));
  compile('request-second');
  await waitFor(() => expect(plans.current.whole).toBe(true));
  const named = (call: readonly unknown[]) => [...call[2] as Iterable<number>];
  expect(named(fetchPlanStructure.mock.calls.at(-1)!)).toEqual([]);
  fetchPlanStructure.mockResolvedValue(partial(hex(5)));
  edit();
  await waitFor(() => expect(plans.current.drawn.plan?.revision).toBe(hex(5)));
  expect(named(fetchPlanStructure.mock.calls.at(-1)!)).toHaveLength(2);
});

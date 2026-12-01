// @vitest-environment jsdom

import { act, renderHook, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import type { ReactNode } from 'react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import type {
  StudioLastSeen, StudioPlanStructure, StudioProjectSnapshot, StudioProjectWindowMapRow, StudioSavedTrainRuns,
} from '@/generated/studioContracts';
import { lastSeenQuery, recordAfterMs } from './lastSeen';
import { ProjectEditController, type ProjectEditTransport } from './projectEditController';
import { projectWindowPlan } from './projectWindowPlan';
import { useSavedPlan } from './useSavedPlan';

const fetchSavedTrainRuns = vi.hoisted(() => vi.fn());
const fetchPlanStructure = vi.hoisted(() => vi.fn());
vi.mock('@/api/jobs', () => ({ fetchPlanStructure, fetchSavedTrainRuns }));

const hex = (number: number) => number.toString(16).padStart(64, '0');
const snapshot: StudioProjectSnapshot = {
  variant_names: {},
  report_values: {},
  project_id: 'reach', revision: hex(1), presentation_revision: hex(2), semantic_root: hex(3), presentation: null,
  declaration: { revision: hex(3), authored_revision: hex(3) }, file_revisions: [], project: {},
};

let client: QueryClient;
beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
});

function wrapper({ children }: { children: ReactNode }) {
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}

// Catches: a run's status shown in the window stays as first read because the plan is never read again.
it('reads the saved plan again when the Service says it changed, and only then', async () => {
  let status = 'queued';
  fetchPlanStructure.mockReturnValue(new Promise(() => {}));
  fetchSavedTrainRuns.mockImplementation(async () => ({ revision: hex(1), rows: [], status } as unknown as StudioSavedTrainRuns));
  const editor = new ProjectEditController({ configuration: { project: 'reach', store: 'results' }, snapshot },
    {} as ProjectEditTransport);
  const { result } = renderHook(() => useSavedPlan(editor), { wrapper });
  await waitFor(() => expect(result.current.current).toBe(true));
  expect(fetchSavedTrainRuns).toHaveBeenCalledTimes(1);

  status = 'running';
  act(() => editor.planChanged());
  await waitFor(() => expect((result.current.shown as unknown as { status: string }).status).toBe('running'));
  expect(fetchSavedTrainRuns).toHaveBeenCalledTimes(2);
  editor.dispose();
});

type Status = StudioProjectWindowMapRow['status'];
const runKey = (row: string) => ({ variant: 'base', step: 'train', row });
const names = { base: { documents: {}, steps: { train: 'Train' }, elements: {} } };
const project: StudioProjectSnapshot['project'] = { steps: { train: { kind: 'train', label: 'Train', base: { inline: {} } } } };

/** A revision whose one step has `requests`: the request each of its runs makes. */
function structureOf(revision: string, requests: Readonly<Record<string, string>>): StudioPlanStructure {
  const rows = Object.keys(requests).map((row) => ({ key: runKey(row), name: row, label: null, coordinates: {} }));
  return { revision, rows: [], window_map: {
    variants: [{ id: 'base', label: 'Base' }], rows, edges: [], problems: [],
    steps: [{ variant: 'base', step_id: 'train', label: 'Train', kind: 'train', group: null, inputs: [], document_ids: {} }],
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
    plans: result, structure, full,
    /** Each run the window draws, with its checked status or the one it was last seen with. */
    runs: () => Object.fromEntries((result.current.drawn
      ? projectWindowPlan(project, names, result.current.drawn, null).steps[0].runs : [])
      .map(({ label, state, seen }) => [label, state ? { state } : { seen: seen?.status }])),
  };
}

beforeEach(() => localStorage.clear());
afterEach(() => vi.useRealTimers());

// Catches: a project that reopens with no runs, and a command that acts on a status nobody checked.
it('draws the runs last seen until the plan is read, and gives nothing else their statuses', async () => {
  keep(structureOf(hex(1), { a: 'request-a', b: 'request-b' }), { a: 'succeeded' });
  const { plans, runs } = await reopen();
  await waitFor(() => expect(runs()).toEqual({ a: { seen: 'succeeded' }, b: { seen: undefined } }));
  expect(plans.current.drawn?.window_map?.rows[0]).toMatchObject({ seen: { status: 'succeeded', at: Date.parse(seenAt) } });
  expect(plans.current.drawn?.window_map?.rows.some((row) => 'status' in row)).toBe(false);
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
  expect(plans.current.drawn).toBeUndefined();
  act(() => structure.resolve(structureOf(hex(1), { a: 'request-a', b: 'another' })));
  await waitFor(() => expect(runs()).toEqual({ a: { seen: 'succeeded' }, b: { seen: undefined } }));
});

// Catches: a window that cannot open because a newer version expands the project into other variants or steps.
it('draws no recorded structure with a step the project does not name', async () => {
  const structure = structureOf(hex(1), { a: 'request-a' });
  structure.window_map.steps.push({ ...structure.window_map.steps[0], step_id: 'gone' });
  keep(structure, { a: 'succeeded' });
  const { plans, structure: read, runs } = await reopen();
  expect(plans.current.drawn).toBeUndefined();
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

// Catches: a result shown as Unchecked that comes back as Done.
it('records no status for a run whose result is unchecked', async () => {
  const planned = structureOf(hex(1), { a: 'request-a', b: 'request-b' });
  const reply = fullOf(planned, { a: 'succeeded', b: 'succeeded' });
  reply.rows = [{ key: runKey('a'), result: { request_id: 'request-a', job_id: 'job-a', validity: { state: 'unchecked' } } },
  ] as StudioSavedTrainRuns['rows'];
  expect(await recordedFrom(planned, reply)).toEqual([{ key: runKey('b'), status: 'succeeded' }]);
});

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
  expect(plans.current.drawn).toBeUndefined();
  act(() => structure.resolve(structureOf(hex(1), { a: 'request-a' })));
  await waitFor(() => expect(runs()).toEqual({ a: { seen: undefined } }));
});

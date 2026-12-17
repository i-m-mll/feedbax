// @vitest-environment jsdom
// The page's count test: what one event costs the whole project window, mounted as Studio mounts it, with the Service
// answered from a fixture and the job stream replaced by a port the test writes to.
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, cleanup, render, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import type {
  StudioPlanStepChecked, StudioPlanStructure, StudioProjectOpened, StudioProjectSnapshot, StudioSavedTrainRuns,
} from '@/generated/studioContracts';
import type { StudioJobMessage, StudioJobPort } from '@/jobs/studioJobConnection';
import { StudioJobsProvider } from '@/hooks/useStudioJobs';
import { withParts } from '@/test/planReplies';
import { ProjectWindowPage } from '@/features/projectWindow/ProjectWindow';

const ports = vi.hoisted(() => [] as StudioJobPort[]);
vi.mock('@/jobs/studioJobStream', () => ({
  openJobPort: (): StudioJobPort => {
    const port: StudioJobPort = { onmessage: null, postMessage: () => {}, close: () => {} };
    ports.push(port);
    queueMicrotask(() => port.onmessage?.({ data: { type: 'attached' } }));
    return port;
  },
  leaveJobStream: () => {},
  retryJobStream: () => {},
}));
/** Renders of the map's step card, counted where the card reads its pending state. */
const cards = vi.hoisted(() => ({ renders: 0 }));
vi.mock('@/components/activity/StudioRegion', async (actual) => {
  const real = await actual<typeof import('@/components/activity/StudioRegion')>();
  return {
    ...real,
    useRegionPending: (pending: Parameters<typeof real.useRegionPending>[0]) => {
      if (/^\s*at StepCardView\d* /.test(new Error().stack?.split('\n')[2] ?? '')) cards.renders += 1;
      return real.useRegionPending(pending);
    },
  };
});
/** Layouts of the map: its graph laid out, and its cards placed; `placing` counts placements not yet returned. */
const layouts = vi.hoisted(() => ({ count: 0, placing: 0 }));
vi.mock('@/components/pipeline/pipelineMapLayout', async (actual) => {
  const real = await actual<typeof import('@/components/pipeline/pipelineMapLayout')>();
  return { ...real, layoutPipelineMap: (...args: Parameters<typeof real.layoutPipelineMap>) => {
    layouts.count += 1;
    return real.layoutPipelineMap(...args);
  } };
});
vi.mock('@/components/canvas/layoutWorker', async (actual) => {
  const real = await actual<typeof import('@/components/canvas/layoutWorker')>();
  return { ...real, placePipelineMap: (...args: Parameters<typeof real.placePipelineMap>) => {
    layouts.count += 1;
    layouts.placing += 1;
    return real.placePipelineMap(...args).finally(() => { layouts.placing -= 1; });
  } };
});
const { default: StudioProjectWorkspace } = await import('./SavedTrainWorkspace');

const hex = (number: number) => number.toString(16).padStart(64, '0');
const key = (step: string) => ({ variant: 'base', step, row: 'default' });

/**
 * A project of `count` Train steps of one run each, its plan, and that plan's full reply with no run done, each of
 * the saved revision `revision`.
 */
function projectOf(count: number, revision = hex(1)) {
  const steps = Array.from({ length: count }, (_, index) => `train-${index}`);
  const structure: StudioPlanStructure = { revision, rows: [], window_map: {
    variants: [{ id: 'base', label: 'Base' }], edges: [], problems: [],
    rows: steps.map((step) => ({ key: key(step), name: 'default', label: null, coordinates: {} })),
    steps: steps.map((step) => ({ variant: 'base', step_id: step, label: step, kind: 'train', inputs: [], document_ids: {} })),
    requests: steps.map((step) => ({ key: key(step), request_id: `${step}-request` })),
  } };
  const reply = (of: readonly string[], status: 'not_run' | 'succeeded'): StudioSavedTrainRuns => {
    const map = structure.window_map!;
    return { revision, host_answered: true, rows: [], window_map: {
      ...map, analysis_elements: [], evaluations: [],
      steps: map.steps.filter(({ step_id }) => of.includes(step_id)).map((step) => ({ ...step, status_counts: {} })),
      rows: map.rows.filter(({ key: { step } }) => of.includes(step)).map((row) => ({ ...row, status, on_run: 'submit' })),
    } as StudioSavedTrainRuns['window_map'] };
  };
  const snapshot: StudioProjectSnapshot = {
    variant_names: { base: { documents: {}, steps: Object.fromEntries(steps.map((step) => [step, step])) } },
    report_values: {}, project_id: 'reach', revision, presentation_revision: hex(2), presentation: null,
    declaration: { revision: hex(3), authored_revision: hex(3) }, file_revisions: [],
    project: { steps: Object.fromEntries(steps.map((step) => [step, { kind: 'train', label: step, base: { inline: {} } }])) },
  };
  const document: StudioProjectOpened = {
    configuration: { project: 'reach', store: 'results' }, snapshot, cursor: { instance: 'backend', position: 0 },
  };
  return { steps, structure, full: reply(steps, 'not_run'), reply, document };
}

const requests: string[] = [];

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} });
  requests.length = 0;
  ports.length = 0;
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const send = (data: StudioJobMessage) => { for (const port of ports) port.onmessage?.({ data }); };

/**
 * Opens a window on a project of `count` steps, saves it `history` times and checks `history` of its steps at the
 * last revision, then sends `asked` `plan_step_checked` events that each make one other step's run Done, and returns
 * what those events cost: the step cards rendered, the requests made and the map's layouts, until each run is drawn Done.
 */
async function checkSteps(count: number, { asked = 1, history = 0 } = {}) {
  let project = projectOf(count);
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    const { pathname } = new URL(String(input), 'http://localhost');
    requests.push(pathname);
    if (pathname.endsWith('/op/readProjectOpened')) return Response.json(project.document);
    const body = pathname.endsWith('/plan-structure') ? project.structure : pathname.endsWith('/train-runs') ? project.full : undefined;
    return body ? Response.json(withParts(body)) : new Response(null, { status: 404 });
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const { container } = render(
    <QueryClientProvider client={client}>
      <ProjectWindowPage>
        <StudioJobsProvider projectId="reach"><StudioProjectWorkspace document={project.document} /></StudioJobsProvider>
      </ProjectWindowPage>
    </QueryClientProvider>,
  );
  const done = () => container.querySelectorAll('[data-map-card] [data-status-mark="succeeded"]').length;
  /** Waits for the plan to be read and the map placed: a placement that returns may start the next, with the cards measured. */
  const read = async () => {
    await waitFor(() => {
      expect(container.querySelectorAll('[data-map-card]')).toHaveLength(count);
      expect(requests).toContain('/api/projects/reach/train-runs');
      expect(client.isFetching()).toBe(0);
    }, { timeout: 30_000 });
    for (let still = 0; still < 2;) {
      await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
      still = layouts.placing ? 0 : still + 1;
    }
  };
  await read();
  for (let save = 1; save <= history; save += 1) {
    const before = project.structure.revision;
    project = projectOf(count, hex(16 + save));
    const { revision, presentation_revision } = project.document.snapshot;
    requests.length = 0;
    await act(async () => send({ type: 'documents', frame: null, change: {
      project_id: 'reach', before: `${before.slice(0, -1)}f`, revision, presentation_revision, files: [],
    } }));
    await read();
  }
  const check = (step: string, number: number): StudioJobMessage => ({ type: 'plan-step-checked', frame: null, checked: {
    project_id: 'reach', revision: project.structure.revision, step: { variant: 'base', step_id: step }, check: number,
    runs: withParts(project.reply([step], 'succeeded')),
  } satisfies StudioPlanStepChecked });
  for (let earlier = 0; earlier < history; earlier += 1) await act(async () => send(check(project.steps[earlier], earlier + 1)));
  await waitFor(() => expect(done()).toBe(history));
  await read();

  const steps = project.steps.slice(-asked);
  const before = requests.length;
  cards.renders = 0;
  layouts.count = 0;
  await act(async () => { steps.forEach((step, at) => send(check(step, history + at + 1))); });
  await waitFor(() => expect(done()).toBe(history + asked));
  return { cards: cards.renders, requests: requests.slice(before), layouts: layouts.count };
}

// Catches: a step's check that the window does not draw, or that makes the window read the plan or anything else again.
it('a checked step is drawn Done on its card from its event alone', async () => {
  const cost = await checkSteps(20);
  expect(cost.requests).toEqual([]);
  // The card counter sees the card that changed; if this fails, the count below measures nothing.
  expect(cost.cards).toBeGreaterThanOrEqual(1);
}, 60_000);

// The page draws what it is sent ([issue:3274399]): k checked steps render k cards and no other, and read and lay out
// nothing, whatever the size of the project and however many saves and checks came before.
it('k checked steps render k cards, with no request and no layout, at any size of project and of history', async () => {
  const costs: Record<string, unknown> = {};
  for (const [name, count, asked, history] of [
    ['one of 111', 111, 1, 0], ['three of 111', 111, 3, 0], ['one of 333', 333, 1, 0], ['one of 111 after 4', 111, 1, 4],
  ] as const) {
    costs[name] = await checkSteps(count, { asked, history });
    cleanup();
  }
  const cost = (cards: number) => ({ cards, requests: [], layouts: 0 });
  expect(costs).toEqual({
    'one of 111': cost(1), 'three of 111': cost(3), 'one of 333': cost(1), 'one of 111 after 4': cost(1),
  });
}, 120_000);

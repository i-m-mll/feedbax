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
import { ProjectWindowPalette } from '@/features/projectWindow/ProjectWindow';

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
      if (/^\s*at StepCard\d* /.test(new Error().stack?.split('\n')[2] ?? '')) cards.renders += 1;
      return real.useRegionPending(pending);
    },
  };
});
const { default: StudioProjectWorkspace } = await import('./SavedTrainWorkspace');

const hex = (number: number) => number.toString(16).padStart(64, '0');
const revision = hex(1);
const key = (step: string) => ({ variant: 'base', step, row: 'default' });

/** A project of `count` Train steps of one run each, its plan, and that plan's full reply with no run done. */
function projectOf(count: number) {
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

/**
 * Opens a window on a project of `count` steps, sends one `plan_step_checked` event that makes one step's run Done, and
 * returns what the event cost: the step cards rendered and the requests made, from the event until the run is drawn Done.
 */
async function checkOneStep(count: number) {
  const project = projectOf(count);
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    const { pathname } = new URL(String(input), 'http://localhost');
    requests.push(pathname);
    const body = pathname.endsWith('/plan-structure') ? project.structure : pathname.endsWith('/train-runs') ? project.full : undefined;
    return body ? Response.json(withParts(body)) : new Response(null, { status: 404 });
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const { container } = render(
    <QueryClientProvider client={client}>
      <ProjectWindowPalette>
        <StudioJobsProvider projectId="reach"><StudioProjectWorkspace document={project.document} /></StudioJobsProvider>
      </ProjectWindowPalette>
    </QueryClientProvider>,
  );
  const done = () => container.querySelectorAll('[data-map-card] [data-status-mark="succeeded"]').length;
  await waitFor(() => {
    expect(container.querySelectorAll('[data-map-card]')).toHaveLength(count);
    expect(requests).toContain('/api/projects/reach/train-runs');
    expect(client.isFetching()).toBe(0);
  }, { timeout: 30_000 });
  expect(done()).toBe(0);

  const step = project.steps[3];
  const checked: StudioPlanStepChecked = {
    project_id: 'reach', revision, step: { variant: 'base', step_id: step }, check: 1, runs: withParts(project.reply([step], 'succeeded')),
  };
  const before = requests.length;
  cards.renders = 0;
  await act(async () => {
    for (const port of ports) port.onmessage?.({ data: { type: 'plan-step-checked', checked, frame: null } satisfies StudioJobMessage });
  });
  await waitFor(() => expect(container.querySelector(`[data-map-step="${step}"] [data-status-mark="succeeded"]`)).not.toBeNull());
  expect(done()).toBe(1);
  return { cards: cards.renders, requests: requests.slice(before) };
}

// Catches: a step's check that the window does not draw, or that makes the window read the plan or anything else again.
it('a checked step is drawn Done on its card from its event alone', async () => {
  const cost = await checkOneStep(20);
  expect(cost.requests).toEqual([]);
  // The card counter sees the card that changed; if this fails, the count below measures nothing.
  expect(cost.cards).toBeGreaterThanOrEqual(1);
}, 60_000);

// The page draws what it is sent ([issue:3274399]): one step's check renders that step's card and no other, at any size
// of project. Today every card renders several times over (444 renders at 111 steps); design B removes the mark.
it.fails('one checked step renders one card, at 111 steps and at three times as many', async () => {
  const small = await checkOneStep(111);
  cleanup();
  const large = await checkOneStep(333);
  expect({ small: small.cards, large: large.cards }).toEqual({ small: 1, large: 1 });
}, 120_000);

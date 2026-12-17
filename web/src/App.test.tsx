// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { StrictMode, type PropsWithChildren } from 'react';
import { afterEach, expect, it, vi } from 'vitest';
import { ApiRequestError, callReceived } from '@/api/request';
import type { StudioProjectOpened } from '@/generated/studioContracts';
import App from './App';
import { studioName } from '@/components/activity/studioVocabulary';

const { bindJobs } = vi.hoisted(() => ({ bindJobs: vi.fn() }));
vi.mock('@/api/request', async (original) => ({ ...await original<object>(), callReceived: vi.fn() }));
const opening = vi.mocked(callReceived) as unknown as ReturnType<typeof vi.fn<(id: string, request: object, options: { project: string; signal: AbortSignal }) => Promise<StudioProjectOpened>>>;
vi.mock('@/hooks/useStudioJobs', () => ({
  StudioJobsProvider: ({ children, projectId }: PropsWithChildren<{ projectId: string }>) => {
    bindJobs(projectId);
    return children;
  },
}));
vi.mock('@/features/projectFolder/SavedTrainWorkspace', async () => {
  const { ProjectWindow } = await import('@/features/projectWindow/ProjectWindow');
  const { defaultProjectWindowState, noViews } = await import('@/features/projectWindow/projectWindowState');
  return {
    default: ({ document }: { document: { configuration: { project: string } } }) => (
      <ProjectWindow state={defaultProjectWindowState} onStateChange={() => {}} projectName={document.configuration.project}
        views={noViews} renderView={() => ({ body: null })} map={null} mapDrawer={null} compactMap={null} commands={[]} />
    ),
  };
});

vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} });
HTMLDialogElement.prototype.showModal = function showModal() { this.open = true; };
HTMLDialogElement.prototype.close = function close() { this.open = false; };

const opened = (project: string, id: string) => ({
  configuration: { project, store: 'results' },
  snapshot: { project_id: id },
} as StudioProjectOpened);

afterEach(() => {
  cleanup();
  window.history.replaceState(null, '', '/');
});

it('opens once through an alias and binds the window to the returned project', async () => {
  window.history.replaceState(null, '', '/?project=archive&another=value');
  opening.mockResolvedValue(opened('Reaching', 'opened-project'));
  render(
    <StrictMode>
      <QueryClientProvider client={new QueryClient()}>
        <App projectId="archive" />
      </QueryClientProvider>
    </StrictMode>,
  );
  expect(await screen.findByText('Reaching')).toBeTruthy();
  await waitFor(() => expect(window.location.search).toBe('?project=opened-project&another=value'));
  // StrictMode mounts the window twice, and the first mount's read is aborted.
  const kept = opening.mock.calls.filter(([, , { signal }]) => !signal.aborted);
  expect(kept.map(([, , { project }]) => project)).toEqual(['archive']);
  expect(new Set(bindJobs.mock.calls.flat())).toEqual(new Set(['opened-project']));
});

it('keeps Settings and a palette opened while the project loads open once the project window replaces the loading one', async () => {
  let release!: () => void;
  opening.mockReturnValue(new Promise((resolve) => {
    release = () => resolve(opened('Reaching', 'held-project'));
  }));
  render(
    <QueryClientProvider client={new QueryClient()}>
      <App projectId="held-project" />
    </QueryClientProvider>,
  );
  fireEvent.click(screen.getByRole('button', { name: studioName('settings') }));
  fireEvent.keyDown(window, { key: 'k', code: 'KeyK', metaKey: true });
  expect(screen.getByRole('dialog', { name: studioName('commandPalette') })).toBeTruthy();
  release();
  expect(await screen.findByRole('heading', { name: 'Reaching', level: 1 })).toBeTruthy();
  expect(screen.getByRole('dialog', { name: studioName('commandPalette') })).toBeTruthy();
  expect(screen.getByRole('region', { name: studioName('settings') })).toBeTruthy();
});

// Catches a title bar left as the window's ticket had it: a page that is loaded, or opens at last, asks for it once.
it('has the native host find the represented document once the project is read or refused', async () => {
  const windowAction = vi.fn(async () => {});
  vi.stubGlobal('__FEEDBAX_STUDIO_MENU__', { publish: async () => {}, windowAction });
  const replaced = new ApiRequestError('http', '/api/projects/reach/op/readProjectOpened', 'Replaced', { status: 422, refusals: [{ code: 'project_folder_replaced' }] });
  opening.mockRejectedValueOnce(replaced).mockResolvedValueOnce(opened('Reaching', 'reach'));
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <App projectId="reach" />
    </QueryClientProvider>,
  );
  // While it loads, the window may offer another Retry, for a Service that does not answer.
  await screen.findByText('Replaced');
  const retry = screen.getByRole('button', { name: studioName('retry') });
  await waitFor(() => expect(windowAction.mock.calls).toEqual([[{ kind: 'representedDocument' }]]));
  fireEvent.click(retry);
  await screen.findByText('Reaching');
  await waitFor(() => expect(windowAction).toHaveBeenCalledTimes(2));
});

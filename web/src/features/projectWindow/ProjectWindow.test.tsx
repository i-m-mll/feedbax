// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { useState } from 'react';
import { afterEach, expect, it, vi } from 'vitest';
import { ProjectWindow, ProjectWindowPage } from './ProjectWindow';
import { defaultProjectWindowState, type ProjectWindowState, type ProjectWindowView } from './projectWindowState';
import { bindStudioCommand } from './studioCommands';
import { studioName } from '@/components/activity/studioVocabulary';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function Window({ zoom }: { zoom: () => void }) {
  const [state, setState] = useState<ProjectWindowState>(defaultProjectWindowState);
  return (
    <ProjectWindow state={state} onStateChange={setState} projectName="Reaching" views={{ available: ['runs', 'scene'], absent: {} }}
      renderView={(view) => ({ body: <p>{view} body</p> })} map={<p>map</p>} mapDrawer={null} compactMap={null}
      mapCommands={[bindStudioCommand('zoomIn', zoom)]} commands={[]} />
  );
}

it('covers the main area with Settings while the rail and gear keep working', () => {
  vi.stubGlobal('ResizeObserver', class {
    constructor(private readonly report: ResizeObserverCallback) {}
    observe(target: Element) {
      const height = target.classList.contains('studio-window-shelf') ? 0 : 860;
      this.report([{ contentRect: { width: 1440, height } } as ResizeObserverEntry], this as never);
    }
    disconnect() {}
  });
  const zoom = vi.fn();
  vi.stubGlobal('fetch', vi.fn(() => new Promise(() => {})));
  render(<QueryClientProvider client={new QueryClient()}><ProjectWindowPage><Window zoom={zoom} /></ProjectWindowPage></QueryClientProvider>);
  const gear = screen.getByRole('button', { name: studioName('settings') });
  const runs = screen.getByRole('tab', { name: studioName('runs') });
  expect(runs.getAttribute('aria-selected')).toBe('true');

  fireEvent.click(gear);
  expect(gear.getAttribute('aria-pressed')).toBe('true');
  expect(screen.getByRole('region', { name: studioName('settings') })).toBeTruthy();
  expect(runs.getAttribute('aria-selected')).toBe('false');
  fireEvent.click(screen.getByRole('button', { name: studioName('zoomIn') }));
  expect(zoom).toHaveBeenCalledOnce();
  expect(screen.getByRole('region', { name: studioName('settings') })).toBeTruthy();

  fireEvent.click(gear);
  expect(gear.getAttribute('aria-pressed')).toBe('false');
  expect(screen.queryByRole('region', { name: studioName('settings') })).toBeNull();
  expect(runs.getAttribute('aria-selected')).toBe('true');
  expect(screen.getByText('runs body')).toBeTruthy();

  fireEvent.click(gear);
  fireEvent.click(screen.getByRole('tab', { name: studioName('scene') }));
  expect(screen.queryByRole('region', { name: studioName('settings') })).toBeNull();
  expect(screen.getByRole('tab', { name: studioName('scene') }).getAttribute('aria-selected')).toBe('true');
});

/** Catches Settings closing by itself in a window just opened, as its saved arrangement or its plan's views arrive. */
it('keeps Settings open while the window loads what it shows, and closes it at a gesture that changes that', () => {
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} });
  vi.stubGlobal('fetch', vi.fn(() => new Promise(() => {})));
  const client = new QueryClient();
  const draw = (state: ProjectWindowState, stateEdited: boolean, available: readonly ProjectWindowView[]) => (
    <QueryClientProvider client={client}><ProjectWindowPage>
      <ProjectWindow state={state} stateEdited={stateEdited} onStateChange={() => {}} projectName="Reaching" views={{ available, absent: {} }}
        renderView={() => ({ body: null })} map={null} mapDrawer={null} compactMap={null} commands={[]} />
    </ProjectWindowPage></QueryClientProvider>
  );
  const page = render(draw(defaultProjectWindowState, false, []));
  fireEvent.click(screen.getByRole('button', { name: studioName('settings') }));
  const restored: ProjectWindowState = { ...defaultProjectWindowState, mode: 'details', primaryView: 'scene' };
  page.rerender(draw(restored, false, []));
  page.rerender(draw(restored, false, ['runs', 'scene']));
  expect(screen.getByRole('region', { name: studioName('settings') })).toBeTruthy();
  page.rerender(draw({ ...restored, primaryView: 'runs' }, true, ['runs', 'scene']));
  expect(screen.queryByRole('region', { name: studioName('settings') })).toBeNull();
});

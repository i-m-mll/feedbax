// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { useState } from 'react';
import { afterEach, expect, it, vi } from 'vitest';
import { ProjectWindow, ProjectWindowPalette } from './ProjectWindow';
import { defaultProjectWindowState, type ProjectWindowState } from './projectWindowState';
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
  render(<QueryClientProvider client={new QueryClient()}><ProjectWindowPalette><Window zoom={zoom} /></ProjectWindowPalette></QueryClientProvider>);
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

// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import type { StudioSavedLightHistory } from '@/generated/studioContracts';
import { SavedFigureResult } from './SavedLightProducts';

beforeEach(() => {
  // Plotly draws its own SVG here; jsdom has no canvas, object URLs or SVG text boxes.
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
  URL.createObjectURL ??= () => '';
  Object.assign(SVGElement.prototype, { getBBox: () => new DOMRect() });
  document.documentElement.style.setProperty('--text-primary', 'rgb(12, 34, 56)');
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  document.documentElement.removeAttribute('style');
});

const title = (text: string, x: number) =>
  ({ text, x, y: 1, xref: 'paper', yref: 'paper', xanchor: 'center', yanchor: 'bottom', showarrow: false, font: { size: 16 } });

// Catches two panels with the same axis titles that nothing tells apart, and titles unreadable on the theme's background.
it('names each panel of a saved two-panel figure in the theme text colour', async () => {
  const axes = { xaxis: { domain: [0, 0.45] }, xaxis2: { domain: [0.55, 1], anchor: 'y2' }, yaxis: {}, yaxis2: { anchor: 'x2' } };
  const figure = {
    data: [
      { type: 'scatter', x: [0, 1], y: [1, 2], meta: { layer: 'near', group: {} } },
      { type: 'scatter', x: [0, 1], y: [2, 1], xaxis: 'x2', yaxis: 'y2', meta: { layer: 'far', group: {} } },
    ],
    layout: {
      ...axes,
      annotations: [title('Near targets', 0.225), title('Far targets', 0.775)],
      meta: { panels: { near: { x_axis: 'x', y_axis: 'y' }, far: { x_axis: 'x2', y_axis: 'y2' } }, runs: {} },
    },
  };
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(figure), { headers: { 'Content-Type': 'application/json' } })));
  const history = { result: { job_id: 'job', request_id: 'request', products: { figure: '/figure.json' } } } as unknown as StudioSavedLightHistory;
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
    <SavedFigureResult history={history} name="Reach" project="p" revision="r" />
  </QueryClientProvider>);
  const plot = await screen.findByRole('img');
  await waitFor(() => expect(plot.getAttribute('aria-busy')).toBeNull(), { timeout: 10_000 });

  const drawn = ['Near targets', 'Far targets'].map((name) =>
    [...plot.querySelectorAll('text')].find(({ textContent }) => textContent === name));
  expect(drawn.map((text) => text?.textContent)).toEqual(['Near targets', 'Far targets']);
  expect(drawn.map((text) => text?.style.fill)).toEqual(['rgb(12, 34, 56)', 'rgb(12, 34, 56)']);
}, 15_000);

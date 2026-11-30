import { expect, it } from 'vitest';
import type { FigureProduct } from '@/generated/studioContracts';
import { figureInUnit } from './figureClock';

const figure = {
  data: [
    { x: [0, 0.01, 0.02], y: [1, 2, 3], meta: { layer: 'speed', group: {} } },
    { x: [0.5, 0.7], y: [1, 2], xaxis: 'x2', yaxis: 'y2', meta: { layer: 'path', group: {} } },
    { x: { dtype: 'f8', bdata: btoa(String.fromCharCode(...new Uint8Array(new Float64Array([0.03, 0.04]).buffer))) }, y: [1, 2], meta: { layer: 'speed', group: {} } },
  ],
  layout: {
    xaxis: { title: { text: 'Time (s)' }, range: [0, 0.02] },
    xaxis2: { title: { text: 'Position (m)' } },
    shapes: [
      { type: 'line', xref: 'x', x0: 0.01, x1: 0.01 },
      { type: 'line', xref: 'x2', x0: 0.6, x1: 0.6 },
    ],
    meta: {
      panels: {
        speed: { x_axis: 'x', y_axis: 'y', time: {}, time_title: 'Time' },
        path: { x_axis: 'x2', y_axis: 'y2' },
      },
      runs: {},
    },
  },
} as unknown as FigureProduct;

it('reads a time axis in steps of the Step, leaving every other axis as rendered', () => {
  const shown = figureInUnit(figure, 'steps', 0.01) as unknown as {
    data: { x: number[] }[];
    layout: { xaxis: { title: { text: string }; range: number[] }; xaxis2: unknown; shapes: { x0: number }[] };
  };
  expect(shown.data[0].x.map(Math.round)).toEqual([0, 1, 2]);
  expect(shown.layout.xaxis.range.map(Math.round)).toEqual([0, 2]);
  expect(Math.round(shown.layout.shapes[0].x0)).toBe(1);
  expect(shown.layout.xaxis.title.text).toBe('Time (st)');
  expect(shown.data[1].x).toEqual([0.5, 0.7]);
  expect(shown.data[2].x.map(Math.round)).toEqual([3, 4]);
  expect(shown.layout.shapes[1].x0).toBe(0.6);
  expect(shown.layout.xaxis2).toEqual({ title: { text: 'Position (m)' } });
});

it('shows the figure as rendered in seconds, or in steps without a Step', () => {
  expect(figureInUnit(figure, 'second', 0.01)).toBe(figure);
  expect(figureInUnit(figure, 'steps', undefined)).toBe(figure);
});

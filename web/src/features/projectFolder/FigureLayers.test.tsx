// @vitest-environment jsdom
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, it } from 'vitest';
import type { DatasetPort, StoredFigureDocument } from '@/generated/studioContracts';
import { FigureLayers, figureEdits, offeredFields, type FigureEdit } from './FigureLayers';

afterEach(cleanup);

const line = (y: string) => ({ role: 'states', panel: 'main', mark: 'line', encode: { x: 'time', y } }) as const;
const figure: StoredFigureDocument = {
  data: ['states'],
  layout: { main: { row: 0, col: 0 } },
  layers: Object.fromEntries(Array.from({ length: 40 }, (_, index) => [`line-${index}`, line(`y${index}`)])),
};

it('writes one member edit for one changed layer, however many layers the figure has', () => {
  const after = { ...figure, layers: { ...figure.layers, 'line-7': line('speed') } };
  expect(figureEdits(figure, after)).toEqual([{ op: 'replace', path: ['layers', 'line-7'], value: line('speed') }]);
});

it('removes a layer by its key, and writes the order only when kept layers move', () => {
  const { 'line-3': _, ...rest } = figure.layers;
  expect(figureEdits(figure, { ...figure, layers: rest })).toEqual([{ op: 'remove', path: ['layers', 'line-3'] }]);
  const { 'line-0': first, ...others } = figure.layers;
  const moved = { ...others, 'line-0': first };
  expect(figureEdits(figure, { ...figure, layers: moved })).toEqual([
    { op: 'order', path: ['layers'], order: Object.keys(moved) },
  ]);
});

/** Two members stacked along a dimension of another name, whose keys sort apart from their stack order. */
const stacked = {
  schema_ids: ['states'],
  variables: { position: { dims: ['stack', 'xy'] } },
  coordinates: {
    member: { dims: ['stack'], label: 'Member', inline_values: ['z/default', 'a/default'] },
    stack: { dims: ['stack'] }, xy: { dims: ['xy'] },
  },
  value_labels: { member: { 'a/default': 'Loud', 'z/default': 'Quiet' } },
} as unknown as DatasetPort;

async function chosenLayer(select?: Record<string, string>, reason?: (path: readonly string[]) => string | undefined) {
  const edits: Parameters<FigureEdit>[1][] = [];
  const points = { role: 'states', panel: 'main', mark: 'points', encode: { x: 'position', y: 'position' }, ...select && { select } } as const;
  render(<FigureLayers figure={{ data: ['states'], layout: { main: { row: 0, col: 0 } }, layers: { points } }}
    values={{ layers: { points: { name: 'Samples' } }, color_scales: {} } as never} roles={{ states: 'States' }}
    fields={() => offeredFields(stacked)} coordinates={() => []} edit={(_, next) => { edits.push(next); }} reason={reason} />);
  await userEvent.click(screen.getByText('Samples'));
  return { edits, points };
}

// Catches a picker that stores the printed name, which a rename would break, or that reorders the stack's members.
it('a layer selects a member by its printed name and stores its key', async () => {
  const { edits, points } = await chosenLayer();
  await userEvent.click(screen.getByRole('combobox', { name: 'Member' }));
  expect((await screen.findAllByRole('option')).slice(1).map((option) => option.textContent)).toEqual(['Quiet', 'Loud']);
  await userEvent.click(screen.getByRole('option', { name: 'Loud' }));
  await waitFor(() => expect(edits).toEqual([
    [{ op: 'replace', path: ['layers', 'points'], value: { ...points, select: { member: 'a/default' } } }],
  ]));
});

// Catches a channel that still asks for the stack's dimension, whose values are internal, once the layer selects a
// member, and a Problem of the selection that is not drawn on it.
it('a layer that selects a member fixes its dimension and shows the Problem of the selection', async () => {
  await chosenLayer({ member: 'gone/default' }, (path) => path.join('/') === 'layers/points/select/member' ? 'No such member' : undefined);
  const names = screen.getAllByRole('region').map((region) => region.getAttribute('aria-label')).join('|');
  expect(names).toContain('xy');
  expect(names).not.toContain('stack');
  expect(document.body.textContent).toContain('No such member');
});

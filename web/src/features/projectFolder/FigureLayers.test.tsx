// @vitest-environment jsdom
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, it } from 'vitest';
import type { StoredFigureDocument, StoredPointsLayer, StudioFigurePort } from '@/generated/studioContracts';
import { FigureLayers, figureEdits, type FigureEdit } from './FigureLayers';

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

/**
 * Two members stacked along a dimension of another name, in an order their keys do not sort in, with an axis of two
 * values that the Service offers by its value as a position and by its ids as a group.
 */
const stacked: StudioFigurePort = {
  fields: {
    position: { dims: ['stack', 'xy', 'step'], label: 'Hand position' },
    member: { dims: ['stack'], label: 'Member', stack_kind: 'member' },
    xy: { dims: ['xy'], label: 'Direction' }, step: { dims: ['step'], label: 'Step' },
    load: { dims: ['stack'], label: 'Load' }, 'load.value': { dims: ['stack'], label: 'Load' },
  },
  dimensions: { stack: 'member', xy: 'xy', step: 'step' },
  position: [{ value: 'position', label: 'Hand position' }, { value: 'load.value', label: 'Load' }],
  continuous_color: [{ value: 'load.value', label: 'Load' }], ordinal_color: [{ value: 'load', label: 'Load' }], line_dash: [],
  group: [{ value: 'member', label: 'Member' }, { value: 'load', label: 'Load' }],
  selection: [
    { value: 'member', label: 'Member', values: { kind: 'listed', values: [
      { value: 'z/default', label: 'Quiet' }, { value: 'a/default', label: 'Loud' },
    ] } },
    { value: 'xy', label: 'Direction', values: { kind: 'listed', values: [{ value: 'x', label: 'Across' }] } },
    { value: 'step', label: 'Step', values: { kind: 'at_run', dtype: 'integer' } },
  ],
  index_selection: [{ value: 'step', label: 'Step' }],
};

const points = { role: 'states', panel: 'main', mark: 'points', encode: { x: 'position', y: 'load.value' } } as const;
type Read = Partial<Pick<StoredPointsLayer, 'select' | 'group' | 'encode'>>;

async function chosenLayer(read: Read = {}, reason?: (path: readonly string[]) => string | undefined,
  scales?: StoredFigureDocument['color_scales'], layer: StoredFigureDocument['layers'][string] = { ...points, ...read }) {
  const edits: Parameters<FigureEdit>[1][] = [];
  render(<FigureLayers figure={{ data: ['states'], layout: { main: { row: 0, col: 0 } }, layers: { points: layer }, ...scales && { color_scales: scales } }}
    values={{ layers: { points: { name: 'Samples' } }, color_scales: {} } as never} roles={{ states: 'States' }}
    port={() => stacked} edit={(_, next) => { edits.push(next); }} reason={reason} />);
  await userEvent.click(screen.getByText('Samples'));
  const stored = (value: object) => waitFor(() => expect(edits).toEqual([
    [{ op: 'replace', path: ['layers', 'points'], value: { ...layer, ...value } }],
  ]));
  async function choose(name: string | RegExp, label: string) {
    await userEvent.click(screen.getByRole('combobox', { name }));
    await userEvent.click(await screen.findByRole('option', { name: label }));
  }
  async function add(label: string) {
    await userEvent.click(screen.getByRole('button', { name: 'Add Selection' }));
    await userEvent.click(await screen.findByRole('menuitem', { name: label }));
  }
  return { edits, stored, choose, add };
}

// Catches a picker that stores the printed name, which a rename would break, or that reorders the stack's members.
it('a layer selects a member by its printed name and stores its key', async () => {
  const { stored, add } = await chosenLayer();
  await add('Member');
  await userEvent.click(screen.getByRole('combobox', { name: 'Member' }));
  expect((await screen.findAllByRole('option')).slice(1).map((option) => option.textContent)).toEqual(['Quiet', 'Loud']);
  await userEvent.click(screen.getByRole('option', { name: 'Loud' }));
  await stored({ select: { member: 'a/default' } });
});

// Catches a channel that asks for the stack's dimension by its own name, or that stores its selection under that name.
it('a channel selects along the stack by its member', async () => {
  const { stored, choose } = await chosenLayer();
  await choose(/X.*Member/, 'Loud');
  await stored({ encode: { ...points.encode, x: { variable: 'position', select: { member: 'a/default' } } } });
});

// Catches a channel that still asks for a dimension the layer fixes, and a Problem not drawn on the selection it is of.
it('a layer that selects a member fixes its dimension and shows the Problem of the selection', async () => {
  await chosenLayer({ select: { member: 'gone/default' } },
    (path) => path.join('/') === 'layers/points/select/member' ? 'No such member' : undefined);
  expect(screen.queryByRole('combobox', { name: /X.*Member/ })).toBeNull();
  expect(screen.getByRole('combobox', { name: /X.*Direction/ })).toBeTruthy();
  expect(screen.getByRole('combobox', { name: 'Member' }).getAttribute('aria-describedby')).toBeTruthy();
});

// Catches a group that stores labels, drops or reorders the names it holds, or takes an axis's values for its ids.
it('a group is chosen by label and appends the stored name the Service offers for groups', async () => {
  const { stored, choose } = await chosenLayer({ group: ['member'] });
  await choose('Add Group', 'Load');
  await stored({ group: ['member', 'load'] });
});

// Catches a number known only at run that is stored as text, or a fraction stored for an integer coordinate.
it('a channel takes a typed number along a coordinate whose values are known only at run', async () => {
  const { edits, stored } = await chosenLayer();
  const step = screen.getByRole('textbox', { name: /X.*Step/ });
  await userEvent.type(step, '0.5{Enter}');
  expect(edits).toEqual([]);
  await userEvent.clear(step);
  await userEvent.type(step, '3{Enter}');
  await stored({ encode: { ...points.encode, x: { variable: 'position', select: { step: 3 } } } });
});

// Catches a stored selection by position that is hidden, or that an edit turns into a selection by value.
it('a selection by position is shown and stays one when it is changed', async () => {
  const { edits, stored } = await chosenLayer({ select: { step: { index: 2 } } });
  const step = screen.getByRole('textbox', { name: 'Step' });
  expect((step as HTMLInputElement).value).toBe('2');
  await userEvent.clear(step);
  await userEvent.type(step, '-1{Enter}');
  expect(edits).toEqual([]);
  await userEvent.clear(step);
  await userEvent.type(step, '4{Enter}');
  await stored({ select: { step: { index: 4 } } });
});

// Catches an added selection that is stored before it has a value, or that is stored by value for a position.
it('a selection added by position is stored once its position is typed', async () => {
  const { edits, stored, add } = await chosenLayer();
  await add('Step');
  expect(edits).toEqual([]);
  await userEvent.type(screen.getByRole('textbox', { name: 'Step' }), '0{Enter}');
  await stored({ select: { step: { index: 0 } } });
});

// Catches a colour that is stored before its field is chosen, and a list that is not of the new scale's kind.
it('an uncoloured layer stores a new scale with the field that its kind offers', async () => {
  const { edits, choose } = await chosenLayer();
  expect(screen.queryByRole('combobox', { name: 'Color By' })).toBeNull();
  await choose('Color Scale', 'New Ordinal');
  expect(edits).toEqual([]);
  await choose('Color By', 'Load');
  await waitFor(() => expect(edits).toHaveLength(1));
  const values = edits[0].map((edit) => 'value' in edit ? edit.value : undefined);
  const scale = (values.find((value) => value && typeof value === 'object' && 'mark' in value) as StoredPointsLayer).encode.color!;
  expect(scale.field).toBe('load');
  expect(JSON.stringify(edits[0])).toContain(JSON.stringify({ kind: 'ordinal' }));
});

// Catches a change of scale that swaps or drops the field, or a Problem that is not on Color By.
it('a layer keeps its colour field when its scale changes, and shows the Problem on it', async () => {
  const encode = { ...points.encode, color: { field: 'load', scale: 'ids' } };
  const { stored, choose } = await chosenLayer({ encode },
    (path) => path.join('/') === 'layers/points/encode/color/field' ? 'Takes numbers' : undefined,
    { ids: { kind: 'ordinal' }, amounts: { kind: 'continuous' } });
  expect(screen.getByRole('combobox', { name: 'Color By' }).getAttribute('aria-describedby')).toBeTruthy();
  await choose('Color Scale', 'amounts');
  await stored({ encode: { ...encode, color: { field: 'load', scale: 'amounts' } } });
});

const rule = { role: 'states', panel: 'main', mark: 'rule', encode: { axis: 'y', at: 1.5 } } as const;

// Catches a field stored by its label, or as the number the rule held.
it('a rule at a field stores the key of the field', async () => {
  const { stored, choose } = await chosenLayer({}, undefined, undefined, rule);
  await choose('At', 'Load');
  await stored({ encode: { axis: 'y', at: 'load.value' } });
});

// Catches a number made up when Value is chosen, and one stored as text.
it('a rule at a field changes to a number once it is typed', async () => {
  const { edits, stored, choose } = await chosenLayer({}, undefined, undefined, { ...rule, encode: { axis: 'y', at: 'load.value' } });
  await choose('At', 'Value');
  expect(edits).toEqual([]);
  await userEvent.type(screen.getByRole('textbox', { name: /At.*Value/ }), '2.5{Enter}');
  await stored({ encode: { axis: 'y', at: 2.5 } });
});

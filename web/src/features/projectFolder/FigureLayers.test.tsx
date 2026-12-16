// @vitest-environment jsdom
import { cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, it } from 'vitest';
import type { StoredFigureDocument, StoredPointsLayer, StudioFigureBinding, StudioFigurePort } from '@/generated/studioContracts';
import { statedLists, stated } from '@/test/statedLists';
import { FigureLayers, figureEdits, type FigureEdit } from './FigureLayers';
import { heldBindings, heldPartNames, type BindingStatus } from './figureNames';
import { studioName } from '@/components/activity/studioVocabulary';

afterEach(cleanup);

const line = (y: string) => ({ role: 'states', panel: 'main', mark: 'line', encode: { x: 'time', y } }) as const;
const figure: StoredFigureDocument = {
  data: ['states'],
  layout: { main: { row: 1, col: 1 } },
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
    { value: 'member', label: 'Member', values: stated('member', [
      { value: 'z/default', label: 'Quiet' }, { value: 'a/default', label: 'Loud' },
    ]) },
    { value: 'xy', label: 'Direction', values: stated('xy', [{ value: 'x', label: 'Across' }]) },
    { value: 'step', label: 'Step', values: { kind: 'at_run', dtype: 'integer' } },
  ],
  index_selection: [{ value: 'step', label: 'Step' }],
};

const points = { role: 'states', panel: 'main', mark: 'points', encode: { x: 'position', y: 'load.value' } } as const;
type Read = Partial<Pick<StoredPointsLayer, 'select' | 'group' | 'encode'>>;

async function chosenLayer(read: Read = {}, reason?: (path: readonly string[]) => string | undefined,
  scales?: StoredFigureDocument['color_scales'], layer: StoredFigureDocument['layers'][string] = { ...points, ...read }, bound: BindingStatus = () => undefined,
  layers: StoredFigureDocument['layers'] = {}) {
  const edits: Parameters<FigureEdit>[1][] = [];
  const shown = (bound: BindingStatus, stored = layer, refusal?: string) => <FigureLayers figure={{ data: ['states'], layout: { main: { row: 1, col: 1 } }, layers: { points: stored, ...layers }, ...scales && { color_scales: scales } }}
    values={{ layers: { points: { name: 'Samples' } }, color_scales: {} } as never} roles={{ states: 'States' }}
    port={() => stacked} lists={statedLists} bound={bound}
    named={{ layers: { points: { name: 'Samples' } }, scales: { ids: { name: 'Identity' }, amounts: { name: 'Amount' } }, panels: {} }} edit={(_, next) => { edits.push(next); }} reason={reason} refusal={refusal} />;
  const { rerender, container } = render(shown(bound));
  await userEvent.click(screen.getByText('Samples'));
  const stored = (value: object) => waitFor(() => expect(edits).toEqual([
    [{ op: 'replace', path: ['layers', 'points'], value: { ...layer, ...value } }],
  ]));
  async function choose(name: string | RegExp, label: string) {
    await userEvent.click(screen.getByRole('combobox', { name }));
    await userEvent.click(await screen.findByRole('option', { name: label }));
  }
  async function add(label: string) {
    await userEvent.click(screen.getByRole('button', { name: studioName('addSelection') }));
    await userEvent.click(await screen.findByRole('menuitem', { name: label }));
  }
  return { edits, stored, choose, add, container, show: (...next: Parameters<typeof shown>) => rerender(shown(...next)) };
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
  const step = screen.getByRole('textbox', { name: studioName('step') });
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
  await userEvent.type(screen.getByRole('textbox', { name: studioName('step') }), '0{Enter}');
  await stored({ select: { step: { index: 0 } } });
});

// Catches a colour that is stored before its field is chosen, and a list that is not of the new scale's kind.
it('an uncoloured layer stores a new scale with the field that its kind offers', async () => {
  const { edits, choose } = await chosenLayer();
  expect(screen.queryByRole('combobox', { name: studioName('colorBy') })).toBeNull();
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
  expect(screen.getByRole('combobox', { name: studioName('colorBy') }).getAttribute('aria-describedby')).toBeTruthy();
  await choose('Color Scale', 'Amount');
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

const statuses = (held: Readonly<Record<string, StudioFigureBinding>>): BindingStatus => (path, value) =>
  held[JSON.stringify([path.slice(2).join('/'), value])];
const status = (path: string, value: string, binding: StudioFigureBinding) => ({ [JSON.stringify([path, value])]: binding });

// Catches a stored key shown while its name is read, a blank field, or one that cannot be changed meanwhile.
it('a field whose name is still being read shows no key and can be changed', async () => {
  const { stored, choose, container } = await chosenLayer({}, undefined, undefined, { ...points, encode: { x: 'hidden-key', y: 'load.value' } });
  expect(screen.getByRole('combobox', { name: studioName('xAxis') }).querySelector('[aria-busy="true"]')).toBeTruthy();
  expect(container.textContent).not.toContain('hidden-key');
  await choose('X', 'Hand position');
  await stored({ encode: { x: 'position', y: 'load.value' } });
});

// Catches a value known only at run shown as refused or by its key, and one the picker cannot replace.
it('a member known only at run reads Unnamed and is replaced in its picker', async () => {
  const { stored, choose, container } = await chosenLayer({ select: { member: 'hidden-key' } }, undefined, undefined, undefined,
    statuses(status('select/member', 'hidden-key', { kind: 'at_run' })));
  expect(screen.getByRole('combobox', { name: 'Member' }).textContent).toContain('Unnamed');
  expect(container.textContent).not.toContain('hidden-key');
  await choose('Member', 'Quiet');
  await stored({ select: { member: 'z/default' } });
});

// Catches a refused value shown blank or by its key, or without its Problem.
it('a refused selection reads Absent with its Problem', async () => {
  const { container } = await chosenLayer({ select: { member: 'hidden-key' } }, undefined, undefined, undefined,
    statuses(status('select/member', 'hidden-key', { kind: 'problem', detail: 'No such member' })));
  const member = screen.getByRole('combobox', { name: 'Member' });
  expect(member.textContent).toContain('Absent');
  expect(document.getElementById(member.getAttribute('aria-describedby')!)?.textContent).toBe('No such member');
  expect(container.textContent).not.toContain('hidden-key');
});

// Catches a grouped name known only at run that reads Absent, or that cannot be removed.
it('a group removes a name known only at run', async () => {
  const { stored } = await chosenLayer({ group: ['hidden-key', 'member'] }, undefined, undefined, undefined, statuses({
    ...status('group', 'hidden-key', { kind: 'at_run' }), ...status('group', 'member', { kind: 'named', label: 'Member' }),
  }));
  const [first, second] = within(screen.getByRole('group', { name: studioName('group') })).getAllByRole('listitem');
  expect([first.textContent, second.textContent]).toEqual([expect.stringContaining('Unnamed'), expect.stringContaining('Member')]);
  await userEvent.click(within(first).getByRole('button', { name: 'Remove Unnamed' }));
  await stored({ group: ['member'] });
});

// Catches a field that loads or shows its key after the author chooses, or keeps that label once the Service names it.
it('a choice is shown by its label until the Service names it', async () => {
  const { choose, show } = await chosenLayer();
  await choose('X', 'Load');
  const chosen = { ...points, encode: { ...points.encode, x: 'load.value' } };
  show(() => undefined, chosen);
  expect(screen.getByRole('combobox', { name: studioName('xAxis') }).textContent).toContain('Load');
  show(statuses(status('encode/x', 'load.value', { kind: 'named', label: 'Load (kg)' })), chosen);
  expect(screen.getByRole('combobox', { name: studioName('xAxis') }).textContent).toContain('Load (kg)');
});

// Catches a refusal that leaves the author to find which field it is about.
it('a refused edit shows its refusal on the field edited', async () => {
  const { choose, show } = await chosenLayer();
  await choose('X', 'Load');
  show(() => undefined, points, 'The file is read-only');
  const x = screen.getByRole('combobox', { name: studioName('xAxis') });
  expect(document.getElementById(x.getAttribute('aria-describedby')!)?.textContent).toBe('The file is read-only');
  expect(screen.queryByRole('alert')).toBeNull();
});

const then = {
  figure: { data: ['states'], layout: { main: { row: 1, col: 1 } }, layers: {
    line: { ...points, group: ['member', 'load'], encode: { x: { variable: 'position', select: { xy: 'x' } }, y: 'load.value' } },
  } } satisfies StoredFigureDocument,
  inputs: { states: { input: 'states' } },
};
const answers: Readonly<Record<string, StudioFigureBinding>> = {
  '/layers/line/encode/x': { kind: 'named', label: 'Hand position' },
  '/layers/line/encode/y': { kind: 'problem', detail: 'Takes a number' },
  '/layers/line/group/1': { kind: 'named', label: 'Load' },
};

// Catches a name given to another value, or lost by an edit that leaves its value and its data as they were.
it('a name holds while its value and the data it is of are unchanged', () => {
  const x = ['layers', 'line', 'encode', 'x'];
  const now = (layer: object, inputs = then.inputs) => heldBindings(answers, then,
    { figure: { ...then.figure, layers: { line: { ...then.figure.layers.line, ...layer } as StoredPointsLayer } }, inputs });
  expect(now({ encode: { x: 'position', y: 'load.value' } })(x, 'position')).toEqual(answers['/layers/line/encode/x']);
  expect(now({ encode: { x: 'load.value', y: 'load.value' } })(x, 'load.value')).toBeUndefined();
  expect(now({}, { states: { input: 'other' } })(x, 'position')).toBeUndefined();
  expect(now({ group: ['load'] })(['layers', 'line', 'group'], 'load')).toEqual(answers['/layers/line/group/1']);
});

// Catches a Problem that stays on a figure it may no longer be true of.
it('a Problem holds only while the whole figure is unchanged', () => {
  const y = ['layers', 'line', 'encode', 'y'];
  expect(heldBindings(answers, then, then)(y, 'load.value')).toEqual(answers['/layers/line/encode/y']);
  const retitled = { ...then, figure: { ...then.figure, layout: { main: { row: 1, col: 1, title: 'Reach' } } } };
  expect(heldBindings(answers, then, retitled)(y, 'load.value')).toBeUndefined();
});

// Catches a generated name that stays on a scale or panel after another one takes its number, or is lost by an unrelated edit.
it('the names of scales hold until any scale is added or titled, and those of panels apart from them', () => {
  const figure: StoredFigureDocument = { ...then.figure, color_scales: { b: { kind: 'continuous' } } };
  const values = { layers: {}, color_scales: { b: { name: 'Continuous 1', legend: true, palette: 'viridis' } },
    panels: { main: { name: 'Row 1, column 1' } } } as const;
  const restyled: StoredFigureDocument = { ...figure, color_scales: { b: { kind: 'continuous', palette: 'plasma' } } };
  expect(heldPartNames(values, figure, restyled).scales).toEqual(values.color_scales);
  const added: StoredFigureDocument = { ...figure, color_scales: { a: { kind: 'continuous' }, b: { kind: 'continuous' } } };
  expect(heldPartNames(values, figure, added)).toMatchObject({ scales: {}, panels: values.panels });
});

// Catches a stored binding the Service gives no status of that loads forever.
it('a stored binding without a status raises while the figure is the catalog\'s', () => {
  const x = ['layers', 'line', 'encode', 'x'];
  expect(() => heldBindings({}, then, then)(x, 'position')).toThrow();
  expect(heldBindings({}, then, { ...then, inputs: { states: { input: 'other' } } })(x, 'position')).toBeUndefined();
});

// Catches a layer named by the number of one added, removed or moved before it, or every name lost when one is added last.
it('a layer keeps its name while the layers up to it are the same', () => {
  const [a, b, c] = [then.figure.layers.line, then.figure.layers.line, then.figure.layers.line];
  const values = { layers: { a: { name: 'Points' }, b: { name: 'Points 2' } }, color_scales: {}, panels: {} };
  const before = { ...then.figure, layers: { a, b } };
  expect(heldPartNames(values, before, { ...before, layers: { a, b, c } }).layers).toEqual(values.layers);
  expect(heldPartNames(values, before, { ...before, layers: { a, c, b } }).layers).toEqual({ a: { name: 'Points' } });
  expect(heldPartNames(values, before, { ...before, layers: { b } }).layers).toEqual({});
});

// Catches a layer that is not in the tree until the catalog names it, or is shown there by its key.
it('a layer the catalog does not name yet has a row and its fields', async () => {
  const { container } = await chosenLayer({}, undefined, undefined, undefined, undefined, { 'hidden-key': rule });
  const rows = screen.getAllByRole('treeitem');
  await userEvent.click(rows[1]);
  expect(screen.getByRole('combobox', { name: studioName('at') })).toBeTruthy();
  expect(container.textContent).not.toContain('hidden-key');
});

// Catches a Problem of an unset field that is not shown on it.
it('a field with nothing stored shows its Problem', async () => {
  await chosenLayer({}, (path) => path.join('/') === 'layers/points/encode/x' ? 'X is required' : undefined, undefined,
    { ...points, encode: { x: '', y: 'load.value' } });
  const x = screen.getByRole('combobox', { name: studioName('xAxis') });
  expect(document.getElementById(x.getAttribute('aria-describedby')!)?.textContent).toBe('X is required');
});

// Catches a selection of a coordinate the data lacks that is hidden, shown by its key, or cannot be removed.
it('a channel selection of a coordinate the data lacks is Absent and can be removed', async () => {
  const { stored, choose, container } = await chosenLayer({}, undefined, undefined,
    { ...points, encode: { ...points.encode, color: { field: { variable: 'load', select: { 'hidden-key': 'v' } }, scale: 'ids' } } },
    statuses(status('encode/color/field/select/hidden-key', 'v', { kind: 'problem', detail: 'No such coordinate' })));
  const row = screen.getByRole('combobox', { name: /Color By.*Absent/ });
  expect(document.getElementById(row.getAttribute('aria-describedby')!)?.textContent).toBe('No such coordinate');
  expect(container.textContent).not.toContain('hidden-key');
  await choose(/Color By.*Absent/, 'None');
  await stored({ encode: { ...points.encode, color: { field: 'load', scale: 'ids' } } });
});

// Catches a stored selection titled Absent although the Service names its coordinate, which the data's choices leave out.
it('a stored selection is titled by the name the Service gives its coordinate', async () => {
  const { container } = await chosenLayer({ select: { 'hidden-key': 'v' } }, undefined, undefined, undefined,
    statuses(status('select/hidden-key', 'v', { kind: 'named', label: 'Slow', coordinate: { kind: 'named', label: 'Pace' } })));
  expect(screen.getByRole('combobox', { name: 'Pace' }).textContent).toContain('Slow');
  expect(container.textContent).not.toContain('hidden-key');
});

// Catches a refused coordinate titled as one the data has, or whose Problem is lost because its value has none.
it('a stored selection of a refused coordinate is titled Absent with the coordinate\'s Problem', async () => {
  await chosenLayer({ select: { member: 'a/default' } }, undefined, undefined, undefined,
    statuses(status('select/member', 'a/default', { kind: 'at_run', coordinate: { kind: 'problem', detail: 'No such coordinate' } })));
  const row = screen.getByRole('combobox', { name: studioName('absent') });
  expect(document.getElementById(row.getAttribute('aria-describedby')!)?.textContent).toBe('No such coordinate');
});

// Catches a channel that hides the selection it stores, or stores one under another channel.
it('a rule\'s At, a line\'s Dash By and a point\'s bounds take selections', async () => {
  const at = { ...rule, encode: { axis: 'y', at: { variable: 'position', select: { xy: 'x' } } } } as const;
  const first = await chosenLayer({}, undefined, undefined, at);
  await first.choose(/At.*Direction/, 'None');
  await first.stored({ encode: { axis: 'y', at: 'position' } });
  cleanup();
  const line = { role: 'states', panel: 'main', mark: 'line', encode: { x: 'step', y: 'load.value', line_dash: 'load' } } as const;
  const dashed = await chosenLayer({}, undefined, undefined, line);
  await dashed.choose(/Dash By.*Member/, 'Loud');
  await dashed.stored({ encode: { ...line.encode, line_dash: { variable: 'load', select: { member: 'a/default' } } } });
  cleanup();
  const bounded = { ...points, encode: { ...points.encode, error_y: { lower: 'position', upper: 'position' } } };
  const bounds = await chosenLayer({}, undefined, undefined, bounded);
  await bounds.choose(/Upper.*Direction/, 'Across');
  await bounds.stored({ encode: { ...bounded.encode, error_y: { lower: 'position', upper: { variable: 'position', select: { xy: 'x' } } } } });
});

// Catches a group that a mark stores and does not show.
it('a span and a line remove the group they store', async () => {
  const span = { role: 'states', panel: 'main', mark: 'span', group: ['member'], encode: { axis: 'x', start: 0, end: 1 } } as const;
  for (const layer of [span, { ...points, mark: 'line', group: ['member'] }] as unknown as StoredFigureDocument['layers'][string][]) {
    const { stored } = await chosenLayer({}, undefined, undefined, layer,
      statuses(status('group', 'member', { kind: 'named', label: 'Member' })));
    await userEvent.click(screen.getByRole('button', { name: 'Remove Member' }));
    await stored({ group: [] });
    cleanup();
  }
});

// @vitest-environment jsdom
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, test } from 'vitest';
import type { JsonValue, StudioDirectSettingChoices as DirectSettingChoices, StudioValueChoices as ValueChoices } from '@/generated/studioContracts';
import { ValueField } from '../ValueField';
import { partDraft, setPartDraft } from '../partDrafts';
import { stated, statedLists } from '@/test/statedLists';
import { settingChoiceField } from './settingChoices';

const listed = { lists: statedLists, current: true };

afterEach(() => {
  cleanup();
  setPartDraft('baseline', undefined);
  setPartDraft('selection', undefined);
});

const baseline: ValueChoices = {
  kind: 'coordinate_value',
  coordinates: [
    { value: 'load', label: 'Load bank', values: stated('load', [{ value: 'quiet', label: 'Quiet' }, { value: 'shift', label: 'Shifted' }]) },
    { value: 'draw', label: 'Draw', values: { kind: 'at_run', dtype: 'real', units: 'm' } },
    { value: 'step', label: 'Step', values: { kind: 'at_run', dtype: 'integer' } },
    { value: 'entry', label: 'Entry', values: { kind: 'at_run', dtype: 'id' } },
  ],
};

const pair = { property: { type: 'object', properties: { coordinate: { type: 'string' }, value: {} } }, root: {} };

function baselineField(value: JsonValue) {
  const written: JsonValue[] = [];
  const model = settingChoiceField({ id: 'baseline', label: 'Baseline', kind: 'coordinate_value', several: false, listed, choices: baseline, value,
    schema: pair, change: (next) => { written.push(next); } });
  return { model, written };
}

const selection = {
  property: { $ref: '#/$defs/Selection' },
  root: { $defs: {
    Selection: { oneOf: [{ $ref: '#/$defs/Position' }, { $ref: '#/$defs/Range' }, { $ref: '#/$defs/Values' }],
      discriminator: { propertyName: 'kind', mapping: {} } },
    Position: { title: 'Position', type: 'object', properties: {
      kind: { const: 'position' }, from: { anyOf: [{ type: 'integer' }, { type: 'null' }] }, to: { anyOf: [{ type: 'integer' }, { type: 'null' }] },
    } },
    Range: { title: 'Range', type: 'object', properties: {
      kind: { const: 'range' }, coordinate: { type: 'string' }, minimum: { anyOf: [{ type: 'number' }, { type: 'null' }] },
      maximum: { anyOf: [{ type: 'number' }, { type: 'null' }] },
    } },
    Values: { title: 'Values', type: 'object', properties: {
      kind: { const: 'values' }, coordinate: { type: 'string' }, values: { type: 'array', minItems: 1, items: {} },
    } },
  } },
};

const ranged: DirectSettingChoices = { kind: 'coordinate', choices: [{ value: 'draw', label: 'Draw' }] };

function selectionField(value: JsonValue, reason?: (part: readonly string[]) => string | undefined,
  offered: { range?: DirectSettingChoices; values?: DirectSettingChoices } = { range: ranged, values: baseline }) {
  const written: JsonValue[] = [];
  const model = settingChoiceField({ id: 'selection', label: 'Selection', kind: undefined, several: false, listed, choices: undefined,
    nested: ([arm]) => arm === 'range' ? offered.range : arm === 'values' ? offered.values : undefined,
    value, schema: selection, reason, change: (next) => { written.push(next); } });
  return { model, written, part: (id: string) => model.parts!.find((part) => part.id === `selection.${id}`)! };
}

// Catches a value picker that offers another coordinate's members, or a coordinate written without the value the
// setting requires with it.
test('a coordinate value offers the chosen coordinate\'s members and writes a new coordinate only with its value', async () => {
  const { model, written } = baselineField({ coordinate: 'draw', value: 3 });
  expect(model.parts![1].type.kind).toBe('number');
  await model.parts![0].commit!({ kind: 'set', value: 'load' });
  const member = model.asDrafted!(partDraft('baseline')!).parts![1];
  expect(written).toEqual([]);
  expect(member.type).toMatchObject({ kind: 'choice', options: [{ label: 'Quiet' }, { label: 'Shifted' }] });
  await member.commit!({ kind: 'set', value: 'shift' });
  expect(written).toEqual([{ coordinate: 'load', value: 'shift' }]);
});

// Catches a coordinate known only at run that either refuses every value or invites a typed id.
test('a coordinate known only at run takes a typed number when numeric and offers nothing otherwise', () => {
  expect(baselineField({ coordinate: 'draw' }).model.parts![1].type.kind).toBe('number');
  expect(baselineField({ coordinate: 'entry' }).model.parts![1].type).toEqual({ kind: 'choice', options: [] });
});

// Catches a several-valued choice that reorders what is held (the order of inputs and outputs sets the matrix blocks),
// drops a held choice when another is added, or hides the held order.
test('a new choice is appended after those held, which are shown in their order', async () => {
  const written: JsonValue[] = [];
  render(<ValueField model={settingChoiceField({
    id: 'outputs', label: 'Outputs', kind: 'model_signals', several: true, listed, value: ['b', 'a'], schema: { property: {}, root: {} },
    change: (next) => { written.push(next); },
    choices: { kind: 'model_signals', choices: [{ value: 'a', label: 'Alpha' }, { value: 'b', label: 'Beta' }, { value: 'c', label: 'Gamma' }] },
  })} />);
  expect(screen.getAllByRole('listitem').map((item) => item.textContent)).toEqual(['1Beta', '2Alpha']);
  await userEvent.click(screen.getByRole('combobox', { name: 'Add Outputs' }));
  await userEvent.click(await screen.findByRole('option', { name: 'Gamma' }));
  await waitFor(() => expect(written).toEqual([['b', 'a', 'c']]));
});

// Catches a several-valued selection that keeps one value, loses its class, or writes a new coordinate with the old
// coordinate's values.
test('a values selection holds one coordinate and several of its values, a new coordinate only with its values', async () => {
  const { model, written, part } = selectionField({ kind: 'values', coordinate: 'load', values: ['quiet'] });
  await part('values').commit!({ kind: 'set', value: ['quiet', 'shift'] });
  expect(written).toEqual([{ kind: 'values', coordinate: 'load', values: ['quiet', 'shift'] }]);
  await part('coordinate').commit!({ kind: 'set', value: 'draw' });
  expect(written).toHaveLength(1);
  const values = model.asDrafted!(partDraft('selection')!).parts!.find((field) => field.id === 'selection.values')!;
  expect(values.value).toBeUndefined();
});

// Catches a class switch that writes a selection the Service refuses (a range or values without their coordinate, or
// with a coordinate only another class offers; values without any value), or a range bound that drops the coordinate.
test('a selection switched to another class is complete, and a range bound keeps its coordinate', async () => {
  const position = selectionField({ kind: 'position', from: 1 });
  await position.model.commit!({ kind: 'set', value: 'values' });
  await position.model.commit!({ kind: 'set', value: 'range' });
  expect(position.written).toEqual([{ kind: 'values', coordinate: 'load', values: ['quiet'] }, { kind: 'range', coordinate: 'draw' }]);
  expect(selectionField({ kind: 'range' }).part('coordinate').type).toEqual({ kind: 'choice', options: [{ value: 'draw', label: 'Draw' }] });
  const range = selectionField({ kind: 'range', coordinate: 'draw' });
  await range.part('minimum').commit!({ kind: 'text', text: '0.5' });
  await range.model.commit!({ kind: 'set', value: 'position' });
  expect(range.written).toEqual([{ kind: 'range', coordinate: 'draw', minimum: 0.5 }, { kind: 'position' }]);
});

// Catches a class that cannot be chosen, or is written incomplete and refused, while its dimension offers it no
// coordinate or only one whose values are known at run; or one that writes the class it replaces' bounds.
test('a class that cannot be completed yet is held unwritten until it is', async () => {
  const timed = selectionField({ kind: 'position', to: 4 }, undefined, {
    values: { kind: 'coordinate_value', coordinates: [{ value: 'draw', label: 'Draw', values: { kind: 'at_run', dtype: 'real' } }] },
  });
  await timed.model.commit!({ kind: 'set', value: 'range' });
  const range = timed.model.asDrafted!(partDraft('selection')!);
  expect([range.value, range.parts!.find((part) => part.id === 'selection.minimum')!.commit]).toEqual(['range', undefined]);
  await range.commit!({ kind: 'set', value: 'values' });
  const values = timed.model.asDrafted!(partDraft('selection')!);
  expect(timed.written).toEqual([]);
  await values.parts!.find((part) => part.id === 'selection.values')!.commit!({ kind: 'text', text: '0.5, 2' });
  expect(timed.written).toEqual([{ kind: 'values', coordinate: 'draw', values: [0.5, 2] }]);
  expect(partDraft('selection')).toBeUndefined();
});

// Catches run-time coordinate values that cannot be typed when numeric, that lose their units, that write text, a
// fraction of an integer coordinate or a refused entry, or that invite a typed id.
test('values of a coordinate known only at run are typed as numbers when numeric and offered nothing for an id', async () => {
  const typed = selectionField({ kind: 'values', coordinate: 'draw', values: [1] });
  expect(typed.part('values').label).toMatch(/\bm\b/);
  expect(await typed.part('values').commit!({ kind: 'text', text: '0.5, x' })).toBeTruthy();
  await typed.part('values').commit!({ kind: 'text', text: '0.5, 2' });
  expect(typed.written).toEqual([{ kind: 'values', coordinate: 'draw', values: [0.5, 2] }]);
  const steps = selectionField({ kind: 'values', coordinate: 'step', values: [1] });
  expect(await steps.part('values').commit!({ kind: 'text', text: '0.5' })).toBeTruthy();
  expect(steps.written).toEqual([]);
  expect(selectionField({ kind: 'values', coordinate: 'entry', values: ['a'] }).part('values').type).toEqual({ kind: 'choices', options: [] });
});

// Catches a Problem about one part of a selection that is drawn on another part, or on none.
test('a Problem about a part of a selection is drawn on that part', () => {
  const { part } = selectionField({ kind: 'range', coordinate: 'load' },
    (path) => path.join('/') === 'range/coordinate' ? 'Not numeric' : undefined);
  expect([part('coordinate').reason, part('minimum').reason]).toEqual(['Not numeric', undefined]);
});

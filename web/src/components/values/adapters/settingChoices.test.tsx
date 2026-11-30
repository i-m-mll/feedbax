// @vitest-environment jsdom
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, test } from 'vitest';
import type { JsonValue, StudioSettingChoices } from '@/generated/studioContracts';
import { ValueField } from '../ValueField';
import { partDraft } from '../partDrafts';
import { settingChoiceField } from './settingChoices';

afterEach(cleanup);

const baseline: StudioSettingChoices = {
  kind: 'coordinate_value',
  coordinates: [
    { value: 'load', label: 'Load bank', values: { kind: 'listed', values: [{ value: 'quiet', label: 'Quiet' }, { value: 'shift', label: 'Shifted' }] } },
    { value: 'draw', label: 'Draw', values: { kind: 'at_run', numeric: true } },
    { value: 'entry', label: 'Entry', values: { kind: 'at_run', numeric: false } },
  ],
};

function baselineField(value: JsonValue) {
  const written: JsonValue[] = [];
  const model = settingChoiceField({ id: 'baseline', label: 'Baseline', kind: 'coordinate_value', several: false, choices: baseline, value,
    change: (next) => { written.push(next); } });
  return { model, written };
}

// Catches a value picker that offers another coordinate's members, or a coordinate written without the value the
// setting requires with it.
test('a coordinate value offers the chosen coordinate\'s members and writes a new coordinate only with its value', async () => {
  const { model, written } = baselineField({ coordinate: 'draw', value: 3 });
  expect(model.parts![1].type.kind).toBe('number');
  await model.parts![0].commit!({ kind: 'set', value: 'load' });
  const member = model.draftParts!(partDraft('baseline')!)[1];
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
    id: 'outputs', label: 'Outputs', kind: 'model_signals', several: true, value: ['b', 'a'],
    change: (next) => { written.push(next); },
    choices: { kind: 'model_signals', choices: [{ value: 'a', label: 'Alpha' }, { value: 'b', label: 'Beta' }, { value: 'c', label: 'Gamma' }] },
  })} />);
  expect(screen.getAllByRole('listitem').map((item) => item.textContent)).toEqual(['1Beta', '2Alpha']);
  await userEvent.click(screen.getByRole('combobox', { name: 'Add Outputs' }));
  await userEvent.click(await screen.findByRole('option', { name: 'Gamma' }));
  await waitFor(() => expect(written).toEqual([['b', 'a', 'c']]));
});

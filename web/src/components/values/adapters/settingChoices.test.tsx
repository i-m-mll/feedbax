// @vitest-environment jsdom
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, expect, test } from 'vitest';
import type { JsonValue, StudioSettingChoices } from '@/generated/studioContracts';
import { ValueField } from '../ValueField';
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
  const model = settingChoiceField({ id: 'baseline', label: 'Baseline', kind: 'coordinate_value', choices: baseline, value,
    change: (next) => { written.push(next); } });
  return { model, written };
}

// Catches a value picker that offers another coordinate's members, or keeps a value the new coordinate does not have.
test('a coordinate value offers the chosen coordinate\'s members and a new coordinate drops the old value', () => {
  const { model, written } = baselineField({ coordinate: 'load', value: 'quiet' });
  const [coordinate, member] = model.parts!;
  expect(member.type).toMatchObject({ kind: 'choice', options: [{ label: 'Quiet' }, { label: 'Shifted' }] });
  void coordinate.commit!({ kind: 'set', value: 'draw' });
  expect(written).toEqual([{ coordinate: 'draw' }]);
});

// Catches a coordinate known only at run that either refuses every value or invites a typed id.
test('a coordinate known only at run takes a typed number when numeric and offers nothing otherwise', () => {
  expect(baselineField({ coordinate: 'draw' }).model.parts![1].type.kind).toBe('number');
  expect(baselineField({ coordinate: 'entry' }).model.parts![1].type).toEqual({ kind: 'choice', options: [] });
});

// Catches a several-valued choice that drops the values already held, or writes them out of the offered order.
test('checking one more of several choices keeps the others in offered order', async () => {
  const written: JsonValue[] = [];
  render(<ValueField model={settingChoiceField({
    id: 'over', label: 'Over', kind: 'dimensions', value: ['time'], change: (next) => { written.push(next); },
    choices: { kind: 'dimensions', choices: [{ value: 'trial', label: 'Trial' }, { value: 'time', label: 'Time' }] },
  })} />);
  await userEvent.click(screen.getByRole('checkbox', { name: 'Trial' }));
  await waitFor(() => expect(written).toEqual([['trial', 'time']]));
});

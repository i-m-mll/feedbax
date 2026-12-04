// @vitest-environment jsdom


import { render } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { expect, it, vi } from 'vitest';
import type { Commit, TrialView } from '../StudioTrialAuthoring';
import { ValidationTrials } from './ValidationTrials';

const view = {
  changedFrom: {}, fields: [], variables: [], families: {}, task_changed: [],
  problems: [{ code: 'structure', reason: 'missing', path: ['validation_trials', 'late', 'epoch_steps', 'prep'] }],
  task: {
    variables: { assigned: { label: 'Assigned', type: { base: 'real' }, value: 0 } },
    epochs: { prep: { label: 'Preparation', end: { kind: 'length', length: '4 st' } } },
    signals: {},
    validation_trials: {
      early: { label: 'Early', variables: { assigned: 1 }, epoch_steps: { prep: 1 } },
      late: { label: 'Late', variables: { assigned: 2 } },
    },
  },
} as unknown as TrialView;

it("puts a trial's missing value on its own cell, and typing there gives the trial that value", async () => {
  const commit = vi.fn<Commit>(async () => undefined);
  const { container } = render(<ValidationTrials view={view} commit={commit} select={() => undefined} />);
  const cell = (trial: string) => container.querySelector(`[data-trial="${trial}"] [data-cell="epoch_steps:prep"]`)!;
  expect(cell('early').querySelector('[data-field-problem]')).toBeNull();
  expect(cell('late').querySelector('[data-field-problem]')?.getAttribute('aria-description')).toBe('missing');
  await userEvent.type(cell('late').querySelector('input')!, '3{Enter}');
  expect(commit.mock.calls.map(([, change]) => change)).toEqual([
    { kind: 'task', edits: [{ op: 'add', path: '/validation_trials/late/epoch_steps', value: { prep: '3' } }] },
  ]);
});

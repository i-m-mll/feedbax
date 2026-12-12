// @vitest-environment jsdom

import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { ProjectSettingRows } from './StudioSettings';

function setDays(label: string, value: string) {
  const input = screen.getByRole('textbox', { name: label });
  fireEvent.change(input, { target: { value } });
  fireEvent.blur(input);
}

const rows = (settings: Record<string, unknown>) => {
  const change = vi.fn();
  render(<ProjectSettingRows settings={settings} defaultDays={14} defaultRemovedDays={3} steps={[]} change={change} />);
  return change;
};

it('writes a changed Keep Removed and drops it again at the default', () => {
  const change = rows({ keep_removed: 7 });
  setDays('Keep Removed', '30');
  expect(change).toHaveBeenLastCalledWith('Keep Removed', 'keep_removed', 30);
  setDays('Keep Removed', '3');
  expect(change).toHaveBeenLastCalledWith('Keep Removed', 'keep_removed', undefined);
});

it('writes nothing when the default is entered while none is stored', () => {
  const change = rows({});
  setDays('Keep Removed', '3');
  expect(change).not.toHaveBeenCalled();
});

it('keeps the two day settings apart', () => {
  const change = rows({});
  setDays('Keep Superseded', '30');
  expect(change).toHaveBeenLastCalledWith('Keep Superseded', 'keep_superseded', 30);
});

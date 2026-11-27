// @vitest-environment jsdom

import { render, screen } from '@testing-library/react';
import { expect, it } from 'vitest';
import { Select } from './Select';

const items = [{ value: 'a', label: 'Position' }, { value: 'b', label: 'Velocity' }] as const;

it('keeps the keyboard on a field whose mark comes and goes while it is focused', () => {
  const field = (trailing?: string) =>
    <Select aria-label="Signal" items={items} value="a" onValueChange={() => {}} trailing={trailing} />;
  const { rerender } = render(field());
  const trigger = screen.getByRole('combobox', { name: 'Signal' });
  trigger.focus();
  rerender(field('changed'));
  expect(document.activeElement).toBe(trigger);
  rerender(field());
  expect(document.activeElement).toBe(trigger);
});

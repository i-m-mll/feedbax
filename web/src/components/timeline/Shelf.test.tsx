// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react';
import { afterEach, expect, test } from 'vitest';
import { Shelf } from './Shelf';
import { timeText } from './timeText';

afterEach(cleanup);

test('shelf ticks read seconds alone, with the step count on hover', () => {
  const { container } = render(<Shelf rows={[]} duration={0.6} stepSeconds={0.01} time={0}
    onTimeChange={() => undefined} selected={[]} onSelect={() => undefined} />);
  const ticks = [...container.querySelectorAll<HTMLElement>('[data-shelf-tick]')];
  expect(ticks.map((tick) => tick.textContent)).toEqual(['0.0 s', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6']);
  expect(ticks.map((tick) => tick.dataset.appTip)).toEqual(['0 st', '10 st', '20 st', '30 st', '40 st', '50 st', '60 st']);
});

test('a time is shown without the float error of the steps it is a multiple of', () => {
  expect(timeText(3 * 0.1, 0.1, 'second')).toBe('0.3 s');
  expect(timeText(7 * 0.01, 0.01, 'second')).toBe('0.07 s');
});

test('a time reads the nearest whole step, not the one below it', () => {
  expect(timeText(0.3, 0.01, 'steps')).toBe('30 st');
});

test('a time with no Step to count reads seconds', () => {
  expect(timeText(0.25, undefined, 'steps')).toBe('0.25 s');
});

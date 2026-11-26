// @vitest-environment jsdom
import { act, cleanup, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';

let connection: typeof import('@/api/connection');
let StudioConnectionStatus: typeof import('./StudioConnectionStatus').StudioConnectionStatus;
const health = vi.fn<typeof fetch>();

beforeEach(async () => {
  vi.useFakeTimers();
  vi.stubGlobal('fetch', health);
  vi.resetModules();
  connection = await import('@/api/connection');
  ({ StudioConnectionStatus } = await import('./StudioConnectionStatus'));
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const elapse = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms));
const answers = () => health.mockImplementation(async () => new Response('{}'));
const refuses = () => health.mockRejectedValue(new TypeError('Failed to fetch'));

it('shows nothing while connected or within a second of a loss, then one steady alert until the window connects', async () => {
  answers();
  const { container } = render(<StudioConnectionStatus />);
  await elapse(500);
  act(() => connection.streamChanged(true));
  await elapse(5000);
  expect(container.childNodes).toHaveLength(0);

  act(() => connection.streamChanged(false));
  act(() => connection.serviceDidNotRespond());
  await elapse(500);
  act(() => connection.streamChanged(true));
  await elapse(5000);
  expect(container.childNodes).toHaveLength(0);

  // The service answers its health, but the event stream stays refused.
  act(() => connection.streamChanged(false));
  act(() => connection.serviceDidNotRespond());
  await elapse(500);
  expect(container.childNodes).toHaveLength(0);
  await elapse(600);
  const alert = screen.getByRole('alert');
  expect([...container.childNodes]).toEqual([alert]);
  expect(within(alert).getAllByRole('button')).toHaveLength(1);
  for (const retry of [refuses, answers, refuses, answers]) {
    retry();
    act(() => connection.retryConnection());
    act(() => connection.serviceDidNotRespond());
    await elapse(300);
    expect([...container.childNodes]).toEqual([alert]);
  }

  act(() => connection.serviceResponded());
  act(() => connection.streamChanged(true));
  expect(container.childNodes).toHaveLength(0);
});

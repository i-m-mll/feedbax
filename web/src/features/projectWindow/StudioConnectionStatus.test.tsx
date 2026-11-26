// @vitest-environment jsdom
import { act, cleanup, render, screen } from '@testing-library/react';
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

it('never says it is connecting, and shows a lost service steadily until the window connects again', async () => {
  render(<StudioConnectionStatus />);
  await elapse(5000);
  expect(screen.queryByRole('status')).toBeNull();
  expect(screen.queryByRole('alert')).toBeNull();

  act(() => connection.streamChanged(true));
  answers();
  act(() => connection.streamChanged(false));
  act(() => connection.serviceDidNotRespond());
  await elapse(5000);
  expect(screen.queryByRole('status')).toBeNull();
  expect(screen.queryByRole('alert')).toBeNull();

  act(() => connection.streamChanged(true));
  refuses();
  act(() => connection.streamChanged(false));
  act(() => connection.serviceDidNotRespond());
  await elapse(500);
  expect(screen.queryByRole('alert')).toBeNull();
  await elapse(1000);
  const alert = screen.getByRole('alert');
  for (const retry of [answers, refuses, answers, refuses]) {
    retry();
    act(() => connection.retryConnection());
    act(() => connection.serviceDidNotRespond());
    await elapse(300);
    expect(screen.getByRole('alert')).toBe(alert);
    expect(screen.queryByRole('status')).toBeNull();
  }

  answers();
  act(() => connection.serviceResponded());
  act(() => connection.streamChanged(true));
  expect(screen.queryByRole('alert')).toBeNull();
});

// @vitest-environment jsdom

import { expect, it, vi } from 'vitest';
import type { StudioJobCommand, StudioJobMessage } from './studioJobConnection';
import { watchProjectFolder } from './watchProjectFolder';

const makePort = vi.hoisted(() => vi.fn(() => ({
  onmessage: null as ((event: { data: StudioJobMessage }) => void) | null,
  postMessage: vi.fn<(message: StudioJobCommand) => void>(),
  close: vi.fn(),
})));

vi.mock('@/jobs/studioJobStream', () => ({ openJobPort: makePort }));
const at = (position: number, instance = 'backend') => ({ instance, position });

it('releases the folder port on pagehide and reopens it on pageshow', () => {
  const connected = vi.fn();
  const revision = vi.fn();
  const release = watchProjectFolder('reach', at(0), { connected, revision, readAgain: async () => at(0) });
  const value = {
    project_id: 'reach',
    revision: 'a'.repeat(64),
    presentation_revision: 'b'.repeat(64),
  };

  try {
    expect(makePort).toHaveBeenCalledOnce();
    const first = makePort.mock.results[0].value;
    const fromFirst = first.onmessage!;
    expect(first.postMessage).toHaveBeenCalledWith({ type: 'subscribe-folder', folderId: 'reach' });
    fromFirst({ data: { type: 'folder-connected' } });
    expect(connected).toHaveBeenCalledOnce();
    window.dispatchEvent(new Event('pagehide'));
    expect(first.postMessage).toHaveBeenLastCalledWith({ type: 'release' });
    expect(first.close).toHaveBeenCalledOnce();
    fromFirst({ data: { type: 'folder-revision', revision: value } });
    expect(revision).not.toHaveBeenCalled();

    window.dispatchEvent(new Event('pageshow'));
    const restored = makePort.mock.results[1].value;
    expect(restored.postMessage).toHaveBeenCalledWith({ type: 'subscribe-folder', folderId: 'reach' });
    restored.onmessage!({ data: { type: 'folder-connected' } });
    restored.onmessage!({ data: { type: 'folder-revision', revision: value } });
    expect(connected).toHaveBeenCalledTimes(2);
    expect(revision).toHaveBeenCalledWith(value);
  } finally {
    release();
  }
  expect(makePort.mock.results[1].value.close).toHaveBeenCalledOnce();
  window.dispatchEvent(new Event('pageshow'));
  expect(makePort).toHaveBeenCalledTimes(2);
});

it('opens at its read, ignores plan frames at or before it, and reads again when the stream asks', async () => {
  makePort.mockClear();
  const planStep = vi.fn();
  const readAgain = vi.fn(async () => at(2, 'restarted'));
  const release = watchProjectFolder('reach', at(5), { connected: vi.fn(), revision: vi.fn(), planStep, readAgain });
  try {
    const port = makePort.mock.results[0].value;
    expect(port.postMessage).toHaveBeenCalledWith({ type: 'read', cursor: at(5) });
    const compiled = (n: number) => ({ project_id: 'reach', n }) as never;
    port.onmessage!({ data: { type: 'plan-step', compiled: compiled(1), frame: at(5) } });
    port.onmessage!({ data: { type: 'plan-step', compiled: compiled(2), frame: at(6) } });
    port.onmessage!({ data: { type: 'plan-step', compiled: compiled(3), frame: at(6) } });
    expect(planStep.mock.calls).toEqual([[compiled(2)]]);

    port.onmessage!({ data: { type: 'read-again' } });
    await vi.waitFor(() => expect(port.postMessage).toHaveBeenLastCalledWith({ type: 'read', cursor: at(2, 'restarted') }));
    port.onmessage!({ data: { type: 'plan-step', compiled: compiled(4), frame: at(3, 'restarted') } });
    expect(planStep.mock.calls).toEqual([[compiled(2)], [compiled(4)]]);
  } finally {
    release();
  }
});

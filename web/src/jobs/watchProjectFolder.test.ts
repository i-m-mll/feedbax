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
  const documents = vi.fn();
  const projectReadAgain = vi.fn();
  const release = watchProjectFolder('reach', at(0), { documents, projectReadAgain, readAgain: async () => at(0) });
  const change = {
    project_id: 'reach',
    before: 'c'.repeat(64),
    revision: 'a'.repeat(64),
    presentation_revision: 'b'.repeat(64),
    files: [{ kind: 'document' as const, id: 'model' }],
  };

  try {
    expect(makePort).toHaveBeenCalledOnce();
    const first = makePort.mock.results[0].value;
    const fromFirst = first.onmessage!;
    expect(first.postMessage).toHaveBeenCalledWith({ type: 'subscribe-folder', folderId: 'reach' });
    fromFirst({ data: { type: 'project-read-again', change: { project_id: 'reach' } } });
    expect(projectReadAgain).toHaveBeenCalledOnce();
    window.dispatchEvent(new Event('pagehide'));
    expect(first.postMessage).toHaveBeenLastCalledWith({ type: 'release' });
    expect(first.close).toHaveBeenCalledOnce();
    fromFirst({ data: { type: 'documents', change, frame: at(1) } });
    expect(documents).not.toHaveBeenCalled();

    window.dispatchEvent(new Event('pageshow'));
    const restored = makePort.mock.results[1].value;
    expect(restored.postMessage).toHaveBeenCalledWith({ type: 'subscribe-folder', folderId: 'reach' });
    restored.onmessage!({ data: { type: 'documents', change: { ...change, project_id: 'other' }, frame: at(1) } });
    restored.onmessage!({ data: { type: 'documents', change, frame: at(1) } });
    expect(documents.mock.calls).toEqual([[change, at(1)]]);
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
  const release = watchProjectFolder('reach', at(5), { documents: vi.fn(), projectReadAgain: vi.fn(), planStep, readAgain });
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

import { afterEach, expect, it, vi } from 'vitest';
import type { StudioRunDetailsRead, StudioSavedTrainKey } from '@/generated/studioContracts';
import { readDetail } from './runDetails';

const key = (row: string): StudioSavedTrainKey => ({ variant: 'default', step: 'evaluate', row });

/** Stands in for the service: each `run-details` request, and what answers it with a detail of each run it asks. */
function service() {
  const requests: { rows: (string | undefined)[]; signal: AbortSignal; answer(): void }[] = [];
  vi.stubGlobal('fetch', vi.fn((_path: string, { body, signal }: { body: string; signal: AbortSignal }) => new Promise((resolve, reject) => {
    const { keys } = JSON.parse(body) as StudioRunDetailsRead;
    signal.addEventListener('abort', () => reject(signal.reason));
    requests.push({
      rows: keys.map(({ row }) => row), signal,
      answer: () => resolve(Response.json({ runs: keys.map((run) => ({ key: run })) })),
    });
  })));
  return requests;
}

const read = (row: string, signal: AbortSignal) => readDetail('project', 'a'.repeat(64), key(row), signal);

afterEach(() => vi.unstubAllGlobals());

// Catches a run that leaves the window taking the detail of one still shown with it.
it('keeps a joined request for the runs still shown, and aborts it when none is', async () => {
  const requests = service();
  const [first, second, third] = [new AbortController(), new AbortController(), new AbortController()];
  const kept = read('second', second.signal);
  const left = read('first', first.signal);
  const last = Promise.allSettled([read('third', third.signal)]);
  await vi.waitFor(() => expect(requests.map(({ rows }) => rows)).toEqual([['second', 'first', 'third']]));
  first.abort();
  third.abort();
  expect(requests[0].signal.aborted).toBe(false);
  requests[0].answer();
  await expect(kept).resolves.toMatchObject({ run: { key: key('second') } });
  await expect(left).rejects.toBe(first.signal.reason);
  await last;

  const [fourth, fifth] = [new AbortController(), new AbortController()];
  const gone = Promise.allSettled([read('fourth', fourth.signal), read('fifth', fifth.signal)]);
  await vi.waitFor(() => expect(requests).toHaveLength(2));
  fourth.abort();
  expect(requests[1].signal.aborted).toBe(false);
  fifth.abort();
  expect(requests[1].signal.aborted).toBe(true);
  expect((await gone).map(({ status }) => status)).toEqual(['rejected', 'rejected']);
});

// Catches a request for runs that left the window before it was sent.
it('sends nothing for a run that has left before the joined request is sent', async () => {
  const requests = service();
  const [first, second] = [new AbortController(), new AbortController()];
  const left = Promise.allSettled([read('first', first.signal)]);
  const kept = read('second', second.signal);
  first.abort();
  await vi.waitFor(() => expect(requests.map(({ rows }) => rows)).toEqual([['second']]));
  requests[0].answer();
  await kept;
  await left;

  const alone = new AbortController();
  const none = read('first', alone.signal);
  alone.abort();
  await expect(none).rejects.toBe(alone.signal.reason);
  expect(requests).toHaveLength(1);
});

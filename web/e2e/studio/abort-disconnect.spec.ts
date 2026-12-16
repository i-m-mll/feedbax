import { devices } from '@playwright/test';
import { randomUUID } from 'node:crypto';
import { expect, test } from './fixtures/studio';

/** Needs the WebKit that Playwright installs: `bun --bun playwright install webkit`. */
test.use({ ...devices['Desktop Safari'], studioBackend: 'aborts' });

declare global {
  interface Window {
    probe: { stop(): void; ended: Promise<string> };
  }
}

/**
 * A page read it aborts reaches the backend as a client disconnect (an ASGI `http.disconnect`), which is what the order
 * of work in `feedbax/keeping.py` relies on to drop a read whose window has moved on. `fixtures/abort_probe_backend.py`
 * says what the probe route reports.
 */
test('an aborted page read reaches the backend as a disconnect @slow', async ({ page, studio, browserName }) => {
  expect(browserName).toBe('webkit');
  const [aborted, kept] = [randomUUID(), randomUUID()];
  const states = async () => await (await fetch(`${studio.origin}/api/_probe/state`)).json() as Record<string, string>;
  await page.goto('/api/health');
  await page.evaluate(([key, other]) => {
    const abort = new AbortController();
    const outcome = (read: Promise<Response>) => read.then(() => 'answered', (error: Error) => error.name);
    window.probe = { stop: () => abort.abort(), ended: outcome(fetch(`/api/_probe/hold/${key}`, { signal: abort.signal })) };
    void outcome(fetch(`/api/_probe/hold/${other}`));
  }, [aborted, kept]);
  await expect.poll(states).toMatchObject({ [aborted]: 'waiting', [kept]: 'waiting' });

  await page.evaluate(() => window.probe.stop());
  expect(await page.evaluate(() => window.probe.ended)).toBe('AbortError');
  // The read left alone is still held at the backend when the aborted one has gone, so the probe tells them apart.
  await expect.poll(states).toMatchObject({ [aborted]: 'disconnected', [kept]: 'waiting' });

  await fetch(`${studio.origin}/api/_probe/release/${kept}`, { method: 'POST' });
  await expect.poll(states).toMatchObject({ [aborted]: 'disconnected', [kept]: 'answered' });
});

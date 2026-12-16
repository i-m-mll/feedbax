import { devices } from '@playwright/test';
import { execFileSync, spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { expect, repo, test } from './fixtures/studio';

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

/**
 * The same, from the window of the desktop shell, whose webview is the system's WebKit. `FEEDBAX_STUDIO_SHELL` names a
 * fixture app: a staged build of the commit (`desktop/README.md`, "Fixtures"; `--signing-identity -` signs it ad hoc)
 * cloned to `~/.feedbax-fixtures/<name>/Feedbax Studio.app`, its own fixture home, with no installation. The shell is
 * opened in the background and its Service is `fixtures/shell_service.py`, which gives the shell this Studio's window,
 * whose home page holds and aborts the reads itself. Remove the fixture's folder afterwards.
 */
test('an aborted page read reaches the backend as a disconnect in the desktop shell @slow', async ({ studio }) => {
  const app = process.env.FEEDBAX_STUDIO_SHELL;
  test.skip(app === undefined, 'FEEDBAX_STUDIO_SHELL names no fixture app');
  const contents = join(app!, 'Contents');
  const { resources: { python } } = JSON.parse(readFileSync(join(contents, 'Resources', 'release.json'), 'utf8'));
  const paths = JSON.parse(execFileSync(join(contents, python), ['-I', '-B', '-m', 'feedbax.desktop', '--contents', contents, 'paths'], {
    env: { PATH: '/usr/bin:/bin' },
  }).toString()) as { service_socket: string; release: string };
  const service = spawn(join(repo, '.venv', 'bin', 'python'), [
    '-B', '-m', 'web.e2e.studio.fixtures.shell_service', '--socket', paths.service_socket, '--release', paths.release,
    '--contents', contents, '--control', studio.control,
  ], { cwd: repo, stdio: 'inherit' });
  try {
    await expect.poll(() => existsSync(paths.service_socket), { message: 'the stand-in Service listens' }).toBe(true);
    execFileSync('open', ['-g', app!]);
    await expect.poll(async () => await (await fetch(`${studio.origin}/api/_probe/state`)).json(), { timeout: 60_000 })
      .toMatchObject({ aborted: 'disconnected', kept: 'waiting' });
  } finally {
    spawn('pkill', ['-f', `${contents}/MacOS/feedbax-studio`]);
    service.kill('SIGTERM');
  }
});

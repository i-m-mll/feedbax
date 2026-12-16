import { devices } from '@playwright/test';
import { execFileSync, spawn } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { expect, repo, test } from './fixtures/studio';

/** Needs the WebKit that Playwright installs: `bun --bun playwright install webkit`. */
test.use({ ...devices['Desktop Safari'], studioBackend: 'aborts' });

/**
 * Drives the probe's home page, once `origin` serves it to a window, through its aborts, and checks what reached the
 * backend: the read it aborted there as a disconnect, and the read asked last, which waited in the browser behind reads
 * that nothing answers. Those hold every connection unless the abort takes them out of the browser's queue.
 */
async function abortsReachBackend(origin: string, opening?: number) {
  const states = async () => await (await fetch(`${origin}/api/_probe/state`)).json() as Record<string, string>;
  const release = (key: string) => fetch(`${origin}/api/_probe/release/${key}`, { method: 'POST' });
  await expect.poll(states, { timeout: opening }).toMatchObject({ cue: 'waiting', aborted: 'waiting', kept: 'waiting', 'queued-0': 'waiting' });
  expect(await states(), 'The last read waits in the browser').not.toHaveProperty('last');

  await release('cue');
  await expect.poll(states).toMatchObject({ cue: 'answered', aborted: 'disconnected', kept: 'waiting', last: 'waiting' });
  const queued = Object.entries(await states()).filter(([key]) => key.startsWith('queued-'));
  expect(queued.length, 'Most of the queued reads never reached the backend').toBeLessThan(10);

  await release('kept');
  await expect.poll(states).toMatchObject({ aborted: 'disconnected', kept: 'answered', last: 'waiting' });
}

/**
 * A page read it aborts reaches the backend as a client disconnect (an ASGI `http.disconnect`), which is what the order
 * of work in `feedbax/keeping.py` relies on to drop a read whose window has moved on, and a read that the browser still
 * queues never reaches it. `fixtures/abort_probe_backend.py` says what the probe's page and route do.
 */
test('an aborted page read reaches the backend as a disconnect, or not at all @slow', async ({ page, studio, browserName }) => {
  expect(browserName).toBe('webkit');
  await page.goto('/');
  await abortsReachBackend(studio.origin);
  await expect(page).toHaveTitle('AbortError');
});

/**
 * The same, from the window of the desktop shell, whose webview is the system's WebKit. `FEEDBAX_STUDIO_SHELL` names a
 * fixture app: a staged build of the commit (`desktop/README.md`, "Fixtures"; `--signing-identity -` signs it ad hoc)
 * cloned to `~/.feedbax-fixtures/<name>/Feedbax Studio.app`, its own fixture home, with no installation. The shell is
 * opened in the background and its Service is `fixtures/shell_service.py`, which gives the shell this Studio's window,
 * whose home page holds and aborts the reads itself. Remove the fixture's folder afterwards.
 */
test('an aborted page read reaches the backend as a disconnect, or not at all, in the desktop shell @slow', async ({ studio }) => {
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
    await abortsReachBackend(studio.origin, 60_000);
  } finally {
    spawn('pkill', ['-f', `${contents}/MacOS/feedbax-studio`]);
    service.kill('SIGTERM');
  }
});

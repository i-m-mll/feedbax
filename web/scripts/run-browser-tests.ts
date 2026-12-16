import { join } from 'node:path';
import { recordFolder, type DurationRecord, type ReporterRecord } from '../e2e/studio/durations';

const allowed = [
  'PATH',
  'TMPDIR',
  'LANG',
  'CI',
  'PLAYWRIGHT_BROWSERS_PATH',
  'PLAYWRIGHT_JSON_OUTPUT_FILE',
  'FEEDBAX_E2E_PORT',
  'FEEDBAX_STUDIO_E2E_WORKERS',
  'FEEDBAX_STUDIO_TIER',
  'FEEDBAX_STUDIO_TRACE',
  'FEEDBAX_STUDIO_CPU_THROTTLE',
  'FEEDBAX_STUDIO_E2E_PYTHON',
  'FEEDBAX_STUDIO_SHELL',
  'FEEDBAX_EDIT_PROFILE_PROJECT',
  'FEEDBAX_EDIT_PROFILE_EDITS',
  'FEEDBAX_EDIT_PROFILE_ROUNDS',
  'FEEDBAX_EDIT_PROFILE_PACE',
  'FEEDBAX_EDIT_PROFILE_REPORT',
] as const;

const env: Record<string, string> = { FEEDBAX_BROWSER_TEST_RUNNER: '1' };
for (const name of allowed) {
  const value = process.env[name];
  if (value !== undefined) env[name] = value;
}

// Each run serves the gallery suite on a port of its own, so that concurrent runs do not collide.
if (env.FEEDBAX_E2E_PORT === undefined) {
  const probe = Bun.listen({ hostname: '127.0.0.1', port: 0, socket: { data() {} } });
  env.FEEDBAX_E2E_PORT = String(probe.port);
  probe.stop(true);
}

const args = process.argv.slice(2);
const studioConfig = 'playwright.studio.config.ts';
const studio = args.includes(studioConfig) || args.includes(`--config=${studioConfig}`);
const folder = recordFolder(import.meta.dir);
const pending = join(folder, `pending-${process.pid}.json`);
if (studio) env.FEEDBAX_STUDIO_RECORD = pending;

const started = new Date();
const runner = Bun.spawn(
  [process.execPath, '--no-env-file', '--bun', 'playwright', 'test', ...args],
  { env, stdin: 'inherit', stdout: 'inherit', stderr: 'inherit' },
);
const exitCode = await runner.exited;
process.exitCode = exitCode;

if (studio) {
  const file = Bun.file(pending);
  if (!await file.exists()) {
    console.error('No duration record: the run replaced the configured reporters or ended before it reported.');
  } else {
    const tier = process.env.FEEDBAX_STUDIO_TIER ?? 'iteration';
    const whole = args.length === 2 && args[0] === '--config';
    const record: DurationRecord = {
      tier,
      whole,
      args,
      started: started.toISOString(),
      wallSeconds: Math.round((Date.now() - started.getTime()) / 100) / 10,
      exitCode,
      ...await file.json() as ReporterRecord,
    };
    const text = JSON.stringify(record);
    await Bun.write(join(folder, 'latest.json'), text);
    if (whole) await Bun.write(join(folder, `whole-${tier}.json`), text);
    await file.delete();
    console.log(`Studio browser run: ${record.wallSeconds} s on ${record.workers} workers; record in ${folder}`);
  }
}

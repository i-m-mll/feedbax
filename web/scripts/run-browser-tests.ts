import { join } from 'node:path';
import cost from '../admit.toml';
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

const web = join(import.meta.dir, '..');
const tier = process.env.FEEDBAX_STUDIO_TIER ?? 'iteration';
const ADMIT_REFUSED = 75;

/** How many tests Playwright selects for `args`, from its listing of them. */
function selectedTests(): number {
  const listing = Bun.spawnSync(
    [process.execPath, '--no-env-file', '--bun', 'playwright', 'test', ...args, '--list', '--reporter=json'],
    { cwd: web, env: { ...env, FEEDBAX_STUDIO_E2E_WORKERS: '1' }, stderr: 'inherit' },
  );
  if (listing.exitCode !== 0) throw new Error(`Listing the selected Studio browser tests failed with ${listing.exitCode}.`);
  type Listed = { specs: { tests: unknown[] }[]; suites?: Listed[] };
  const count = (suite: Listed): number =>
    suite.specs.reduce((sum, spec) => sum + spec.tests.length, 0) + (suite.suites ?? []).reduce((sum, child) => sum + count(child), 0);
  return (JSON.parse(listing.stdout.toString()) as { suites: Listed[] }).suites.reduce((sum, suite) => sum + count(suite), 0);
}

/**
 * Leases this process's workers from `admit`, booked at web/admit.toml's memory per worker, and returns the grant.
 * The run wants admit.toml's workers, exactly FEEDBAX_STUDIO_E2E_WORKERS when set, one in the release tier, and never
 * more than it has tests. A refusal is a wait that `admit` bounded, so it asks again. The lease ends with this process.
 */
function lease(): number {
  const exact = tier === 'release' ? 1 : env.FEEDBAX_STUDIO_E2E_WORKERS === undefined ? undefined : Number(env.FEEDBAX_STUDIO_E2E_WORKERS);
  const want = Math.max(1, Math.min(exact ?? cost.want, selectedTests()));
  const command = [
    'admit', 'acquire', '--pid', String(process.pid), '--want', String(want), '--min', String(Math.min(exact ?? cost.min, want)),
    '--cmd', ['run-browser-tests', ...args].join(' '), '--json',
  ];
  for (;;) {
    const result = Bun.spawnSync(command, { cwd: web, stderr: 'inherit' });
    if (result.exitCode === 0) return (JSON.parse(result.stdout.toString()) as { workers: number }).workers;
    if (result.exitCode !== ADMIT_REFUSED) throw new Error(`admit acquire failed with ${result.exitCode}.`);
  }
}

const leased = studio && !args.includes('--list');
if (studio) env.FEEDBAX_STUDIO_E2E_WORKERS = leased ? String(lease()) : '1';

const started = new Date();
const runner = Bun.spawn(
  [process.execPath, '--no-env-file', '--bun', 'playwright', 'test', ...args],
  { env, stdin: 'inherit', stdout: 'inherit', stderr: 'inherit' },
);
const exitCode = await runner.exited;
process.exitCode = exitCode;
if (leased && Bun.spawnSync(['admit', 'release', '--pid', String(process.pid)], { stderr: 'inherit' }).exitCode !== 0) {
  throw new Error('admit release failed.');
}

if (studio) {
  const file = Bun.file(pending);
  if (!await file.exists()) {
    console.error('No duration record: the run replaced the configured reporters or ended before it reported.');
  } else {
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

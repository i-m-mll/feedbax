import { join, resolve } from 'node:path';
import { recordFolder, testKey, type DurationRecord } from '../e2e/studio/durations';

// `@slow` keeps a Studio browser test out of the iteration tier. It follows the last whole run of every tier: a test
// whose own time was over `takes` seconds, or that needs a Studio of its own, has it; one under `loses` seconds that
// shares its worker's Studio does not. Between the two either is right, so that a loaded run does not flip a tag.
const takes = 5;
const loses = 2;

const web = resolve(import.meta.dir, '..');
const recordFile = Bun.file(join(recordFolder(web), 'whole-all.json'));
if (!await recordFile.exists()) {
  console.log('check-slow-tags: no whole run of `bun run test:studio:all` is recorded yet; nothing to check.');
  process.exit(0);
}
const record = await recordFile.json() as DurationRecord;
const measured = new Map(record.tests
  .filter((test) => test.status === 'passed' && test.project === 'interface')
  .map((test) => [testKey(test.file, test.title), test]));

type Spec = { title: string; file: string; line: number; tags: string[] };
type ListedSuite = { title: string; specs: Spec[]; suites?: ListedSuite[] };
const listing = Bun.spawnSync(
  [process.execPath, '--no-env-file', '--bun', 'playwright', 'test', '--config', 'playwright.studio.config.ts', '--list', '--reporter=json'],
  { cwd: web, env: { PATH: process.env.PATH!, FEEDBAX_BROWSER_TEST_RUNNER: '1', FEEDBAX_STUDIO_TIER: 'all', FEEDBAX_STUDIO_E2E_WORKERS: '1' } },
);
if (listing.exitCode !== 0) throw new Error(`Listing the Studio browser tests failed:\n${listing.stderr.toString()}`);
const { suites } = JSON.parse(listing.stdout.toString()) as { suites: ListedSuite[] };

const errors: string[] = [];
const visit = (suite: ListedSuite, titles: string[]) => {
  for (const spec of suite.specs) {
    const test = measured.get(testKey(spec.file, [...titles, spec.title].join(' › ')));
    if (test === undefined) continue;
    const slow = spec.tags.includes('slow');
    const where = `e2e/studio/${spec.file}:${spec.line} (${test.seconds} s${test.ownStudio ? ', own Studio' : ''})`;
    if (!slow && (test.seconds > takes || test.ownStudio)) errors.push(`${where} takes @slow`);
    if (slow && test.seconds < loses && !test.ownStudio) errors.push(`${where} loses @slow`);
  }
  for (const child of suite.suites ?? []) visit(child, [...titles, child.title]);
};
for (const file of suites) visit(file, []);

if (errors.length) {
  console.error(`@slow differs from the whole run of ${record.started}:\n${errors.join('\n')}`);
  process.exit(1);
}

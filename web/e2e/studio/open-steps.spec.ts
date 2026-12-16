import { existsSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { expect, test } from './fixtures/studio';
import { runProjectFixture } from './fixtures/canonicalTrain';
import { followRequests, openStep } from './fixtures/openedSteps';

/** What the backend logged of it, as `fixtures/timed_backend.py` describes. */
type Served = { id: number; arrived: number; ended: number; cpu: number };

test.use({ studioBackend: 'timed' });

/**
 * `scripts/edit_profile.py --part steps` runs this on a project and reads `FEEDBAX_EDIT_PROFILE_REPORT`. Without one it
 * opens the fixture's steps. Nothing is compared with a budget: it fails when the last step opened is never answered.
 */
test('times each request of steps opened one after another @responsiveness', async ({ page, studio }, info) => {
  test.setTimeout(1_800_000);
  const { FEEDBAX_EDIT_PROFILE_PROJECT: source, FEEDBAX_EDIT_PROFILE_REPORT: report } = process.env;
  const pace = Number(process.env.FEEDBAX_EDIT_PROFILE_PACE ?? 250);
  const { project, steps: kinds } = JSON.parse(source
    ? await runProjectFixture('web.e2e.studio.fixtures.edit_profile', 'copy', studio.home, source)
    : await runProjectFixture('web.e2e.studio.fixtures.edit_profile', 'seed', studio.home, 'opened')) as { project: string; steps: Record<string, string> };
  await page.addInitScript(followRequests, false);
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await expect(page.locator('[data-map-card]').first()).toBeVisible({ timeout: 90_000 });
  const steps = Object.entries(kinds);
  // A group's card stands for its steps until it is expanded, and may hold other groups.
  await expect(async () => {
    const closed = page.locator('[role=tree] button[data-command-id="collapseGroup"][aria-pressed="true"]').first();
    if (await closed.count()) await closed.evaluate((button: HTMLElement) => button.click());
    expect(await page.locator('[data-map-step] button[data-canvas-focus]').count()).toBe(steps.length);
  }).toPass({ intervals: [500], timeout: 60_000 });
  // The steps are opened once the plan is compiled, so that what a request waits for is the other requests.
  await expect(page.locator('[data-map-canvas] [aria-busy="true"]')).toHaveCount(0, { timeout: 180_000 });
  const started = Date.now();
  for (const [id, kind] of steps) {
    const due = Date.now() + pace;
    await openStep(page, id, kind);
    await page.waitForTimeout(Math.max(0, due - Date.now()));
  }
  const opening = (Date.now() - started) / 1000;
  await page.waitForFunction(() => window.openedSteps.asked.every(({ answered, abandoned }) => answered ?? abandoned), undefined, { timeout: 900_000 });
  const asked = await page.evaluate(() => window.openedSteps.asked);
  const log = join(studio.home, 'requests.jsonl');
  const served = async () => existsSync(log)
    ? (await readFile(log, 'utf8')).trimEnd().split('\n').map((line) => JSON.parse(line) as Served) : [];
  // A request the page gave up may still be at work; one it gave up before it was sent never arrives.
  let before = -1;
  await expect.poll(async () => {
    const ended = (await served()).length;
    const same = ended === before;
    before = ended;
    return same && asked.filter(({ answered }) => answered).length <= ended;
  }, { timeout: 900_000, intervals: [5_000] }).toBe(true);
  const work = new Map((await served()).map((each) => [each.id, each]));
  const result = { pace: pace / 1000, steps: steps.length, opening, requests: asked.map((each) => ({ ...work.get(each.id), ...each })) };
  expect(result.requests.filter(({ answered }) => answered).length).toBeGreaterThan(0);
  await page.close();
  await info.attach('open-steps', { body: JSON.stringify(result, null, 2), contentType: 'application/json' });
  if (report) await writeFile(report, JSON.stringify(result));
});

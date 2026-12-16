import { expect, test } from './fixtures/studio';
import type { StudioRunDetailsRead } from '../../src/generated/studioContracts';
import { mapCard, runProjectFixture } from './fixtures/canonicalTrain';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';

const module = 'web.e2e.studio.fixtures.noticed_train';

// Catches a window whose status reads no longer carry the notice and that never reads it for a shown Train run, so a
// result made under another install loses what differs; or one that reads it for runs it does not show.
test("a shown Train run's result lists what differs in the install that made it", { tag: '@slow' }, async ({ page, studio }) => {
  test.setTimeout(300_000);
  const name = 'run-notice';
  const project: string = JSON.parse(await runProjectFixture(module, 'seed', studio.home, name));
  const distribution: string = JSON.parse(await runProjectFixture(module, 'results', studio.home, name));
  const asked = new Set<string>();
  page.on('request', (sent) => {
    if (sent.method() !== 'POST' || !new URL(sent.url()).pathname.endsWith('/run-details')) return;
    for (const { step } of (sent.postDataJSON() as StudioRunDetailsRead).keys) asked.add(step);
  });
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  // The window opens on the project's first step, the Evaluate, whose run it shows and reads until the Train's is chosen.
  await expect.poll(() => [...asked]).toEqual(['evaluate-0']);
  asked.clear();
  await mapCard(page, 'train-0').locator('[data-result-run]').click();
  const reasons = page.getByRole('list', { name: studioName('reason'), exact: true });
  await expect(reasons).toContainText(`${distribution} 0.0.1 →`);
  await expect(page.getByRole('img', { name: studioRunStatus('stale'), exact: true })).toHaveCount(0);
  expect([...asked]).toEqual(['train-0']);
});

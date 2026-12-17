import { expect, test } from './fixtures/studio';
import { fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { stepKeys } from './fixtures/stored';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { windowInspector } from './fixtures/page';

// Catches editor reads of steps the window has not shown, whose cost grows with the project, and a step read again
// each time it is shown.
test('a step\'s editor is read when the step is first shown, and not again at the same revision', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('hold-campaign-files'));
  const reads: string[] = [];
  let answered = 0;
  const isRead = (url: string) => {
    const path = new URL(url).pathname;
    return ['readTrialAuthoring', 'readTrainAuthoring', 'readTrainFields', 'prepareTrainStart'].some((id) => path === `${projectPath}/op/${id}`);
  };
  page.on('request', (sent) => {
    if (!isRead(sent.url())) return;
    const body = sent.postDataJSON() as { step?: string; run: { step: string } };
    reads.push(body.step ?? body.run.step);
  });
  page.on('requestfinished', (sent) => { if (isRead(sent.url())) answered += 1; });
  const definition = windowInspector(page)
    .getByRole('region', { name: studioName('definition'), exact: true });
  /** Waits for `step` to be shown with every read answered, since leaving a step abandons a read in flight. */
  const shown = async (step: string) => {
    await expect(mapStep(page, step)).toHaveAttribute('aria-current', 'step');
    await expect(definition).toBeVisible();
    await expect(page.locator('[aria-busy="true"]')).toHaveCount(0);
    await expect.poll(() => reads.length - answered).toBe(0);
  };

  const [first, second] = stepKeys(snapshot);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await shown(first);
  expect(new Set(reads), 'Only the shown step is read on open').toEqual(new Set([first]));

  await mapStep(page, second).click();
  await expect.poll(() => new Set(reads)).toEqual(new Set([first, second]));
  await shown(second);

  const before = reads.length;
  await mapStep(page, first).click();
  await shown(first);
  expect(reads.slice(before), 'A step shown again is not read again').toEqual([]);
});

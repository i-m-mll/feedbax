import { expect, test } from './fixtures/studio';
import { mapCard, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { windowInspector } from './fixtures/page';

test('a step outside its group frame is named by its path, and its card inside the frame by its label', async ({ page, studio }) => {
  const projectId: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-step-names', studio.home, 'step-names',
  ));
  const inspector = windowInspector(page);

  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await expect(mapCard(page, 'slow_train').locator('[data-step-name]')).toHaveText(studioName('train'));

  await mapStep(page, 'baseline').click();
  const subject = inspector.getByRole('combobox', { name: studioName('subject'), exact: true }).first();
  await expect(subject).toHaveText('Slow / Train');
  await subject.click();
  await expect(page.getByRole('option', { name: 'Fast / Train', exact: true })).toBeVisible();
  await expect(page.getByRole('option', { name: 'Slow / Train', exact: true })).toBeVisible();
  await page.keyboard.press('Escape');

  await mapStep(page, 'slow_train').click();
  await expect(inspector.getByRole('heading', { name: 'Slow / Train', exact: true })).toBeVisible();
});

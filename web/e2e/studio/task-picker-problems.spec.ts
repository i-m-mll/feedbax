import { expect, test } from './fixtures/studio';
import { mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { taskPickerUntargeted } from './fixtures/seeds/taskPickerProblems';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { tab } from './fixtures/page';

// Catches a Task in the picker marked with another Task's problem, or left unmarked when it leaves the Model's
// target input unfed.
test("the Task picker marks only the Task that leaves the Model's input unfed", async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await taskPickerUntargeted());

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'task').click();
  const picker = page.locator('.studio-window-slot__header').getByRole('button', { name: /^Task Document / });
  await expect(picker).toHaveText('Simple reaches', { timeout: 30_000 });
  await picker.click();
  const items = page.getByRole('menu', { name: studioName('taskDocument'), exact: true }).getByRole('menuitemradio');
  await expect(items.filter({ hasText: 'Untargeted' }).getByRole('img', { name: 'Leaves target_pos unfed' })).toHaveCount(1);
  await expect(items.getByRole('img', { name: /unfed$/ })).toHaveCount(1);
});

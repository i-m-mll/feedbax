import { expect, test } from './fixtures/studio';
import { mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { taskPickerUntargeted } from './fixtures/seeds/taskPickerProblems';

test.use({ viewport: { width: 1440, height: 900 } });

// Catches a Task in the picker marked with another Task's problem, or left unmarked when it leaves the Model's
// target input unfed.
test("the Task picker marks only the Task that leaves the Model's input unfed", async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await taskPickerUntargeted());

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Task', exact: true }).click();
  const picker = page.locator('.studio-window-slot__header').getByRole('button', { name: /^Task Document / });
  await expect(picker).toHaveText('Simple reaches', { timeout: 30_000 });
  await picker.click();
  const items = page.getByRole('menu', { name: 'Task Document', exact: true }).getByRole('menuitemradio');
  await expect(items.filter({ hasText: 'Untargeted' }).getByRole('img', { name: 'Leaves target_pos unfed' })).toHaveCount(1);
  await expect(items.getByRole('img', { name: /unfed$/ })).toHaveCount(1);
});

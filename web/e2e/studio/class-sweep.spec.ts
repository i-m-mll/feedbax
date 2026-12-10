import { expect, test } from './fixtures/studio';
import { authorLearningRateSweep, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { pick } from './fixtures/controls';
import { classSweepAdamB1 } from './fixtures/seeds/classSweep';
import { studioName } from '../../src/components/activity/studioVocabulary';

test('an optimizer swept with its classes crosses the learning rate, and a member selects its runs and parameters', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await classSweepAdamB1());
  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  const table = page.getByRole('table', { name: studioName('runs') });
  const optimizer = page.getByRole('region', { name: 'Optimizer', exact: true });
  const picker = optimizer.getByRole('combobox', { name: 'Optimizer', exact: true });
  const b1 = optimizer.getByRole('textbox', { name: 'B1', exact: true });

  await authorLearningRateSweep(page.getByRole('region', { name: 'Learning Rate field', exact: true }));
  await optimizer.getByRole('button', { name: 'Optimizer kind: Value', exact: true }).click();
  await page.getByRole('menuitemradio', { name: studioName('sweep'), exact: true }).click();
  await expect(optimizer.getByRole('button', { name: 'Optimizer kind: Sweep', exact: true })).toBeVisible();
  await pick(picker, 'SGD');

  await expect(table).toHaveAttribute('aria-rowcount', '7');
  for (const name of ['Optimizer', 'Learning Rate']) await expect(table.getByRole('columnheader', { name, exact: true })).toBeVisible();
  await expect(table.getByRole('cell', { name: 'SGD', exact: true })).toHaveCount(3);
  await expect(picker).toHaveAttribute('placeholder', 'Adam, SGD');
  await expect(optimizer.getByRole('region', { name: 'Learning Rate field', exact: true })).toBeVisible();
  await expect(b1).toHaveCount(0);

  await optimizer.getByRole('button', { name: 'Select Optimizer Adam', exact: true }).click();
  await expect(b1).toHaveValue('0.8');
});

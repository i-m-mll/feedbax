import { expect, test } from './fixtures/studio';
import { fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { windowInspector } from './fixtures/page';

// Catches the package's sentence printed under the field again, a field without the mark, the package listed once per
// run that needs it, and a mark that does not reveal the package's Problem.
test('a Method from an unavailable package carries a mark that reveals the package\'s one Problem', { tag: '@jobs' }, async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await fixture('package-method-files'));
  const inspector = windowInspector(page);
  const problems = page.getByRole('dialog', { name: studioName('problems'), exact: true });

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  const mark = inspector.getByRole('button', { name: studioName('problem'), exact: true });
  await expect(mark).toHaveCount(1);
  await expect(inspector.getByRole('alert')).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Problems 1', exact: true })).toBeVisible();

  await mark.click();
  await expect(problems.getByRole('listitem')).toHaveCount(1);
  await expect(problems.getByRole('listitem')).toContainText('absent_package');
});

import { expect, test } from './fixtures/studio';
import { enter, mapStep, seedManagedProject, sweepLabel, mapCard } from './fixtures/canonicalTrain';
import { pythonSeeds } from './fixtures/seeds/registry';
import { studioName } from '../../src/components/activity/studioVocabulary';

// Catches an Evaluate whose Trials take no sweep, whose sweep is not crossed with the runs it evaluates, or whose
// Trials editor is lost once its step has an axis of its own.
test("typing a list in an Evaluate's Trials sweeps them across its subject's seeds", async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await pythonSeeds('web.e2e.studio.fixtures.evaluate_authoring', 'own-sweep-files'));
  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'probe').click();
  const card = mapCard(page, 'probe');
  const table = page.getByRole('table', { name: studioName('runs') });
  await expect(table).toHaveAttribute('aria-rowcount', '3');
  const trials = page.getByRole('region', { name: studioName('trials'), exact: true });
  await enter(trials.getByRole('textbox', { name: studioName('sampleCount'), exact: true }), '1, 4');
  await expect(table).toHaveAttribute('aria-rowcount', '5');
  await expect(trials.getByRole('button', { name: 'Count kind: Sweep', exact: true })).toBeVisible();
  await sweepLabel(card, 'Trials').click();
  for (const name of ['1', '4']) await expect(page.getByRole('menuitem', { name, exact: true })).toBeVisible();
});

// Catches Add Sweep missing from an Evaluate, listing none of the fields its own Task defines, or not sweeping one.
test("Add Sweep on an Evaluate lists its own fields and its Task's", async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await pythonSeeds('web.e2e.studio.fixtures.evaluate_authoring', 'own-sweep-files'));
  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'probe').click();
  const card = mapCard(page, 'probe');
  await card.getByRole('button', { name: 'Add Sweep probe' }).click();
  const menu = page.getByRole('menu', { name: studioName('newSweep') });
  await expect(menu.getByRole('menuitem', { name: studioName('seed'), exact: true })).toBeVisible();
  await expect(menu.getByRole('menuitem', { name: studioName('trials'), exact: true })).toBeVisible();
  await menu.getByRole('menuitem', { name: studioName('task'), exact: true }).click();
  await page.getByRole('menu', { name: studioName('task') }).getByRole('menuitem', { name: 'gain', exact: true }).click();
  await enter(page.locator(':focus'), '0.5, 1');
  await expect(card.getByRole('button', { name: /^Sweep / })).toHaveCount(2);
});

import type { APIRequestContext } from '@playwright/test';
import { expect, test } from './fixtures/studio';
import type { StudioProjectSnapshot, TaskTrialSampleResponse } from '../../src/generated/studioContracts';
import { composedDrawn } from '../../src/api/jobs';
import { fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { trialPopup } from './fixtures/controls';
import { trialView } from './fixtures/trialFields';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { detailsDrawer, tab, windowInspector } from './fixtures/page';

/** The fixture's Train batch size, which bounds the count the clock samples. */
const batchSize = 4;

/** The trials the sampling route draws for the project's one Train run under `seed`: the runtime's own trials. */
async function routeTrials(request: APIRequestContext, snapshot: StudioProjectSnapshot, seed: number) {
  const response = await request.post('/api/execution/task-trials/sample', {
    data: {
      project_id: snapshot.project_id, revision: snapshot.revision,
      run: { variant: 'default', step: 'train', row: 'default' }, seed, count: batchSize,
    },
  });
  expect(response.ok(), await response.text()).toBe(true);
  const drawn = composedDrawn((await response.json() as TaskTrialSampleResponse).drawn);
  if (drawn.kind !== 'trials') throw new Error('The route answered an aggregate.');
  return drawn.trials;
}

test('the clock picks the nominal trial or a sample of a task document, and the shelf draws that trial', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await fixture('delayed-reaches-files'));
  const period = (await trialView(request, snapshot.project_id)).period_seconds!;
  const holdEnd = (trials: Awaited<ReturnType<typeof routeTrials>>, index: number) =>
    trials[index].timeline.find(({ epoch }) => epoch === 'hold')!.end * period;
  const seeded = await routeTrials(request, snapshot, 0);
  let seed = 1;
  let reseeded = await routeTrials(request, snapshot, seed);
  while (holdEnd(reseeded, 0) === holdEnd(seeded, 0)) reseeded = await routeTrials(request, snapshot, ++seed);

  const primary = page.locator('[data-slot="primary"]');
  const footer = page.locator('footer.studio-window-bottom');
  const clock = footer.getByRole('group', { name: studioName('clock'), exact: true });
  const picker = clock.getByRole('button', { name: /^Trial / });
  const shelf = page.getByRole('region', { name: studioName('shelf'), exact: true });
  const epochs = shelf.getByRole('group', { name: studioName('epochs'), exact: true });
  const hold = epochs.getByRole('button', { name: 'hold', exact: true });
  const open = async () => {
    await page.goto(`/?project=${snapshot.project_id}`);
    await mapStep(page, 'train').click();
    await tab(page, 'task').click();
  };
  const pick = async (entry: string) => {
    await picker.click();
    await page.getByRole('radio', { name: entry }).click();
    await expect(picker).toHaveText(entry);
  };

  await open();
  await expect(picker).toHaveText('nominal');
  await expect(primary.getByRole('table', { name: studioName('variables'), exact: true })).toBeVisible();
  await expect(primary.getByRole('group', { name: studioName('timeline') })).toHaveCount(0);
  const slot = async () => (await primary.boundingBox())!.height;
  const shelfSwitch = clock.getByRole('button', { name: studioName('shelf'), exact: true });
  await expect(hold).toBeVisible();
  const short = await slot();
  await shelfSwitch.click();
  await expect(hold).toBeHidden();
  expect(await slot()).toBeGreaterThan(short);
  await shelfSwitch.click();
  await expect(hold).toBeVisible();
  const whisker = epochs.getByRole('img', { name: /^hold / });
  await expect(whisker).toBeVisible();
  expect(Number(await whisker.getAttribute('data-least'))).toBeCloseTo(5 * period, 9);
  expect(Number(await whisker.getAttribute('data-greatest'))).toBeCloseTo(14 * period, 9);

  await pick('sample 2 of 4');
  await expect(hold).toHaveAttribute('data-end', String(holdEnd(seeded, 1)));
  await expect(epochs.getByRole('img', { name: /^hold / })).toHaveCount(0);
  const target = shelf.getByRole('group', { name: 'target position', exact: true });
  await expect(target.locator('[data-start]').first()).toHaveAttribute('data-start', String(holdEnd(seeded, 1)));
  const drawn = seeded[1].variables.catch as boolean;
  const variables = primary.getByRole('table', { name: studioName('variables'), exact: true });
  await expect(variables.getByRole('columnheader', { name: studioName('drawn'), exact: true })).toBeVisible();
  await expect(variables.getByRole('row').filter({ has: page.getByRole('textbox', { name: 'Rename catch', exact: true }) })
    .getByRole('cell').nth(-2)).toHaveText(String(drawn));

  await target.getByRole('button', { name: 'target position', exact: true }).click();
  const drawer = detailsDrawer(page);
  await expect(drawer.getByRole('tree', { name: studioName('signals'), exact: true }).getByRole('treeitem', { name: 'target position', exact: true })).toHaveAttribute('aria-selected', 'true');
  const inspector = windowInspector(page);
  await expect(inspector.getByRole('img', { name: 'Plot target position', exact: true })).toBeVisible();

  await pick('sample 1 of 4');
  await expect(hold).toHaveAttribute('data-end', String(holdEnd(seeded, 0)));
  await picker.click();
  const seedField = page.getByRole('textbox', { name: studioName('seed'), exact: true });
  await seedField.fill(String(seed));
  await seedField.press('Enter');
  await page.keyboard.press('Escape');
  await expect(hold).toHaveAttribute('data-end', String(holdEnd(reseeded, 0)));

  await open();
  await expect(picker).toHaveText('sample 1 of 4');
  await expect(hold).toHaveAttribute('data-end', String(holdEnd(reseeded, 0)));

  await picker.click();
  const showing = trialPopup(page).getByRole('group', { name: studioName('trials'), exact: true });
  await expect(showing.getByRole('button', { name: studioName('trialMean'), exact: true })).toBeDisabled();
  await showing.getByRole('button', { name: studioName('allTrials'), exact: true }).click();
  await expect(trialPopup(page).getByRole('radio', { name: /^sample / })).toHaveCount(0);
  await page.keyboard.press('Escape');
  await expect(picker).toHaveText(`${batchSize} trials`);
  await expect(epochs).toHaveCount(0);
  for (const name of ['hold', 'cue', 'move']) await expect(shelf.getByRole('group', { name, exact: true })).toHaveCount(1);
  const ends = reseeded.map((_, index) => holdEnd(reseeded, index));
  const bands = shelf.getByRole('group', { name: 'hold', exact: true });
  await expect(bands.locator('[data-share="all"]')).toHaveAttribute('data-end', String(Math.min(...ends)));
  await expect(bands.locator('[data-share="some"]')).toHaveAttribute('data-end', String(Math.max(...ends)));
  const catches = [...new Set(reseeded.map(({ variables }) => variables.catch as boolean))].sort();
  await expect(variables.getByRole('row').filter({ has: page.getByRole('textbox', { name: 'Rename catch', exact: true }) })
    .getByRole('cell').nth(-2)).toHaveText(catches.map(String).join(', '));
});

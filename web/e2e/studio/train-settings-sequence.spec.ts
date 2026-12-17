import { expect, test } from './fixtures/studio';
import type { StudioProjectSnapshot } from '../../src/generated/studioContracts';
import { enter, mapStep, runProjectFixture, seedManagedProject } from './fixtures/canonicalTrain';
import { sequencePrices } from './fixtures/seeds/sharedTrainField';
import { trainSettings } from './fixtures/serviceViews';
import { trainPlan } from './fixtures/stored';
import { studioName, studioProblemDetail } from '../../src/components/activity/studioVocabulary';
import { readSaved, tab } from './fixtures/page';

async function problems(request: Parameters<typeof trainSettings>[0], projectPath: string) {
  const { revision } = await readSaved(request, projectPath);
  return (await trainPlan(request, projectPath, revision)).window_map?.problems ?? [];
}

// Catches a sequence stored as its expansion or as the text of a list, a stored rule drawn as its numbers, and a
// refused rule stored, or its reason shown anywhere but the field.
test('a sequence setting stores a typed list as numbers and a typed rule as its text', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await sequencePrices());
  const knots = page.getByRole('region', { name: 'Knots field', exact: true });
  const text = knots.getByRole('textbox', { name: 'Knots', exact: true });
  const stored = async () => ((await trainSettings(request, projectPath)) as { prices: { knots: unknown } }).prices.knots;
  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'runs').click();
  await expect(text).toHaveValue('[0.5, 1]');
  await enter(text, '0.25, 0.5, 2');
  await expect.poll(stored).toEqual([0.25, 0.5, 2]);
  await enter(text, 'geomspace(0.02, 1, 14)');
  await expect.poll(stored).toBe('geomspace(0.02, 1, 14)');
  await page.reload();
  await expect(text).toHaveValue('geomspace(0.02, 1, 14)');
  const revision = ((await (await request.post(projectPath + '/op/readProject', { data: {} })).json()) as StudioProjectSnapshot).revision;
  await enter(text, 'linspace(-1, 1, 3)');
  await expect(knots.getByRole('img', { name: studioName('problem'), exact: true })).toHaveAccessibleDescription(/\S/);
  expect(((await (await request.post(projectPath + '/op/readProject', { data: {} })).json()) as StudioProjectSnapshot).revision).toBe(revision);
  expect(await stored()).toBe('geomspace(0.02, 1, 14)');
});

// Catches a stored invalid setting inside a class marked only when revealed, or revealed at its class.
test('a stored invalid setting inside a class shows its reason on its field, and revealing it focuses the field', async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.train_settings', 'seed-invalid-b1', studio.home, 'invalid-b1'));
  const projectPath = '/api/projects/' + encodeURIComponent(project);
  const [problem] = (await problems(request, projectPath)).filter(({ at }) => at?.part?.part === 'method');
  expect(problem?.at?.part).toMatchObject({ part: 'method', setting: 'optimizer.b1' });
  const b1 = page.getByRole('region', { name: 'B1 field', exact: true });
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await mapStep(page, 'train').click();
  await tab(page, 'runs').click();
  await expect(b1.getByRole('img', { name: studioName('problem'), exact: true })).toHaveAccessibleDescription(studioProblemDetail(problem!));
  await page.getByRole('button', { name: /^Problems \d+$/ }).click();
  await page.getByRole('dialog', { name: studioName('problems'), exact: true }).getByRole('listitem')
    .filter({ hasText: studioProblemDetail(problem!) }).getByRole('button').first().click();
  await expect(b1.getByRole('textbox', { name: 'B1', exact: true })).toBeFocused();
});

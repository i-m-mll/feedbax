import { expect, test, jobTimeout } from './fixtures/studio';
import type { Page } from '@playwright/test';
import { modelDocumentSchemaId, taskDocumentSchemaId, type StudioProjectDocument, type StudioSavedTrainRuns } from '../../src/generated/studioContracts';
import { appendManagedFiles, mapStep, runProjectFixture, stepTrials } from './fixtures/canonicalTrain';
import { pick } from './fixtures/controls';
import { referenceAnalysis } from './fixtures/seeds/referenceField';
import { documentKeys, mappedStep, storedDocument, trainPlan } from './fixtures/stored';
import { analyzeInputNames } from './fixtures/serviceViews';

test.use({ viewport: { width: 1440, height: 900 } });

const tab = (page: Page, name: string) => page.getByRole('tab', { name, exact: true });

async function open(page: Page, project: string) {
  const response = await page.request.get(`/api/projects/${project}/open`);
  expect(response.ok(), await response.text()).toBe(true);
  return (await response.json() as StudioProjectDocument).snapshot;
}

async function saved(page: Page, project: string, action: () => Promise<unknown>) {
  const saving = page.waitForResponse((response) => response.request().method() === 'PATCH'
    && new URL(response.url()).pathname === `/api/projects/${project}`);
  await action();
  const response = await saving;
  expect(response.ok(), await response.text()).toBe(true);
  await expect(page.getByText('Edited', { exact: true })).toBeHidden();
  return open(page, project);
}

async function runStep(page: Page, project: string, step: string) {
  await mapStep(page, step).click();
  await tab(page, 'Runs').click();
  const admitted = page.waitForResponse((response) => response.request().method() === 'POST'
    && new URL(response.url()).pathname === `/api/projects/${project}/train-runs`);
  await page.getByRole('tabpanel', { name: 'Runs', exact: true }).getByRole('button', { name: 'Run', exact: true }).click();
  expect((await admitted).status()).toBe(202);
  await expect(page.getByRole('table', { name: 'Runs', exact: true }).getByText('Done', { exact: true })).toBeVisible({
    timeout: jobTimeout,
  });
}

test('one reference field sets an Evaluate subject by list and by crosshair, and an Analyze role by kind', async ({ page, studio }) => {
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'reference-field'));
  const initial = await open(page, project);
  await appendManagedFiles(page.request, initial, await referenceAnalysis());
  // A document is offered by the name the snapshot gives it, as the Model and Task views do.
  const documents = documentKeys(initial).map((id) => ({ id, ...storedDocument(initial, id)! }));
  const models = documents.filter(({ schema }) => schema === modelDocumentSchemaId).map(({ id, label }) => ({ id, name: label }));
  const tasks = documents.filter(({ schema }) => schema === 'feedbax.spec.python_task' || schema === taskDocumentSchemaId)
    .map(({ label }) => label);
  expect(models.length).toBeGreaterThan(0);

  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'baseline').click();
  await tab(page, 'Runs').click();
  const inputs = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const subject = inputs.getByRole('combobox', { name: 'Subject', exact: true });
  await expect(subject).toHaveText('Train');

  await saved(page, project, () => pick(subject, models[0]!.name));
  await expect(subject).toHaveText(models[0]!.name);
  await expect(inputs.getByRole('combobox', { name: 'Task', exact: true })).toBeVisible();
  await expect(page.getByRole('dialog')).toHaveCount(0);

  await inputs.getByRole('button', { name: 'Pick Subject', exact: true }).click();
  await expect(page.locator('[data-map-step="train"]')).toHaveAttribute('data-pick', 'allowed');
  await expect(page.locator('[data-map-step="baseline"]')).toHaveAttribute('data-pick', 'refused');
  const toCheckpoint = await saved(page, project, () => mapStep(page, 'train').click());
  expect((await mappedStep(page.request, `/api/projects/${project}`, toCheckpoint.revision, 'baseline')).inputs
    .map(({ id, source_step_id }) => [id, source_step_id])).toEqual([['subject', 'train']]);
  await expect(page.locator('[data-pick]')).toHaveCount(0);
  await expect(subject).toHaveText('Train');
  await expect(inputs.getByRole('combobox', { name: 'Task', exact: true })).toHaveCount(0);

  const inputNames = analyzeInputNames(page);
  await mapStep(page, 'analyze').click();
  await tab(page, 'Analysis').click();
  const { policy: policyName, protocol: protocolName } = await inputNames;
  const canvas = page.getByRole('tabpanel', { name: 'Analysis', exact: true });
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  await canvas.getByRole('group', { name: `Select ${policyName}`, exact: true }).click();
  if (!await inspector.isVisible()) await page.getByRole('button', { name: 'Show Inspector', exact: true }).click();
  await inspector.getByRole('button', { name: 'Add Policy', exact: true }).click();
  const policy = inspector.getByRole('list', { name: 'Policy', exact: true }).getByRole('combobox', { name: 'Policy', exact: true });
  await policy.click();
  const listbox = page.getByRole('listbox');
  await expect(listbox.getByRole('option')).toHaveText([...models.map(({ name }) => name), 'Train']);
  await page.keyboard.press('Escape');
  const bound = await saved(page, project, () => pick(policy, 'Train'));
  expect((await mappedStep(page.request, `/api/projects/${project}`, bound.revision, 'analyze')).inputs)
    .toContainEqual(expect.objectContaining({ id: 'policy', source_step_id: 'train' }));
  await canvas.getByRole('group', { name: `Select ${protocolName}`, exact: true }).click();
  const protocol = inspector.getByRole('combobox', { name: 'Protocol', exact: true });
  await protocol.click();
  await expect(listbox.getByRole('option')).toHaveText(tasks);
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
});

test('Evaluate edits that remove runs ask first and keep the other results', { tag: '@jobs' }, async ({ page, studio }) => {
  // The Evaluate `trials` reads a Task of its own with fewer trials than its subject's, so the trials it offers are its own.
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed-own-trials', studio.home, 'reference-removal'));
  await page.addInitScript(() => window.localStorage.setItem('feedbax.settings', JSON.stringify({ removalThreshold: 0 })));
  await page.goto('/?project=' + encodeURIComponent(project));
  await runStep(page, project, 'train');
  await runStep(page, project, 'trials');
  const plan = async () => {
    const { revision } = await open(page, project);
    return await trainPlan(page.request, `/api/projects/${project}`, revision);
  };
  const requests = (runs: StudioSavedTrainRuns) => Object.fromEntries([
    ...runs.rows.map(({ key, request_id }) => [key.step + '/' + key.row, request_id]),
    ...(runs.window_map?.evaluations ?? []).map(({ key, request_id }) => [key.step + '/' + key.row, request_id]),
  ]);
  const planned = await plan();
  const before = requests(planned);
  const conditions = async (step: string) => (await stepTrials(page.request, `/api/projects/${project}`, planned.revision,
    planned.window_map!.rows.find(({ key }) => key.step === step)!.key)).conditions;
  const own = await conditions('trials');
  expect(own.length, 'The Evaluate plans fewer trials than its subject').toBeLessThan((await conditions('train')).length);
  const trialSet = page.getByRole('region', { name: 'Trials', exact: true });
  const removal = page.getByRole('dialog', { name: /^Remove \d+ runs?\?$/ });
  const condition = trialSet.getByRole('checkbox').first();
  await pick(trialSet.getByRole('combobox'), 'Selected Conditions');
  const offered = trialSet.getByRole('checkbox');
  await expect(offered, 'Selected Conditions offers the trials the Evaluate plans').toHaveCount(own.length);
  for (const [index, { name }] of own.entries()) {
    await expect.soft(offered.nth(index), 'Selected Conditions names each trial as the Service does')
      .toHaveAccessibleName(name ?? `trial ${index + 1} of ${own.length}`);
  }
  await condition.check();
  await expect(removal).toContainText('Existing results remain on disk but disappear from the project.');
  await removal.getByRole('button', { name: 'Cancel', exact: true }).click();
  expect(requests(await plan())).toEqual(before);

  await condition.uncheck();
  await saved(page, project, async () => {
    await condition.check();
    await removal.getByRole('button', { name: 'Remove', exact: true }).click();
  });
  const after = requests(await plan());
  const changed = Object.keys(before).filter((key) => key.startsWith('trials/'));
  expect(changed.length).toBeGreaterThan(0);
  for (const key of changed) expect(after[key]).not.toBe(before[key]);
  const kept = Object.fromEntries(Object.entries(before).filter(([key]) => !changed.includes(key)));
  expect(Object.fromEntries(Object.keys(kept).map((key) => [key, after[key]]))).toEqual(kept);
  const done = (await plan()).rows.find(({ key }) => key.step === 'train');
  expect(done?.result).toBeTruthy();
  await expect(trialSet.getByRole('combobox')).toHaveText('Selected Conditions');
});

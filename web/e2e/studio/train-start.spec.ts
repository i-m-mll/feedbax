import { expect, test } from './fixtures/studio';
import { modelDocumentSchemaId } from '../../src/generated/studioContracts';
import { appendManagedFiles, enter, fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { pick } from './fixtures/controls';
import { rowBasedTrain, rowedTrain } from './fixtures/seeds/trainStart';
import { stepKeys, storedStep, trainPlan } from './fixtures/stored';
import { chooseStepKind } from './fixtures/studioKeyboard';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { readSaved, tab, windowInspector } from './fixtures/page';

test('a continuation started from its Model keeps its definition and continues again, and a step based on a row shows its refusal', { tag: '@slow' }, async ({ page, request }) => {
  const files = await rowedTrain();
  const modelFile = files.find((file) => file.kind === 'document' && file.document.schema === modelDocumentSchemaId);
  if (modelFile?.kind !== 'document') throw new Error('The seed has no Model');
  const model = modelFile.document.label;
  const { snapshot, projectPath } = await seedManagedProject(request, files);
  const saved = () => readSaved(request, projectPath);
  async function requests(step: string) {
    const { rows } = await trainPlan(request, projectPath);
    return rows.filter(({ key }) => key.step === step).map(({ request_id }) => request_id).sort();
  }

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'runs').click();
  await page.getByRole('button', { name: 'New Step Train', exact: true }).click();
  await chooseStepKind(page, 'Train');
  await expect(mapStep(page, 'train-2')).toHaveAttribute('aria-pressed', 'true');
  const continuation = storedStep(await saved(), 'train-2')!;
  const inspector = windowInspector(page);
  const start = inspector.getByRole('combobox', { name: studioName('start'), exact: true });
  await expect(start).toHaveText(studioName('train'));

  await pick(start, model);
  await expect.poll(() => requests('train-2')).toEqual(await requests('train'));
  await expect(start).toHaveText(model);
  await expect(inspector.getByRole('textbox', { name: studioName('batches'), exact: true })).toHaveValue('2');

  await pick(start, 'Train');
  const startStep = async () => {
    const { base } = storedStep(await saved(), 'train-2')!;
    return 'step' in base ? base.step : undefined;
  };
  await expect.poll(startStep).toBe('train');
  const restored = storedStep(await saved(), 'train-2')!;
  expect(restored.inputs).toEqual(continuation.inputs);
  expect(restored.sweep).toBeUndefined();
  expect(restored.deltas?.flatMap(({ patches }) => patches)).toEqual(continuation.deltas?.flatMap(({ patches }) => patches));
  await expect(inspector.getByRole('textbox', { name: studioName('batches'), exact: true })).toHaveValue('2');

  const { snapshot: based } = await appendManagedFiles(request, await saved(), await rowBasedTrain());
  await page.reload();
  await mapStep(page, 'row-based').click();
  const refusal = page.locator('[aria-description="Train step \'row-based\' takes its definition from row \'slow\' of step \'train\'"]');
  await expect(refusal.first()).toBeVisible();
  await expect(inspector.getByRole('combobox', { name: studioName('start'), exact: true })).toHaveCount(0);
  expect(stepKeys(based)).toContain('row-based');
});

// Catches a Start that offers only another step's last checkpoint: Start is the one input editor, so At 500 is a rule
// it takes, and the plan then reads update 500 of the train step's run.
test('a Train step started at update 500 of another plans a continuation from that checkpoint', async ({ page, request }) => {
  const files = await fixture('ordinary-files', '600');
  const { snapshot, projectPath } = await seedManagedProject(request, files);
  const requestOf = async () => (await trainPlan(request, projectPath)).rows.find(({ key }) => key.step === 'train-2')?.request_id;

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'runs').click();
  await page.getByRole('button', { name: 'New Step Train', exact: true }).click();
  await chooseStepKind(page, 'Train');
  await expect(mapStep(page, 'train-2')).toHaveAttribute('aria-pressed', 'true');
  const inspector = windowInspector(page);
  await expect(inspector.getByRole('combobox', { name: studioName('start'), exact: true })).toHaveText(studioName('train'));
  const last = await requestOf();

  await pick(inspector.getByRole('combobox', { name: studioName('checkpoint'), exact: true }), 'At');
  const saving = page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === projectPath);
  await enter(inspector.getByRole('textbox', { name: studioName('update'), exact: true }), '500');
  expect((await saving).ok()).toBe(true);
  const planned = await trainPlan(request, projectPath);
  expect(planned.window_map!.problems.filter(({ at }) => at?.step === 'train-2')).toEqual([]);
  expect(planned.window_map!.steps.find(({ step_id }) => step_id === 'train-2')!.inputs)
    .toEqual([expect.objectContaining({ source_step_id: 'train', checkpoint: { at: 500 } })]);
  expect(await requestOf()).not.toEqual(last);
  await expect(inspector.getByRole('textbox', { name: studioName('update'), exact: true })).toHaveValue('500');
});

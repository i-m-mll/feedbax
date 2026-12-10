import { expect, test } from './fixtures/studio';
import { enter, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { labelledHistory, signalReaders } from './fixtures/seeds/memberNames';
import { activityJob, documentPicker, problemGroup } from './fixtures/members';
import { trainPlan } from './fixtures/stored';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { detailsDrawer, readSaved, runStep, tab, windowInspector } from './fixtures/page';

test('a member reads the same in the map, Inspector, picker, Problems and Activity', { tag: '@jobs' }, async ({ page, request }) => {
  const files = await labelledHistory();
  const [model, task, , train] = files;
  if (model?.kind !== 'document' || task?.kind !== 'document' || train?.kind !== 'step') throw new Error('The seed is not the history project');
  const taskLabel = task.document.label;
  const { snapshot, projectPath, configuration } = await seedManagedProject(request, files);
  const inspector = windowInspector(page).getByRole('heading', { level: 3 });

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  const labels = { train: train.step.label, sibling: 'Reach sibling', broken_reach: 'Broken reach' };
  const cardLabel = (step: string) => page.locator(`[data-map-step="${step}"] .studio-map-card__head`);
  async function stepNames(names: Record<string, string>) {
    for (const [id, label] of Object.entries(names)) {
      await expect(cardLabel(id)).toHaveText(label);
      await mapStep(page, id).click();
      await expect(inspector).toHaveText(label);
    }
  }
  await stepNames(labels);
  const jobs = new Map<string, string>();
  for (const id of ['train', 'sibling']) jobs.set(id, (await runStep(page, projectPath, id, { firstRow: true }))[0].job_id!);

  const header = page.locator('[data-slot="primary"]').getByRole('tabpanel').locator('.studio-window-slot__header');
  const problems = page.getByRole('dialog', { name: studioName('problems') });
  const activity = page.getByRole('region', { name: studioName('activity'), exact: true })
    .getByRole('region', { name: configuration.project, exact: true });
  async function otherNames(names: Record<string, string>, modelLabel: string) {
    await mapStep(page, 'train').click();
    await tab(page, 'model').click();
    await expect(documentPicker(header, model.id)).toHaveText(modelLabel);
    await tab(page, 'task').click();
    await expect(documentPicker(header, task.id)).toHaveText(taskLabel);

    await page.getByRole('button', { name: /^Problems \d+$/ }).click();
    await expect(problemGroup(problems, 'step:broken_reach').locator('h2')).toHaveText(names.broken_reach);
    await page.keyboard.press('Escape');

    const activityToggle = page.getByRole('button', { name: /^Activity( \d+)?$/ });
    await activityToggle.click();
    for (const step of ['train', 'sibling']) {
      await expect(activityJob(activity, jobs.get(step)!).locator('button > span:last-child')).toHaveText(names[step]);
    }
    await activityToggle.click();
  }
  await otherNames(labels, model.document.label);

  const renamed = { ...labels, train: 'Trained reach', broken_reach: 'Incomplete reach' };
  for (const id of ['train', 'broken_reach'] as const) {
    const step = mapStep(page, id);
    await step.click();
    await step.press('F2');
    await enter(page.locator(`[data-map-step="${id}"]`).getByRole('textbox', { name: /^Rename / }), renamed[id]);
    await expect(cardLabel(id)).toHaveText(renamed[id]);
  }
  await mapStep(page, 'train').click();
  await tab(page, 'model').click();
  await documentPicker(header, model.id).click();
  await page.getByRole('menu', { name: studioName('modelDocument') }).getByRole('menuitem', { name: studioName('rename'), exact: true }).click();
  const modelLabel = 'Point mass controller';
  await enter(header.getByRole('textbox'), modelLabel);
  await tab(page, 'runs').click();
  await stepNames(renamed);
  await otherNames(renamed, modelLabel);
});

// Catches a signal rename that leaves the Model input it fed unfed, an Outline that does not say what feeds it, and an
// Inputs card that keeps the old name or lists the renamed signal again as an unused port.
test('renaming a Task signal updates its readers and keeps the Train request', { tag: '@jobs' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await signalReaders());
  async function requestId() {
    const { revision } = await readSaved(request, projectPath);
    const { rows } = await trainPlan(request, projectPath, revision);
    return rows.find(({ key }) => key.step === 'train')?.request_id;
  }
  const before = await requestId();
  expect(before).toBeTruthy();
  await page.goto(`/?project=${snapshot.project_id}`);
  await runStep(page, projectPath, 'train', { firstRow: true });
  await runStep(page, projectPath, 'evaluate', { firstRow: true });
  await mapStep(page, 'train').click();
  await tab(page, 'task').click();
  const grid = page.locator('[data-slot="primary"]').getByRole('tabpanel').getByRole('table', { name: studioName('epochs'), exact: true });
  await enter(grid.getByRole('textbox', { name: 'Rename target position', exact: true }), 'aim');
  await expect(grid.getByRole('textbox', { name: 'Rename aim', exact: true })).toBeVisible();
  const input = detailsDrawer(page)
    .getByRole('tree', { name: studioName('modelInputs'), exact: true }).getByRole('treeitem').filter({ hasText: 'target_pos' });
  await expect(input).toContainText('aim');
  await expect(input.locator('[data-status-mark]')).toHaveCount(0);

  await tab(page, 'model').click();
  const inputs = page.locator('[data-slot="primary"]').getByRole('tabpanel', { name: studioName('model'), exact: true })
    .locator('[data-id="@inputs"] .studio-model-port [data-port-name]');
  await expect(inputs.filter({ hasText: /^aim$/ })).toHaveCount(1);
  await expect(inputs.filter({ hasText: /^target_pos$/ })).toHaveCount(0);
  expect(await requestId()).toBe(before);

  await tab(page, 'objective').click();
  const terms = page.getByRole('table', { name: studioName('objectiveTerms'), exact: true });
  const targetTerm = terms.getByRole('row').filter({ has: page.getByRole('textbox', { name: 'Rename Target size', exact: true }) });
  await expect(targetTerm.getByRole('textbox', { name: studioName('measure'), exact: true })).toHaveValue('sqnorm(aim)');

  await mapStep(page, 'analyze').click();
  await tab(page, 'analysis').click();
  await page.getByRole('group', { name: 'Select Align', exact: true }).click();
  const inspector = windowInspector(page);
  const target = inspector.getByRole('combobox', { name: 'Target', exact: true });
  await expect(target).toHaveText('aim');
  await target.click();
  await expect(page.getByRole('option', { name: 'aim', exact: true })).toBeVisible();
});

import { expect, test } from './fixtures/studio';
import type { ModelFieldResponse, StudioSavedTrainRuns } from '../../src/generated/studioContracts';
import { enter, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { chooseStepKind, readSaved, written } from './fixtures/studioKeyboard';
import { placeFromLibrary } from './fixtures/controls';
import { modelField, modelFields } from './fixtures/serviceViews';

test.use({ viewport: { width: 1440, height: 900 } });

test('reopens a Model duration range and an integer sample in their saved forms', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, []);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await page.getByRole('button', { name: 'New Step', exact: true }).click();
  await chooseStepKind(page, 'Train');
  await mapStep(page, 'train').click();
  const model = page.getByRole('tabpanel', { name: 'Model', exact: true });
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const tau = inspector.getByRole('region', { name: 'Tau field', exact: true });
  const tauText = tau.getByRole('textbox', { name: 'Tau', exact: true });
  const hidden = inspector.getByRole('textbox', { name: 'Hidden size', exact: true });
  await placeFromLibrary(page, 'VanillaRNN');
  await expect(tauText).toHaveValue(/ st$/);
  const save = (action: () => Promise<unknown>) => written(page, projectPath, action);
  await save(() => enter(tauText, '30 ms'));
  await expect(tauText).toHaveValue('0.03 s');
  await save(() => enter(tauText, 'linspace(20 ms, 40 ms, 3)'));
  await expect(tauText).toHaveValue('linspace(0.02 s, 0.04 s, 3)');
  await save(() => enter(tau.getByRole('textbox', { name: 'Count', exact: true }), '4'));
  await expect(tauText).toHaveValue('linspace(0.02 s, 0.04 s, 4)');
  await save(() => enter(hidden, 'sample(choice(8, 12), 4)'));
  await expect(hidden).toHaveValue('sample(choice(8, 12, per=run), 4)');
  const rnn = await model.locator('.react-flow__node').filter({ hasText: 'VanillaRNN' }).getAttribute('data-id');
  const { revision } = await readSaved(request, projectPath);
  const plan = await request.get(`${projectPath}/train-runs?revision=${revision}`);
  expect(plan.ok(), await plan.text()).toBe(true);
  const [{ key: run }] = (await plan.json() as StudioSavedTrainRuns).rows;
  const fields = await modelFields(request, projectPath, 'model', rnn!, run);
  const sweep = (label: string) => fields.find((field) => field.label === label)?.sweep;
  expect(sweep('Tau')).toMatchObject({ kind: 'range', rule: { start: 0.02, stop: 0.04, count: 4 } });
  expect(sweep('Hidden size')).toMatchObject({ kind: 'sampler', rule: { count: 4, distribution: { family: 'choice', per: 'run' } } });
  await page.reload();
  await mapStep(page, 'train').click();
  await expect(model).toBeVisible();
  await model.locator('.react-flow__node').filter({ hasText: 'VanillaRNN' }).locator('header').click();
  await expect(tauText).toHaveValue('linspace(0.02 s, 0.04 s, 4)');
  await expect(hidden).toHaveValue('sample(choice(8, 12, per=run), 4)');
});

test('edits and reopens a stored Model field sweep through project history', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, []);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await page.getByRole('button', { name: 'New Step', exact: true }).click();
  await chooseStepKind(page, 'Train');
  await mapStep(page, 'train').click();

  const model = page.locator('[data-slot="primary"]').getByRole('tabpanel', { name: 'Model', exact: true });
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const hidden = inspector.getByRole('textbox', { name: 'Hidden size', exact: true });
  await placeFromLibrary(page, 'GRU');
  const gru = await model.locator('.react-flow__node').filter({ hasText: 'GRU' }).getAttribute('data-id');
  /** The GRU's Hidden size as the Inspector reads it for the step's first run. */
  const hiddenField = async () => {
    const { revision } = await readSaved(request, projectPath);
    const plan = await request.get(`${projectPath}/train-runs?revision=${revision}`);
    expect(plan.ok(), await plan.text()).toBe(true);
    const [{ key: run }] = (await plan.json() as StudioSavedTrainRuns).rows;
    return modelField(request, projectPath, 'model', gru!, 'Hidden size', run);
  };
  /** The values of the Hidden size sweep, or undefined while it is a single value. */
  const swept = async () => {
    const { sweep } = await hiddenField();
    return sweep?.kind === 'list' ? sweep.values : undefined;
  };
  const save = (action: () => Promise<unknown>) => written(page, projectPath, action);
  await expect(hidden).toHaveValue('4');
  await save(() => enter(hidden, '64'));
  await expect(inspector.getByRole('button', { name: 'Hidden size kind: Value' })).toBeVisible();
  await expect(hidden).toHaveValue('64');
  expect((await hiddenField()).text).toBe('64');

  const valueMenu = inspector.getByRole('button', { name: 'Hidden size kind: Value' });
  await valueMenu.click();
  await expect(page.getByRole('menuitemradio')).toHaveText(['Value', 'Sweep']);
  await page.getByRole('menuitemradio', { name: 'Sweep', exact: true }).click();
  await expect(hidden).toBeFocused();
  await save(() => enter(hidden, '64, 96, 128'));
  await expect(inspector.getByText('128', { exact: true })).toBeVisible();
  expect((await swept())?.length).toBe(3);
  const ids = (await swept())!.map(({ id }) => id);
  await save(() => enter(hidden, '64, 100, 128'));
  expect((await swept())?.map(({ value }) => value)).toContain(100);
  expect((await swept())!.map(({ id }) => id)).toEqual(ids);

  const select = page.getByRole('button', { name: /Select Hidden size/ }).first();
  await select.click();
  await expect(hidden).toHaveValue('64, 100, 128');
  await mapStep(page, 'train').click();
  await model.focus();
  await save(() => page.keyboard.press('Meta+Z'));
  expect((await swept())?.map(({ value }) => value)).toContain(96);
  await model.focus();
  await save(() => page.keyboard.press('Meta+Shift+Z'));
  expect((await swept())?.map(({ value }) => value)).toContain(100);
  await expect(hidden).toHaveValue('64, 100, 128');

  await save(() => enter(hidden, '100'));
  await expect(inspector.getByRole('button', { name: 'Hidden size kind: Value', exact: true })).toBeVisible();
  expect(await swept()).toBeUndefined();
  await model.focus();
  await save(() => page.keyboard.press('Meta+Z'));
  expect((await swept())?.map(({ id }) => id)).toEqual(ids);

  await page.reload();
  await mapStep(page, 'train').click();
  await expect(model).toBeVisible();
  await model.locator('.react-flow__node').filter({ hasText: 'GRU' }).locator('header').click();
  await expect(hidden).toHaveValue('64, 100, 128');
  const invalid = page.waitForResponse((response) => response.url().endsWith('/model/fields') &&
    response.request().postDataJSON()?.edit?.text === 'U(0, 1)');
  await enter(hidden, 'U(0, 1)');
  const { problems } = await (await invalid).json() as ModelFieldResponse;
  expect(problems![0].reason).toContain('Value, Sweep, Formula');
  // The text is stored in the selected run's sweep value, and its Problem is marked there and kept on reopening.
  await expect(hidden).toHaveAttribute('aria-invalid', 'true');
  await expect(hidden).toHaveAccessibleDescription(/Value, Sweep, Formula/);
  await hidden.press('Escape');
  await expect(hidden).toHaveValue('U(0, 1), 100, 128');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await page.reload();
  await mapStep(page, 'train').click();
  await model.locator('.react-flow__node').filter({ hasText: 'GRU' }).locator('header').click();
  await expect(hidden).toHaveValue('U(0, 1), 100, 128');
  await expect(hidden).toHaveAccessibleDescription(/Value, Sweep, Formula/);
});

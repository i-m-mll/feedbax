import { expect, type APIRequestContext, type Locator, type Page } from '@playwright/test';
import {
  firstTrainTask, modelDocumentSchemaId, objectiveDocumentSchemaId, taskDocumentSchemaId, type StudioProjectSnapshot,
} from '../../../src/generated/studioContracts';
import { mapStep } from './canonicalTrain';
import { pick } from './controls';
import { palette, post, readSaved } from './page';
import { activate, activateMenuItem, number, startProject } from './studioKeyboard';
import { keyLabelled } from './members';
import { stateLinkKey, trialView } from './trialFields';
import { modelField, trainSettings } from './serviceViews';
import { documentKeys, documentPayload, payloadOf, stepKeys, storedDocument, trainField, trainPlan } from './stored';
import { studioName } from '../../../src/components/activity/studioVocabulary';

/** The Task document a first Train creates: simple reaches, named by its label. */
const taskDocument = 'simple-reaches';

export async function authorFirstTrain(
  page: Page, request: APIRequestContext, totalUpdates: number,
  forceComparison?: { activation: 'softmax' },
) {
  const { snapshot } = await startProject(page);
  expect(stepKeys(snapshot)).toEqual([]);
  expect(documentKeys(snapshot)).toEqual([]);
  const projectPath = '/api/projects/' + snapshot.project_id;
  const savedProject = () => readSaved(request, projectPath);
  const plan = async (revision: string) => {
    return await trainPlan(request, projectPath, revision);
  };
  /** Enters `value` in `target` and waits until `shown`, a read of the Service, gives it. */
  const setNumber = async (target: Locator, value: number, shown: () => Promise<unknown>) => {
    await number(page, target, String(value));
    await expect.poll(async () => String(await shown())).toBe(String(value));
  };
  const model = page.getByRole('tabpanel', { name: studioName('model'), exact: true });
  const task = page.getByRole('tabpanel', { name: studioName('task'), exact: true });
  const objective = page.getByRole('tabpanel', { name: studioName('objective'), exact: true });
  const runs = page.getByRole('tabpanel', { name: studioName('runs'), exact: true });
  const inspector = page.getByRole('complementary', { name: studioName('windowInspector'), exact: true });
  const weight = objective.getByRole('textbox', { name: studioName('weight'), exact: true });
  const nBatches = inspector.getByRole('textbox', { name: studioName('batches'), exact: true });
  const batchSize = inspector.getByRole('textbox', { name: studioName('batchSize'), exact: true });
  const terms = (saved: StudioProjectSnapshot) => storedDocument(saved, 'objective')
    ? Object.values(payloadOf(saved, 'objective', objectiveDocumentSchemaId).terms ?? {}) : [];
  const trainValue = (label: string) => () => trainField(request, projectPath, 'train', label);

  await expect(page.getByRole('button', { name: studioName('newStep'), exact: true })).toBeEnabled();
  await palette(page, 'newStep');
  await expect(page.getByRole('menu').getByRole('menuitem', { name: studioName('train'), exact: true })).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(model).toBeFocused();
  await page.keyboard.press('Meta+3');
  await expect(task).toBeVisible();

  await page.keyboard.press('Meta+2');
  const component = (name: string) => model.locator('.react-flow__node').filter({
    has: page.getByRole('article', { name, exact: true }),
  });
  async function add(name: string, category: string) {
    await expect(model).toBeFocused();
    await expect(model.getByRole('button', { name: studioName('lock'), exact: true })).toBeEnabled();
    await page.keyboard.press('Shift+A');
    const add = page.getByRole('dialog', { name: studioName('addComponent'), exact: true });
    await expect(add.getByRole('textbox', { name: studioName('components'), exact: true })).toBeFocused();
    await page.keyboard.type(name);
    await activate(page, add.getByRole('region', { name: category, exact: true })
      .getByRole('button', { name: 'Add ' + name, exact: true }));
    await expect(add).toBeHidden();
    await expect(component(name)).toBeVisible();
    return component(name);
  }
  const linear = await add('Linear', 'Runtime');
  const linearId = await linear.getAttribute('data-id');
  expect(linearId).toBeTruthy();
  const linearField = async (label: string) => (await modelField(request, projectPath, 'model', linearId!, label)).text;
  await expect(inspector.getByRole('textbox', { name: 'Input size', exact: true })).toHaveCount(0);
  await setNumber(inspector.getByRole('textbox', { name: 'Output size', exact: true }), 2, () => linearField('Output size'));
  if (forceComparison) {
    const activation = inspector.getByRole('combobox', { name: 'Activation', exact: true });
    await pick(activation, new RegExp(`^${forceComparison.activation}$`, 'i'));
    await expect(activation).toHaveText(new RegExp(forceComparison.activation, 'i'));
    // The Service views only numeric Model fields; a class choice is a stored fact.
    await expect.poll(async () => {
      const component = payloadOf(await savedProject(), 'model', modelDocumentSchemaId).interior.components?.[linearId!];
      return component?.kind === 'leaf' ? component.fields?.activation : undefined;
    }).toBe(forceComparison.activation);
  }
  await page.keyboard.press('Meta+2');
  const plant = await add('PointMass', 'Mechanics');
  const plantId = await plant.getAttribute('data-id');
  expect(plantId).toBeTruthy();
  const output = model.locator('[data-id="@outputs"]');

  async function connect(source: Locator, target: Locator) {
    const { revision } = await savedProject();
    await page.keyboard.press('Meta+2');
    await expect(model).toBeFocused();
    await expect(source).toBeVisible();
    await expect(source).toHaveAttribute('aria-disabled', 'false');
    await expect(source).toHaveAttribute('tabindex', '0');
    for (let hop = 0; hop < 20 && !await source.evaluate((handle) => handle === document.activeElement); hop += 1) {
      await page.keyboard.press('Tab');
      expect(await model.evaluate((panel) => panel.contains(document.activeElement))).toBe(true);
    }
    await expect(source).toBeFocused();
    const reviewed = post(page, projectPath + '/op/reviewModelConnections');
    await page.keyboard.press('Enter');
    const review = await reviewed;
    expect(review.ok(), await review.text()).toBe(true);
    expect(review.request().postDataJSON()).toMatchObject({ revision });
    await expect(source).toHaveAttribute('aria-disabled', 'true');
    await expect(target).toHaveAttribute('aria-disabled', 'false');
    await expect(source).toBeFocused();
    for (let count = 0; count < 8 && !await target.evaluate((node) => node === document.activeElement); count += 1) {
      await page.keyboard.press('ArrowRight');
    }
    await expect(target).toBeFocused();
    const edit = post(page, projectPath + '/op/editModel');
    await page.keyboard.press('Enter');
    const response = await edit;
    expect(response.ok(), await response.text()).toBe(true);
    const { result } = await response.json();
    expect(result.status, result.problem?.detail).toBe('applied');
  }
  const source = linear.locator('[data-handleid="output:output"]');
  await connect(model.locator('[data-handleid="output:@task:target_pos"]'), linear.locator('[data-handleid="input:input"]'));
  await connect(source, plant.locator('[data-handleid="input:force"]'));
  await connect(source, output.locator('[data-handleid="input:__new_port__"]'));

  await page.keyboard.press('Meta+4');
  await activate(page, objective.getByRole('button', { name: studioName('addTerm'), exact: true }));
  await activateMenuItem(page, page.getByRole('menu', { name: studioName('addTerm'), exact: true }).getByRole('menuitem', { name: studioName('output'), exact: true }));
  await expect(objective.getByRole('textbox', { name: studioName('measure'), exact: true })).toHaveValue('sqnorm(Output)');
  await setNumber(weight, 2, async () => terms(await savedProject())[0]?.weight);
  await page.keyboard.press('Meta+1');
  await setNumber(nBatches, totalUpdates, trainValue('Batches'));
  await expect(nBatches).toBeEditable();
  await setNumber(batchSize, 4, trainValue('Batch Size'));

  // Simple reaches starts nothing until `start` is chosen to initialize this Model's point mass.
  const shipped = documentPayload(firstTrainTask, taskDocumentSchemaId);
  const problems = async () => (await trialView(request, snapshot.project_id)).problems;
  const plantLink = await stateLinkKey(request, snapshot.project_id, plantId!, 'effector/position');
  const taskOf = (saved: StudioProjectSnapshot) => payloadOf(saved, taskDocument, taskDocumentSchemaId);
  const links = async () => taskOf(await savedProject()).links ?? {};
  expect(await links()).toEqual({});
  await page.keyboard.press('Meta+3');
  const initializes = task.getByRole('combobox', { name: 'Initializes start', exact: true });
  const toggle = async (component: string) => {
    await initializes.click();
    await page.keyboard.type('effector position');
    await page.getByRole('option', { name: `${component} · effector · position`, exact: true }).click();
    await page.keyboard.press('Escape');
  };
  await toggle('PointMass');
  await expect.poll(links).toEqual({ [plantLink]: 'start' });
  expect(await problems()).toEqual([]);
  await page.keyboard.press('Meta+1');
  // A comparison of forces reads one reach: simple reaches' others point every way, and their mean along the reach is
  // flat. The Task view does not edit validation trials yet.
  const [[reachKey, reach]] = Object.entries(shipped.validation_trials!);
  if (forceComparison) {
    const narrowed = await request.patch(projectPath, { data: { revision: (await savedProject()).revision, files: [
      { address: { kind: 'document', id: taskDocument }, patches: [{ op: 'replace', path: '/payload/validation_trials', value: { [reachKey]: reach } }] },
    ] } });
    expect(narrowed.ok(), await narrowed.text()).toBe(true);
  }

  const saved = await savedProject();
  expect(saved.project_id).toBe(snapshot.project_id);
  expect(saved.revision).not.toBe(snapshot.revision);
  expect(Object.values((await plan(saved.revision)).window_map!.steps.find(({ step_id }) => step_id === 'train')!.document_ids))
    .toEqual(expect.arrayContaining(['model', taskDocument, 'objective']));
  expect(String(await trainValue('Batches')())).toBe(String(totalUpdates));
  expect(String(await trainValue('Batch Size')())).toBe('4');
  expect(await trainSettings(request, projectPath)).toMatchObject({
    optimizer: { type: 'adam', learning_rate: { type: 'constant_schedule', value: 0.001 } },
  });
  const savedModel = payloadOf(saved, 'model', modelDocumentSchemaId);
  expect(savedModel.interior.components).toMatchObject({
    [linearId!]: { type: 'feedbax.Linear' }, [plantId!]: { type: 'feedbax.PointMass' },
  });
  expect(keyLabelled(savedModel.ports.inputs, 'target position')).toBeTruthy();
  expect(keyLabelled(savedModel.ports.outputs, 'Output')).toBeTruthy();
  expect(Object.values(savedModel.interior.wires ?? {})).toHaveLength(3);
  expect(taskOf(saved)).toEqual({
    ...shipped, links: { [plantLink]: 'start' },
    ...(forceComparison && { validation_trials: { [reachKey]: reach } }),
  });
  const [term] = terms(saved);
  expect(terms(saved)).toHaveLength(1);
  expect(term).toMatchObject({ weight: 2 });
  const before = await plan(saved.revision);
  expect(before.window_map?.problems).toEqual([]);
  expect(before.rows).toMatchObject([{ key: { variant: 'default', step: 'train', row: 'default' },
    request_id: expect.any(String), status: 'not_run', attempts: [] }]);
  async function reopen() {
    await page.reload();
    await expect(page).toHaveURL(new RegExp(`[?&]project=${snapshot.project_id}(?:&|$)`));
    await activate(page, mapStep(page, 'train'));
    // The window comes back as it was left, on Runs.
    await expect(runs).toBeVisible();
  }
  await reopen();
  expect(await savedProject()).toMatchObject({ project_id: saved.project_id, revision: saved.revision, project: saved.project });
  expect((await plan(saved.revision)).rows).toEqual(before.rows);
  await page.keyboard.press('Meta+4');
  await expect(objective.getByRole('textbox', { name: studioName('measure'), exact: true })).toHaveValue('sqnorm(Output)');
  await expect(weight).toHaveValue('2');
  await page.keyboard.press('Meta+1');
  await expect(nBatches).toHaveValue(String(totalUpdates));
  await expect(batchSize).toHaveValue('4');
  return { saved, projectPath, savedProject, plan, plantId: plantId!, task: taskOf(saved), reach };
}

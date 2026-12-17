import { expect, test, jobTimeout } from './fixtures/studio';
import { windowMap, submittedFor, trainPlan } from './fixtures/stored';
import type { StudioJobSubmission } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture, seedManagedProject } from './fixtures/canonicalTrain';
import { post, readSaved, runStep, runsTable, tab, windowInspector } from './fixtures/page';
import { chooseStepKind, createdFiles } from './fixtures/studioKeyboard';
import { pick, reveal } from './fixtures/controls';
import { studioName } from '../../src/components/activity/studioVocabulary';

// Catches: a Synthesize step that New cannot make from a chosen method, or that is authored in a form the Service
// does not read, so its Method and settings are lost.
test('New makes a Synthesize step whose Method and settings are edited in its inspector', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, []);
  await page.goto(`/?project=${snapshot.project_id}`);
  await page.getByRole('button', { name: studioName('newStep'), exact: true }).click();
  await chooseStepKind(page, 'Synthesize');
  await page.locator('[data-step-choice="feedbax.constant_parameters"]').click();
  await expect(page.locator('[data-map-step="synthesize"] [data-map-detail]')).toBeVisible();

  await mapStep(page, 'synthesize').click();
  await tab(page, 'runs').click();
  await reveal(page, 'inspector');
  const inspector = windowInspector(page);
  await expect(inspector.getByRole('combobox', { name: studioName('method'), exact: true })).toHaveValue('Constant parameters');
  const value = inspector.getByRole('textbox', { name: studioName('value'), exact: true });
  const saving = page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === projectPath);
  await value.fill('2');
  await value.press('Enter');
  expect((await saving).ok()).toBe(true);
  await page.reload();
  await mapStep(page, 'synthesize').click();
  await tab(page, 'runs').click();
  await reveal(page, 'inspector');
  await expect(inspector.getByRole('textbox', { name: studioName('value'), exact: true })).toHaveValue('2');
});

// Catches: a synthesized model an Evaluate or a Train start cannot read, or one read as a Train checkpoint, so the
// Evaluate's result names no origin.
test('a Synthesize step on the shipped Model is run, read by an Evaluate made from it, and starts a Train', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.synthesis', 'seed', studio.home, 'synthesis'));
  const projectPath = `/api/projects/${project}`;
  /** Step `id` as the window map gives it at the current revision. */
  const mapped = async (id: string) => {
    const found = (await windowMap(request, projectPath)).steps.find(({ step_id, variant }) => step_id === id && variant === 'default');
    if (!found) throw new Error(`The window map has no step ${id}`);
    return found;
  };
  const sources = async (id: string) => (await mapped(id)).inputs.map(({ source_step_id }) => source_step_id);
  const header = page.locator('[data-slot="primary"]').getByRole('tabpanel').locator('.studio-window-slot__header');
  const picker = (label: string) => header.getByRole('button', { name: new RegExp(`^${label} Document `) });

  await page.goto(`/?project=${project}`);
  const train = mapStep(page, 'simple-reaches');
  if (await train.getAttribute('aria-pressed') === 'true') await train.click({ modifiers: ['ControlOrMeta'] });
  await expect(train).toHaveAttribute('aria-pressed', 'false');
  await page.getByRole('button', { name: studioName('newStep'), exact: true }).click();
  await chooseStepKind(page, 'Synthesize');
  await page.locator('[data-step-choice="feedbax.constant_parameters"]').click();
  await expect(mapStep(page, 'synthesize')).toBeVisible();
  await mapStep(page, 'synthesize').click();
  await tab(page, 'model').click();
  await expect(picker('Model')).toHaveText('Point mass');
  for (const [view, label] of [['task', 'Task'], ['objective', 'Objective']] as const) {
    await tab(page, view).click();
    await picker(label).click();
    await page.getByRole('menuitemradio', { name: /^Simple reaches/ }).click();
  }
  await expect.poll(async () => Object.values((await mapped('synthesize')).document_ids).sort())
    .toEqual(['point-mass', 'simple-reaches-objective', 'simple-reaches-task']);
  await runStep(page, projectPath, 'synthesize', { firstRow: true });

  await mapStep(page, 'synthesize').click();
  const creating = post(page, `${projectPath}/op/createProjectFiles`);
  await page.getByRole('button', { name: studioName('newStep'), exact: true }).click();
  await chooseStepKind(page, 'Evaluate');
  const created = await creating;
  expect(created.status(), await created.text()).toBe(200);
  const evaluate = createdFiles(created.request()).find(({ kind }) => kind === 'step')!.id;
  await expect.poll(() => sources(evaluate)).toEqual(['synthesize']);
  await runStep(page, projectPath, evaluate, { firstRow: true });
  await tab(page, 'results').click();
  const results = page.locator('[data-slot="primary"]').getByRole('tabpanel');
  await expect(results.getByText(studioName('synthesized'), { exact: true })).toBeVisible();
  await expect(results.getByRole('button', { name: studioName('synthesize'), exact: true })).toBeVisible();
  await expect(tab(page, 'scene')).toBeEnabled();

  await mapStep(page, 'simple-reaches').click();
  await tab(page, 'runs').click();
  await pick(windowInspector(page)
    .getByRole('combobox', { name: studioName('start'), exact: true }), 'Synthesize');
  await expect.poll(() => sources('simple-reaches')).toContain('synthesize');
  await runStep(page, projectPath, 'simple-reaches', { firstRow: true });
});

// Catches a successful synthesized rollout whose recorded position never reaches the Scene.
test('the shipped linear controller draws its solved reach in the Scene', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.synthesis', 'seed_linear', studio.home, 'linear-controller-scene',
  ));
  const projectPath = `/api/projects/${project}`;
  const runsPath = `${projectPath}/train-runs`;
  const { revision } = await readSaved(request, projectPath);
  for (const step of ['synthesize-controller', 'controller-reaches']) {
    const response = await request.post(runsPath, { data: {
      revision, token: `linear-controller-scene-${step}`, run_keys: [{ variant: 'default', step, row: 'default' }],
    } });
    expect(response.status(), await response.text()).toBe(202);
    const [item] = submittedFor((await response.json() as StudioJobSubmission).items, step);
    expect(item?.disposition).toBe('admitted');
    await expect.poll(async () => {
      const plan = await trainPlan(request, projectPath, revision);
      return plan.window_map?.rows.find(({ key }) => key.step === step)?.status;
    }, { timeout: jobTimeout }).toBe('succeeded');
  }

  await page.goto(`/?project=${project}`);
  await mapStep(page, 'controller-reaches').click();
  await tab(page, 'runs').click();
  await runsTable(page).getByRole('button').first().click();
  await tab(page, 'scene').click();
  const scene = page.getByRole('tabpanel', { name: studioName('scene'), exact: true });
  const track = scene.locator('[data-scene-track="picked"]');
  await expect(track).toBeVisible();
  await page.getByRole('slider', { name: studioName('playbackPosition'), exact: true }).press('End');
  await expect.poll(() => track.evaluate((line: SVGPolylineElement) => {
    const count = line.points.numberOfItems;
    if (count < 2) return 0;
    const first = line.points.getItem(0);
    const last = line.points.getItem(count - 1);
    return Math.hypot(last.x - first.x, last.y - first.y);
  })).toBeGreaterThan(1);
});

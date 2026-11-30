import { expect, test } from './fixtures/studio';
import { payloadOf, stepKeys, storedDocument, storedStep } from './fixtures/stored';
import type { APIRequestContext, Page } from '@playwright/test';
import {
  setDocumentSchemaId, type StudioLoadedModelImportResult, type StudioProjectDocument, type StudioProjectSnapshot,
  type StudioProjectWindowMapProblem, type StudioSavedTrainRuns,
} from '../../src/generated/studioContracts';
import { appendManagedFiles, fixture, mapStep, runProjectFixture, seedManagedProject } from './fixtures/canonicalTrain';
import { pick } from './fixtures/controls';

test.use({ viewport: { width: 1440, height: 900 } });

/** The Problems the Service reports, one per place and reason whatever the number of runs it holds for. */
function serviceProblems(problems: readonly StudioProjectWindowMapProblem[]) {
  return new Set(problems.filter(({ code }) => code !== 'blocked_input').map((problem) => JSON.stringify(problem.package != null
    ? [problem.package] : [problem.step, problem.variant, problem.place, problem.path, problem.detail]))).size;
}

const variables = (page: Page) => page.locator('[data-slot="primary"]').getByRole('table', { name: 'Variables', exact: true });
const variableRow = (page: Page, name: string) => variables(page).getByRole('row')
  .filter({ has: page.getByRole('textbox', { name: `Rename ${name}`, exact: true }) });

/** The labels the hold campaign's Set gives itself, its pulse family and the variables of its two entries. */
function setLabels(snapshot: StudioProjectSnapshot) {
  const { entries } = payloadOf(snapshot, 'command-kicks', setDocumentSchemaId);
  const variable = (entry: string, name: string) => (entries[entry] as { task_variables: Record<string, { label: string }> })
    .task_variables[name].label;
  return { set: storedDocument(snapshot, 'command-kicks')!.label!, pulse: entries.pulse.label!, kick: variable('pulse', 'kick'), bias: variable('drift', 'bias') };
}
type SetLabels = ReturnType<typeof setLabels>;

/** What the Task view of the Evaluate that lists its own Set shows of it: its entries and the family's variable. */
async function listedSet(page: Page, { set, pulse, kick: kickLabel }: SetLabels) {
  const entries = variables(page).getByRole('row').filter({ has: page.getByRole('list', { name: `Values ${set}`, exact: true }) })
    .getByRole('listitem');
  await expect.soft(entries, 'The listed Set shows its two entries').toHaveCount(2);
  await expect.soft(entries.filter({ hasText: new RegExp(`^${pulse}\\s*× 4`) }), 'The family is one entry with its count').toHaveCount(1);
  const kick = variableRow(page, kickLabel);
  await expect.soft(kick, 'The family\'s variable is one row').toHaveCount(1);
  const entry = variables(page).getByRole('row').filter({ has: page.getByRole('rowheader', { name: new RegExp(`^${pulse}`) }) });
  await expect.soft(entry.locator('xpath=following-sibling::tr[1]').getByRole('textbox', { name: `Rename ${kickLabel}`, exact: true }),
    'The variable is grouped under its entry').toHaveCount(1);
  const header = page.locator('[data-slot="primary"] .studio-window-slot__header');
  await expect.soft(header.locator('button[data-document] [data-status-mark]'), 'The Task in use has no Problem mark').toHaveCount(0);
}

/** What the Task view of the Evaluate that does not cross its subject's Set shows: none of the Set's variables. */
async function uncrossedSet(page: Page, { kick, bias }: SetLabels) {
  for (const name of [kick, bias]) await expect.soft(variableRow(page, name), `${name} has no row`).toHaveCount(0);
}

const module = 'web.e2e.studio.fixtures.canonical_train';

/** The hold campaign's project, with its Loaded Model loaded through the Service and the Evaluate step that reads it. */
async function holdCampaign(request: APIRequestContext) {
  const { snapshot: seeded, projectPath } = await seedManagedProject(request, await fixture('hold-campaign-files'));
  const archive = Buffer.from(JSON.parse(await runProjectFixture(module, 'hold-campaign-archive')), 'base64');
  const loaded = await request.post(`${projectPath}/loaded-models/import`, {
    params: { revision: seeded.revision, name: 'loaded-controllers', model: 'campaign-point-mass', label: 'Loaded controllers' },
    headers: { 'content-type': 'application/octet-stream' }, data: archive,
  });
  expect(loaded.status(), await loaded.text()).toBe(201);
  const result = await loaded.json() as StudioLoadedModelImportResult;
  if (result.status !== 'imported') throw new Error(`The archive did not load: ${JSON.stringify(result)}`);
  return appendManagedFiles(request, result.snapshot, await fixture('loaded-check-files'));
}

// Catches a view that fails to render a Set entry family, a lowered Set member, a trial family, an Objective family, a
// based Model or a Loaded Model, a Problems count that differs from the Service's, and a member key or generated id shown as a name.
test('every view of every step of a hold-campaign project renders, with only Service names', { tag: '@round' }, async ({ page, request, memberLabels }) => {
  const { snapshot, projectPath } = await holdCampaign(request);
  const plan = await request.get(`${projectPath}/train-runs`, { params: { revision: snapshot.revision, window_map: 'true' } });
  expect(plan.ok(), await plan.text()).toBe(true);
  const expected = serviceProblems((await plan.json() as StudioSavedTrainRuns).window_map!.problems);
  const tabs = page.getByRole('navigation', { name: 'Details', exact: true }).locator('[role="tab"]:not([aria-disabled="true"])');
  const failures = page.getByRole('alert');
  const problems = page.getByRole('button', { name: /^Problems \d+$/ });

  const setViews = new Set<string>();
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  for (const step of stepKeys(snapshot)) {
    await mapStep(page, step).click();
    await expect(tabs.first()).toBeVisible();
    await expect(page.locator('[aria-busy="true"]')).toHaveCount(0);
    for (const view of await tabs.evaluateAll((items) => items.map((item) => item.dataset.commandId!))) {
      await test.step(`${step} ${view}`, async () => {
        const tab = tabs.and(page.locator(`[data-command-id="${view}"]`));
        await tab.click();
        await expect(tab).toHaveAttribute('aria-selected', 'true');
        await expect(page.locator('[aria-busy="true"]')).toHaveCount(0);
        expect.soft(await failures.allInnerTexts(), `${step} ${view} shows no failure`).toEqual([]);
        await expect.soft(problems, 'Studio counts the Service\'s Problems').toHaveAccessibleName(`Problems ${expected}`);
        const sets = view === 'task' && { 'loaded-check': listedSet, 'kick-check': uncrossedSet }[step];
        if (sets) {
          await sets(page, setLabels(snapshot));
          setViews.add(step);
        }
        await memberLabels(`${step} ${view}`);
      });
    }
  }
  expect(setViews, 'Both Evaluates\' Task views were checked').toEqual(new Set(['loaded-check', 'kick-check']));
});

// Catches a Set entry's row that opens an empty Inspector, or that loses its selection.
test('a Set entry row is selected with no Inspector of its own, as with nothing selected', { tag: '@round' }, async ({ page, request }) => {
  const { snapshot } = await holdCampaign(request);
  const { pulse, kick } = setLabels(snapshot);
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'loaded-check').click();
  await page.getByRole('tab', { name: 'Task', exact: true }).click();
  await variableRow(page, kick).getByRole('rowheader').click();
  await expect(inspector).toContainText(kick);
  const entry = variables(page).getByRole('row').filter({ has: page.getByRole('rowheader', { name: new RegExp(`^${pulse}`) }) });
  await entry.getByRole('rowheader').click();
  await expect(entry).toHaveAttribute('aria-selected', 'true');
  await expect(inspector).toBeHidden();
});

// Catches an Evaluate of a Loaded Model, which sweeps no subject, drawn without its Trials field or saving a choice elsewhere.
test('a Loaded Model Evaluate chooses its trials', { tag: '@round' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await holdCampaign(request);
  const plan = await request.get(`${projectPath}/train-runs`, { params: { revision: snapshot.revision, window_map: 'true' } });
  const offered = (await plan.json() as StudioSavedTrainRuns).window_map!.rows
    .find(({ key }) => key.step === 'loaded-check')!.evaluation_conditions!;
  expect(offered.length, 'The Loaded Model Evaluate plans trials').toBeGreaterThan(1);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'loaded-check').click();
  await page.getByRole('tab', { name: 'Runs', exact: true }).click();
  const trials = page.getByRole('region', { name: 'Trials', exact: true });
  await pick(trials.getByRole('combobox'), 'Selected Conditions');
  await expect(trials.getByRole('checkbox'), 'It offers the trials the Service plans').toHaveCount(offered.length);
  const saving = page.waitForResponse((response) => response.request().method() === 'PATCH'
    && new URL(response.url()).pathname === projectPath);
  await trials.getByRole('checkbox').nth(1).check();
  expect((await saving).ok()).toBe(true);
  await expect(page.getByText('Edited', { exact: true })).toBeHidden();
  const opened = await request.get(`${projectPath}/open`);
  const step = storedStep((await opened.json() as StudioProjectDocument).snapshot, 'loaded-check')!;
  expect(step.base).toMatchObject({ inline: { params: { trial_set: { kind: 'conditions', ids: [offered[1].id] } } } });
});

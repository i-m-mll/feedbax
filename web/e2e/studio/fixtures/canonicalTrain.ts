import { expect, type APIRequestContext, type Locator, type Page, type TestInfo } from '@playwright/test';
import type { StudioProjectDocument, StudioProjectMembers, StudioStepTrials } from '../../../src/generated/studioContracts';
import { createHash } from 'node:crypto';
import { readFile, rename, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { readSaved } from './page';
import { runPython } from './python';
import { pythonSeeds, type Seed } from './seeds/registry';
import { activate, activateMenuItem, chooseStepKind, number, testProjectName } from './studioKeyboard';
import { studioName } from '../../../src/components/activity/studioVocabulary';


/** Runs a pure project-file generator (an action named `…files`) once per arguments and Python source. */
async function generatedFiles(module: string, arguments_: readonly string[]) {
  const root = process.env.FEEDBAX_STUDIO_E2E_FIXTURES;
  if (root === undefined) throw new Error('The Studio global setup did not create the fixture cache');
  const path = join(root, createHash('sha256').update(JSON.stringify([module, ...arguments_])).digest('hex') + '.json');
  const cached = await readFile(path, 'utf8').catch(() => undefined);
  if (cached !== undefined) return cached;
  const output = await runPython({ module }, arguments_);
  const staging = `${path}.${process.pid}`;
  await writeFile(staging, output);
  await rename(staging, path);
  return output;
}

export async function runProjectFixture(module: string, ...arguments_: string[]) {
  if (/(^|-)files$/.test(arguments_[0] ?? '')) return generatedFiles(module, arguments_);
  return runPython({ module }, arguments_);
}

/** The canonical Train fixture's files for a seed action (`…-files`), or what another of its actions prints. */
export async function fixture(action: `${string}-files`, ...arguments_: string[]): Promise<readonly Seed[]>;
export async function fixture(action: string, ...arguments_: string[]): Promise<unknown>;
export async function fixture(action: string, ...arguments_: string[]) {
  if (action.endsWith('-files')) return pythonSeeds(CANONICAL_TRAIN, action, ...arguments_);
  return JSON.parse(await runProjectFixture(CANONICAL_TRAIN, action, ...arguments_));
}

const CANONICAL_TRAIN = 'web.e2e.studio.fixtures.canonical_train';

export async function seedManagedProject(request: APIRequestContext, files: readonly Seed[], origin = '') {
  const response = await request.post(origin + '/api/op/newProject', { data: { name: testProjectName() } });
  expect(response.status(), await response.text()).toBe(200);
  const { snapshot, configuration } = await response.json() as StudioProjectDocument;
  return { ...await appendManagedFiles(request, snapshot, files, origin), configuration };
}

export async function appendManagedFiles(
  request: APIRequestContext, initial: Pick<StudioProjectMembers, 'project_id' | 'revision'>, files: readonly Seed[], origin = '',
) {
  let revision = initial.revision;
  const projectPath = `/api/projects/${initial.project_id}`;
  for (const file of files) {
    const saved = await request.post(`${origin}${projectPath}/op/createProjectFiles`, { data: { revision, files: [file] } });
    expect(saved.status(), await saved.text()).toBe(200);
    ({ revision } = await saved.json() as StudioProjectMembers);
  }
  return { snapshot: await readSaved(request, `${origin}${projectPath}`), projectPath };
}

/** A Runs table row's accessible name: its ordinal, then the run's label. */
export function runName(label: string) {
  return new RegExp(`^\\d+ ${label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}$`);
}

type RowKey = { readonly variant: string; readonly step: string; readonly row: string };

/** The name the Runs table draws for a saved row. */
export function shownRunLabel(row: { readonly name: string }) {
  return row.name;
}

type DrawnMap = { readonly rows: readonly { readonly key: RowKey; readonly name: string }[] };

/** The name the Runs table draws for the saved row at `key`. */
export function drawnRunLabel(map: DrawnMap, key: RowKey) {
  const row = map.rows.find((item) => item.key.variant === key.variant && item.key.step === key.step && item.key.row === key.row);
  if (!row) throw new Error(`The window map has no run ${JSON.stringify(key)}.`);
  return row.name;
}

/** The name the window map gives a run's step. */
export function drawnStepLabel(map: { readonly steps: readonly { readonly variant: string; readonly step_id: string; readonly label: string }[] }, key: Omit<RowKey, 'row'>) {
  return map.steps.find((step) => step.variant === key.variant && step.step_id === key.step)!.label;
}

/** The trials the step of `key` states at `revision`, which the plan only counts, and those its run recorded. */
export async function stepTrials(
  request: APIRequestContext, projectPath: string, revision: string, { variant, step, row }: Pick<RowKey, 'variant' | 'step'> & Partial<RowKey>,
) {
  const response = await request.get(`${projectPath}/step-trials`, { params: { revision, variant, step, ...row === undefined ? {} : { row } } });
  expect(response.ok(), await response.text()).toBe(true);
  return await response.json() as StudioStepTrials;
}

/** A step's card on the map, found by its id since the card reads the step's name. */
export function mapCard(scope: Page | Locator, stepId: string) {
  return scope.locator(`[data-map-card][data-map-step="${stepId}"]`);
}

export function mapStep(page: Page, stepId: string) {
  return page.locator(`[data-map-step="${stepId}"] button[data-canvas-focus]`);
}

/** The label of an axis on a map card (a sweep, a Set used across runs, or copies of a run), which opens the list of its values. */
export function sweepLabel(card: Locator, sweep: string) {
  return card.getByRole('button', { name: new RegExp(`^(?:Sweep|Set|Copies) ${sweep} \\d+$`) });
}

/** Chooses a value from a sweep's label on a map card; with Shift, adds it to the chosen values. */
export async function chooseSweepValue(card: Locator, sweep: string, value: string, extend = false) {
  await sweepLabel(card, sweep).click();
  await card.page().getByRole('menuitem', { name: value, exact: true }).click({ modifiers: extend ? ['Shift'] : [] });
}

export async function chooseTrainSuccessor(page: Page) {
  await chooseStepKind(page, 'Train');
}

export async function captureStudioWindow(page: Page, info: TestInfo, name: string) {
  const path = info.outputPath(`${name}.png`);
  await page.screenshot({ path, animations: 'disabled' });
  await info.attach(name, { path, contentType: 'image/png' });
}

export async function openResultsSlot(page: Page) {
  const split = page.getByRole('button', { name: studioName('splitDetails'), exact: true });
  if (await split.isVisible()) await split.click();
  await page.locator('[data-slot="secondary"] > section').focus();
  const rail = page.getByRole('navigation', { name: studioName('details'), exact: true });
  await rail.getByRole('tab', { name: studioName('results'), exact: true }).click();
}

export async function enter(field: Locator, value: string) {
  await field.fill(value);
  await field.press('Enter');
}

/** Sweeps the learning rate over three values; `store` is the Apply To choice when another run reads the step. */
export async function authorLearningRateSweep(rate: Locator, store?: string) {
  const page = rate.page();
  await activate(page, rate.getByRole('button', { name: 'Learning Rate kind: Value', exact: true }));
  await activateMenuItem(page, page.getByRole('menuitemradio', { name: studioName('sweep'), exact: true }));
  const text = rate.getByRole('textbox', { name: 'Learning Rate Value', exact: true });
  await expect(text).toBeFocused();
  await expect(text).toHaveValue('0.001');
  await number(page, text, '0.001, 0.002, 0.003');
  if (store) await activateMenuItem(page, page.getByRole('menu', { name: studioName('applyTo'), exact: true }).getByRole('menuitem', { name: store, exact: true }));
  for (const value of ['0.001', '0.002', '0.003']) await expect(rate.getByText(value, { exact: true })).toBeVisible();
}

import { expect, test } from './fixtures/studio';
import { type Locator, type Page } from '@playwright/test';
import { setDocumentSchemaId, type StudioJobSnapshot, type StudioProjectSnapshot, type StudioSavedTrainRuns } from '../../src/generated/studioContracts';
import { chooseSweepValue, enter, mapStep, runProjectFixture, sweepLabel } from './fixtures/canonicalTrain';
import { applyTo, modelEdit, outlineRow, placeFromLibrary } from './fixtures/controls';
import { baseOf, documentLabelled, payloadOf, storedStep } from './fixtures/stored';

/** The axis `axis` of step `step`'s sweep as stored. */
const axisOf = (snapshot: StudioProjectSnapshot, step: string, axis: string) => storedStep(snapshot, step)?.sweep?.axes?.[axis];
/** The keys of the entries of Set document `key`. */
const entryKeys = (snapshot: StudioProjectSnapshot, key: string) => Object.keys(payloadOf(snapshot, key, setDocumentSchemaId).entries).sort();

test.use({ viewport: { width: 1440, height: 900 } });

const tab = (page: Page, name: string) => page.getByRole('tab', { name, exact: true });

/** Opens a mark's context menu and chooses a command from it. */
async function fromMenu(target: Locator, command: string) {
  await target.click({ button: 'right' });
  await target.page().getByRole('menuitem', { name: command, exact: true }).click();
}

test('authors a set across runs: Duplicate Run, Save Set, a set as a sweep, Inline Set', { tag: '@round' }, async ({ page, request, studio }) => {
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.set_authoring', 'seed', studio.home, 'sets'));
  const path = '/api/projects/' + project;
  const runPath = path + '/train-runs';
  const runs = page.getByRole('table', { name: 'Runs', exact: true });
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const model = page.locator('[data-slot="primary"]').getByRole('tabpanel', { name: 'Model', exact: true });
  const card = (step: string) => page.locator(`[data-map-step="${step}"]`);
  const marks = (step: string) => card(step).locator('.studio-map-run-mark');
  const mutation = (method: string, route: string) => page.waitForResponse((response) =>
    response.request().method() === method && new URL(response.url()).pathname === route);

  async function snapshot() {
    const response = await request.get(path);
    expect(response.ok(), await response.text()).toBe(true);
    return await response.json() as StudioProjectSnapshot;
  }
  async function plan() {
    const response = await request.get(runPath, { params: { revision: (await snapshot()).revision, window_map: 'true' } });
    expect(response.ok(), await response.text()).toBe(true);
    return (await response.json() as StudioSavedTrainRuns).window_map!;
  }
  async function evaluations(step: string) {
    return Object.fromEntries((await plan()).evaluations!.filter(({ key }) => key.step === step)
      .map(({ key, request_id, status }) => [key.row, { request_id, status }]));
  }
  async function rows(step: string) {
    return (await plan()).rows.filter(({ key }) => key.step === step).map(({ key }) => key.row).sort();
  }
  async function saved() {
    await expect(page.getByText('Edited', { exact: true })).toBeHidden();
  }
  async function run(step: string, count: number) {
    await mapStep(page, step).click();
    await tab(page, 'Runs').click();
    const admitted = mutation('POST', runPath);
    await page.getByRole('tabpanel', { name: 'Runs', exact: true }).getByRole('button', { name: 'Run', exact: true }).click();
    expect((await admitted).status()).toBe(202);
    await expect(runs.getByText('Done', { exact: true })).toHaveCount(count, { timeout: 90_000 });
    const failed = (await (await request.get('/api/jobs', { params: { project } })).json() as StudioJobSnapshot).jobs
      .filter(({ status }) => status === 'failed').map(({ kind, reason }) => ({ kind, reason }));
    expect(failed).toEqual([]);
  }
  async function editModel(
    action: () => Promise<unknown>, selection: { axes: Record<string, string[]>; chosen_steps?: string[] }, store?: string,
  ) {
    const edited = await modelEdit(page, path, action, store);
    expect(edited.ok(), await edited.text()).toBe(true);
    expect(edited.request().postDataJSON()).toMatchObject(selection);
    const { result } = await edited.json() as { result: { status: string; problem?: { detail: string } } };
    expect(result.status, result.problem?.detail).toBe('applied');
    await saved();
  }
  /** The runs an optional axis keeps beside their copies: its first mark, named by no value. */
  async function chooseOriginals(step: string, axis: string) {
    await sweepLabel(card(step), axis).click();
    await page.getByRole('menu', { name: `Sweep ${axis}` }).getByRole('menuitem').first().click();
  }

  await page.goto('/?project=' + encodeURIComponent(project), { waitUntil: 'domcontentloaded' });
  await run('train', 1);
  await run('train_b', 1);
  await run('pair', 2);
  const before = await evaluations('pair');
  expect(Object.keys(before)).toHaveLength(2);

  // One run selected gains one copy; Undo removes it.
  await marks('pair').first().click();
  await fromMenu(marks('pair').first(), 'Duplicate Run');
  await expect(marks('pair')).toHaveCount(3);
  await saved();
  await page.keyboard.press('ControlOrMeta+z');
  await expect(marks('pair')).toHaveCount(2);
  await saved();

  // The whole card gains a copy of each run, which is selected; an added component and its wire is stored on it.
  await mapStep(page, 'pair').click();
  await fromMenu(marks('pair').first(), 'Duplicate Run');
  await expect(marks('pair')).toHaveCount(4);
  await saved();
  await tab(page, 'Model').click();
  await expect(model.locator('.react-flow__node[data-id="plant"]')).toBeVisible();
  await editModel(() => placeFromLibrary(page, 'GRU'), { axes: { run: ['run-2'] } });
  const gru = model.locator('.react-flow__node').filter({ hasText: 'GRU' }).first();
  await expect(gru).toHaveClass(/\bdraggable\b/);
  const handle = (direction: 'input' | 'output') => gru.locator(`[data-handleid="${direction}:hidden"]`);
  await editModel(async () => {
    await handle('output').hover();
    await page.mouse.down();
    await handle('input').hover();
    await page.mouse.up();
  }, { axes: { run: ['run-2'] } });

  // The original runs gain another copy: an intervention on it.
  await chooseOriginals('pair', 'Run');
  await fromMenu(marks('pair').first(), 'Duplicate Run');
  await expect(marks('pair')).toHaveCount(6);
  await saved();
  await outlineRow(page, 'Wrapper.Force → Plant.force').click();
  await inspector.getByRole('button', { name: 'Add Attachment', exact: true }).click();
  await editModel(() => page.getByRole('menuitem', { name: 'Add Intervention', exact: true }).click(), { axes: { run: ['run-3'] } });

  // And once more: a field.
  await chooseOriginals('pair', 'Run');
  await fromMenu(marks('pair').first(), 'Duplicate Run');
  await expect(marks('pair')).toHaveCount(8);
  await saved();
  await outlineRow(page, 'Plant').click();
  await editModel(() => enter(inspector.getByRole('textbox', { name: 'Mass', exact: true }), '3'), { axes: { run: ['run-4'] } });

  const edited = await evaluations('pair');
  expect(Object.keys(edited)).toHaveLength(8);
  for (const [row, original] of Object.entries(before)) expect(edited[row]).toEqual(original);
  const copies = Object.entries(edited).filter(([row]) => !(row in before));
  expect(new Set(copies.map(([, { request_id }]) => request_id)).size).toBe(6);
  for (const [, { request_id, status }] of copies) {
    expect(Object.values(before).map((item) => item.request_id)).not.toContain(request_id);
    expect(status).not.toBe('succeeded');
  }

  // A refused Save Set lands on the axis's label, not on the step.
  const sets = (url: URL) => url.pathname === path + '/authoring/sets';
  await page.route(sets, (route) => route.fulfill({ status: 422, json: { detail: 'The axis holds no values.' } }));
  await sweepLabel(card('pair'), 'Run').click();
  await page.getByRole('menuitem', { name: 'Save Set', exact: true }).click();
  await expect(sweepLabel(card('pair'), 'Run')).toHaveAccessibleDescription('The axis holds no values.');
  await expect(page.locator('[aria-description="The axis holds no values."]')).toHaveCount(1);
  await page.unroute(sets);

  // Save Set: the axis reads the new set `set`, named Set.
  await sweepLabel(card('pair'), 'Run').click();
  await page.getByRole('menuitem', { name: 'Save Set', exact: true }).click();
  await expect(sweepLabel(card('pair'), 'Set')).toBeVisible();
  await saved();
  const stored = await snapshot();
  expect(axisOf(stored, 'pair', 'run')).toMatchObject({ set: 'set', optional: true });
  expect(entryKeys(stored, 'set')).toEqual(['run-2', 'run-3', 'run-4']);
  expect(await evaluations('pair')).toEqual(edited);

  // A Train card's Add Sweep offers the set, and has one run per entry.
  await mapStep(page, 'other').click();
  await card('other').getByRole('button', { name: 'Add Sweep Other', exact: true }).click();
  await page.getByRole('menuitem', { name: 'Set', exact: true }).click();
  await expect(marks('other')).toHaveCount(3);
  await saved();
  expect(await rows('other')).toEqual(['set=run-2', 'set=run-3', 'set=run-4']);

  // An entry edited from the Train card with the Evaluate card taken out makes a set based on `set`.
  await chooseSweepValue(card('other'), 'Set', 'Run 4');
  await tab(page, 'Model').click();
  await mapStep(page, 'pair').click({ modifiers: ['Shift'] });
  await outlineRow(page, 'Plant').click();
  // The edit reaches the Evaluate card's runs too, so it asks where it applies; Escape stores nothing.
  const mass = inspector.getByRole('textbox', { name: 'Mass', exact: true });
  const unasked = (await snapshot()).revision;
  await enter(mass, '4');
  await expect(applyTo(page)).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(applyTo(page)).toBeHidden();
  expect((await snapshot()).revision).toBe(unasked);
  // Selected Readers names the Train card only, and it alone reads the changed entry.
  await editModel(async () => {
    await enter(mass, '4');
    await expect(applyTo(page).getByRole('menuitem', { name: 'Selected Readers', exact: true }))
      .toHaveAccessibleDescription('Other');
  }, { chosen_steps: ['other'], axes: { set: ['run-4'] } }, 'Selected Readers');
  const narrowed = await snapshot();
  const based = documentLabelled(narrowed, 'Set 2');
  expect(baseOf(narrowed, based)).toBe('set');
  expect(axisOf(narrowed, 'other', 'set')).toMatchObject({ set: based });
  expect(axisOf(narrowed, 'pair', 'run')).toMatchObject({ set: 'set', optional: true });
  await sweepLabel(card('other'), 'Set 2').click();
  const listed = page.getByRole('menuitemradio');
  await expect(listed).toHaveText(['Set', 'Set 2']);
  await expect(page.getByRole('menuitemradio', { name: 'Set 2', exact: true })).toHaveAttribute('aria-checked', 'true');
  await page.keyboard.press('Escape');

  // Inline Set returns the Evaluate card to an inline axis, and no run is out of date.
  await sweepLabel(card('pair'), 'Set').click();
  await page.getByRole('menuitem', { name: 'Inline Set', exact: true }).click();
  await expect(sweepLabel(card('pair'), 'Run')).toBeVisible();
  await saved();
  const inlined = axisOf(await snapshot(), 'pair', 'run');
  expect(inlined && 'set' in inlined).toBe(false);
  expect(await evaluations('pair')).toEqual(edited);
});

test('a required Set keeps its axis when its last entry is removed, marked until an entry is added', { tag: '@slow' }, async ({ page, request, studio }) => {
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.set_authoring', 'seed_entries', studio.home, 'entries'));
  const card = page.locator('[data-map-step="train"]');
  const marks = card.locator('.studio-map-run-mark');
  const label = () => sweepLabel(card, 'Set');
  // The label's own description, not its accessible one, which a hover tip it showed last can still supply.
  const empty = 'A required Set has no entries.';
  async function entries() {
    const response = await request.get('/api/projects/' + project);
    expect(response.ok(), await response.text()).toBe(true);
    return entryKeys(await response.json() as StudioProjectSnapshot, 'set');
  }
  async function removeEntry(entry: string) {
    await label().click();
    await page.getByRole('menuitem', { name: 'Remove Entry', exact: true }).hover();
    await page.getByRole('menu', { name: 'Remove Entry', exact: true }).getByRole('menuitem', { name: entry, exact: true }).click();
    await expect(page.getByText('Edited', { exact: true })).toBeHidden();
  }

  await page.goto('/?project=' + encodeURIComponent(project), { waitUntil: 'domcontentloaded' });
  await expect(marks).toHaveCount(2);
  await removeEntry('Light');
  await expect(marks).toHaveCount(1);
  await expect(label()).not.toHaveAttribute('aria-description');

  // The last entry goes too: the Set is stored empty, and its axis stays on the card with the Problem, after a reload.
  await removeEntry('Heavy');
  await expect(marks).toHaveCount(0);
  expect(await entries()).toEqual([]);
  await page.reload({ waitUntil: 'domcontentloaded' });
  await expect(label()).toHaveAttribute('aria-description', empty);

  // Add Entry, offered on the empty Set's axis, repairs it.
  await label().click();
  await page.getByRole('menuitem', { name: 'Add Entry', exact: true }).click();
  await expect(marks).toHaveCount(1);
  await expect(label()).not.toHaveAttribute('aria-description');
  expect(await entries()).toHaveLength(1);
});

import { expect, test } from './fixtures/studio';
import type { APIRequestContext } from '@playwright/test';
import { taskDocumentSchemaId } from '../../src/generated/studioContracts';
import { enter, fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { documentKeys, payloadOf, storedDocument } from './fixtures/stored';
import { readSaved, tab, windowInspector } from './fixtures/page';
import { studioName } from '../../src/components/activity/studioVocabulary';

/** The Task made from the Delayed reaches example, once the project holds it. */
async function delayedReaches(request: APIRequestContext, projectPath: string) {
  const saved = await readSaved(request, projectPath);
  const key = documentKeys(saved).find((item) => storedDocument(saved, item)?.label === 'Delayed reaches');
  return key === undefined ? undefined : payloadOf(saved, key, taskDocumentSchemaId);
}

// Catches a Merge that writes more than one cell or loses the span on reload, an absent cell drawn the same as a cell
// holding its absent value (or drawn without the value), a column drag that does not reorder the epochs, and a grid
// that squashes its columns or scrolls its signal names away once five columns do not fit.
test('the epochs grid merges cells, draws an absent cell apart from a zero, reorders columns and scrolls with its names held', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const task = () => delayedReaches(request, projectPath);
  const primary = page.locator('[data-slot="primary"]');
  const grid = primary.getByRole('tabpanel').getByRole('table', { name: studioName('epochs'), exact: true });
  const row = (name: string) => grid.getByRole('row').filter({ has: page.getByRole('textbox', { name: `Rename ${name}`, exact: true }) });
  const cells = (name: string) => row(name).locator('td[data-cell]');
  const header = (name: string) => grid.locator('th[data-epoch]').filter({ has: page.getByRole('textbox', { name: `Rename ${name}`, exact: true }) });
  const openTask = async () => {
    await mapStep(page, 'train').click();
    await tab(page, 'task').click();
  };

  await page.goto(`/?project=${snapshot.project_id}`);
  await openTask();
  await primary.locator('.studio-window-slot__header').getByRole('button', { name: /^Task Document / }).click();
  await page.getByRole('menu', { name: studioName('taskDocument'), exact: true }).getByRole('menuitem', { name: studioName('new'), exact: true }).click();
  await page.getByRole('menuitem', { name: /delayed/i }).click();
  await page.keyboard.press('Escape');
  await expect.poll(async () => Object.values((await task())?.epochs ?? {}).map(({ label }) => label)).toEqual(['hold', 'cue', 'move']);

  // target_on is absent in hold, where it reads its absent value 0; its cell over cue and move is given 0.
  await enter(cells('target on').nth(1).getByRole('textbox'), '0');
  await expect(cells('target on').nth(1).getByRole('textbox')).toHaveValue('0');
  const absent = cells('target on').nth(0).getByRole('textbox', { name: 'Absent 0', exact: true });
  await expect(absent).toHaveAttribute('placeholder', '0');
  await expect(absent).toHaveValue('');
  await expect(cells('target on').nth(1).getByRole('textbox', { name: /^Absent/ })).toHaveCount(0);
  const look = (locator: typeof absent) => locator.evaluate((node) => ({ hatch: getComputedStyle(node).backgroundImage }));
  const absentLook = await look(absent);
  const zeroLook = await look(cells('target on').nth(1).getByRole('textbox'));
  expect(absentLook.hatch).toContain('gradient');
  expect(zeroLook.hatch).not.toContain('gradient');

  // target_pos is absent in hold and one cell over cue and move: its cells under all three columns merge into one.
  await cells('target position').nth(0).click();
  await cells('target position').nth(1).click({ modifiers: ['Shift'], position: { x: 4, y: 4 } });
  await page.getByRole('button', { name: 'Cells target position', exact: true }).click();
  await page.getByRole('menuitem', { name: studioName('merge'), exact: true }).click();
  await expect.poll(async () => Object.values((await task())?.signals.target_pos?.cells ?? {}).map(({ first_epoch, last_epoch }) => [first_epoch, last_epoch])).toEqual([['hold', 'move']]);
  await expect(cells('target position')).toHaveCount(1);
  await expect(cells('target position')).toHaveAttribute('colspan', '3');

  // Dragging cue's handle onto the leading half of hold puts cue first.
  const hold = await header('hold').boundingBox();
  await grid.getByRole('img', { name: 'Move cue', exact: true }).dragTo(header('hold'), {
    targetPosition: { x: 8, y: hold!.height / 2 },
  });
  await expect.poll(async () => Object.values((await task())?.epochs ?? {}).map(({ label }) => label)).toEqual(['cue', 'hold', 'move']);

  for (const name of ['reach', 'settle']) {
    await grid.getByRole('button', { name: studioName('addEpoch'), exact: true }).click();
    await enter(grid.getByRole('textbox', { name: studioName('addEpoch'), exact: true }), name);
    await expect(header(name)).toBeVisible();
  }
  await expect.poll(async () => Object.keys((await task())?.epochs ?? {}).length).toBe(5);

  // Moving cue out of the merged cell leaves it over hold and move, the cell still stored once.
  await page.reload();
  await openTask();
  await expect(cells('target position').locator('xpath=self::*[@colspan="2"]')).toHaveCount(1);
  await expect(cells('target position').getByRole('textbox', { name: 'target position', exact: true })).toHaveCount(1);
  expect(Object.values((await task())?.signals.target_pos?.cells ?? {}).map(({ first_epoch, last_epoch }) => [first_epoch, last_epoch])).toEqual([['hold', 'move']]);
  await expect(grid.locator('th[data-epoch]')).toHaveCount(5);

  await page.setViewportSize({ width: 900, height: 900 });
  const box = grid.locator('xpath=ancestor::*[contains(@class, "studio-table-box")][1]');
  await expect.poll(() => box.evaluate((node) => node.scrollWidth - node.clientWidth)).toBeGreaterThan(0);
  const columnWidth = (await header('hold').boundingBox())!.width;
  const rem = await page.evaluate(() => parseFloat(getComputedStyle(document.documentElement).fontSize));
  expect(columnWidth).toBeGreaterThanOrEqual(8 * rem - 1);
  const name = row('target position').locator('th').first();
  const before = (await name.boundingBox())!.x;
  const settle = (await header('settle').boundingBox())!.x;
  await box.evaluate((node) => { node.scrollLeft = node.scrollWidth; });
  await expect.poll(async () => (await header('settle').boundingBox())!.x).toBeLessThan(settle);
  expect((await name.boundingBox())!.x).toBe(before);
});

// Catches a structure change the grid waits on the service's compile to draw (each change below is drawn while its
// store is held), and a refused change that stays drawn once the service refuses it.
test('structure changes are drawn before the service answers and a refused one is undone', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const spans = async () => Object.values((await delayedReaches(request, projectPath))?.signals.target_pos?.cells ?? {})
    .map(({ first_epoch, last_epoch }) => [first_epoch, last_epoch]);
  const primary = page.locator('[data-slot="primary"]');
  const grid = primary.getByRole('tabpanel').getByRole('table', { name: studioName('epochs'), exact: true });
  const cells = (name: string) => grid.getByRole('row')
    .filter({ has: page.getByRole('textbox', { name: `Rename ${name}`, exact: true }) }).locator('td[data-cell]');
  const header = (name: string) => grid.locator('th[data-epoch]').filter({ has: page.getByRole('textbox', { name: `Rename ${name}`, exact: true }) });

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'task').click();
  await primary.locator('.studio-window-slot__header').getByRole('button', { name: /^Task Document / }).click();
  await page.getByRole('menu', { name: studioName('taskDocument'), exact: true }).getByRole('menuitem', { name: studioName('new'), exact: true }).click();
  await page.getByRole('menuitem', { name: /delayed/i }).click();
  await page.keyboard.press('Escape');
  await expect(cells('target position')).toHaveCount(2);

  // Each structure change's store is held until the grid is checked; a rename is then refused.
  let release: (() => void) | undefined;
  await page.route((url) => url.pathname === `${projectPath}/op/readTrialAuthoring`, async (route) => {
    const change = (route.request().postDataJSON() as { change?: { kind: string; changes: { op: string }[] } }).change;
    if (change?.kind !== 'structure') return route.fallback();
    await new Promise<void>((resolve) => { release = resolve; });
    release = undefined;
    if (change.changes[0].op === 'rename') return route.fulfill({ status: 422, json: { refusals: [{ code: 'invalid_delta', detail: 'Refused.' }] } });
    return route.fallback();
  });
  const answer = async () => {
    await expect.poll(() => release !== undefined).toBe(true);
    release!();
  };

  await cells('target position').nth(0).getByRole('textbox', { name: /^Absent/ }).click();
  await page.keyboard.type('start');
  await page.keyboard.press('Enter');
  await expect(cells('target position').nth(0).getByRole('textbox', { name: /^Absent/ })).toHaveCount(0);
  await answer();
  await expect.poll(spans).toEqual([['hold', 'hold'], ['cue', 'move']]);

  await cells('target position').nth(0).click();
  await cells('target position').nth(1).click({ modifiers: ['Shift'], position: { x: 4, y: 4 } });
  await page.getByRole('button', { name: 'Cells target position', exact: true }).click();
  await page.getByRole('menuitem', { name: studioName('merge'), exact: true }).click();
  await expect(cells('target position')).toHaveCount(1);
  await expect(cells('target position')).toHaveAttribute('colspan', '3');
  await answer();
  await expect.poll(spans).toEqual([['hold', 'move']]);

  await cells('target position').nth(0).click({ position: { x: 4, y: 4 } });
  await page.getByRole('button', { name: 'Cells target position', exact: true }).click();
  await page.getByRole('menuitem', { name: studioName('split'), exact: true }).click();
  await expect(cells('target position').nth(0)).not.toHaveAttribute('colspan', '3');
  await answer();
  await expect.poll(spans).toEqual([['hold', 'hold']]);

  await grid.getByRole('button', { name: studioName('addEpoch'), exact: true }).click();
  await enter(grid.getByRole('textbox', { name: studioName('addEpoch'), exact: true }), 'settle');
  await expect(header('settle')).toBeVisible();
  await answer();
  await expect.poll(async () => Object.keys((await delayedReaches(request, projectPath))?.epochs ?? {}).length).toBe(4);

  await enter(grid.getByRole('textbox', { name: 'Rename target position', exact: true }), 'aim');
  await expect(cells('aim')).toHaveCount(4);
  await answer();
  await expect(cells('target position')).toHaveCount(4);
  await expect(cells('aim')).toHaveCount(0);
});

// Catches a New that acts before the authoring catalog is read instead of opening with Blank alone, or whose menu does
// not gain the examples once the catalog arrives, a New from an example that shows the file's key instead of the
// example's label, an absent cell that takes no caret (so only the Inspector could fill it), typed text that is dropped
// or written as two edits, and a present cell emptied of its text that is refused or stored empty instead of becoming
// absent.
test('a Task from an example shows its label, and typing into an absent cell makes it present', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const saved = () => readSaved(request, projectPath);
  const spans = async () => Object.values((await delayedReaches(request, projectPath))?.signals.target_pos?.cells ?? {})
    .map(({ first_epoch, last_epoch }) => [first_epoch, last_epoch]);
  const primary = page.locator('[data-slot="primary"]');
  const picker = primary.locator('.studio-window-slot__header').getByRole('button', { name: /^Task Document / });
  const grid = primary.getByRole('tabpanel').getByRole('table', { name: studioName('epochs'), exact: true });
  async function command(name: string) {
    await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
    await page.getByRole('dialog', { name: studioName('commandPalette') }).getByRole('option', { name: new RegExp(`^${name}\\b`) }).click();
  }
  const cells = grid.getByRole('row')
    .filter({ has: page.getByRole('textbox', { name: 'Rename target position', exact: true }) }).locator('td[data-cell]');

  let readCatalog!: () => void;
  const catalogHeld = new Promise<void>((resolve) => { readCatalog = resolve; });
  await page.route('**/api/op/readAuthoringCatalog', async (route) => { await catalogHeld; await route.fallback(); });
  const documents = async () => documentKeys(await saved()).sort();
  const before = await documents();

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'task').click();
  await expect(picker).toHaveText('Simple reaches');
  await picker.click();
  const menu = page.getByRole('menu', { name: studioName('taskDocument'), exact: true });
  const newMenu = page.getByRole('menu', { name: studioName('new'), exact: true });
  await menu.getByRole('menuitem', { name: studioName('new'), exact: true }).click();
  await expect(newMenu.getByRole('menuitem')).toHaveText(['Blank']);
  readCatalog();
  await expect(newMenu.getByRole('menuitem', { name: 'Delayed reaches', exact: true })).toBeVisible();
  expect(await documents()).toEqual(before);
  await page.getByRole('menuitem', { name: 'Delayed reaches', exact: true }).click();
  const rename = primary.locator('.studio-window-slot__header').getByRole('textbox');
  await expect(rename).toBeFocused();
  await expect(rename).toHaveValue('Delayed reaches');
  await page.keyboard.press('Escape');
  await expect(picker).toHaveText('Delayed reaches');
  expect(await delayedReaches(request, projectPath)).toBeDefined();
  await picker.click();
  await expect(menu.getByRole('menuitemradio')).toHaveText(['Delayed reaches', 'Simple reaches']);
  await page.keyboard.press('Escape');

  const absent = cells.nth(0).getByRole('textbox', { name: /^Absent/ });
  await absent.click();
  await expect(absent).toBeFocused();
  await page.keyboard.type('start');
  await page.keyboard.press('Enter');
  await expect.poll(spans).toEqual([['hold', 'hold'], ['cue', 'move']]);
  await expect(cells.nth(0).getByRole('textbox', { name: 'target position', exact: true })).toHaveValue('start');
  await command('Undo');
  await expect.poll(spans).toEqual([['cue', 'move']]);
  await command('Redo');
  await expect.poll(spans).toEqual([['hold', 'hold'], ['cue', 'move']]);

  const held = cells.nth(0).getByRole('textbox', { name: 'target position', exact: true });
  await held.fill('');
  await held.press('Enter');
  await expect.poll(spans).toEqual([['cue', 'move']]);
  await expect(cells.nth(0).getByRole('textbox', { name: /^Absent/ })).toBeVisible();
});

// Catches a time field that shows only its authored unit, a paired value left from the old Step after Step changes, and
// a length that rounds to no step taken without its Problem.
test('an End reads in both units, re-reads when Step changes, and refuses a length that rounds to no step', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const primary = page.locator('[data-slot="primary"]');
  const inspector = windowInspector(page);
  const end = primary.getByRole('tabpanel').getByRole('table', { name: studioName('epochs'), exact: true })
    .getByRole('group', { name: 'End field', exact: true });
  const shown = end.locator('[data-field-box]');
  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'task').click();
  await expect(shown).toHaveText('80 st · 0.8 s');
  await enter(end.getByRole('textbox', { name: studioName('end'), exact: true }), '0.07 s');
  await expect(shown).toHaveText('0.07 s · 7 st');

  await tab(page, 'model').click();
  await enter(inspector.getByRole('textbox', { name: studioName('step'), exact: true }), '0.02 s');
  await tab(page, 'task').click();
  await expect(shown).toHaveText('0.07 s · 4 st');

  await enter(end.getByRole('textbox', { name: studioName('end'), exact: true }), '0.004 s');
  await expect(end.getByRole('textbox', { name: studioName('end'), exact: true })).toHaveAttribute('aria-invalid', 'true');
  await expect(end.locator('[data-field-after]')).toHaveCount(0);
});

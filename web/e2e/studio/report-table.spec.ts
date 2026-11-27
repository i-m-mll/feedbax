import { expect, test, jobTimeout } from './fixtures/studio';
import type { Page } from '@playwright/test';
import {
  analysisDocumentSchemaId, type StoredTable, type StudioProjectDocument, type StudioProjectSnapshot, type StudioSavedTrainRuns,
  type TableContent,
} from '../../src/generated/studioContracts';
import { enter, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick } from './fixtures/controls';
import { chooseStepKind } from './fixtures/studioKeyboard';
import { payloadOf, storedStep } from './fixtures/stored';

test.use({ viewport: { width: 1440, height: 900 } });

const tab = (page: Page, name: string) => page.getByRole('tab', { name, exact: true });

// Catches a table inspector edit that is drawn but not stored, a table card that formats numbers itself, a Report block
// added without its input binding or left bound after it is removed, and a Report whose table is not the product's.
test('tabulates an Analyze output and places the table in a Report', { tag: '@round' }, async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.report_table', 'seed', studio.home, 'report-table'));
  const path = '/api/projects/' + project;
  const figures = page.getByRole('tabpanel', { name: 'Figures', exact: true });
  const document = page.getByRole('tabpanel', { name: 'Document', exact: true });
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const tableOf = (saved: StudioProjectSnapshot) => {
    const views = payloadOf(saved, 'peaks', analysisDocumentSchemaId).views ?? {};
    const [name, view] = Object.entries(views).find(([, value]) => 'table' in value) ?? [];
    if (!name || !view || !('table' in view)) throw new Error('The Analysis has no table');
    return { name, table: view.table as StoredTable };
  };
  const mutation = (method: string, route: string) => page.waitForResponse((response) =>
    response.request().method() === method && new URL(response.url()).pathname === route);
  async function edit(action: () => Promise<unknown>) {
    const saving = mutation('PATCH', path);
    await action();
    const response = await saving;
    expect(response.ok(), await response.text()).toBe(true);
    await expect(page.getByText('Edited', { exact: true })).toBeHidden();
    return await response.json() as StudioProjectSnapshot;
  }
  async function snapshot() {
    const response = await request.get(path + '/open');
    expect(response.ok(), await response.text()).toBe(true);
    return (await response.json() as StudioProjectDocument).snapshot;
  }
  async function windowMap(revision: string) {
    const response = await request.get(path + '/train-runs', { params: { revision, window_map: 'true' } });
    expect(response.ok(), await response.text()).toBe(true);
    return (await response.json() as StudioSavedTrainRuns).window_map!;
  }
  async function run(step: string) {
    await mapStep(page, step).click();
    await tab(page, 'Runs').click();
    const admitted = mutation('POST', path + '/train-runs');
    await page.getByRole('tabpanel', { name: 'Runs', exact: true }).getByRole('button', { name: 'Run', exact: true }).click();
    expect((await admitted).status()).toBe(202);
    await expect(page.getByRole('table', { name: 'Runs', exact: true }).getByText('Done', { exact: true }).first())
      .toBeVisible({ timeout: jobTimeout });
  }
  /** The table product the Service saved for the view `name`. */
  async function product(name: string): Promise<TableContent> {
    const map = await windowMap((await snapshot()).revision);
    const element = map.analysis_elements?.find((item) => item.name === name);
    const url = element?.requests[0]?.result?.products.table;
    if (!url) throw new Error(`The table ${name} has no product`);
    const response = await request.get(url);
    expect(response.ok(), await response.text()).toBe(true);
    return await response.json() as TableContent;
  }
  async function palette(name: string) {
    await page.keyboard.press('Meta+K');
    const dialog = page.getByRole('dialog', { name: 'Command Palette', exact: true });
    await dialog.getByRole('combobox').fill(name);
    await dialog.getByRole('option', { name, exact: true }).press('Enter');
  }

  await page.goto('/?project=' + encodeURIComponent(project));
  await run('train');
  await run('reaches');

  await mapStep(page, 'peaks').click();
  await tab(page, 'Figures').click();
  // The command applies once the step's catalog, which names the operation's output, is read.
  await page.keyboard.press('Meta+K');
  const commands = page.getByRole('dialog', { name: 'Command Palette', exact: true });
  await commands.getByRole('combobox').fill('Add Table');
  const addTable = commands.getByRole('option', { name: 'Add Table', exact: true });
  await expect(addTable).toHaveAttribute('aria-disabled', 'false');
  const added = await edit(() => addTable.press('Enter'));
  const { name } = tableOf(added);
  const rows = inspector.getByRole('tree', { name: 'Rows', exact: true });
  const columns = inspector.getByRole('tree', { name: 'Columns', exact: true });
  await inspector.getByRole('button', { name: 'Add Rows', exact: true }).click();
  await edit(() => page.getByRole('menuitem', { name: 'Condition', exact: true }).click());
  await expect(rows.getByRole('treeitem')).toHaveCount(2);
  await columns.getByRole('treeitem').nth(1).click();
  const formatted = await edit(() => enter(inspector.getByRole('textbox', { name: 'Format', exact: true }), '.2f'));
  const stored = tableOf(formatted).table;
  expect(stored.rows).toEqual(['checkpoint', 'condition']);
  expect(stored.columns[1]).toEqual({ value: 'mean', format: '.2f' });
  expect((await windowMap(formatted.revision)).problems.filter(({ step }) => step === 'peaks')).toEqual([]);

  await run('peaks');
  await mapStep(page, 'peaks').click();
  await tab(page, 'Figures').click();
  await figures.getByRole('button', { name: 'Table', exact: true }).click();
  const content = await product(name);
  expect(content.rows.length).toBeGreaterThan(0);
  expect(content.rows[0][1]).toMatch(/^-?\d+\.\d{2}$/);
  const card = figures.getByRole('table', { name: 'Table Table', exact: true });
  const cells = async () => (await card.locator('tbody tr').all()).map((row) => row.locator('td').allTextContents());
  await expect.poll(async () => Promise.all(await cells())).toEqual(content.rows);

  await page.reload();
  await mapStep(page, 'peaks').click();
  await tab(page, 'Figures').click();
  await expect.poll(async () => Promise.all(await cells())).toEqual(content.rows);
  expect(tableOf(await snapshot()).table).toEqual(stored);

  await figures.getByRole('button', { name: 'Table', exact: true }).click();
  await palette('New Step');
  await chooseStepKind(page, 'Report', true);
  const blocks = document.getByRole('listitem');
  await expect(blocks).toHaveCount(1);
  await document.getByRole('button', { name: 'Add Text', exact: true }).click();
  const addText = page.getByRole('dialog', { name: 'Add Text', exact: true });
  await addText.getByRole('textbox', { name: 'Text' }).fill('Peak velocity by condition.');
  await edit(() => addText.getByRole('button', { name: 'Add Text', exact: true }).click());
  const removed = await edit(() => blocks.first().getByRole('button', { name: 'Remove 1', exact: true }).click());
  expect(storedStep(removed, 'report')?.inputs ?? {}).toEqual({});
  expect((await windowMap(removed.revision)).problems.filter(({ step }) => step === 'report')).toEqual([]);

  await document.getByRole('button', { name: 'Add Table', exact: true }).click();
  const dialog = page.getByRole('dialog', { name: 'Add Table', exact: true });
  const [names] = Object.values((await snapshot()).variant_names);
  await pick(dialog.getByRole('combobox', { name: 'Tables' }), `${names.steps.peaks} · ${names.elements.peaks[name]}`);
  const placed = await edit(() => dialog.getByRole('button', { name: 'Add Table', exact: true }).click());
  const [, block] = payloadOf(placed, 'report', 'feedbax.report_document.v1').blocks;
  if (!('table' in block)) throw new Error('The Report has no table block');
  expect(storedStep(placed, 'report')?.inputs?.[block.table]).toMatchObject({ step: 'peaks', element: name, product: 'table' });

  await run('report');
  await mapStep(page, 'report').click();
  await tab(page, 'Document').click();
  await document.getByRole('button', { name: 'Result', exact: true }).click();
  const frame = page.frameLocator('iframe[aria-label="Report"]');
  await expect(frame.locator('table tbody tr').first().locator('td')).toHaveText(content.rows[0]);
});

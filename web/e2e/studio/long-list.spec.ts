import { expect, test } from './fixtures/studio';
import { analysisDocumentSchemaId, type OperationElement, type StudioAnalyzeValuesRequest, type StudioProjectDocument } from '../../src/generated/studioContracts';
import { studioAccessibleName, studioName } from '../../src/components/activity/studioVocabulary';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { popupListbox, reveal } from './fixtures/controls';
import { hold } from './fixtures/heldRequest';
import { tab, windowInspector } from './fixtures/page';
import { payloadOf } from './fixtures/stored';

// Catches a long list that is read before its picker opens, a picker that shows its list as empty or the stored values as
// the whole of it while it is read, text typed to find a choice that is lost because the list had not come, a popup
// that is placed for one row and stays that small when the list comes, and a stored value with no label until then.
test('a picker of a long list waits for its choices and keeps what was typed to find one', async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-long-list', studio.home, 'long-list',
  ));
  const path = '/api/projects/' + project;
  const values = path + '/op/readAnalyzeValues';
  const asked: string[] = [];
  page.on('request', (sent) => { if (new URL(sent.url()).pathname === values) asked.push(sent.url()); });
  const list = await hold(page, values, (body) => (body as StudioAnalyzeValuesRequest).range?.count === undefined);
  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'analyze').click();
  await tab(page, 'analysis').click();
  await page.getByRole('tabpanel', { name: studioName('analysis'), exact: true })
    .getByRole('group', { name: 'Select Select', exact: true }).click();
  await reveal(page, 'inspector');
  const inspector = windowInspector(page);
  const add = inspector.getByRole('combobox', { name: studioAccessibleName('add', studioName('values')), exact: true });
  const held = inspector.getByRole('group', { name: studioName('values'), exact: true }).getByRole('listitem');
  await expect(held).toHaveText([/Reach 98$/, /Reach 99$/]);
  await expect(add).toBeEnabled();
  expect(asked).toEqual([]);

  await add.click();
  await list.sent;
  const listbox = popupListbox(page);
  const options = listbox.getByRole('option');
  await expect(listbox.locator('[aria-busy="true"]')).toBeVisible();
  await expect(options).toHaveCount(0);
  const placed = await listbox.boundingBox();
  await page.keyboard.type('Reach 57');

  list.release();
  await expect(options).toHaveCount(98);
  expect(await listbox.boundingBox()).toEqual(placed);
  await expect(listbox.locator('[role="option"][data-highlighted]')).toHaveText('Reach 57');
  const saved = page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
  await page.keyboard.press('Enter');
  expect((await saved).ok()).toBe(true);
  await expect(held).toHaveText([/Reach 98$/, /Reach 99$/, /Reach 57$/]);
  const { snapshot } = await (await request.post(path + '/op/readProjectOpened', { data: {} })).json() as StudioProjectDocument;
  expect((payloadOf(snapshot, 'analysis', analysisDocumentSchemaId).operations!.select as OperationElement).params!.selection)
    .toEqual({ kind: 'values', coordinate: 'trial', values: ['reach-98', 'reach-99', 'reach-57'] });
});

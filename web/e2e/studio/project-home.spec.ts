import { mkdir, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { expect, folderChoice, test } from './fixtures/studio';
import { runPython } from './fixtures/python';
import type { StudioProjectList, StudioProjectListEntry } from '../../src/generated/studioContracts';
import { runProjectFixture } from './fixtures/canonicalTrain';
import { studioName } from '../../src/components/activity/studioVocabulary';

const readable = (list: StudioProjectList): StudioProjectListEntry[] =>
  list.projects.flatMap((project) => 'unreadable' in project ? [] : [project]);

test('the start page stays until a project is opened from its row, and makes none of its own', async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'listed'));
  const listed = async () => readable(await (await request.get('/api/projects')).json() as StudioProjectList);
  const before = await listed();
  const { name } = before.find(({ project_id }) => project_id === project)!;
  await page.goto('/');
  const start = page.getByRole('dialog', { name: studioName('studio'), exact: true });
  const table = start.getByRole('table', { name: studioName('projects'), exact: true });
  await expect(table.getByRole('link', { name, exact: true })).toBeVisible();
  await page.keyboard.press('Escape');
  await page.mouse.click(4, 4);
  await expect(start).toBeVisible();
  expect((await listed()).length).toBe(before.length);
  await table.getByRole('link', { name, exact: true }).click();
  await expect(page).toHaveURL(new RegExp(`[?&]project=${project}\\b`));
  await expect(page.getByRole('tree', { name: studioName('steps'), exact: true })).toBeVisible();
});

// Catches a saved project opened on the start page's own origin when the launcher serves it from its environment's.
test('a listed project with a location opens there', async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'located'));
  const { name } = readable(await (await request.get('/api/projects')).json() as StudioProjectList)
    .find(({ project_id }) => project_id === project)!;
  const location = `http://127.0.0.1:9/?project=${project}`;
  await page.route('**/api/projects', async (route) => {
    const listed = await (await route.fetch()).json() as StudioProjectList;
    await route.fulfill({ json: { ...listed, projects: listed.projects.map((entry) => (
      entry.project_id === project ? { ...entry, location } : entry
    )) } });
  });
  await page.route(location, (route) => route.fulfill({ contentType: 'text/html', body: '<title>elsewhere</title>' }));
  await page.goto('/');
  const table = page.getByRole('dialog', { name: studioName('studio'), exact: true }).getByRole('table', { name: studioName('projects'), exact: true });
  await table.getByRole('link', { name, exact: true }).click();
  await expect(page).toHaveURL(location);
});

// Catches a project window with no way back to the project list: its name in the title bar (Open Project) and Close
// Project in the command palette both show the start page.
test('the project\'s name opens the project list and the palette\'s Close Project returns to it', async ({ page, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'switch'));
  const start = page.getByRole('dialog', { name: studioName('studio'), exact: true });
  const steps = page.getByRole('tree', { name: studioName('steps'), exact: true });
  await page.goto(`/?project=${project}`);
  await expect(steps).toBeVisible();
  await page.getByRole('banner').getByRole('heading', { level: 1 }).getByRole('button').click();
  await expect(start.getByRole('table', { name: studioName('projects'), exact: true })).toBeVisible();

  await page.goBack();
  await expect(steps).toBeVisible();
  await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
  const palette = page.getByRole('dialog', { name: studioName('commandPalette'), exact: true });
  await palette.getByRole('combobox').fill('close');
  await palette.getByRole('option', { name: studioName('closeProject'), exact: true }).click();
  await expect(start.getByRole('table', { name: studioName('projects'), exact: true })).toBeVisible();
});

test('an example makes a named copy that opens, and Delete removes a filtered row', async ({ page, request }) => {
  const listed = async () => readable(await (await request.get('/api/projects')).json() as StudioProjectList);
  await page.goto('/');
  const start = page.getByRole('dialog', { name: studioName('studio'), exact: true });
  await start.getByRole('button', { name: studioName('examples'), exact: true }).click();
  await page.getByRole('menu', { name: studioName('examples') }).getByRole('menuitem').first().click();
  const naming = page.getByRole('dialog', { name: studioName('newProject'), exact: true });
  await naming.getByRole('textbox', { name: studioName('name') }).fill('reach_copy');
  await naming.getByRole('button', { name: studioName('newProject'), exact: true }).click();
  await expect(page.getByRole('tree', { name: studioName('steps'), exact: true })).toBeVisible();
  const copy = (await listed()).find(({ name }) => name === 'reach_copy')!;
  expect(page.url()).toContain(`project=${copy.project_id}`);
  expect(copy.step_count).toBeGreaterThan(0);

  await page.goto('/');
  const table = start.getByRole('table', { name: studioName('projects'), exact: true });
  await start.getByRole('textbox', { name: studioName('filter') }).fill('REACH_C');
  await expect(table.getByRole('link')).toHaveText(['reach_copy']);
  const row = table.getByRole('row', { name: /reach_copy/ });
  await row.hover();
  await row.getByRole('button', { name: 'Project reach_copy', exact: true }).click();
  await page.getByRole('menuitem', { name: studioName('delete') }).click();
  await page.getByRole('dialog', { name: 'Delete reach_copy?' }).getByRole('button', { name: studioName('delete'), exact: true }).click();
  await expect(table.getByRole('link')).toHaveCount(0);
  expect((await listed()).some(({ name }) => name === 'reach_copy')).toBe(false);
});

// Catches a browser-served Studio with no Open Folder, a cancelled dialog read as a failure, a folder opened by copy or
// missing from the list, and Remove from List deleting the folder or leaving its row.
test('Open Folder opens a chosen folder in place and lists it until it is removed from the list', async ({ page, request, studio }) => {
  const listed = async () => readable(await (await request.get('/api/projects')).json() as StudioProjectList);
  const start = page.getByRole('dialog', { name: studioName('studio'), exact: true });
  const openFolder = start.getByRole('button', { name: studioName('openFolder'), exact: true });
  const opening = () => page.waitForResponse((response) => response.url().endsWith('/api/projects/open-folder'));
  await rm(folderChoice(studio.home), { force: true });
  await page.goto('/');
  const cancelled = opening();
  await openFolder.click();
  expect((await cancelled).status()).toBe(204);
  await expect(openFolder).toBeEnabled();
  await expect(start.getByRole('alert')).toHaveCount(0);

  const plain = join(studio.home, 'elsewhere', 'plain');
  await mkdir(plain, { recursive: true });
  await writeFile(folderChoice(studio.home), plain);
  await openFolder.click();
  await expect(start.getByRole('alert')).toBeVisible();

  const folder = join(studio.home, 'elsewhere', 'opened_here');
  await runPython({ path: 'web/e2e/studio/fixtures/folder_project.py' }, ['seed', folder]);
  await writeFile(folderChoice(studio.home), folder);
  await openFolder.click();
  await expect(page.getByRole('tree', { name: studioName('steps'), exact: true })).toBeVisible();
  const opened = (await listed()).find((project) => project.folder.endsWith('/elsewhere/opened_here'))!;
  expect(new URL(page.url()).searchParams.get('project')).toBe(opened.project_id);

  await page.goto('/');
  const table = start.getByRole('table', { name: studioName('projects'), exact: true });
  const row = table.getByRole('row', { name: /opened_here/ });
  await row.hover();
  await row.getByRole('button', { name: 'Project opened_here', exact: true }).click();
  await expect(page.getByRole('menuitem', { name: studioName('delete') })).toHaveCount(0);
  await page.getByRole('menuitem', { name: 'Remove from List', exact: true }).click();
  await expect(row).toHaveCount(0);
  expect((await listed()).some(({ project_id }) => project_id === opened.project_id)).toBe(false);
  expect(JSON.parse(await runPython({ path: 'web/e2e/studio/fixtures/folder_project.py' }, ['read', folder])).batch)
    .toBeGreaterThan(0);
});

test('The desktop start window\'s own host chooses the folder', async ({ page }) => {
  await page.addInitScript(() => {
    const counted = window as Window & { picked?: number };
    Object.defineProperty(window, '__FEEDBAX_STUDIO_START__', {
      value: { openFolder: async () => { counted.picked! += 1; } },
    });
    counted.picked = 0;
  });
  await page.goto('/');
  await page.getByRole('dialog', { name: studioName('studio'), exact: true }).getByRole('button', { name: studioName('openFolder'), exact: true }).click();
  await expect.poll(() => page.evaluate(() => (window as Window & { picked?: number }).picked)).toBe(1);
});

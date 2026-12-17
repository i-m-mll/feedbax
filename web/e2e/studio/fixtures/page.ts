import { expect, type APIRequestContext, type Page } from '@playwright/test';
import { studioName, studioRunStatus, type StudioNameId } from '../../../src/components/activity/studioVocabulary';
import type { ProjectWindowView } from '../../../src/features/projectWindow/projectWindowState';
import type { StudioJobSnapshot, StudioJobSubmission, StudioProjectSnapshot } from '../../../src/generated/studioContracts';
import { mapStep } from './canonicalTrain';
import { jobTimeout } from './studio';
import { submittedFor } from './stored';

// The page as specs find it: by command id, by the vocabulary's ids, or by the Service's routes. A spec finds nothing
// by a copy of the text Studio draws, so a reword changes no spec.

/** The window's Inspector. */
export const windowInspector = (page: Page) => page.getByRole('complementary', { name: studioName('windowInspector'), exact: true });

/** The window's Details Drawer. */
export const detailsDrawer = (page: Page) => page.getByRole('complementary', { name: studioName('detailsDrawer'), exact: true });

/** The rail's tab for `view`. */
export const tab = (page: Page, view: ProjectWindowView) => page.getByRole('tab').and(page.locator(`[data-command-id="${view}"]`));

/** The Runs view's panel. */
export const runsPanel = (page: Page) => page.getByRole('tabpanel', { name: studioName('runs'), exact: true });

/** The Runs view's table. */
export const runsTable = (page: Page) => page.getByRole('table', { name: studioName('runs'), exact: true });

/** Runs the command `id` from the command palette, finding it by `label` (by default, the command's own name). */
export async function palette(page: Page, id: StudioNameId, label: string = studioName(id)) {
  await page.keyboard.press('Meta+K');
  const dialog = page.getByRole('dialog', { name: studioName('commandPalette') });
  await expect(dialog.getByRole('combobox')).toBeFocused();
  await page.keyboard.type(label);
  const item = dialog.getByRole('option').and(dialog.locator(`[data-command-id="${id}"]`));
  await expect(item).toHaveAccessibleName(new RegExp(`^${label}(?: |$)`));
  await expect(item).toBeEnabled();
  const options = await dialog.getByRole('option').count();
  for (let index = 0; index < options && await item.getAttribute('aria-selected') !== 'true'; index += 1) {
    await page.keyboard.press('ArrowDown');
  }
  await expect(item).toHaveAttribute('aria-selected', 'true');
  await page.keyboard.press('Enter');
  await expect(dialog).toBeHidden();
}

export async function openView(page: Page, view: ProjectWindowView) {
  await palette(page, view);
  await expect(page.getByRole('tabpanel', { name: studioName(view), exact: true })).toBeVisible();
}

/** The response to the next POST to `path`. */
export function post(page: Page, path: string) {
  return page.waitForResponse((response) => response.request().method() === 'POST' && new URL(response.url()).pathname === path);
}

/**
 * Selects `step` on the map, presses Run in its Runs view, and returns the step's items of the submission once the Runs
 * table shows at least `done` runs settled (by default, as many runs as the submission names), none of its jobs having
 * failed. With `firstRow`, the table's first run is selected before Run. Unless `reuse`, every item is a new job.
 */
export async function runStep(
  page: Page, projectPath: string, step: string,
  { done, firstRow = false, reuse = false }: { done?: number; firstRow?: boolean; reuse?: boolean } = {},
) {
  await mapStep(page, step).click();
  await tab(page, 'runs').click();
  if (firstRow) await runsTable(page).getByRole('button').first().click();
  const run = runsPanel(page).getByRole('button', { name: studioName('run'), exact: true });
  await expect(run).toBeEnabled();
  const admission = post(page, `${projectPath}/train-runs`);
  await run.click();
  const response = await admission;
  expect(response.status(), await response.text()).toBe(202);
  const items = submittedFor((await response.json() as StudioJobSubmission).items, step);
  expect(items.length).toBeGreaterThan(0);
  if (!reuse) expect(items.filter(({ disposition }) => disposition !== 'admitted'), JSON.stringify(items)).toEqual([]);
  // An Analyze run answers with an item for each of its elements.
  const runs = done ?? new Set(items.map(({ run_key }) => run_key.split('/elements/')[0])).size;
  if (runs > 0) {
    const table = runsTable(page);
    const settled = table.getByText(studioRunStatus('succeeded'), { exact: true })
      .or(table.getByText(studioRunStatus('failed'), { exact: true }));
    await expect(settled.nth(runs - 1)).toBeVisible({ timeout: jobTimeout });
    const jobs = new Set(items.map(({ job_id }) => job_id));
    const failed = (await (await page.request.get('/api/jobs')).json() as StudioJobSnapshot).jobs
      .filter(({ job_id, status }) => jobs.has(job_id) && status === 'failed')
      .map(({ kind, reason }) => ({ kind, reason }));
    expect(failed).toEqual([]);
  }
  return items;
}

/** The operations a Model gesture asks the Service for: the review of a connection, an edit and its Undo. */
export const modelOperation = { connections: 'reviewModelConnections', edit: 'editModel', undo: 'undoModel' } as const;

/** The requests by which Studio writes a project's edits and their Undo and Redo. */
const projectWrites = [['PATCH', ''], ['POST', '/op/replayProject'], ['POST', '/op/editModel'], ['POST', '/op/undoModel']] as const;

/**
 * Runs `action` and waits for the project write it makes, so that a read of the project after it, at a revision and
 * then by that revision, sees the write and is not refused as stale.
 */
export async function written(page: Page, projectPath: string, action: () => Promise<unknown>) {
  const write = page.waitForResponse((response) => {
    const method = response.request().method();
    const { pathname } = new URL(response.url());
    return projectWrites.some(([writeMethod, route]) => method === writeMethod && pathname === projectPath + route);
  });
  await action();
  const response = await write;
  expect(response.ok(), await response.text()).toBe(true);
}

/** Waits until the window shows no unsaved edit. */
export const editsSaved = (page: Page) => expect(page.getByText(studioName('edited'), { exact: true })).toBeHidden();

/** The project as it is saved. */
export async function readSaved(request: APIRequestContext, projectPath: string) {
  const response = await request.post(projectPath + '/op/readProject', { data: {} });
  expect(response.ok(), await response.text()).toBe(true);
  return await response.json() as StudioProjectSnapshot;
}

/**
 * Records the requests `page` sends to a project, as their method and path, in the order sent. `readsAfter(method,
 * suffix)` is the project reads (`POST …/op/readProjectOpened`) sent after the last request of that method to a path ending in `suffix`.
 */
export function recordProjectRequests(page: Page) {
  const sent: string[] = [];
  page.on('request', (request) => {
    const { pathname } = new URL(request.url());
    if (pathname.startsWith('/api/projects/')) sent.push(`${request.method()} ${pathname}`);
  });
  return {
    readsAfter(method: string, suffix: string) {
      const save = sent.map((line) => line.startsWith(`${method} `) && line.endsWith(suffix)).lastIndexOf(true);
      expect(save, `no ${method} …${suffix} was sent`).toBeGreaterThanOrEqual(0);
      return sent.slice(save + 1).filter((line) => line.startsWith('POST ') && line.endsWith('/op/readProjectOpened'));
    },
  };
}

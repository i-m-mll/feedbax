import type { APIRequestContext, Page } from '@playwright/test';
import { expect, test } from './fixtures/studio';
import { seedManagedProject } from './fixtures/canonicalTrain';
import { studioName } from '../../src/components/activity/studioVocabulary';

/** Opens Settings in a loaded project's window; the window drawn while the project loads is replaced. */
async function openSettings(page: Page, request: APIRequestContext) {
  const { snapshot, configuration } = await seedManagedProject(request, []);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await expect(page.getByRole('heading', { level: 1, name: configuration.project })).toBeVisible();
  await page.getByRole('button', { name: studioName('settings'), exact: true }).click();
  return page.getByRole('region', { name: studioName('settings'), exact: true });
}

/**
 * Catches a specimen drawn apart from the components it samples, or one that reads the setting only when Settings
 * opens: its field row must grow with Density while Settings stays open.
 */
test('changing Density in Settings changes the specimen row height at once', async ({ page, request }) => {
  const settings = await openSettings(page, request);
  const density = settings.getByRole('group', { name: studioName('density'), exact: true });
  // The specimen is inert, so it is outside the accessibility tree.
  const field = settings.locator('[data-settings-specimen] input').first();
  await density.getByRole('button', { name: studioName('compact'), exact: true }).click();
  const compact = (await field.boundingBox())!.height;
  await density.getByRole('button', { name: studioName('regular'), exact: true }).click();
  await expect.poll(async () => (await field.boundingBox())!.height).toBeGreaterThan(compact);
  await expect(settings).toBeVisible();
});

/** Catches a browser window keeping settings where the backend, which judges whether a run is long, cannot read them. */
test("a setting changed in Settings is stored in the home's file", async ({ page, request }) => {
  const settings = await openSettings(page, request);
  const threshold = settings.getByRole('textbox', { name: studioName('longRunThreshold'), exact: true });
  await threshold.fill('5');
  await threshold.press('Enter');
  await expect.poll(async () => (await request.get('/api/desktop/preferences/app')).json()).toEqual({ longRunThreshold: 5 });
  await page.reload();
  await page.getByRole('button', { name: studioName('settings'), exact: true }).click();
  // Settings opened while the project loads stays open; a field edited before the loaded window is drawn would be drawn anew.
  await expect(page.getByRole('heading', { level: 1 }).filter({ hasText: /\S/ })).toBeVisible();
  await expect(threshold).toHaveValue('5');
  const period = settings.getByRole('textbox', { name: studioName('planAfterUpdate'), exact: true });
  await expect(period).toHaveValue('7');
  await period.fill('0');
  await period.press('Enter');
  await expect.poll(async () => (await request.get('/api/desktop/preferences/app')).json()).toEqual({ longRunThreshold: 5, planAfterUpdate: 0 });
});

/** Catches a search that leaves unmatched rows, or their emptied sections, on the page. */
test('the search field hides the rows that do not match', async ({ page, request }) => {
  const settings = await openSettings(page, request);
  await settings.getByRole('searchbox', { name: studioName('searchSettings') }).fill('density');
  await expect(settings.getByRole('group', { name: studioName('density'), exact: true })).toBeVisible();
  await expect(settings.getByRole('group', { name: studioName('theme'), exact: true })).toBeHidden();
  await expect(settings.getByRole('textbox', { name: studioName('longRunThreshold'), exact: true })).toBeHidden();
  await expect(settings.getByRole('heading', { name: studioName('shortcuts') })).toBeHidden();
});

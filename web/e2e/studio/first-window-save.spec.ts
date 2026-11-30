import { expect, test } from './fixtures/studio';
import type { Page } from '@playwright/test';
import { mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { modelViewDelayStart } from './fixtures/seeds/modelViewSigns';

test.use({ viewport: { width: 1400, height: 1200 } });

const regionHeights = (page: Page) => page.evaluate(() => Object.fromEntries(
  ['steps', 'inspector'].map((region) => [region,
    document.querySelector(`[data-studio-focus-region="${region}"]`)!.getBoundingClientRect().height]),
));
const savedWindows = (page: Page) => page.evaluate(() =>
  Object.keys(localStorage).filter((key) => key.startsWith('feedbax.studio.window.')).length);

// Catches a row or bar laid out only once the window's state has been saved, which moves every drawer on a new
// project's first change. The clock's line arrives with the project's trials, before any save, so it is awaited first.
test('the first change that saves a new project window’s state leaves its drawers’ heights unchanged', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await modelViewDelayStart());
  await page.goto(`/?project=${snapshot.project_id}`);
  await expect(page.locator('.studio-clock__line')).toBeVisible();
  await expect(page.locator('[data-studio-focus-region="inspector"]')).toBeVisible();
  expect(await savedWindows(page)).toBe(0);
  const before = await regionHeights(page);

  await mapStep(page, 'train').click();
  await expect.poll(() => savedWindows(page)).toBe(1);
  expect(await regionHeights(page)).toEqual(before);
});

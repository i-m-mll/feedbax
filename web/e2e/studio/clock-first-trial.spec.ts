import { expect, test } from './fixtures/studio';
import type { Page } from '@playwright/test';
import { palette, startProject } from './fixtures/studioKeyboard';

test.use({ viewport: { width: 1400, height: 1200 } });

const heights = (page: Page) => page.evaluate(() => Object.fromEntries(
  ['steps', 'inspector', 'bottom'].map((region) => [region,
    document.querySelector(`[data-studio-focus-region="${region}"]`)!.getBoundingClientRect().height]),
));

// Catches a clock that lays out its scrubber as a new row of the bottom bar when it gets its first trial, which
// shrinks every drawer and the Inspector on a new project's first edit.
test('the clock’s first trial leaves the drawers’ and the Inspector’s heights unchanged', async ({ page }) => {
  await startProject(page);
  const track = page.locator('[data-clock-track]');
  await expect(track).toHaveCount(0);
  const before = await heights(page);

  await expect(page.getByRole('button', { name: 'New Step', exact: true })).toBeEnabled();
  await palette(page, 'newStep', 'New Step');
  await expect(page.getByRole('menu').getByRole('menuitem', { name: 'Train', exact: true })).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(track).toBeVisible();
  expect(await heights(page)).toEqual(before);
});

import { expect, test } from '@playwright/test';
import { studioName } from '../src/components/activity/studioVocabulary';

test.use({ trace: 'off' });

// Catches a row whose secondary text takes its width from the name (a name cut to a few letters beside a long
// detail), a cut detail that cannot be read, and a tip shown for a detail that is already whole.
test("a row's name keeps its width while its secondary text is cut, and only cut text is the row's tip", async ({ page }) => {
  await page.goto('/gallery.html');
  const rows = page.getByRole('tree', { name: studioName('variables'), exact: true }).getByRole('treeitem');
  const kick = rows.first();
  await kick.scrollIntoViewIfNeeded();
  const { box, text } = await kick.getByText('kick', { exact: true }).evaluate((name) => {
    const range = document.createRange();
    range.selectNodeContents(name);
    return { box: name.getBoundingClientRect().width, text: range.getBoundingClientRect().width };
  });
  expect(box).toBeGreaterThanOrEqual(text);
  await kick.hover();
  await expect(page.getByRole('tooltip')).toHaveText('Initial position {axis} {sign} × 4');

  await page.getByRole('tree', { name: studioName('steps'), exact: true }).getByRole('treeitem', { name: /^Pipeline/ }).hover();
  await expect(page.getByRole('tooltip')).toHaveCount(0);
});

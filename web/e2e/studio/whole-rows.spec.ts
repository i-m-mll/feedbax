import { expect, test } from './fixtures/studio';
import { fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { tab } from './fixtures/page';

test.use({ viewport: { width: 1400, height: 900 } });

// Catches a drawer list whose height cuts through a row (a list a few pixels short of its rows that scrolls a little
// and fades its last row), and a window whose map and shelf leave the Task view too short to show the grid under the
// Variables table; and a list that hides rows without marking the edge it overflows.
test('the Task tab shows whole rows in its Outline and the grid under the Variables table', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const primary = page.locator('[data-slot="primary"]');
  const drawer = page.locator('[data-studio-focus-region="drawer"]');

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'task').click();
  await primary.locator('.studio-window-slot__header').getByRole('button', { name: /^Task Document / }).click();
  await page.getByRole('menu', { name: studioName('taskDocument'), exact: true }).getByRole('menuitem', { name: studioName('new'), exact: true }).click();
  await page.getByRole('menuitem', { name: 'Delayed reaches', exact: true }).click();
  await page.keyboard.press('Escape');
  const variables = drawer.getByRole('tree', { name: studioName('variables'), exact: true });
  await expect(variables.getByRole('treeitem')).toHaveCount(3);
  await expect(primary.getByRole('table', { name: studioName('epochs'), exact: true })).toBeVisible();

  const bodies = () => drawer.locator('[data-section="drawer"][data-open] > [data-section-body]').evaluateAll((nodes) =>
    nodes.map((body) => {
      const box = body.getBoundingClientRect();
      const listed = [...body.querySelectorAll('[data-list-row]')].map((row) => row.getBoundingClientRect());
      const rows = listed.filter(({ top, bottom }) => bottom > box.top + 0.5 && top < box.bottom - 0.5);
      const hidden = body.scrollHeight - body.clientHeight;
      return {
        name: body.closest('section')!.querySelector('[data-section-header]')!.textContent,
        scrolls: hidden > 0.5,
        slight: hidden > 0.5 && hidden < Math.min(...listed.map(({ height }) => height)) - 0.5,
        faded: body.hasAttribute('data-overflow-bottom'),
        cut: rows.some(({ bottom }) => bottom > box.bottom + 0.5),
      };
    }));
  await expect.poll(async () => (await bodies()).filter(({ cut, slight, scrolls, faded }) => cut || slight || scrolls !== faded))
    .toEqual([]);
  expect((await bodies()).some(({ faded }) => faded)).toBe(true);

  const view = await primary.locator('.studio-window-slot__body').boundingBox();
  const grid = await primary.getByRole('table', { name: studioName('epochs'), exact: true }).boundingBox();
  expect(grid!.y).toBeLessThan(view!.y + view!.height);
});

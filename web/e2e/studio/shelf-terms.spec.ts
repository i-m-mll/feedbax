import { expect, test } from './fixtures/studio';
import { mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { shelfTermLongLabel, shelfTermsFour } from './fixtures/seeds/shelfTerms';

test.use({ viewport: { width: 1440, height: 900 } });

// Catches a term's bar that disagrees with where training applies it (drawn over its whole window, ignoring that the
// target is absent before the cue), a term that applies nowhere losing its row, a term that does not compile looking
// like one that applies nowhere, and a term row whose selection does not reach the Objective view or the Inspector.
test('each term that is on has a row on the shelf, barred where it applies, and selects the term', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await shelfTermsFour());
  const clock = page.locator('footer.studio-window-bottom').getByRole('group', { name: 'Clock', exact: true });
  const picker = clock.getByRole('button', { name: /^Trial / });
  const shelf = page.getByRole('region', { name: 'Shelf', exact: true });
  const row = (name: string) => shelf.getByRole('group', { name, exact: true });
  const starts = async (name: string) => (await row(name).locator('[data-start]').evaluateAll((marks) =>
    marks.map((mark) => Number(mark.getAttribute('data-start')))));

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Task', exact: true }).click();
  await picker.click();
  await page.getByRole('radio', { name: 'nominal', exact: true }).click();
  await expect(row('reach').locator('[data-start]')).toHaveCount(1);

  const move = Number(await row('Epochs').getByRole('button', { name: 'move', exact: true }).getAttribute('data-start'));
  const [present] = await starts('target position');
  const [reach] = await starts('reach');
  expect(reach).toBeCloseTo(Math.max(move, present), 6);
  await expect(row('held')).toBeVisible();
  await expect(row('held').locator('[data-start]')).toHaveCount(0);
  await expect(row('off')).toHaveCount(0);
  await expect(row('held').locator('[data-status-mark]')).toHaveCount(0);
  await expect(row('untyped').locator('[data-status-mark="cannot_run"]')).toHaveAccessibleName(/\S/);

  await row('reach').getByRole('button', { name: 'reach', exact: true }).click();
  await expect(page.getByRole('complementary', { name: 'Inspector', exact: true }).getByRole('region', { name: 'reach', exact: true })).toBeVisible();
  await page.getByRole('tab', { name: 'Objective', exact: true }).click();
  const terms = page.locator('[data-slot="primary"]').getByRole('table', { name: 'Objective Terms', exact: true });
  await expect(terms.locator('tbody tr[aria-selected="true"]')).toHaveCount(1);
  await expect(terms.locator('tbody tr[aria-selected="true"] th input')).toHaveValue('reach');
});

// Catches a shelf row name cut off at the default window width, and a shelf whose time axis no longer starts and ends
// with the scrubber's track once its names push the axis right, and a scrubber that moves back when the shelf closes.
test("a long row name is shown whole, and the scrubber's track moves to span the shelf's axis", async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await shelfTermLongLabel());
  const label = 'stationary hand velocity';
  const clock = page.locator('footer.studio-window-bottom').getByRole('group', { name: 'Clock', exact: true });
  const shelf = page.getByRole('region', { name: 'Shelf', exact: true });
  const row = shelf.getByRole('group', { name: label, exact: true });

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Task', exact: true }).click();
  const name = row.getByText(label, { exact: true });
  await expect(name).toBeVisible();
  await expect.poll(() => name.evaluate((text) => text.scrollWidth - text.clientWidth)).toBe(0);

  const track = clock.locator('[data-clock-track]');
  const axis = row.locator(':scope > div');
  await expect.poll(async () => {
    const [a, b] = [(await track.boundingBox())!, (await axis.boundingBox())!];
    return [Math.round(a.x - b.x), Math.round(a.width - b.width)];
  }).toEqual([0, 0]);
  const nameBox = (await name.boundingBox())!;
  const span = (await axis.boundingBox())!;
  expect(nameBox.x + nameBox.width).toBeLessThanOrEqual(span.x);

  await clock.getByRole('button', { name: 'Shelf', exact: true }).click();
  await expect(shelf).toBeHidden();
  expect((await track.boundingBox())!.x).toBeCloseTo(span.x, 0);
});

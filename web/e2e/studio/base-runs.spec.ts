import { expect, test } from './fixtures/studio';
import { mapCard, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { keptRuns } from './fixtures/seeds/baseRuns';

test.use({ viewport: { width: 1440, height: 900 } });

// Catches Edit Base Runs not reaching the field, a based step whose runs are not the ones its rule keeps, a rule being
// written checked against the runs the saved rule kept rather than the base's, and a refused
// rule shown anywhere but on the field: on the base step, or again on the based step's runs.
test('Edit Base Runs keeps the base runs a rule chooses, and a value the base lacks is refused on the field alone', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await keptRuns());
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const field = inspector.getByRole('combobox', { name: 'Base Runs', exact: true });
  const runs = page.locator('[data-studio-focus-region="primary"]').getByRole('table', { name: 'Runs', exact: true }).getByRole('rowheader');
  const saving = () => page.waitForResponse((response) => response.request().method() === 'PATCH'
    && new URL(response.url()).pathname === projectPath);

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'kept').click();
  await page.getByRole('button', { name: 'Command Palette', exact: true }).click();
  await page.getByRole('dialog', { name: 'Command Palette' }).getByRole('option', { name: /^Edit Base Runs Kept\b/ }).click();
  await expect(field).toBeFocused();
  await expect(runs).toHaveCount(4);

  await field.fill('seed=1..2');
  const saved = saving();
  await field.press('Enter');
  expect((await saved).ok()).toBe(true);
  await expect(runs).toHaveCount(2);
  await expect(field).not.toHaveAttribute('aria-invalid', 'true');
  await field.fill('seed=0..2');
  await expect(field.locator('..').locator('..')).toContainText('3/4');

  await field.fill('seed=9');
  const refused = saving();
  await field.press('Enter');
  expect((await refused).ok()).toBe(true);
  await expect(field).toHaveAttribute('aria-invalid', 'true');
  await expect(field).toHaveAccessibleDescription(/seed has no value 9/);
  await expect(runs).toHaveCount(0);
  const problems = inspector.getByRole('img', { name: 'Problem', exact: true });
  await expect(problems).toHaveCount(1);
  await expect(problems).toHaveAttribute('data-app-tip', /seed has no value 9/);
  await expect(field.locator('..').getByRole('img', { name: 'Problem', exact: true })).toHaveCount(1);
  await expect(mapCard(page, 'train').locator('[data-app-tip*="has no value 9"]')).toHaveCount(0);
  await expect(mapCard(page, 'train').getByRole('button', { name: "Can't run", exact: true })).toHaveCount(0);
});

// Catches a based step that takes its base's copies of a run without asking, Include Optional Runs not adding them, and
// the command not reaching the step from the palette.
test("Include Optional Runs takes the base step's copies of a run, and Exclude Optional Runs leaves its own runs", async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await keptRuns());
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const runs = page.locator('[data-studio-focus-region="primary"]').getByRole('table', { name: 'Runs', exact: true }).getByRole('rowheader');
  const saving = () => page.waitForResponse((response) => response.request().method() === 'PATCH'
    && new URL(response.url()).pathname === projectPath);

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'kept').click();
  await page.getByRole('button', { name: 'Command Palette', exact: true }).click();
  await page.getByRole('dialog', { name: 'Command Palette' }).getByRole('option', { name: /^Edit Base Runs Kept\b/ }).click();
  await expect(runs).toHaveCount(4);

  const included = saving();
  await inspector.getByRole('button', { name: /^Include Optional Runs\b/ }).click();
  expect((await included).ok()).toBe(true);
  await expect(runs).toHaveCount(8);
  await expect(inspector.getByRole('button', { name: /^Exclude Optional Runs\b/ })).toBeVisible();

  const excluded = saving();
  await page.getByRole('button', { name: 'Command Palette', exact: true }).click();
  await page.getByRole('dialog', { name: 'Command Palette' }).getByRole('option', { name: /^Exclude Optional Runs Kept\b/ }).click();
  expect((await excluded).ok()).toBe(true);
  await expect(runs).toHaveCount(4);
  await expect(inspector.getByRole('button', { name: /^Include Optional Runs\b/ })).toBeVisible();
});

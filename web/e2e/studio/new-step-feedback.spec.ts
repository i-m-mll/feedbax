import { expect, test } from './fixtures/studio';
import type { Route } from '@playwright/test';
import { seedManagedProject, mapCard } from './fixtures/canonicalTrain';
import { studioName } from '../../src/components/activity/studioVocabulary';

// Catches: a chosen step that appears only once the Service has saved it and the plan is read, so the click seems lost.
test('a chosen step is drawn on the map before the Service has saved it', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, []);
  await page.goto(`/?project=${snapshot.project_id}`);
  const held: Route[] = [];
  const files = (url: URL) => url.pathname === `${projectPath}/op/createProjectFiles`;
  await page.route(files, (route) => {
    if (route.request().method() !== 'POST') return route.fallback();
    held.push(route);
  });
  await page.getByRole('button', { name: studioName('newStep'), exact: true }).click();
  await page.getByRole('menu').getByRole('menuitem', { name: studioName('train'), exact: true }).click();
  const adding = page.locator('[data-map-adding]');
  await expect(adding).toBeVisible();
  await expect.poll(() => held.length).toBeGreaterThan(0);

  await page.unroute(files);
  for (const route of held) await route.fallback();
  await expect(mapCard(page, 'train')).toBeVisible();
  await expect(adding).toHaveCount(0);
});

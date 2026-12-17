import { expect, type Locator, type Page } from '@playwright/test';
import { palette } from './page';
import { startProject } from './studioKeyboard';
import { studioName } from '../../../src/components/activity/studioVocabulary';

/** Creates a project with one new Train and returns its focused Model panel once its canvas can be edited. */
export async function newModel(page: Page) {
  await startProject(page);
  await palette(page, 'newStep');
  await expect(page.getByRole('menu').getByRole('menuitem', { name: studioName('train'), exact: true })).toBeFocused();
  await page.keyboard.press('Enter');
  const model = page.getByRole('tabpanel', { name: studioName('model'), exact: true });
  await expect(model).toBeFocused();
  await expect(model.locator('.react-flow__node[data-id="@inputs"]')).toHaveClass(/\bdraggable\b/);
  return model;
}

/** Adds a `name` card from the Library's Runtime group and returns it once it can be edited. */
export async function addFromLibrary(page: Page, model: Locator, name: string) {
  const cards = model.locator('.react-flow__node.draggable');
  const ids = () => cards.evaluateAll((nodes) => nodes.map((node) => (node as HTMLElement).dataset.id!));
  const before = await ids();
  const drawer = page.getByRole('complementary', { name: studioName('detailsDrawer'), exact: true });
  await drawer.getByRole('textbox', { name: studioName('searchLibrary'), exact: true }).fill(name);
  await drawer.getByRole('listbox', { name: 'Runtime', exact: true }).getByRole('option', { name, exact: true }).dblclick();
  await expect(cards).toHaveCount(before.length + 1);
  return model.locator(`.react-flow__node[data-id="${(await ids()).find((id) => !before.includes(id))}"]`);
}

/** Runs `act` and expects the Model edit it sends to be applied; returns the edit's result. */
export async function edited(page: Page, act: () => Promise<void>) {
  const saved = page.waitForResponse((response) => response.request().method() === 'POST' && response.url().endsWith('/op/editModel'));
  await act();
  const { result } = await (await saved).json();
  expect(result.status, result.problem?.detail).toBe('applied');
  return result as { changed: { element: { kind: string; id?: string } }[] };
}

/** Samples a wire's drawn route at equal distances in page coordinates. The default includes its midpoint. */
export async function wireRoute(edge: Locator, segments = 2) {
  const path = edge.locator('path.react-flow__edge-path');
  await expect(path).toHaveCount(1);
  return path.evaluate((element: SVGPathElement, count) => {
    const length = element.getTotalLength();
    const matrix = element.getScreenCTM()!;
    return Array.from({ length: count + 1 }, (_, index) => {
      const point = element.getPointAtLength(length * index / count).matrixTransform(matrix);
      return { x: point.x, y: point.y };
    });
  }, segments);
}

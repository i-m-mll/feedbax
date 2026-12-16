import type { Page } from '@playwright/test';
import { expect, type Studio } from './studio';
import { mapStep, runProjectFixture } from './canonicalTrain';
import { tab } from './page';

const module = 'web.e2e.studio.fixtures.populated';
const size = 40;

/** Twenty steps of the generated project, whose last is an Evaluate, the kind of step with the most reads. */
export const leftSteps = [1, 2, 3, 4, 5].flatMap((group) =>
  ['train', 'velocity-analysis', 'report', 'evaluate'].map((kind) => `${kind}-${group}`));

/** The generated project with its saved results, which the first run after a change to Feedbax's source computes. */
export async function seedLeftSteps(studio: Studio, name: string): Promise<string> {
  const project: string = JSON.parse(await runProjectFixture(module, 'seed', studio.home, name, `${size}`));
  await runProjectFixture(module, 'results', studio.home, name, `${size}`);
  return project;
}

/** Opens the project, and returns once its map shows every step with nothing pending. */
export async function openLeftSteps(page: Page, project: string) {
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await tab(page, 'runs').click();
  await expect(page.locator('[data-map-card]')).toHaveCount(size);
  await expect(page.locator('[aria-busy="true"]')).toHaveCount(0);
}

/** Selects ``step``. A card outside the map's view is selected without moving the map to it. */
export async function selectStep(page: Page, step: string) {
  await mapStep(page, step).dispatchEvent('click');
  await expect(mapStep(page, step)).toHaveAttribute('aria-current', 'step');
}

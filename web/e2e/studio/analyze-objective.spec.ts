import { expect, test } from './fixtures/studio';
import type { StudioProjectSnapshot } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick, reveal } from './fixtures/controls';
import { storedStep } from './fixtures/stored';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { windowInspector } from './fixtures/page';

// Catches an Analyze whose operation reads the Objective but offers no Objective field, a missing Objective refused
// anywhere but on that field, a chosen Objective stored in another shape than Evaluate's, and the producer's Objective
// chosen back leaving a stated one.
test('an Analyze that reads the Objective states one, and reads its Train\'s again', { tag: '@jobs' }, async ({ page, studio }) => {
  const projectId = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed-analyze-objective', studio.home, 'analyzed'));
  const path = `/api/projects/${projectId}`;
  const inspector = windowInspector(page);
  const objective = inspector.getByRole('combobox', { name: studioName('objective'), exact: true });
  async function choose(step: string, label: string) {
    const saving = page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
    await pick(objective, label);
    const response = await saving;
    expect(response.ok(), await response.text()).toBe(true);
    return storedStep(await response.json() as StudioProjectSnapshot, step)?.inputs?.objective;
  }
  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await reveal(page, 'inspector');

  await mapStep(page, 'initial').click();
  await expect(objective).toHaveAttribute('aria-invalid', 'true');
  expect(await choose('initial', 'Score')).toEqual({ kind: 'objective', source: { document: 'score' } });
  await expect(objective).not.toHaveAttribute('aria-invalid', 'true');

  await mapStep(page, 'trained').click();
  await expect(objective).toHaveText(studioName('objective'));
  expect(await choose('trained', 'Score')).toEqual({ kind: 'objective', source: { document: 'score' } });
  expect(await choose('trained', 'Objective')).toBeUndefined();
});

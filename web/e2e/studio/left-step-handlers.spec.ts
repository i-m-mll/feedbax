import { expect, test } from './fixtures/studio';
import { leftSteps, openLeftSteps, seedLeftSteps, selectStep } from './fixtures/leftSteps';
import { followRequests } from './fixtures/openedSteps';

test.use({ studioBackend: 'reads' });

// Catches a backend that works for steps the window has left before the one it shows.
test('a backend starts the reads of the step a window shows and at most its permits of those it left', { tag: '@slow' }, async ({ page, studio }) => {
  // The first run after a change to Feedbax's source computes the project's saved results.
  test.setTimeout(300_000);
  const project = await seedLeftSteps(studio, 'left-step-handlers');
  const probe = (action: string) => fetch(`${studio.origin}/api/_probe/${action}`, { method: 'POST' });
  const reads = async () =>
    await (await fetch(`${studio.origin}/api/_probe/reads`)).json() as { started: number[]; queued: number[]; permits: number };
  const asked = (step: string) => page.evaluate((shown) => window.openedSteps.asked.filter((each) => each.step === shown), step);
  await page.addInitScript(followRequests, null);
  await openLeftSteps(page, project);

  const shown = leftSteps.at(-1)!;
  const ofShown = async (ids: number[]) => {
    const own = new Set((await asked(shown)).map((each) => each.id));
    return ids.every((id) => own.has(id));
  };
  await probe('hold');
  try {
    for (const step of leftSteps) {
      await page.evaluate((shown) => { window.openedSteps.step = shown; }, step);
      await selectStep(page, step);
      await expect.poll(async () => (await asked(step)).length, { message: `${step} is read` }).toBeGreaterThan(0);
    }
    // The backend has heard that the window left the other steps.
    await expect.poll(async () => {
      const { started, queued, permits } = await reads();
      return started.length === permits && queued.length > 0 && ofShown(queued);
    }).toBe(true);
  } finally {
    await probe('release');
  }
  await expect(page.locator('[aria-busy="true"]')).toHaveCount(0);
  await expect.poll(async () => (await asked(shown)).every((each) => each.answered ?? each.abandoned)).toBe(true);
  const { started, permits } = await reads();
  const own = await asked(shown);
  const answered = own.filter((each) => each.answered !== undefined).map((each) => each.path.split('/').slice(4).join('/'));
  expect(answered).toEqual(expect.arrayContaining(['run-details', 'result-keeping/planned-outputs', 'step-trials']));
  const ids = new Set(own.map((each) => each.id));
  expect(started.filter((id) => !ids.has(id)).length).toBeLessThanOrEqual(permits);
});

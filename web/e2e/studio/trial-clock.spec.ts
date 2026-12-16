import type { Locator } from '@playwright/test';
import { expect, test } from './fixtures/studio';
import { fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { showTrials } from './fixtures/controls';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { tab } from './fixtures/page';

const centre = async (locator: Locator) => {
  const box = (await locator.boundingBox())!;
  return box.x + box.width / 2;
};

// Catches a sample with no transport, a Play that moves the readout but not the shelf's playhead (or the reverse), a
// scrubber whose track is not the shelf's time axis, a playhead that returns to the start when All is picked, a shelf
// that does not open in the Task view, and a shelf that the Task view reopens after the user closed it there.
test('one clock plays every picked trial, its scrubber on the shelf\'s axis, and the shelf is the Task view\'s', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await fixture('delayed-reaches-files'));
  const footer = page.locator('footer.studio-window-bottom');
  const clock = footer.getByRole('group', { name: studioName('clock'), exact: true });
  const picker = clock.getByRole('button', { name: /^Trial / });
  const shelf = page.getByRole('region', { name: studioName('shelf'), exact: true });
  const shelfSwitch = clock.getByRole('button', { name: studioName('shelf'), exact: true });
  const readout = clock.getByText(/^\d+\.\d\d s \/ \d+\.\d\d s$/);

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'task').click();
  await expect(shelf).toBeVisible();
  await expect(shelfSwitch).toHaveAttribute('aria-pressed', 'true');

  await picker.click();
  await page.getByRole('radio', { name: 'sample 2 of 4' }).click();
  await expect(picker).toHaveText('sample 2 of 4');
  await expect(readout).toHaveText(/^0\.00 s \/ \d+\.\d\d s$/);
  await clock.getByRole('button', { name: studioName('play'), exact: true }).click();
  await expect(readout).not.toHaveText(/^0\.00 s/);
  await clock.getByRole('button', { name: studioName('pause'), exact: true }).click();
  const [time, duration] = (await readout.textContent())!.match(/\d+\.\d\d/g)!.map(Number);
  const axis = shelf.getByRole('group', { name: studioName('epochs'), exact: true }).locator('.touch-none');
  const playhead = axis.locator('[data-shelf-playhead]');
  const span = (await axis.boundingBox())!;
  expect(((await centre(playhead)) - span.x) / span.width).toBeCloseTo(time / duration, 1);
  const thumb = clock.locator('[data-clock-track] [data-index]');
  expect(Math.abs(await centre(thumb) - await centre(playhead))).toBeLessThan(1.5);
  const track = (await clock.locator('[data-clock-track]').boundingBox())!;
  expect(Math.abs(track.x - span.x)).toBeLessThan(1);
  expect(Math.abs(track.width - span.width)).toBeLessThan(1);
  expect(track.width).toBeGreaterThan(0.3 * (await footer.boundingBox())!.width);
  const middle = track.y + track.height / 2;
  for (const button of await footer.getByRole('button').all()) {
    const { y, height } = (await button.boundingBox())!;
    expect(middle).toBeGreaterThan(y);
    expect(middle).toBeLessThan(y + height);
  }

  await showTrials(page, 'All');
  await expect(picker).toHaveText('4 trials');
  await expect(readout).toHaveText(new RegExp(`^${time.toFixed(2)} s /`));

  await shelfSwitch.click();
  await expect(shelf).toBeHidden();
  expect((await clock.locator('[data-clock-track]').boundingBox())!.x).toBeCloseTo(track.x, 0);
  await tab(page, 'model').click();
  await expect(shelf).toBeHidden();
  await tab(page, 'task').click();
  await expect(shelf).toBeHidden();
});

// Catches a sample refused because the Task links a variable to a field the Model lacks (the owner's 422): the link
// is a Problem on its cell, and the trial the Task determines is still drawn.
test('a link to a field the Model lacks does not stop a sample', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await fixture('task-link-files', 'delayed-reaches', 'start', 'plant', 'reset', 'effector', 'elsewhere'));
  const clock = page.locator('footer.studio-window-bottom').getByRole('group', { name: studioName('clock'), exact: true });
  const picker = clock.getByRole('button', { name: /^Trial / });
  const shelf = page.getByRole('region', { name: studioName('shelf'), exact: true });
  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'task').click();
  await picker.click();
  await page.getByRole('radio', { name: 'sample 1 of 4' }).click();
  await expect(picker).toHaveText('sample 1 of 4');
  const variables = page.locator('[data-slot="primary"]').getByRole('table', { name: studioName('variables'), exact: true });
  await expect(variables.getByRole('columnheader', { name: studioName('drawn'), exact: true })).toBeVisible();
  await expect(shelf).not.toHaveAttribute('aria-disabled', 'true');
});

// Catches a scrubber that moves or resizes when the trial picker's label changes length, which also moves the shelf's
// columns that follow its span.
test('the scrubber\'s bounds do not depend on the trial picker\'s label', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await fixture('delayed-reaches-files'));
  const clock = page.locator('footer.studio-window-bottom').getByRole('group', { name: studioName('clock'), exact: true });
  const picker = clock.getByRole('button', { name: /^Trial / });
  const track = clock.locator('[data-clock-track]');
  const pick = async (name: string) => {
    await picker.click();
    await page.getByRole('radio', { name, exact: true }).click();
    await expect(picker).toHaveText(name);
    return (await track.boundingBox())!;
  };

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'task').click();
  const short = await pick('nominal');
  const long = await pick('sample 2 of 4');
  expect(long.x).toBeCloseTo(short.x, 1);
  expect(long.width).toBeCloseTo(short.width, 1);
});

// Catches a bottom bar that wraps onto a second row, or whose clock overflows or clips a control, at the narrowest
// window Studio opens (820 px); below about 980 px a very long shelf name is cut instead.
test.describe('at the narrowest window', () => {
  test.use({ viewport: { width: 820, height: 560 } });

  test('the bottom bar is one row holding every clock control', async ({ page, request }) => {
    const { snapshot } = await seedManagedProject(request, await fixture('delayed-reaches-files'));
    const footer = page.locator('footer.studio-window-bottom');
    const clock = footer.getByRole('group', { name: studioName('clock'), exact: true });
    await page.goto(`/?project=${snapshot.project_id}`);
    await mapStep(page, 'train').click();
    await tab(page, 'task').click();
    await expect(page.getByRole('region', { name: studioName('shelf'), exact: true })).toBeVisible();
    const bar = (await footer.boundingBox())!;
    expect(bar.height).toBe(36);
    expect(await footer.evaluate((node) => node.scrollWidth - node.clientWidth)).toBe(0);
    expect(await clock.evaluate((node) => node.scrollWidth - node.clientWidth)).toBe(0);
    const area = (await clock.boundingBox())!;
    for (const button of await clock.getByRole('button').all()) {
      const box = (await button.boundingBox())!;
      expect(box.x).toBeGreaterThanOrEqual(area.x);
      expect(box.x + box.width).toBeLessThanOrEqual(area.x + area.width + 0.5);
      expect(box.y).toBeGreaterThanOrEqual(bar.y);
      expect(box.y + box.height).toBeLessThanOrEqual(bar.y + bar.height);
    }
    expect((await clock.locator('[data-clock-track]').boundingBox())!.width).toBeGreaterThanOrEqual(96);
  });
});

import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { Page } from '@playwright/test';
import { runProjectFixture } from './fixtures/canonicalTrain';
import { expect, isolatedTest as test } from './fixtures/studio';

/** Each card's step and text, with the name and the status of each of its runs' marks, once every run is checked. */
const drawn = (page: Page) => page.locator('[data-map-card]').evaluateAll((cards) =>
  !cards.length || cards.some((card) => card.matches('[aria-busy="true"]') || !card.querySelector('[data-status-mark]')
    || card.querySelector('[data-status-seen], [data-status-unread]')) ? 'pending' : cards.map((card) => [
      card.getAttribute('data-map-step'), card.textContent, ...[...card.querySelectorAll('[role="gridcell"] button')].map((mark) =>
        [mark.getAttribute('aria-label'), mark.querySelector('[data-status-mark]')?.getAttribute('data-status-mark')].join()),
    ]));

// Catches: a window that, sent only the runs an edit changed, keeps a run that changed or ended, or lacks one: after
// edits, their undo, edits made while it had no connection, and with another window on the project.
test('windows sent what an edit changed draw what a window opened after it does', { tag: '@slow' }, async ({ page, studio }) => {
  test.setTimeout(240_000);
  const seeded = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.edit_profile', 'seed', studio.home, 'edited', '2', '2', '1', '4')) as {
    project: string; folder: string;
  };
  const file = (path: string) => join(seeded.folder, path);
  const evaluate = file('steps/evaluate-0.json');
  const written = await readFile(evaluate, 'utf8');
  const masses = async (change: (values: number[]) => number[]) => {
    const content = JSON.parse(written);
    const mass = content.sweep.axes.mass;
    mass.values = change(mass.values);
    await writeFile(evaluate, JSON.stringify(content, null, 2));
  };
  const open = async (window: Page) => {
    await window.goto(`${studio.origin}/?project=${encodeURIComponent(seeded.project)}`);
    await expect.poll(() => drawn(window), { timeout: 60_000 }).not.toBe('pending');
  };
  const other = await page.context().newPage();
  await open(page);
  await open(other);
  const first = await drawn(page);

  /** Both windows come to draw what a window opened now does: `shown` values of mass on the Analyze that names each. */
  const same = async (shown: number) => {
    const named = async (window: Page) => {
      const cards = await drawn(window);
      return typeof cards === 'string' ? [] : cards.find(([step]) => step === 'velocity-0')!.slice(2);
    };
    const pulses = 2;
    await expect.poll(async () => (await named(page)).length, { timeout: 60_000 }).toBe(pulses * shown);
    const fresh = await page.context().newPage();
    await open(fresh);
    expect(await named(fresh)).toHaveLength(pulses * shown);
    const expected = await drawn(fresh);
    await fresh.close();
    for (const window of [page, other]) await expect.poll(() => drawn(window), { timeout: 60_000 }).toEqual(expected);
    return expected;
  };
  await masses((values) => [...values, 17.5]);
  await same(5);
  await masses((values) => [values[0] + 0.25, ...values.slice(1, 3)]);
  await same(3);
  await writeFile(evaluate, written);
  expect(await same(4)).toEqual(first);

  await studio.stopBackend();
  await masses((values) => [...values.slice(1), 19]);
  await studio.startBackend();
  await masses((values) => [...values, 18, 19]);
  await same(6);
  await other.close();
});

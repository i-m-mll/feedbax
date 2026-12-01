import { expect, test } from '@playwright/test';
import { runProjectFixture } from './fixtures/canonicalTrain';

// Catches a Report that draws every figure as it opens, that moves what is being read as figures appear, whose links
// land on a figure that is not drawn, or that prints without the figures nobody scrolled to.
test('draws a Report figure when it is seen, and every figure for printing', { tag: '@slow' }, async ({ page }) => {
  const { policy, files } = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.report_figures', 'render')) as {
    policy: string; files: Record<string, string>;
  };
  const fetched = new Set<string>();
  await page.route('http://report.test/**', (route) => {
    const name = new URL(route.request().url()).pathname.slice(1);
    if (!(name in files)) return route.fulfill({ status: 404 });
    if (name.startsWith('figures/')) fetched.add(name);
    const contentType = name.endsWith('.html') ? 'text/html' : name.endsWith('.js') ? 'text/javascript' : 'application/json';
    return route.fulfill({ body: files[name], contentType, headers: { 'Content-Security-Policy': policy } });
  });
  const figures = page.locator('main figure');
  const drawn = page.locator('.plot-container');
  const places = () => figures.evaluateAll((all) => all.map((figure) => {
    const { top, height } = figure.getBoundingClientRect();
    return [top + scrollY, height];
  }));

  await page.goto('http://report.test/report.html');
  await expect(figures.first().locator('.plot-container')).toBeVisible();
  await expect.poll(() => fetched.size).toBe(6);
  await expect(drawn).toHaveCount(await figures.evaluateAll((all) =>
    all.filter((figure) => figure.firstElementChild!.getBoundingClientRect().top < innerHeight).length));
  expect(await drawn.count()).toBeLessThan(6);
  const reserved = await places();

  await page.getByRole('link', { name: 'Last figure' }).click();
  await expect(figures.last().locator('.plot-container')).toBeVisible();
  await expect(figures.last()).toBeInViewport();
  expect(await drawn.count()).toBeLessThan(6);

  // The last response is read by the page after it is sent, so a print may need to wait for it.
  await expect(async () => {
    await page.pdf();
    expect(await drawn.count()).toBe(6);
  }).toPass();
  expect(await places()).toEqual(reserved);
});

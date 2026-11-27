import { expect, type Locator } from '@playwright/test';

/** The interval a metric plot marks under the pointer: its attempt, update, mean and the text the tooltip shows. */
export type PointedInterval = { attempt: string; update: number; value: number; text: string };

/**
 * Points at each vertex of the mean line of `series` (a plot, or a group inside it holding one line) and reads the
 * interval the plot marks there.
 */
export async function pointedIntervals(plot: Locator, series: Locator = plot): Promise<PointedInterval[]> {
  const page = plot.page();
  const mark = plot.locator('g[data-update]');
  const area = plot.locator('rect[pointer-events="all"]');
  const tooltip = page.getByRole('tooltip');
  const line = series.locator('polyline').first();
  await plot.scrollIntoViewIfNeeded();
  // A scroll's event arrives on the next frame and closes the tooltip; let it pass before pointing.
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  const count = await line.evaluate((curve: SVGPolylineElement) => curve.points.numberOfItems);
  const outside = (await plot.boundingBox())!;
  await page.mouse.move(outside.x - 4, outside.y - 4);
  const pointed: PointedInterval[] = [];
  for (let index = 0; index < count; index += 1) {
    // The vertex is read again on each try, so a plot that moves while it settles is still pointed where it is drawn.
    await expect.poll(async () => {
      const vertex = await line.evaluate((curve: SVGPolylineElement, at) => {
        const { x, y } = curve.points.getItem(at).matrixTransform(curve.getScreenCTM()!);
        return { x, y };
      }, index);
      // A still pointer sends no event, so each try arrives from beside the vertex.
      await page.mouse.move(vertex.x, vertex.y + 1);
      await page.mouse.move(vertex.x, vertex.y);
      return plot.evaluate((svg, { x, y }) => {
        const circle = svg.querySelector<SVGCircleElement>('g[data-update] circle');
        if (!circle) return Infinity;
        const center = new DOMPoint(circle.cx.baseVal.value, circle.cy.baseVal.value).matrixTransform(circle.getScreenCTM()!);
        return Math.hypot(center.x - x, center.y - y);
      }, { x: vertex.x, y: vertex.y });
    }).toBeLessThan(0.5);
    const text = (await area.getAttribute('data-app-tip'))!;
    await expect(tooltip).toHaveText(text);
    pointed.push({
      attempt: (await mark.getAttribute('data-attempt'))!,
      update: Number(await mark.getAttribute('data-update')),
      value: Number(await mark.getAttribute('data-value')),
      text,
    });
  }
  await page.mouse.move(outside.x - 4, outside.y - 4);
  return pointed;
}

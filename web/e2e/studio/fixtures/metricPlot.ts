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
  await plot.scrollIntoViewIfNeeded();
  const vertices = await series.locator('polyline').first().evaluate((line: SVGPolylineElement) => {
    const screen = line.getScreenCTM()!;
    return Array.from({ length: line.points.numberOfItems }, (_, index) => {
      const { x, y } = line.points.getItem(index).matrixTransform(screen);
      return { x, y };
    });
  });
  const pointed: PointedInterval[] = [];
  for (const vertex of vertices) {
    await page.mouse.move(vertex.x, vertex.y);
    await expect.poll(() => plot.evaluate((svg, vertex) => {
      const circle = svg.querySelector<SVGCircleElement>('g[data-update] circle');
      if (!circle) return Infinity;
      const center = new DOMPoint(circle.cx.baseVal.value, circle.cy.baseVal.value).matrixTransform(circle.getScreenCTM()!);
      return Math.hypot(center.x - vertex.x, center.y - vertex.y);
    }, vertex)).toBeLessThan(0.5);
    const text = await area.getAttribute('data-app-tip');
    await expect(tooltip).toHaveText(text!);
    pointed.push({
      attempt: (await mark.getAttribute('data-attempt'))!,
      update: Number(await mark.getAttribute('data-update')),
      value: Number(await mark.getAttribute('data-value')),
      text: text!,
    });
  }
  await page.mouse.move(0, 0);
  return pointed;
}

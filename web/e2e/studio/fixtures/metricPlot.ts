import { expect, type Locator, type Page } from '@playwright/test';

/** The plot of the metric at `path` in its method's metric tree, found by the keys the method declares. */
export function metricPlot(scope: Locator | Page, ...path: string[]) {
  return scope.locator(`section[data-metric='${JSON.stringify(path)}']`);
}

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
  const count = await line.evaluate((curve: SVGPolylineElement) => curve.points.numberOfItems);
  const pointed: PointedInterval[] = [];
  for (let index = 0; index < count; index += 1) {
    // The vertex is read again on each try, so a plot that moves while it settles is still pointed where it is drawn.
    await expect.poll(async () => {
      const vertex = await line.evaluate((curve: SVGPolylineElement, at) => {
        const { x, y } = curve.points.getItem(at).matrixTransform(curve.getScreenCTM()!);
        return { x, y };
      }, index);
      if (!await plot.evaluate((svg, { x, y }) => svg.contains(document.elementFromPoint(x, y)), vertex)) {
        await plot.scrollIntoViewIfNeeded();
        // A scroll's event arrives on the next frame and closes the tooltip; let it pass before entering the plot.
        await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
        return { marked: false, under: 'scrolled' };
      }
      // A still pointer sends no event, so each try arrives from beside the vertex, on the plot's side of it: a vertex
      // may lie on the pointer area's edge. The tooltip opens only as the pointer enters the plot, and a scroll or click
      // shuts it, so while it is shut the try enters from outside.
      const box = (await plot.boundingBox())!;
      if (await tooltip.isVisible()) {
        const inward = vertex.y > box.y + box.height / 2 ? -1 : 1;
        await page.mouse.move(vertex.x, vertex.y + inward);
        await page.mouse.move(vertex.x, vertex.y);
      } else {
        await page.mouse.move(box.x - 4, box.y - 4);
        await page.mouse.move(vertex.x, vertex.y);
      }
      return plot.evaluate((svg, { x, y }) => {
        const circle = svg.querySelector<SVGCircleElement>('g[data-update] circle');
        const center = circle && new DOMPoint(circle.cx.baseVal.value, circle.cy.baseVal.value).matrixTransform(circle.getScreenCTM()!);
        // What lies under the pointer, so a failure says what took it.
        const under = document.elementFromPoint(x, y)?.cloneNode(false) as Element | undefined;
        return { marked: center ? Math.hypot(center.x - x, center.y - y) < 0.5 : false, under: under?.outerHTML.slice(0, 160) };
      }, vertex);
    }).toMatchObject({ marked: true });
    // The tooltip opens after a delay and then follows the pointed interval's text.
    const text = (await area.getAttribute('data-app-tip'))!;
    await expect(tooltip, `tooltip at update ${await mark.getAttribute('data-update')}`).toHaveText(text);
    pointed.push({
      attempt: (await mark.getAttribute('data-attempt'))!,
      update: Number(await mark.getAttribute('data-update')),
      value: Number(await mark.getAttribute('data-value')),
      text,
    });
  }
  const box = (await plot.boundingBox())!;
  await page.mouse.move(box.x - 4, box.y - 4);
  return pointed;
}

import type { Page } from '@playwright/test';

/**
 * Records, in every frame, where the Inspector draws each element that is not the place of a part still loading, and
 * lists those drawn in a later place than before, and whether a frame drew nothing. An element is what a reader sees:
 * one that draws text, or a control.
 */
export async function watchInspector(page: Page) {
  const watch = await page.evaluateHandle(() => {
    const seen = new Map<Element, number>();
    const result: { moved: string[]; blank: boolean; stop?: boolean } = { moved: [], blank: false };
    const frame = () => {
      if (result.stop) return;
      const drawn = [...document.querySelectorAll('.studio-window-side--inspector :is(h3, button, input, label, span, a)')]
        .filter((element) => element.checkVisibility() && !element.closest('[aria-busy="true"]')
          && element.getBoundingClientRect().height > 0);
      if (!drawn.length) result.blank = true;
      for (const element of drawn) {
        const { top } = element.getBoundingClientRect();
        const before = seen.get(element);
        if (before !== undefined && Math.abs(top - before) > 1) {
          result.moved.push(`${element.textContent || element.getAttribute('aria-label') || element.tagName}: ${before} to ${top}`);
        }
        seen.set(element, top);
      }
      requestAnimationFrame(frame);
    };
    frame();
    return result;
  });
  /** Ends the watch, giving what it found. */
  return () => watch.evaluate((result) => {
    result.stop = true;
    return { moved: result.moved, blank: result.blank };
  });
}

import clsx from 'clsx';
import type { HTMLAttributes, SyntheticEvent } from 'react';
import { secondaryText } from './styles';

/** A row's secondary text: cut before the row's name is, and the row's tip once it is cut (`tipCut`). */
export function SecondaryText({ className, ...props }: HTMLAttributes<HTMLSpanElement>) {
  return <span data-secondary-text="" className={clsx(secondaryText, className)} {...props} />;
}

/**
 * Makes the cut secondary text of the row the handler is on its tip, read as the pointer or focus enters the row and
 * before the tip is shown; a row whose secondary text is whole has no tip.
 */
function tipCut(event: SyntheticEvent<HTMLElement>) {
  const row = event.currentTarget;
  const cut = [...row.querySelectorAll<HTMLElement>(':scope > [data-secondary-text]')]
    .filter((text) => text.scrollWidth > text.clientWidth + 0.5)
    .map((text) => text.textContent ?? '')
    .join(' ');
  if (cut) row.dataset.appTip = cut;
  else delete row.dataset.appTip;
}

/** The handlers a row holding `SecondaryText` spreads on itself. */
export const secondaryTip = { onPointerOverCapture: tipCut, onFocusCapture: tipCut };

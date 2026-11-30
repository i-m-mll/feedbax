import { appTip } from '@window-shell/browser/tooltip';
import clsx from 'clsx';
import { TriangleAlert } from 'lucide-react';
import { studioName } from '@/components/activity/studioVocabulary';
import { Button } from '@/components/ui/Button';

export interface FieldProblemProps {
  /** Why the field's draft is refused, or why its stored value asks for something that does not exist. */
  reason: string;
  /** The id of the reason's text, for the field's control to be described by it. A mark inside a control whose text
   * is its value leaves it out and draws `FieldProblemReason` beside the control. */
  id?: string;
  className?: string;
}

/** A Problem's mark, as at the trailing end inside a field: its tip and its description the reason. */
export function FieldProblem({ reason, id, className }: FieldProblemProps) {
  return <span role="img" aria-label={studioName('problem')} aria-description={reason} data-field-problem="" {...appTip(reason)}
    className={clsx('inline-flex size-[1.5em] shrink-0 items-center justify-center text-shell-status-failure [&_svg]:size-[1.15em]', className)}>
    <TriangleAlert aria-hidden="true" />
    {id && <FieldProblemReason reason={reason} id={id} />}
  </span>;
}

/** The reason's text, which describes the field's control. */
export function FieldProblemReason({ reason, id }: { reason: string; id: string }) {
  return <span id={id} hidden>{reason}</span>;
}

/**
 * The mark of a field that fails only for want of a package, which says why once on its own Problem: activating the
 * mark reveals that Problem.
 */
export function PackageProblem({ reason, onReveal }: { reason: string; onReveal(opener: HTMLElement): void }) {
  return <Button variant="ghost" size="mark" aria-label={studioName('problem')} aria-description={reason} data-field-problem=""
    {...appTip(reason)} className="text-shell-status-failure [&_svg]:size-[1.15em]"
    onClick={(event) => { event.stopPropagation(); onReveal(event.currentTarget); }}>
    <TriangleAlert aria-hidden="true" />
  </Button>;
}

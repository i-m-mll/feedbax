import clsx from 'clsx';
import { groupText, type GroupPath } from './mapGroups';

/**
 * A step named outside its group's frame, where there is room to style it: its group's path muted, then its label.
 * When the text is cut, the path is cut first. Its text is `stepName`'s.
 */
export function StepName({ step, className }: { step: { readonly label: string; readonly group?: GroupPath }; className?: string }) {
  if (!step.group?.length) return <span className={clsx('min-w-0 truncate', className)}>{step.label}</span>;
  return <span className={clsx('inline-flex min-w-0 max-w-full items-baseline', className)}>
    <span className="min-w-0 truncate text-shell-muted [flex-shrink:1000]">{groupText(step.group)}</span>
    <span className="shrink-0 whitespace-pre text-shell-muted">{' / '}</span>
    <span className="min-w-0 truncate">{step.label}</span>
  </span>;
}

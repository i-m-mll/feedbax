import { Button as BaseButton } from '@base-ui/react/button';
import { appTip } from '@window-shell/browser/tooltip';
import clsx from 'clsx';
import { forwardRef, type ComponentPropsWithoutRef, type ReactNode } from 'react';
import { disabledLook, focusRing, glyph } from './styles';
import { helpAttributes, type HelpId } from '@/help/studioHelp';

export type ButtonVariant = 'default' | 'primary' | 'ghost' | 'bare';
export type ButtonSize = 'control' | 'mark' | 'content';
export type ButtonAlign = 'center' | 'start';

const pressedLook = 'text-shell-foreground aria-pressed:bg-shell-selected aria-pressed:font-medium';
const variants: Record<ButtonVariant, string> = {
  default: clsx(pressedLook,
    'border border-shell-control bg-shell-surface hover:[&:not([data-disabled])]:bg-shell-hover active:[&:not([data-disabled])]:bg-shell-selected'),
  primary:
    'border border-shell-foreground bg-shell-foreground font-medium text-shell-surface hover:[&:not([data-disabled])]:opacity-90 active:[&:not([data-disabled])]:opacity-80',
  ghost: clsx(pressedLook,
    'border border-transparent bg-transparent hover:[&:not([data-disabled])]:bg-shell-hover active:[&:not([data-disabled])]:bg-shell-selected'),
  bare: '',
};

const frame = clsx('inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-control', glyph);
const textSizes: Record<ButtonSize, string> = {
  control: clsx(frame, 'h-control px-control-inline'),
  mark: clsx(frame, 'h-[1.5em] px-1 text-xs'),
  content: '',
};
const alignments: Record<ButtonAlign, string> = { center: 'justify-center', start: 'justify-start text-left' };
const iconSizes: Record<ButtonSize, string> = {
  control: clsx(frame, 'h-control w-control'),
  mark: clsx(frame, 'size-[1.5em] text-xs'),
  content: '',
};

const base = clsx('select-none', focusRing, disabledLook);

type BaseProps = Omit<ComponentPropsWithoutRef<typeof BaseButton>, 'className'> & { className?: string };

export interface ButtonProps extends BaseProps {
  variant?: ButtonVariant;
  size?: ButtonSize;
  align?: ButtonAlign;
  pressed?: boolean;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { variant = 'default', size = 'control', align = 'center', pressed, className, type = 'button', ...props }, ref,
) {
  return <BaseButton ref={ref} type={type} aria-pressed={pressed}
    className={clsx(base, variants[variant], textSizes[size], alignments[align], className)} {...props} />;
});

export interface IconButtonProps extends Omit<ButtonProps, 'children' | 'aria-label' | 'align'> {
  label: string;
  /** The help of what the label names. */
  help?: HelpId;
  icon: ReactNode;
  pressed?: boolean;
  tipPlacement?: 'bottom' | 'right';
}

export const IconButton = forwardRef<HTMLButtonElement, IconButtonProps>(function IconButton(
  { label, help, icon, pressed, tipPlacement = 'bottom', variant = 'ghost', size = 'control', className, type = 'button', ...props }, ref,
) {
  return (
    <BaseButton
      ref={ref}
      type={type}
      aria-label={label}
      aria-pressed={pressed}
      focusableWhenDisabled
      className={clsx(base, variants[variant], iconSizes[size], 'justify-center px-0', className)}
      {...appTip(label, tipPlacement)}
      {...helpAttributes(help)}
      {...props}
    >
      {icon}
    </BaseButton>
  );
});

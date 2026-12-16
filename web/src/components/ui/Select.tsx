import { Select as BaseSelect } from '@base-ui/react/select';
import clsx from 'clsx';
import { Check, ChevronsUpDown } from 'lucide-react';
import { useEffect, useRef, type KeyboardEvent, type ReactNode } from 'react';
import { NameLoading } from '@/components/activity/StudioRegion';
import { disabledLook, focusRing, glyph, leadingSlot, popupItem, popupSurface, primaryText } from './styles';
import { usePopupLayer } from './popupLayer';
import { helpAttributes, type HelpId } from '@/help/studioHelp';

export interface Option<Value extends string> {
  value: Value;
  label: string;
  /** The help of what the label names. */
  help?: HelpId;
  glyph?: ReactNode;
  /** Trailing text in the list, such as a declaration's package. */
  detail?: string;
  /** A mark after the label, in the list and in the trigger, such as a machine's state. */
  mark?: ReactNode;
  disabled?: boolean;
}

export interface SelectProps<Value extends string> {
  items: readonly Option<Value>[];
  value: NoInfer<Value> | null;
  onValueChange: (value: Value) => void;
  placeholder?: string;
  /** The help of what the placeholder names. */
  placeholderHelp?: HelpId;
  /** Drawn in place of the value while its name is read. */
  loading?: ReactNode;
  /** A glyph drawn at the start of the trigger and not in the list, such as the picker's kind. */
  leading?: ReactNode;
  /** A control at the box's trailing end, before the list's glyph: the changed mark. */
  trailing?: ReactNode;
  disabled?: boolean;
  /** Told as the list opens and closes, and as text typed in the closed box needs a list that is still to be read. */
  onOpenChange?: (open: boolean) => void;
  /**
   * The list of `waiting` items is still to be read, so the popup waits for it and text typed to find an item is held until it comes; or it
   * could not be read, and the items are those known without it.
   */
  list?: 'failed' | { readonly waiting: number };
  /** Where the keyboard goes when the list closes; the trigger when it gives none. */
  finalFocus?: () => HTMLElement | null | undefined;
  'aria-label'?: string;
  'aria-labelledby'?: string;
  'aria-describedby'?: string;
  id?: string;
  className?: string;
}

export function Select<Value extends string>(
  { items, value, onValueChange, onOpenChange, list, placeholder, placeholderHelp, loading, leading, trailing, disabled, finalFocus, id, className, ...aria }: SelectProps<Value>,
) {
  const popup = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const typed = useRef<string[]>([]);
  const waited = useRef(false);
  const isOpen = () => trigger.current?.getAttribute('aria-expanded') === 'true';
  const waiting = typeof list === 'object';
  const failed = list === 'failed';
  const hold = !waiting ? undefined : (event: KeyboardEvent) => {
    if (event.key.length !== 1 || event.ctrlKey || event.metaKey || event.altKey || event.key === ' ' && !typed.current.length) return;
    event.preventDefault();
    event.stopPropagation();
    typed.current.push(event.key);
    if (!isOpen()) onOpenChange?.(true);
  };
  useEffect(() => {
    if (waiting) { waited.current = true; return; }
    if (!waited.current) return;
    waited.current = false;
    const arrived = () => {
      const keys = typed.current.splice(0);
      const open = isOpen();
      // A list that comes while it is open starts at its selected item, as one that is there when it opens.
      if (open) popup.current?.querySelector<HTMLElement>('[role="option"][aria-selected="true"]')?.focus();
      if (!failed && (open || trigger.current === document.activeElement)) {
        for (const key of keys) {
          document.activeElement!.dispatchEvent(new window.KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
        }
      }
      if (keys.length && !open) onOpenChange?.(false);
    };
    // A list that comes as the popup opens is first given the focus an opening popup gives its first item, a frame later.
    let frame = requestAnimationFrame(() => { frame = requestAnimationFrame(arrived); });
    return () => cancelAnimationFrame(frame);
  }, [waiting, failed, onOpenChange]);
  const selectedMark = items.find((item) => item.value === value)?.mark;
  const select = (
    <BaseSelect.Root
      items={items}
      value={value}
      onValueChange={(next) => { if (next !== null) onValueChange(next as Value); }}
      disabled={disabled}
      onOpenChange={onOpenChange && ((open) => onOpenChange(open))}
    >
      <BaseSelect.Trigger
        ref={trigger}
        onKeyDownCapture={hold}
        id={id}
        data-field-box=""
        className={clsx(
          'flex h-control min-w-0 select-none items-center gap-1 rounded-control border border-shell-field bg-shell-surface pr-control-inline text-shell-foreground flex-1',
          leading ? null : 'pl-control-inline',
          'hover:[&:not([data-disabled])]:bg-shell-hover data-[popup-open]:bg-shell-hover',
          focusRing, glyph, disabledLook,
        )}
        {...aria}
      >
        {leading ? <span aria-hidden="true" className={leadingSlot}>{leading}</span> : null}
        {loading ? <span className="min-w-0 flex-1">{loading}</span>
          : <BaseSelect.Value className={clsx(primaryText, 'text-left data-[placeholder]:text-shell-muted')} placeholder={placeholder}
            {...helpAttributes(value === null ? placeholderHelp : undefined)} />}
        {selectedMark}
        {trailing ? <span aria-hidden="true" className="size-[1.5em] shrink-0" /> : null}
        <BaseSelect.Icon className="flex text-shell-muted"><ChevronsUpDown /></BaseSelect.Icon>
      </BaseSelect.Trigger>
      <BaseSelect.Portal container={usePopupLayer()}>
        <BaseSelect.Positioner className="z-50 outline-none" sideOffset={4} alignItemWithTrigger={false} align="start">
          <BaseSelect.Popup ref={popup} onKeyDownCapture={hold} className={clsx(popupSurface, 'min-w-[var(--anchor-width)]')}
            finalFocus={finalFocus && (() => finalFocus() ?? true)}>
            <BaseSelect.List className="max-h-[var(--available-height)] overflow-y-auto">
              {typeof list === 'object'
                // As tall as the list, so that the popup is placed and sized for it and stays where it is when it comes.
                ? <div style={{ height: `calc(${list.waiting} * var(--row-height))` }}><div className={popupItem}><NameLoading /></div></div>
                : items.map((item) => (
                <BaseSelect.Item key={item.value} value={item.value} disabled={item.disabled}
                  className={clsx(popupItem, 'pr-6 data-[selected]:font-medium')}>
                  <span className="flex w-[1.15em] justify-center">
                    <BaseSelect.ItemIndicator className="flex"><Check /></BaseSelect.ItemIndicator>
                  </span>
                  {item.glyph}
                  <BaseSelect.ItemText {...helpAttributes(item.help)}>{item.label}</BaseSelect.ItemText>
                  {item.mark}
                </BaseSelect.Item>
              ))}
            </BaseSelect.List>
          </BaseSelect.Popup>
        </BaseSelect.Positioner>
      </BaseSelect.Portal>
    </BaseSelect.Root>
  );
  // The trigger is a button, so a trailing control is drawn over the place the trigger keeps for it rather than inside
  // it. The tree is the same with and without one: a mark that comes or goes must not remount the focused trigger.
  return <div className={clsx('relative flex min-w-0', className)}>
    {select}
    {trailing ? <span className="absolute inset-y-0 right-[calc(var(--control-padding-inline)+1.15em+0.25rem)] flex items-center">{trailing}</span> : null}
  </div>;
}

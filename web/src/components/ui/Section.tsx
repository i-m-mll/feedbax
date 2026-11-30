import clsx from 'clsx';
import { ChevronRight } from 'lucide-react';
import { createContext, useContext, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { PaneLayout } from '@window-shell/browser/layout';
import { installSeparator, separatorValues } from '@window-shell/browser/separator';
import { helpAttributes, type HelpId } from '@/help/studioHelp';
import { ScrollFade } from './ScrollFade';
import { focusRing, glyph } from './styles';

/**
 * A folding header's place in the hierarchy. A `drawer` section is one fold of a `SectionStack` and scrolls its own body;
 * a `group` (a group inside a list) and a `field` (a field group in a form) are plain blocks in their parent's body.
 */
export type SectionLevel = 'drawer' | 'group' | 'field';

export interface SectionProps {
  name: ReactNode;
  /** The id of the help the name shows. */
  help?: HelpId;
  /** Id for the name, for a body that is labelled by it. */
  nameId?: string;
  /** What a `SectionStack` keeps this section's share of its height under; without it, a key for this mount only. */
  shareId?: string;
  level?: SectionLevel;
  /** Trailing commands, drawn at the header's far edge. */
  actions?: ReactNode;
  /** Drawn under the header and above the body, outside the body's scrolling, as a search field. */
  lead?: ReactNode;
  /** Drawn under the header whether or not the section is open: a field group's own control, as a class's picker. */
  control?: ReactNode;
  open?: boolean;
  defaultOpen?: boolean;
  onOpenChange?: (open: boolean) => void;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
}

const header: Record<SectionLevel, string> = {
  drawer: 'border-b border-shell-divider bg-shell-header text-sm font-medium text-shell-foreground',
  group: 'text-sm text-shell-category',
  field: 'text-xs text-shell-muted',
};

export function Section({
  name, help, nameId, shareId, level = 'drawer', actions, lead, control, open: controlled, defaultOpen = true, onOpenChange, children, className, bodyClassName,
}: SectionProps) {
  const [uncontrolled, setUncontrolled] = useState(defaultOpen);
  const open = controlled ?? uncontrolled;
  const body = useId();
  const generated = useId();
  const title = nameId ?? generated;
  const toggle = () => {
    if (controlled === undefined) setUncontrolled(!open);
    onOpenChange?.(!open);
  };
  const content = <div className={bodyClassName}>{children}</div>;
  const stack = useContext(Stack);
  const sashed = level === 'drawer' && stack !== null;
  const section = useRef<HTMLElement>(null);
  const sash = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (sashed) return stack.install(sash.current!, section.current!);
  }, [sashed, stack]);
  return (
    <section
      ref={section}
      aria-labelledby={title}
      data-section={level}
      data-section-key={sashed ? shareId ?? title : undefined}
      data-open={open || undefined}
      className={clsx(
        'flex min-w-0 shrink-0 flex-col',
        sashed && 'relative',
        level === 'drawer' && '[[data-section=drawer][data-open]+&]:border-t [[data-section=drawer][data-open]+&]:border-shell-divider',
        className,
      )}
    >
      {sashed && <div ref={sash} data-section-sash hidden role="separator" tabIndex={0} aria-labelledby={title} aria-controls={body}
        className="shell-separator absolute inset-x-0 -top-[3px] z-10 h-[5px] cursor-row-resize hover:bg-[var(--studio-shell-selection)]" />}
      <div data-section-header className={clsx('flex h-row shrink-0 items-center gap-0.5', level !== 'field' && 'px-1', header[level], glyph)}>
        <button
          type="button"
          aria-expanded={open}
          aria-controls={body}
          onClick={toggle}
          className={clsx(
            'flex h-full min-w-0 flex-1 cursor-default select-none items-center gap-1 px-1 text-left hover:text-shell-foreground',
            level === 'field' && '-ml-1',
            focusRing,
          )}
        >
          <span id={title} className="min-w-0 truncate" {...helpAttributes(help)}>{name}</span>
          <ChevronRight aria-hidden data-section-disclosure
            className={clsx('text-shell-muted transition-transform', open && 'rotate-90')} />
        </button>
        {actions ? <div className="flex shrink-0 items-center gap-0.5">{actions}</div> : null}
      </div>
      {control}
      {lead && open ? <div className="shrink-0">{lead}</div> : null}
      {level === 'drawer'
        ? <ScrollFade id={body} hidden={!open} data-section-body className="flex-none">{content}</ScrollFade>
        : <div id={body} hidden={!open}>{content}</div>}
    </section>
  );
}

/**
 * An open section's body: its content's height and, for a list, the heights at which the body ends on a row's bottom
 * edge, ascending and ending at the content's own.
 */
export interface FoldBody {
  content: number;
  stops?: readonly number[];
}

/** Each takes an equal share of `available`; one whose content is shorter takes only its content, giving the rest to the others. */
function fill(contents: readonly number[], available: number) {
  const heights = contents.map(() => 0);
  let remaining = Math.max(0, available);
  let active = contents.map((_, index) => index);
  while (active.length) {
    const share = remaining / active.length;
    const fitting = active.filter((index) => contents[index] <= share);
    if (!fitting.length) {
      for (const index of active) heights[index] = share;
      return { heights, remaining: 0 };
    }
    for (const index of fitting) {
      heights[index] = contents[index];
      remaining -= contents[index];
    }
    active = active.filter((index) => contents[index] > share);
  }
  return { heights, remaining };
}

/**
 * Heights for the open sections of a stack, given their bodies and the height they share: each takes an equal share,
 * one whose content is shorter takes only its content and gives the rest to those that overflow. A list that overflows
 * shows whole rows: its height ends on a row, and what that frees goes row by row first to the lists it lets show all
 * their rows, then to the lists that show least, then to bodies that are not lists. What nothing needs goes to the
 * last, unless the last is a list it would cut into; it is then the `rest`, a gap below the last.
 */
export function shareHeight(bodies: readonly FoldBody[], available: number): { heights: number[]; rest: number } {
  const contents = bodies.map(({ content }) => content);
  const { heights } = fill(contents, available);
  const listed = (index: number) => bodies[index].stops !== undefined;
  const short = (index: number) => heights[index] < contents[index];
  bodies.forEach(({ stops }, index) => {
    if (stops && short(index)) heights[index] = stops.filter((stop) => stop <= heights[index]).at(-1) ?? 0;
  });
  let free = Math.max(0, available) - heights.reduce((sum, height) => sum + height, 0);
  for (;;) {
    const next = (index: number) => bodies[index].stops!.find((stop) => stop > heights[index])!;
    const growing = bodies.map((_, index) => index)
      .filter((index) => listed(index) && short(index) && next(index) - heights[index] <= free)
      .sort((a, b) => Number(next(b) === contents[b]) - Number(next(a) === contents[a]) || heights[a] - heights[b]);
    if (!growing.length) break;
    const [index] = growing;
    free -= next(index) - heights[index];
    heights[index] = next(index);
  }
  const plain = bodies.map((_, index) => index).filter((index) => !listed(index) && short(index));
  const grown = fill(plain.map((index) => contents[index] - heights[index]), free);
  plain.forEach((index, at) => { heights[index] += grown.heights[at]; });
  free = plain.length ? grown.remaining : free;
  const last = heights.length - 1;
  if (last < 0) return { heights, rest: 0 };
  if (listed(last) && short(last)) return { heights, rest: free };
  heights[last] += free;
  return { heights, rest: 0 };
}

/** Where a list's body can end: on the bottom edge of each row but the last, and at the end of its content. */
function stopsOf(content: HTMLElement): readonly number[] | undefined {
  const top = content.getBoundingClientRect().top;
  const bottoms = [...content.querySelectorAll('[data-list-row]')]
    .map((row) => row.getBoundingClientRect())
    .filter(({ height }) => height > 0)
    .map(({ bottom }) => bottom - top);
  if (!bottoms.length) return undefined;
  // The last row ends the list with the content's own end, so its padding is never all that scrolls.
  const end = content.getBoundingClientRect().height;
  return [...new Set([...bottoms.slice(0, -1).filter((bottom) => bottom < end), end])].sort((a, b) => a - b);
}

/** A drawer section of a stack, in order. */
interface Member {
  section: HTMLElement;
  body: HTMLElement;
  key: string;
  open: boolean;
  /** The least its body takes while open: one row, the height of its header. */
  least: number;
}

/** A stack's sections and the height their open bodies share. */
function measure(stack: HTMLElement) {
  const members: Member[] = [];
  let fixed = 0;
  for (const section of stack.children) {
    if (!(section instanceof HTMLElement) || section.dataset.section !== 'drawer') continue;
    const body = section.querySelector<HTMLElement>(':scope > [data-section-body]');
    if (!body) continue;
    fixed += section.offsetHeight - body.offsetHeight;
    const header = section.querySelector<HTMLElement>(':scope > [data-section-header]')!;
    members.push({ section, body, key: section.dataset.sectionKey!, open: section.dataset.open !== undefined, least: header.offsetHeight });
  }
  return { members, available: stack.clientHeight - fixed };
}

/** Kept shares of a stack's body height, by section key. */
export type SectionShares = Readonly<Partial<Record<string, number>>>;

/**
 * Heights for a stack's open sections. With no share kept, `shareHeight` gives them; otherwise the sections with a
 * share split what the others leave in proportion to their shares, and the others split, as `shareHeight` does, what
 * their shares leave or else at least their equal part of the stack.
 */
function sectionHeights(open: readonly { fold: FoldBody; share?: number; least: number }[], available: number) {
  const kept = open.filter(({ share }) => share !== undefined);
  const unkept = open.filter(({ share }) => share === undefined);
  const total = kept.reduce((sum, { share }) => sum + share!, 0);
  const left = !kept.length ? available
    : !unkept.length ? 0
    : Math.min(available, Math.max(available * (1 - total), (available * unkept.length) / open.length));
  const shared = shareHeight(unkept.map(({ fold }) => fold), left);
  const heights = open.map(({ share, least }) => share === undefined ? 0 : Math.max(least, (share / total) * (available - left)));
  unkept.forEach((entry, at) => { heights[open.indexOf(entry)] = shared.heights[at]; });
  const last = unkept.at(-1);
  return { heights, rest: shared.rest, restOn: last ? open.indexOf(last) : -1 };
}

function layout(stack: HTMLElement, shares: SectionShares) {
  const { members, available } = measure(stack);
  const open = members.filter((member) => member.open);
  for (const { section, body, open } of members) {
    section.style.removeProperty('margin-bottom');
    if (!open) body.style.removeProperty('height');
  }
  const { heights, rest, restOn } = sectionHeights(open.map(({ body, key, least }) => {
    const content = body.firstElementChild as HTMLElement | null;
    return {
      fold: content ? { content: content.getBoundingClientRect().height, stops: stopsOf(content) } : { content: 0 },
      share: shares[key], least,
    };
  }), available);
  open.forEach(({ body }, index) => { body.style.height = `${heights[index]}px`; });
  if (rest > 0) open[restOn].section.style.marginBottom = `${rest}px`;
  members.forEach(({ section }, index) => {
    const sash = section.querySelector<HTMLElement>(':scope > [data-section-sash]');
    if (!sash) return;
    const pane = index > 0 ? paneOf(members, index) : undefined;
    sash.hidden = !pane;
    if (pane) for (const [name, value] of Object.entries(separatorValues(pane, 'y'))) sash.setAttribute(name, String(value));
  });
}

/** The open sections a sash on `members[index]` moves the boundary between: the nearest above it and at or below it. */
function pairOf(members: readonly Member[], index: number) {
  const above = members.slice(0, index).reverse().find(({ open }) => open);
  const below = members.slice(index).find(({ open }) => open);
  return above && below ? { above, below } : undefined;
}

const heightOf = (member: Member) => member.body.getBoundingClientRect().height;

/** The lower section's body height, as a separator resizes it. */
function paneOf(members: readonly Member[], index: number): PaneLayout | undefined {
  const pair = pairOf(members, index);
  if (!pair) return undefined;
  const size = heightOf(pair.below);
  const max = heightOf(pair.above) + size - pair.above.least;
  return { open: true, size, min: Math.min(pair.below.least, max), max };
}

interface StackSashes {
  install(sash: HTMLElement, section: HTMLElement): () => void;
}

const Stack = createContext<StackSashes | null>(null);

const roundShare = (share: number) => Math.round(share * 1e4) / 1e4;

/**
 * A column of drawer sections sharing its height. A folded section is its header; the open ones share the rest
 * (`sectionHeights`), so with nothing overflowing the headers folded under the last open section sit at the bottom,
 * and with every section folded the headers stack from the top. The top edge of each header but the first is a sash
 * that moves the boundary between the open sections around it, passing over folded ones; a moved boundary keeps every
 * open section's share of the height, and a double click forgets the shares of the two it divides.
 */
export function SectionStack({ children, className, shares: controlled, onSharesChange }: {
  children: ReactNode;
  className?: string;
  shares?: SectionShares;
  /** Shares to keep, and with `undefined` to forget. */
  onSharesChange?: (change: Readonly<Record<string, number | undefined>>) => void;
}) {
  const stack = useRef<HTMLDivElement>(null);
  const [uncontrolled, setUncontrolled] = useState<SectionShares>({});
  const shares = controlled ?? uncontrolled;
  const kept = useRef(shares);
  kept.current = shares;
  const change = useRef(onSharesChange);
  change.current = onSharesChange;
  const commit = (update: Readonly<Record<string, number | undefined>>) => {
    if (controlled === undefined) {
      setUncontrolled((current) => {
        const next: Partial<Record<string, number>> = { ...current };
        for (const [key, share] of Object.entries(update)) if (share === undefined) delete next[key]; else next[key] = share;
        return next;
      });
    }
    change.current?.(update);
  };
  const commitRef = useRef(commit);
  commitRef.current = commit;
  const sashes = useMemo<StackSashes>(() => ({
    install: (sash, section) => {
      const at = () => {
        const { members, available } = measure(section.parentElement!);
        const index = members.findIndex((member) => member.section === section);
        return { members, available, index, pair: pairOf(members, index) };
      };
      const place = (size: number) => {
        const { members, available, pair } = at();
        if (!pair) return undefined;
        const total = heightOf(pair.above) + heightOf(pair.below);
        pair.above.body.style.height = `${total - size}px`;
        pair.below.body.style.height = `${size}px`;
        return { members, available };
      };
      const uninstall = installSeparator(sash, {
        axis: 'y',
        direction: -1,
        layout: () => { const { members, index } = at(); return paneOf(members, index) ?? { open: false, size: 0, min: 0, max: 0 }; },
        onPreview: (size) => { if (size === null) layout(section.parentElement!, kept.current); else place(size); },
        onResize: (size) => {
          const placed = place(size);
          if (!placed || placed.available <= 0) return;
          const open = placed.members.filter((member) => member.open);
          const heights = open.map(heightOf);
          heights[heights.length - 1] += placed.available - heights.reduce((sum, height) => sum + height, 0);
          commitRef.current(Object.fromEntries(open.map(({ key }, index) => [key, roundShare(heights[index] / placed.available)])));
        },
      });
      const reset = () => {
        const { pair } = at();
        if (pair) commitRef.current({ [pair.above.key]: undefined, [pair.below.key]: undefined });
      };
      sash.addEventListener('dblclick', reset);
      return () => { uninstall(); sash.removeEventListener('dblclick', reset); };
    },
  }), []);
  useLayoutEffect(() => {
    const node = stack.current!;
    const update = () => layout(node, kept.current);
    const sizes = new ResizeObserver(update);
    const sections = new MutationObserver(update);
    const observe = () => {
      sizes.disconnect();
      sections.disconnect();
      sizes.observe(node);
      for (const section of node.children) {
        sections.observe(section, { childList: true, attributes: true, attributeFilter: ['data-open'] });
        for (const part of section.children) {
          if (!(part instanceof HTMLElement) || part.dataset.sectionSash !== undefined) continue;
          const measured = part.dataset.sectionBody !== undefined ? part.firstElementChild : part;
          if (measured) sizes.observe(measured);
        }
      }
    };
    const stackChildren = new MutationObserver(() => { observe(); update(); });
    stackChildren.observe(node, { childList: true });
    observe();
    update();
    return () => { sizes.disconnect(); sections.disconnect(); stackChildren.disconnect(); };
  }, []);
  useLayoutEffect(() => { layout(stack.current!, shares); }, [shares]);
  return <Stack.Provider value={sashes}>
    <div ref={stack} data-section-stack className={clsx('flex h-full min-h-0 flex-col overflow-hidden', className)}>{children}</div>
  </Stack.Provider>;
}

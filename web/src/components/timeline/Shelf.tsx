import { holdsMissing, plainText, Shown, type ShownText } from '@/components/ui/ShownText';
import clsx from 'clsx';
import { useRef, type CSSProperties, type PointerEvent, type ReactNode } from 'react';
import { appTip } from '@window-shell/browser/tooltip';
import { studioName } from '@/components/activity/studioVocabulary';
import { helpAttributes, type HelpId } from '@/help/studioHelp';
import { Button } from '@/components/ui/Button';
import { StatusMark } from '@/components/ui/StatusMark';
import { elementKey, isModelAddress, type ElementAddress } from '@/features/projectWindow/elementSelection';
import { useAxisWithin, usePublishedNamesEnd, type TimeAxisStore } from './timeAxis';
import { timeText, useTimeUnit } from './timeText';

/**
 * A named span of a row, in seconds: an epoch of one trial. `spread` is where its end may fall over trials, drawn as a
 * whisker; `dashedFrom` is where a remainder the trial may not reach begins, drawn dashed. `ended` is how an epoch that
 * ends on a condition ended in this trial: at its condition, its end edge drawn heavy, or at its limit, drawn dashed.
 */
export interface ShelfSegment {
  readonly key: string;
  readonly name: ShownText;
  readonly start: number;
  readonly end: number;
  readonly selects?: ElementAddress;
  readonly spread?: { readonly least: number; readonly greatest: number };
  readonly dashedFrom?: number;
  readonly ended?: 'condition' | 'limit';
}

/**
 * An unnamed span of a row, in seconds: where a signal is present, or where a term applies. Over a batch of trials,
 * `some` marks a span where only some of the trials have it, drawn light.
 */
export interface ShelfBar {
  readonly start: number;
  readonly end: number;
  readonly some?: boolean;
}

/**
 * A row of the shelf: its name at the left, then its segments or its bars on the shelf's time axis. `problem` is the
 * reason what the row stands for cannot be drawn as authored, marked at its name.
 */
export type ShelfRow = {
  readonly key: string;
  readonly name: ShownText;
  readonly help?: HelpId;
  readonly glyph?: ReactNode;
  readonly problem?: string;
} & (
  | { readonly kind: 'segments'; readonly segments: readonly ShelfSegment[] }
  | { readonly kind: 'bars'; readonly bars: readonly ShelfBar[]; readonly selects?: ElementAddress }
);

export interface ShelfProps {
  readonly rows: readonly ShelfRow[];
  /** The axis's length, in seconds: it runs from `start` (0 unless given) for this long, as the scrubber does. */
  readonly duration: number;
  readonly start?: number;
  /** The Model's Step, in seconds: a tick shows its time in the other unit on hover. */
  readonly stepSeconds?: number;
  readonly time: number;
  readonly onTimeChange: (time: number) => void;
  readonly selected: readonly ElementAddress[];
  readonly onSelect: (address: ElementAddress) => void;
  /** Controls drawn at the shelf's trailing end. */
  readonly trailing?: ReactNode;
  /** The scrubber whose track the time axis spans; without one the shelf lays out its own axis. */
  readonly axis?: TimeAxisStore;
  /** Why the shown trial cannot be drawn: the rows are dimmed, with this reason across the axis. */
  readonly unavailable?: ReactNode;
  /** The shelf's first line, above its rows: what the shown trial got. */
  readonly heading?: ReactNode;
}

const percent = (value: number, total: number) => `${(100 * value / total).toFixed(3)}%`;

/** A tick spacing of 1, 2 or 5 times a power of ten giving about `count` ticks over `span`. */
function tickStep(span: number, count = 6) {
  const raw = span / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((factor) => factor * power).find((step) => step >= raw) ?? raw;
}

function Ticks({ start, duration, stepSeconds }: { start: number; duration: number; stepSeconds?: number }) {
  const unit = useTimeUnit();
  const spacing = tickStep(duration);
  const first = Math.ceil(start / spacing - 1e-9);
  const ticks = Array.from({ length: Math.floor((start + duration) / spacing + 1e-9) - first + 1 }, (_, index) => (first + index) * spacing);
  const other = unit === 'second' ? 'steps' : 'second';
  return <div aria-hidden="true" className="relative h-4 text-xs tabular-nums text-shell-muted">
    {ticks.map((tick, index) => <span key={tick} data-shelf-tick={tick}
      {...appTip(stepSeconds === undefined ? undefined : timeText(tick, stepSeconds, other))}
      className="absolute top-0 flex -translate-x-1/2 flex-col items-center whitespace-nowrap leading-none"
      style={{ left: percent(tick - start, duration) }}>
      <span className="h-1 w-px bg-shell-divider" />
      <span>{timeText(tick, stepSeconds, unit, { grid: spacing, bare: index > 0 })}</span>
    </span>)}
  </div>;
}

const markAttribute = 'data-shelf-mark';

/** The element an address names, whichever of its fields is selected: a row is chosen while any cell of its element is. */
const elementOf = (address: ElementAddress) =>
  elementKey(isModelAddress(address) ? address : { ...address, element: { kind: 'named', id: address.element.id } });

function Segment({ segment, origin, duration, step, chosen }: {
  segment: ShelfSegment; origin: number; duration: number; step?: number; chosen: boolean;
}) {
  const unit = useTimeUnit();
  const { key, name, start, end, spread, dashedFrom, ended, selects } = segment;
  const width = end - start;
  const text = plainText(name);
  const missing = holdsMissing(name) || undefined;
  return <>
    <span role={selects ? 'button' : undefined} tabIndex={selects ? -1 : undefined}
      aria-label={ended ? `${text}, ${studioName(ended === 'condition' ? 'endCondition' : ended)}` : text} aria-invalid={missing}
      aria-pressed={selects ? chosen : undefined} {...{ [markAttribute]: key }} data-start={start} data-end={end} data-ended={ended}
      className={clsx('absolute inset-y-0 flex min-w-0 items-center overflow-hidden rounded-sm border px-1 text-xs',
        chosen ? 'border-shell-foreground' : 'border-shell-control', dashedFrom === undefined && 'bg-shell-field')}
      style={{ left: percent(start - origin, duration), width: percent(width, duration) }}>
      {dashedFrom !== undefined && <>
        <span aria-hidden="true" className="absolute inset-y-0 left-0 bg-shell-field" style={{ width: percent(dashedFrom - start, width) }} />
        <span aria-hidden="true" className="absolute inset-y-[-1px] right-[-1px] rounded-r-sm border border-dashed border-shell-muted"
          style={{ left: percent(dashedFrom - start, width) }} />
      </>}
      {ended && <span aria-hidden="true" className={clsx('absolute inset-y-0 right-0 border-r-2 border-shell-foreground',
        ended === 'limit' && 'border-dashed')} />}
      <span className="relative truncate"><Shown text={name} /></span>
    </span>
    {spread && spread.greatest > spread.least && <span role="img"
      aria-label={`${text} ${timeText(spread.least, step, unit, { bare: true })}–${timeText(spread.greatest, step, unit)}`}
      data-least={spread.least} data-greatest={spread.greatest}
      className="pointer-events-none absolute -bottom-1 h-1.5 border-x border-shell-foreground"
      style={{ left: percent(spread.least - origin, duration), width: percent(spread.greatest - spread.least, duration) }}>
      <span className="absolute inset-x-0 top-1/2 h-px bg-shell-foreground" />
    </span>}
  </>;
}

/**
 * Rows on one time axis under the clock, their ends at the scrubber's ends, for one trial: each a name, then named
 * segments or bars. The rows scroll inside the shelf's height; the axis stays below them. A row, or a segment, selects what it stands for; dragging along the axis moves the playhead,
 * which runs through every row. The shelf knows what its rows select, not what they are.
 */
/** Makes a row name its own tip while it is cut, which it is only when the window is too narrow for the whole name. */
function tipWhenCut({ currentTarget: name }: PointerEvent<HTMLElement>) {
  if (name.scrollWidth > name.clientWidth + 0.5) name.dataset.appTip = name.textContent ?? '';
  else delete name.dataset.appTip;
}

export function Shelf({ rows, start = 0, duration, stepSeconds, time, onTimeChange, selected, onSelect, trailing, axis, unavailable, heading }: ShelfProps) {
  const section = useRef<HTMLElement>(null);
  const span = useAxisWithin(axis, section);
  const names = useRef<HTMLDivElement>(null);
  usePublishedNamesEnd(axis, names);
  const chosen = new Set(selected.map(elementOf));
  const isChosen = (address?: ElementAddress) => !!address && chosen.has(elementOf(address));
  const selects = new Map(rows.flatMap((row) => row.kind === 'segments'
    ? row.segments.flatMap(({ key, selects }) => selects ? [[`${row.key}:${key}`, selects] as const] : [])
    : row.selects ? [[row.key, row.selects] as const] : []));
  const drag = useRef<{ mark?: string; x: number; moved: boolean }>(undefined);
  const timeAt = (event: PointerEvent<HTMLElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    return start + Math.min(duration, Math.max(0, (event.clientX - box.left) / box.width * duration));
  };
  const along = (row: ShelfRow) => ({
    onPointerDown: (event: PointerEvent<HTMLElement>) => {
      if (event.button !== 0) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      const mark = (event.target as Element).closest(`[${markAttribute}]`)?.getAttribute(markAttribute);
      drag.current = { mark: mark ? `${row.key}:${mark}` : row.kind === 'bars' ? row.key : undefined, x: event.clientX, moved: false };
    },
    onPointerMove: (event: PointerEvent<HTMLElement>) => {
      const current = drag.current;
      if (!current || !event.currentTarget.hasPointerCapture(event.pointerId)) return;
      if (!current.moved && Math.abs(event.clientX - current.x) < 3) return;
      current.moved = true;
      onTimeChange(timeAt(event));
    },
    onPointerUp: (event: PointerEvent<HTMLElement>) => {
      const current = drag.current;
      drag.current = undefined;
      if (!current) return;
      if (current.moved) return;
      const address = current.mark ? selects.get(current.mark) : undefined;
      if (address) onSelect(address);
      onTimeChange(timeAt(event));
    },
    onPointerCancel: () => { drag.current = undefined; },
  });
  const head = Math.min(duration, Math.max(0, time - start));
  const first = heading ? 2 : 1;
  const columns: CSSProperties = span
    ? { gridTemplateColumns: `${Math.max(0, span.left)}px ${span.width}px minmax(0,1fr)` }
    : { gridTemplateColumns: '7rem minmax(0,1fr) auto' };
  const nameCell = span ? 'pl-3 pr-2' : 'pl-3';
  const nameOf = (row: ShelfRow) => <>{row.glyph}<span className="truncate font-mono" {...helpAttributes(row.help)}
    onPointerOverCapture={tipWhenCut}><Shown text={row.name} /></span>
    {row.problem && <StatusMark status="cannot_run" label={row.problem} className="ml-auto" />}</>;
  return <section ref={section} aria-label={studioName('shelf')} aria-disabled={unavailable ? true : undefined}
    className={clsx('relative grid max-h-[40vh] min-w-0 items-start gap-y-1 py-2', heading ? 'grid-rows-[auto_minmax(0,1fr)_auto]' : 'grid-rows-[minmax(0,1fr)_auto]',
      !span && 'gap-x-2')}
    style={columns}>
    {heading && <div className="col-start-2 row-start-1 flex h-5 min-w-0 items-center text-xs">{heading}</div>}
    <div data-shelf-rows="" style={{ gridRow: first }} className={clsx('col-span-2 col-start-1 grid max-h-full min-h-0 grid-cols-subgrid content-start gap-y-1 overflow-y-auto',
      !span && 'gap-x-2')}>
    {rows.map((row, index) => {
      const rowChosen = row.kind === 'bars' && isChosen(row.selects);
      const name = nameOf(row);
      return <div key={row.key} role="group" aria-label={plainText(row.name)} aria-invalid={holdsMissing(row.name) || undefined}
        className={clsx('col-span-2 col-start-1 grid grid-cols-subgrid items-center', unavailable && 'opacity-40')}
        style={{ gridRow: index + 1 }}>
        {row.kind === 'bars' && row.selects && !unavailable
          ? <Button variant="bare" size="content" align="start" pressed={rowChosen} onClick={() => onSelect(row.selects!)}
            className={clsx(nameCell, 'flex h-5 min-w-0 items-center gap-1 text-left text-xs', rowChosen ? 'text-shell-foreground' : 'text-shell-muted')}>
            {name}
          </Button>
          : <span className={clsx(nameCell, 'flex h-5 min-w-0 items-center gap-1 text-xs text-shell-muted')}>{name}</span>}
        <div className="relative h-5 touch-none" {...unavailable ? {} : along(row)}>
          {row.kind === 'segments'
            ? row.segments.map((segment) => <Segment key={segment.key} segment={segment} origin={start} duration={duration} step={stepSeconds}
              chosen={isChosen(segment.selects)} />)
            : row.bars.map((bar) => <span key={bar.start} data-start={bar.start} data-end={bar.end} data-share={bar.some ? 'some' : 'all'}
              className={clsx('absolute inset-y-1 rounded-sm bg-shell-foreground',
                bar.some ? rowChosen ? 'opacity-30' : 'opacity-[0.15]' : rowChosen ? 'opacity-70' : 'opacity-40')}
              style={{ left: percent(bar.start - start, duration), width: percent(bar.end - bar.start, duration) }} />)}
          {!unavailable && <span aria-hidden="true" data-shelf-playhead="" className="pointer-events-none absolute -inset-y-0.5 w-px bg-shell-accent"
            style={{ left: percent(head, duration) }} />}
        </div>
      </div>;
    })}
    {unavailable && <div className="col-start-2 text-xs text-shell-muted" style={{ gridRow: rows.length + 1 }}>{unavailable}</div>}
    </div>
    {span && <div ref={names} aria-hidden="true" className="invisible absolute left-0 top-0 grid h-0 w-max overflow-hidden">
      {rows.map((row) => <span key={row.key} className={clsx(nameCell, 'flex max-w-80 items-center gap-1 text-xs')}>{nameOf(row)}</span>)}
    </div>}
    <div className="col-start-2" style={{ gridRow: first + 1 }}>
      <Ticks start={start} duration={duration} stepSeconds={stepSeconds} />
    </div>
    {trailing && <div className="col-start-3 flex justify-end pr-3" style={{ gridRow: first }}>{trailing}</div>}
  </section>;
}

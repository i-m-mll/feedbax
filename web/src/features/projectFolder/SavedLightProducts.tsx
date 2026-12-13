import { useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { ClickPoint, FullAxis, PlotElement } from 'plotly.js-dist-min';
import { useQuery } from '@tanstack/react-query';
import { requestJson, sentBody } from '@/api/request';
import { RegionSkeleton, StudioRegion, studioRegionIssue, type StudioRegionState } from '@/components/activity/StudioRegion';
import { useRootAttribute } from '@/appearance/useRootAttribute';
import { studioAccessibleName, studioName, studioRunStatus } from '@/components/activity/studioVocabulary';
import { StatusMark } from '@/components/ui/StatusMark';
import { parseContract, type FigureProduct, type StudioFigureMean, type StudioSavedLightHistory, type StudioSavedLightResult, type TrialMeanSelection } from '@/generated/studioContracts';
import { NotKept } from '@/components/activity/NotKept';
import type { StudioCommand } from '@/features/projectWindow/studioCommands';
import { notKept, useResultHold } from './resultKeeping';
import { useTimeUnit } from '@/components/timeline/timeText';
import { axisAttribute, FigureClockContext, figureInUnit, marksTrials, plottedTraces, timePanels, traceTrial, trialRestyle, type DrawnFrom, type TimePanel } from './figureClock';
import { Button } from '@/components/ui/Button';
import { Section } from '@/components/ui/Section';
import { StudioName } from '@/help/StudioName';

type Fields = Record<string, unknown>;

function themedLayout(layout: FigureProduct['layout']): Fields {
  const style = getComputedStyle(document.documentElement);
  const token = (name: string) => style.getPropertyValue(name).trim();
  const [text, muted, divider, chrome] = [token('--text-primary'), token('--text-muted'), token('--app-divider'), token('--surface-chrome')];
  const template = (layout.template ?? {}) as { layout?: Fields };
  const base = template.layout ?? {};
  const axis = (key: string) => ({
    ...(base[key] as Fields | undefined), color: muted, gridcolor: divider, linecolor: divider, zerolinecolor: divider,
  });
  const { width: _width, height: _height, title: _title, annotations, ...sized } = layout;
  // The annotations are panel titles; a single panel's repeats the name of the view it is shown in.
  const titles = Object.keys(layout.meta.panels).length > 1 ? annotations as Fields[] | undefined : undefined;
  return {
    ...sized,
    annotations: titles?.map((title) => ({ ...title, font: { ...(title.font as Fields | undefined), color: text } })),
    autosize: true,
    legend: { ...(sized.legend as Fields | undefined), orientation: 'h', x: 0, xanchor: 'left', y: -0.2, yanchor: 'top', maxheight: 0.2 },
    template: {
      ...template,
      layout: {
        ...base, paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
        font: { ...(base.font as Fields | undefined), color: text }, xaxis: axis('xaxis'), yaxis: axis('yaxis'),
        hoverlabel: { ...(base.hoverlabel as Fields | undefined), bgcolor: chrome, bordercolor: divider, font: { color: text } },
      },
    },
  };
}

/**
 * Where the playhead is drawn in each time panel, whose axes read `per` seconds to their unit, in the plot's pixels;
 * null where the time is outside the panel's range.
 */
function playheadPlaces(node: PlotElement, panels: readonly TimePanel[], per: number, time: number) {
  return panels.map(({ x, y }) => {
    const xa = node._fullLayout[axisAttribute(x)] as FullAxis | undefined;
    const ya = node._fullLayout[axisAttribute(y)] as FullAxis | undefined;
    if (!xa || !ya) return null;
    const left = xa.l2p(time / per);
    return left < 0 || left > xa._length ? null : { left: xa._offset + left, top: ya._offset, height: ya._length };
  });
}

/** The time panel at a point of the plot, and the time there, in seconds. */
function timeAt(node: PlotElement, panels: readonly TimePanel[], per: number, clientX: number, clientY: number) {
  const box = node.getBoundingClientRect();
  const [px, py] = [clientX - box.left, clientY - box.top];
  for (const { x, y } of panels) {
    const xa = node._fullLayout[axisAttribute(x)] as FullAxis | undefined;
    const ya = node._fullLayout[axisAttribute(y)] as FullAxis | undefined;
    if (xa && ya && px >= xa._offset && px <= xa._offset + xa._length && py >= ya._offset && py <= ya._offset + ya._length) {
      return xa.p2l(px - xa._offset) * per;
    }
  }
  return undefined;
}

/** Of the points a click reports, the trace drawn nearest the pointer, since a unified hover reports every trace at its x. */
function clickedTrace(node: PlotElement, figure: FigureProduct, points: readonly ClickPoint[], clientY: number) {
  const top = node.getBoundingClientRect().top;
  let best: { trace: number; distance: number } | undefined;
  for (const { curveNumber, y } of points) {
    const ya = node._fullLayout[axisAttribute(String(figure.data[curveNumber]?.yaxis ?? 'y'))] as FullAxis | undefined;
    if (!ya || typeof y !== 'number') continue;
    const distance = Math.abs(top + ya._offset + ya.l2p(y) - clientY);
    if (!best || distance < best.distance) best = { trace: curveNumber, distance };
  }
  return best?.trace;
}

/**
 * Where a figure's product is read: its saved product, or under Mean the Service's rendering of its job for the
 * clock's By and Align, which is not saved.
 */
type FigureSource =
  | { readonly kind: 'saved'; readonly url: string }
  | { readonly kind: 'mean'; readonly project: string; readonly revision: string; readonly jobId: string; readonly mean: TrialMeanSelection };

/** The figure `source` reads, and the requests whose outputs the window holds while it shows it. */
async function readFigure(source: FigureSource, signal: AbortSignal): Promise<StudioFigureMean> {
  if (source.kind === 'saved') return { figure: parseContract('FigureProduct', await requestJson(source.url, { signal })), holds: [] };
  const path = `/api/projects/${encodeURIComponent(source.project)}/figures/mean`;
  return parseContract('StudioFigureMean', await requestJson(path, {
    method: 'POST', signal,
    body: sentBody('StudioSavedFigureMeanRequest', { revision: source.revision, job_id: source.jobId, mean: source.mean }, path),
  }));
}

const figureSize = 'h-[min(70vh,36rem)] min-h-80';

/**
 * A figure's plot, which declares the jobs it was drawn from; under Mean, `Not kept` with `recompute` when an output it
 * reads was released.
 */
function SavedPlot({ source, drawnFrom, name, recompute }: {
  source: FigureSource; drawnFrom: DrawnFrom; name: string; recompute?: StudioCommand;
}) {
  const target = useRef<HTMLDivElement>(null);
  const lines = useRef<(HTMLDivElement | null)[]>([]);
  /** The drawn plot, and the seconds each unit of its time axes reads. */
  const [drawn, setDrawn] = useState<{ node: PlotElement; per: number }>();
  const [plot, setPlot] = useState<{ attempt: number; error?: unknown }>({ attempt: 0 });
  const theme = useRootAttribute('data-theme');
  const { clock, declare } = useContext(FigureClockContext);
  const latest = useRef(clock);
  latest.current = clock;
  const drawnFromLatest = useRef(drawnFrom);
  drawnFromLatest.current = drawnFrom;
  const read = useQuery({ queryKey: ['saved-plotly-figure', source], queryFn: ({ signal }) => readFigure(source, signal) });
  useResultHold(source.kind === 'mean' ? source.project : '', read.data?.holds ?? []);
  const figure = read.data?.figure;
  const declared = JSON.stringify(drawnFrom);
  useEffect(() => {
    declare?.(JSON.parse(declared) as DrawnFrom);
  }, [declare, declared]);
  const epoch = clock?.epoch ?? null;
  const unit = useTimeUnit();
  const step = clock?.step;
  /** The product as the window's unit reads it, and the seconds each unit of its time axes reads. */
  const shown = useMemo(() => {
    if (!figure) return undefined;
    const product = figureInUnit(figure, unit, step);
    return { product, per: product !== figure && step ? step : 1 };
  }, [figure, unit, step]);
  const panels = useMemo(() => figure ? timePanels(figure, epoch) : [], [figure, epoch]);
  useEffect(() => {
    const node = target.current;
    if (!node || !shown) return;
    let active = true;
    let purge: (() => void) | undefined;
    const { product, per } = shown;
    const { layout, frames } = product;
    const timed = timePanels(product, latest.current?.epoch ?? null).length > 0;
    void (async () => {
      try {
        const Plotly = await import('plotly.js-dist-min');
        if (!active) return;
        purge = () => Plotly.purge(node);
        const plotted = await Plotly.newPlot(node, {
          ...structuredClone({ data: plottedTraces(product), layout: { ...themedLayout(layout), ...timed && { dragmode: false } }, frames: frames ?? undefined }),
          config: { responsive: true },
        }) as PlotElement;
        plotted.on('plotly_click', ({ points, event }) => {
          const trace = clickedTrace(plotted, product, points, event.clientY);
          const trial = trace === undefined ? undefined : traceTrial(product, trace);
          if (trial !== undefined && marksTrials(drawnFromLatest.current, latest.current)) latest.current!.pickTrial(trial);
        });
        if (active) setDrawn({ node: plotted, per });
      } catch (error) {
        if (active) setPlot((current) => ({ ...current, error }));
      }
    })();
    return () => {
      active = false;
      setDrawn(undefined);
      purge?.();
    };
  }, [shown, theme, plot.attempt]);
  const restyle = figure && trialRestyle(figure, drawnFrom, clock);
  const restyled = JSON.stringify(restyle);
  useEffect(() => {
    if (!drawn || !restyle) return;
    void import('plotly.js-dist-min').then((Plotly) => Plotly.restyle(drawn.node, restyle.update, restyle.traces));
    // The restyle is keyed by its value, which a new clock object with the same pick leaves unchanged.
  }, [drawn, restyled]);
  const time = clock?.time ?? 0;
  const place = useCallback(() => {
    if (!drawn) return;
    const places = playheadPlaces(drawn.node, panels, drawn.per, latest.current?.time ?? 0);
    places.forEach((at, index) => {
      const line = lines.current[index];
      if (!line) return;
      line.hidden = !at;
      if (at) {
        line.style.transform = `translateX(${at.left}px)`;
        line.style.top = `${at.top}px`;
        line.style.height = `${at.height}px`;
      }
    });
  }, [drawn, panels]);
  useLayoutEffect(place, [place, time]);
  useEffect(() => {
    drawn?.node.on('plotly_afterplot', place);
  }, [drawn, place]);
  function press(event: React.PointerEvent) {
    if (!drawn || !clock || event.button !== 0) return;
    const at = timeAt(drawn.node, panels, drawn.per, event.clientX, event.clientY);
    if (at === undefined) return;
    latest.current?.setTime(at);
    const move = (moved: PointerEvent) => {
      const next = timeAt(drawn.node, panels, drawn.per, moved.clientX, moved.clientY);
      if (next !== undefined) latest.current?.setTime(next);
    };
    const release = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', release);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', release);
  }
  const error = read.error ?? plot.error;
  if (notKept(read.error)) {
    return <div className={`grid place-items-center ${figureSize}`}><NotKept recompute={recompute} /></div>;
  }
  const state: StudioRegionState = error
    ? { kind: 'failed', issue: studioRegionIssue('figures', error), retry: () => {
      setPlot(({ attempt }) => ({ attempt: attempt + 1 }));
      if (read.error) void read.refetch();
    } }
    : figure ? { kind: 'result', missing: [] } : { kind: 'loading' };
  return <StudioRegion state={state} skeleton={<RegionSkeleton className={figureSize} />}>
    <div className="relative" onPointerDown={clock && panels.length ? press : undefined}>
      <div ref={target} role="img" aria-label={studioAccessibleName('figure', name)} className={`${figureSize} w-full`} aria-busy={!drawn || undefined} />
      {!drawn && <RegionSkeleton className="absolute inset-0" />}
      {drawn && panels.map((_, index) => <div key={index} ref={(line) => { lines.current[index] = line; }} data-figure-playhead=""
        hidden className="pointer-events-none absolute left-0 w-px bg-[var(--text-primary)]" />)}
    </div>
  </StudioRegion>;
}

/**
 * A light step's current or previous result, of those that `holds` accepts: the current one, unless only the
 * previous one holds or it is chosen, when it is marked stale.
 */
export function LightResultChoice({ history, holds, className, children }: {
  history: StudioSavedLightHistory;
  holds(result: StudioSavedLightResult): boolean;
  className?: string;
  children(result: StudioSavedLightResult): ReactNode;
}) {
  const [previousSelected, setPreviousSelected] = useState(false);
  const current = history.result && holds(history.result) ? history.result : undefined;
  const previous = history.previous && holds(history.previous) ? history.previous : undefined;
  const showPrevious = Boolean(previous && (!current || previousSelected));
  const shown = showPrevious ? previous : current;
  if (!shown) return null;
  return <section aria-label={studioName(showPrevious ? 'previousResult' : 'currentResult')} className={className}>
    {(showPrevious || current && previous) && <div className="flex items-center gap-2">
      {showPrevious && <StatusMark status="stale" label={studioRunStatus('stale')} />}
      {current && previous && <>
        <Button pressed={!showPrevious} onClick={() => setPreviousSelected(false)}><StudioName id="currentResult" /></Button>
        <Button pressed={showPrevious} onClick={() => setPreviousSelected(true)}><StudioName id="previousResult" /></Button>
      </>}
    </div>}
    {children(shown)}
  </section>;
}

/**
 * A figure's current or previous result; under Mean (`mean`), the current result's job rendered as each condition's
 * mean at the project's `revision`.
 */
export function SavedFigureResult({ history, name, project, revision, mean, recompute }: {
  history: StudioSavedLightHistory; name: string; project: string; revision: string; mean?: TrialMeanSelection;
  /** Recompute Result on the current result, offered where its Mean finds an output it reads released. */
  recompute?: StudioCommand;
}) {
  const { declare } = useContext(FigureClockContext);
  // The jobs stay declared while the plot is read again for another Mean, which keeps the clock, and its open menus,
  // on the same trials; they are withdrawn when the result is no longer shown.
  useEffect(() => () => declare?.(undefined), [declare]);
  return <LightResultChoice history={history} holds={({ products }) => !!products.figure} className="space-y-2 p-2">
    {(shown) => {
      const source: FigureSource = mean
        ? { kind: 'mean', project, revision, jobId: shown.job_id, mean }
        : { kind: 'saved', url: shown.products.figure };
      return <SavedPlot key={JSON.stringify(source)} source={source} drawnFrom={shown.drawn_from ?? []} name={name}
        recompute={shown === history.result ? recompute : undefined} />;
    }}
  </LightResultChoice>;
}

export function SavedReportResult({ url }: { url: string }) {
  const [open, setOpen] = useState(false);
  return <Section level="group" name={studioName('result')} help={'result'} open={open} onOpenChange={setOpen}>
    {open && <iframe aria-label={studioName('report')} src={url} sandbox="allow-scripts allow-same-origin"
      className="h-[28rem] w-full rounded-shell-control border border-shell-divider" />}
  </Section>;
}

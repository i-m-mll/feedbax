import { appTip } from "@window-shell/browser/tooltip";
import { memo, useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { StudioCollectionProgress, StudioRunCompleted, StudioRunProgress, StudioRunStatus } from "@/components/activity/StudioRunStatus";
import { studioBytes, studioDateTime, studioDuration, studioName, studioRunPhase, studioRunReason, studioRunStatus, type StudioNameId } from "@/components/activity/studioVocabulary";
import { StatusMark, statusCounted, uncountedRun } from "@/components/ui/StatusMark";
import type { PlanEvaluationRecord, PlanRunView, PlanStepView, PlanSweepView } from "@/features/pipeline/planView";
import { useSelectedRuns } from "@/features/pipeline/selectedRuns";
import {
  selectionButton,
  selectRun,
  selectStep,
  type PipelineSelectionState,
  type RunSetsByStep,
} from "@/features/pipeline/selection";
import { Button } from "@/components/ui/Button";
import { Table, TableCell, TableHeaderCell, TableRow, TableRowHeader } from "@/components/ui/Table";
import { rulePickSurface } from "@/features/projectWindow/elementSelection";
import { CommandContextMenu, MenuRegion, type RunMenu } from "./CommandContextMenu";
import type { AxisMenu } from "./PipelineRunMarks";
import { useLatest } from "@/hooks/useLatest";
import { DocumentPicker } from "@/features/projectWindow/DocumentPicker";
import { StudioName } from '@/help/StudioName';

const gutter = "pl-1 pr-2 text-right";

/** The controls inside a run's row; a press anywhere else on the row chooses the run. */
const rowControls = "button, a, input, select, textarea, [role=button], [role=menuitem], [contenteditable=true]";

/** What an Evaluate's run table shows of each run's result, after its status. */
const recordColumns = ["trials", "replicates", "duration", "finished", "expected", "size"] as const;
const columnNames = { trials: "trials", replicates: "replicates", duration: "duration", finished: "finished", expected: "expectedSize", size: "recordSize", progress: "progress" } as const satisfies Record<typeof recordColumns[number] | "progress", StudioNameId>;
const count = new Intl.NumberFormat();

function recordCell({ trials, replicates, span, sizeBytes }: PlanEvaluationRecord, column: Exclude<typeof recordColumns[number], "expected">) {
  switch (column) {
    case "trials": return trials === undefined ? null : count.format(trials);
    case "replicates": return replicates === undefined ? null : count.format(replicates);
    case "duration": return span && studioDuration((span.endMs - span.startMs) / 1000);
    case "finished": return span && studioDateTime(span.endMs);
    case "size": return studioBytes(sizeBytes);
  }
}

export interface RunSelectionProps {
  step: PlanStepView;
  state: PipelineSelectionState;
  onSelectionChange: (state: PipelineSelectionState) => void;
}

/** The step's drawn axes whose values differ between the shown rows, the fields that tell those runs apart. */
export function runColumns(step: PlanStepView, rows: readonly PlanRunView[]) {
  return step.sweeps.filter((sweep) => new Set(rows.map(({ values }) => values[sweep.id])).size > 1);
}

/** Whether the shown columns leave two rows with the same cells, so the runs' own names must be drawn. */
function needsNames(rows: readonly PlanRunView[], sweeps: readonly PlanSweepView[], showVariant: boolean) {
  const seen = new Set<string>();
  for (const run of rows) {
    const cells = JSON.stringify([showVariant ? run.variant : null, ...sweeps.map(({ id }) => run.values[id] ?? null)]);
    if (seen.has(cells)) return true;
    seen.add(cells);
  }
  return false;
}

function useValueLabels(sweeps: readonly PlanSweepView[]) {
  return useMemo(() => new Map(sweeps.map((sweep) => [
    sweep.id, new Map(sweep.values.map((value) => [value.id, value.valueLabel])),
  ])), [sweeps]);
}

interface TableProps extends RunSelectionProps {
  rows: readonly PlanRunView[];
  related: RunSetsByStep;
  fillSlot?: boolean;
  runMenu?: RunMenu;
  axisMenu?: AxisMenu;
  /** While runs are picked for a rule: those picked, drawn as selected, and the toggle a press on a row takes. */
  picking?: { readonly runs: ReadonlySet<string>; toggle(runs: readonly string[]): void };
  /** Hears the runs whose rows are drawn, by ID, as they change; what it returns ends their showing. */
  onShown?: (runs: readonly string[]) => () => void;
}

/** A sweep's column head: the axis, the set it reads, and the axis's context menu. */
function AxisHead({ step, sweep, axisMenu }: { step: string; sweep: PlanSweepView; axisMenu?: AxisMenu }) {
  const [editing, setEditing] = useState<string>();
  const authored = axisMenu?.(step, sweep.id);
  const head = <TableHeaderCell scope="col">
    {authored?.open ? <Button variant="bare" size="content" className="underline-offset-2 hover:underline" onClick={authored.open}>{sweep.label}</Button>
      : authored?.picker ? <DocumentPicker model={authored.picker} editing={editing} setEditing={setEditing} /> : sweep.label}
    {authored?.refusal && <span className="inline-flex" aria-description={authored.refusal}
      {...appTip(studioRunReason({ reason: authored.refusal }))}>
      <StatusMark status="cannot_run" label={studioRunStatus('cannot_run')} />
    </span>}
  </TableHeaderCell>;
  return authored?.commands.length ? <CommandContextMenu commands={() => authored.commands} trigger={head} /> : head;
}

const cellFocus = "outline-none focus-visible:outline focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-shell-accent";

/** Chrome's focus scrolls only a cell that is out of view, so a wide cell partly in view is scrolled to here. */
function focusCell(row: HTMLTableRowElement, column: number) {
  const target = column === 0 ? row.cells[0]?.querySelector('button') : row.cells[column];
  target?.focus({ preventScroll: true });
  target?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
}

interface RunRowProps {
  run: PlanRunView;
  index: number;
  ordinal?: number;
  /** Whether the run is selected or, while runs are picked for a rule, picked. */
  lit: boolean;
  related?: boolean;
  pressed: boolean;
  focused: boolean;
  picking: boolean;
  named: boolean;
  showVariant: boolean;
  /** The run's value of each shown sweep, as its cell writes it. */
  values: readonly (string | undefined)[];
  evaluates: boolean;
  choose: (run: string, extend: boolean) => void;
  chooseStep: (step: string) => void;
  /** Hears the row's element as it is mounted, and none as it is unmounted. */
  mounted: (run: string, row: HTMLTableRowElement | null) => void;
  navigate: (event: KeyboardEvent<HTMLTableRowElement>, index: number) => void;
  runMenu?: RunMenu;
}

/** One run's row, drawn again only when what it shows changes. */
const RunRow = memo(function RunRow({
  run, index, ordinal, lit, related, pressed, focused, picking, named, showVariant, values, evaluates,
  choose, chooseStep, mounted, navigate, runMenu,
}: RunRowProps) {
  const { id } = run;
  const ref = useCallback((row: HTMLTableRowElement | null) => mounted(id, row), [mounted, id]);
  const reason = run.results.some(({ validity }) => validity.reasons?.length) ? undefined : run.reason;
  const shownReason = studioRunReason({ ...run, reason });
  const button = selectionButton((extend) => choose(id, extend));
  const selectRow = { onClick: button.onClick, onKeyDown: picking ? undefined : button.onKeyDown };
  return (
    <CommandContextMenu onOpen={() => { if (!lit) choose(id, false); }}
      commands={runMenu && ((anchor) => runMenu([run], anchor))} trigger={<TableRow
        data-result-run={id}
        ref={ref}
        data-index={index}
        data-run={id}
        selected={lit}
        related={related}
        aria-rowindex={index + 2}
        onKeyDown={(event) => { if (!event.defaultPrevented) navigate(event, index); }}
        onMouseDown={picking ? (event) => event.preventDefault() : undefined}
        onClick={(event) => {
          const control = (event.target as Element).closest(rowControls);
          if (!event.defaultPrevented && (!control || !event.currentTarget.contains(control))) selectRow.onClick(event);
        }}
        className={statusCounted(run.state) ? "studio-run-row" : `studio-run-row ${uncountedRun}`}
      >
        <TableRowHeader className={gutter}>
          <Button
            variant="bare" size="content"
            pressed={pressed}
            aria-current={focused || undefined}
            onClick={selectRow.onClick}
            onKeyDown={selectRow.onKeyDown}
            className="w-full justify-end rounded-row tabular-nums text-shell-muted underline-offset-2 aria-[current=true]:underline"
          >
            <span data-run-ordinal>{ordinal}</span>{' '}
            <span className="sr-only">{run.label}</span>
          </Button>
        </TableRowHeader>
        {named && <TableCell tabIndex={-1} className={cellFocus}>{run.label}</TableCell>}
        {showVariant && <TableCell tabIndex={-1} className={cellFocus}>{run.variant}</TableCell>}
        {values.map((value, column) => (
          <TableCell key={column} tabIndex={-1} className={`${cellFocus} tabular-nums`}>{value}</TableCell>
        ))}
        <TableCell tabIndex={-1} className={cellFocus} aria-description={shownReason}>
          <span className="flex min-w-0 items-center gap-1.5">
            <StudioRunStatus status={run.state} seen={run.seen} {...appTip(studioRunReason({ ...run, reason }))} />
            {run.state === "failed" && shownReason && <span data-run-reason className="min-w-0 truncate text-sm"
              {...appTip(studioRunReason({ ...run, reason }))}>{shownReason.split("\n")[0]}</span>}
            {run.blockedBy && <Button variant="bare" size="content" className="underline-offset-2 hover:underline"
              onClick={() => chooseStep(run.blockedBy!.stepId)}>{run.blockedBy.label}</Button>}
          </span>
        </TableCell>
        {evaluates ? recordColumns.map((column) => (
          <TableCell key={column} tabIndex={-1} className={`${cellFocus} tabular-nums`} data-run-record={column}>
            {column === "expected" ? run.keptBytes !== undefined && studioBytes(run.keptBytes)
              : column === "size" && run.status === "collecting"
                ? <StudioCollectionProgress progress={run.collectionProgress} />
                : column === "duration" && run.status === "running"
                  ? <StudioRunProgress progress={run.progress} runningSinceMs={run.runningSinceMs} />
                  : column === "duration" && run.status === "starting"
                    ? <span className="text-xs text-shell-muted">{studioRunPhase(run.phase)}</span>
                    : run.record && recordCell(run.record, column)}
          </TableCell>
        )) : <TableCell tabIndex={-1} className={cellFocus}>
          {run.status === "running" && <StudioRunProgress progress={run.progress} runningSinceMs={run.runningSinceMs} />}
          {run.status === "starting" && <span className="text-xs text-shell-muted">{studioRunPhase(run.phase)}</span>}
          {run.status === "stopped" && run.progress && <StudioRunProgress progress={run.progress} live={false} />}
          {run.status === "succeeded" && run.progress && <StudioRunCompleted progress={run.progress} />}
          {run.status === "collecting" && <StudioCollectionProgress progress={run.collectionProgress} />}
        </TableCell>}
      </TableRow>} />
  );
}, ({ values, ...left }, { values: others, ...right }) => values.length === others.length && values.every((value, at) => value === others[at]) &&
  (Object.keys({ ...left, ...right }) as (keyof typeof left)[]).every((name) => left[name] === right[name]));

export function StudioRunTable({ step, state, onSelectionChange, rows, related, fillSlot, runMenu, axisMenu, picking, onShown }: TableProps) {
  const scroll = useRef<HTMLDivElement>(null);
  const mountedRows = useRef(new Map<string, HTMLTableRowElement>());
  const pendingKeyboardFocus = useRef<{ id: string; column: number } | null>(null);
  const getScrollElement = useCallback(() => scroll.current, []);
  const itemKey = useCallback((index: number) => rows[index].id, [rows]);
  const virtual = useVirtualizer({
    count: rows.length,
    getScrollElement,
    estimateSize: () => 44,
    getItemKey: itemKey,
    overscan: 6,
    initialRect: { width: 0, height: 360 },
  });
  const showVariant = new Set(rows.map(({ variant }) => variant)).size > 1;
  const sweeps = useMemo(() => runColumns(step, rows), [step, rows]);
  const named = useMemo(() => needsNames(rows, sweeps, showVariant), [rows, sweeps, showVariant]);
  const labels = useValueLabels(sweeps);
  const ordinals = useMemo(() => new Map(step.runs.map(({ id }, index) => [id, index + 1])), [step.runs]);
  const selected = new Set(useSelectedRuns(step).map(({ id }) => id));
  const focus = state.focus?.stepId === step.id ? state.focus.runId : null;
  const focusedIndex = focus === null ? -1 : rows.findIndex(({ id }) => id === focus);
  useEffect(() => {
    if (focusedIndex >= 0) virtual.scrollToIndex(focusedIndex);
  }, [focusedIndex, virtual]);

  function navigate(event: KeyboardEvent<HTMLTableRowElement>, index: number) {
    const gridCell = (event.target as HTMLElement).closest('th,td') as HTMLTableCellElement | null;
    if (gridCell?.parentElement !== event.currentTarget) return;
    const { cellIndex } = gridCell;
    let destination: number;
    switch (event.key) {
      case "ArrowLeft":
      case "ArrowRight": {
        event.preventDefault();
        const column = cellIndex + (event.key === "ArrowLeft" ? -1 : 1);
        focusCell(event.currentTarget, column);
        return;
      }
      case "ArrowUp": destination = Math.max(0, index - 1); break;
      case "ArrowDown": destination = Math.min(rows.length - 1, index + 1); break;
      case "Home": destination = 0; break;
      case "End": destination = rows.length - 1; break;
      default: return;
    }
    event.preventDefault();
    const id = rows[destination].id;
    const row = mountedRows.current.get(id);
    pendingKeyboardFocus.current = row ? null : { id, column: cellIndex };
    virtual.scrollToIndex(destination);
    if (row) focusCell(row, cellIndex);
  }
  const chooseRun = useLatest((run: string, extend: boolean) => picking ? picking.toggle([run])
    : onSelectionChange(selectRun(state, { stepId: step.id, runId: run }, extend)))!;
  const chooseStep = useLatest((id: string) => onSelectionChange(selectStep(state, id)))!;
  const navigateFrom = useLatest(navigate)!;
  const menuOf = useLatest(runMenu);
  const rowMounted = useCallback((run: string, row: HTMLTableRowElement | null) => {
    virtual.measureElement(row);
    if (!row) {
      mountedRows.current.delete(run);
      return;
    }
    mountedRows.current.set(run, row);
    if (pendingKeyboardFocus.current?.id === run) {
      const { column } = pendingKeyboardFocus.current;
      pendingKeyboardFocus.current = null;
      focusCell(row, column);
    }
  }, [virtual]);
  const relatedIds = related.get(step.id);
  const items = virtual.getVirtualItems();
  const drawn = JSON.stringify(items.map(({ index }) => rows[index].id));
  useEffect(() => onShown?.(JSON.parse(drawn) as string[]), [drawn, onShown]);
  const evaluates = step.kind === "evaluate";
  const width = sweeps.length + (showVariant ? 1 : 0) + (named ? 1 : 0) + (evaluates ? recordColumns.length + 2 : 3);
  const first = items[0];
  const last = items[items.length - 1];
  const top = first?.start ?? 0;
  const bottom = last ? virtual.getTotalSize() - last.end : 0;

  return (
    <MenuRegion value={{}}>
      <Table aria-label={studioName("runs")} aria-rowcount={rows.length + 1} {...picking && { [rulePickSurface]: "" }}
        columns={[
          { least: "2.5rem", greatest: "2.5rem" },
          ...named ? [{ least: "6rem", greatest: "16rem" }] : [],
          ...showVariant ? [{ least: "6rem" }] : [],
          ...sweeps.map(() => ({ least: "6rem" })),
          { least: "8rem", greatest: "28rem" },
          ...evaluates ? recordColumns.map(() => ({ least: "5rem" })) : [{ least: "8rem" }],
        ]}
        held={named ? 2 : 1}
        box={{ ref: scroll, axis: "both", className: `${fillSlot ? "h-full" : "max-h-96"}` }}>
        <thead className="sticky top-0 z-10">
          <tr aria-rowindex={1}>
            <TableHeaderCell aria-hidden="true" className={gutter} />
            {named && <TableHeaderCell scope="col"><StudioName id="runColumn" /></TableHeaderCell>}
            {showVariant && <TableHeaderCell scope="col"><StudioName id="variant" /></TableHeaderCell>}
            {sweeps.map((sweep) => <AxisHead key={sweep.id} step={step.id} sweep={sweep} axisMenu={axisMenu} />)}
            <TableHeaderCell scope="col"><StudioName id="status" /></TableHeaderCell>
            {(evaluates ? recordColumns : ["progress"] as const).map((column) =>
              <TableHeaderCell key={column} scope="col"><StudioName id={columnNames[column]} /></TableHeaderCell>)}
          </tr>
        </thead>
        <tbody>
          {top > 0 && <tr aria-hidden="true"><td colSpan={width} style={{ height: top }} /></tr>}
          {items.map(({ index }) => {
            const run = rows[index];
            const lit = picking ? picking.runs.has(run.id) : selected.has(run.id);
            return <RunRow key={run.id} run={run} index={index} ordinal={ordinals.get(run.id)} lit={lit} related={relatedIds?.has(run.id)}
              pressed={state.selection?.kind === "rows" && lit} focused={focus === run.id} picking={!!picking}
              named={named} showVariant={showVariant} values={sweeps.map((sweep) => labels.get(sweep.id)?.get(run.values[sweep.id]))} evaluates={evaluates}
              choose={chooseRun} chooseStep={chooseStep} mounted={rowMounted} navigate={navigateFrom} runMenu={picking ? undefined : menuOf} />;
          })}
          {bottom > 0 && <tr aria-hidden="true"><td colSpan={width} style={{ height: bottom }} /></tr>}
        </tbody>
      </Table>
    </MenuRegion>
  );
}

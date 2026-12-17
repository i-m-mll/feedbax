import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { stepName } from "./mapGroups";
import { StepName } from "./StepName";
import { LoaderCircle } from "lucide-react";
import { appTip } from "@window-shell/browser/tooltip";
import type { RuleChoice } from "@/features/projectWindow/elementSelection";
import { NameLoading, RegionSkeleton, StudioRegion, StudioRegionBoundary, useRegionPending, type RegionPending, type StudioRegionState } from "@/components/activity/StudioRegion";
import { StudioRunStatus } from "@/components/activity/StudioRunStatus";
import {
  studioAccessibleName, studioChangeDetail, studioCountOf, studioMentionReason, studioName, studioPlaceName, studioProblemDetail, studioProblemName,
  studioReason, studioRunReason, studioRunStatus, studioValidityReason, studioVersionNotice, type StudioPlace, type StudioResultState, type StudioValidityRows,
} from "@/components/activity/studioVocabulary";
import { StatusMark } from "@/components/ui/StatusMark";
import { StepKindMark } from "./StepKindMark";
import { commandAttributes, type StudioCommand, type StudioCommandId } from "@/features/projectWindow/studioCommands";
import { sharedSeen, type PlanRunView, type PlanView } from "@/features/pipeline/planView";
import { MentionRow } from "@/features/projectWindow/StudioProblems";
import type { Refusal } from "@/generated/studioContracts";
import { useSelectedRuns } from "@/features/pipeline/selectedRuns";
import {
  selectionButton,
  indexPlanLineage,
  lineageRoots,
  selectRun,
  selectSweepGroup,
  type RunSetsByStep,
} from "@/features/pipeline/selection";
import { Button } from "@/components/ui/Button";
import { ScrollFade } from "@/components/ui/ScrollFade";
import { CommandBar, withGlyph, type BarControl, type BarEntry } from "@/components/ui/CommandBar";
import { Select } from "@/components/ui/Select";
import { Table, TableCell, TableHeaderCell, TableRowHeader } from "@/components/ui/Table";
import { StudioRunTable, type RunSelectionProps } from "./StudioRunTable";
import { focusRing } from "@/components/ui/styles";
import { CommandContextMenu, type RunMenu, type StepMenu } from "./CommandContextMenu";
import type { AxisMenu } from "./PipelineRunMarks";
import { StudioName } from '@/help/StudioName';

interface StudioRunsProps extends RunSelectionProps {
  plan: PlanView;
  region: StudioRegionState;
  /** The shown revision's plan is being read. */
  pending?: RegionPending;
  pivotActive?: boolean;
  runMenu?: RunMenu;
  axisMenu?: AxisMenu;
  /** The runs a rule field chooses, and while they are picked, the toggle a press on a row of their step takes. */
  choosing?: RuleChoice | null;
  /** The step's Side Runs, under its runs. */
  sideRuns?: ReactNode;
  /** Hears the runs whose rows the run table draws, by ID. */
  onShown?: (runs: readonly string[]) => () => void;
}

const noRuns: RunSetsByStep = new Map();

/** The steps the chosen runs were made from and are used by, one row each; pressed, a row selects its step. */
function StudioRunLineage({
  plan,
  upstream,
  downstream,
  onChoose,
  single,
  upstreamDetail,
}: {
  plan: PlanView;
  upstream: RunSetsByStep;
  downstream: RunSetsByStep;
  onChoose: (stepId: string) => void;
  single: boolean;
  upstreamDetail?: ReactNode;
}) {
  return <>
    {([["madeFrom", upstream], ["usedBy", downstream]] as const).map(([name, runs]) => plan.steps.map((step) => {
      const members = runs.get(step.id);
      if (!members?.size) return null;
      const summary = studioCountOf(members.size, step.runs.length);
      return <li key={`${name}:${step.id}`}>
        <InspectorRow aria-label={studioAccessibleName("select", `${studioName(name)} ${stepName(step)} ${summary}`)}
          onClick={() => onChoose(step.id)}>
          <span className="text-shell-muted"><StudioName id={name} /></span>{" · "}<StepName step={step} />{" · "}
          <span className="tabular-nums text-shell-muted">{summary}</span>
        </InspectorRow>
        {single && step.runs.length > 1 && <ul className="ps-4 text-shell-muted">
          {step.runs.filter(({ id }) => members.has(id)).map(({ id, label }) => <li key={id}>{label}</li>)}
        </ul>}
        {name === "madeFrom" && single && upstreamDetail}
      </li>;
    }))}
  </>;
}

/** One row under the inspector's hairline: an input or a step the runs relate to. */
export function InspectorRow({ children, ...props }: { children: ReactNode; onClick?: () => void; "aria-label"?: string }) {
  return props.onClick
    ? <Button variant="ghost" size="content" className="block w-full truncate rounded-control px-control-inline py-1 text-left" {...props}>
      {children}
    </Button>
    : <div className="truncate px-control-inline py-1">{children}</div>;
}

function groupPivotRows(rows: readonly PlanRunView[], rowAxis: string, columnAxis: string) {
  const groups = new Map<string, Map<string, PlanRunView[]>>();
  const unplaced: PlanRunView[] = [];
  for (const run of rows) {
    const y = run.values[rowAxis];
    const x = run.values[columnAxis];
    if (y === undefined || x === undefined) {
      unplaced.push(run);
      continue;
    }
    let columns = groups.get(y);
    if (!columns) groups.set(y, columns = new Map());
    let cell = columns.get(x);
    if (!cell) columns.set(x, cell = []);
    cell.push(run);
  }
  return { groups, unplaced };
}

function StudioRunPivot({ step, state, onSelectionChange, rows, related, runMenu, onShown }: RunSelectionProps & {
  rows: readonly PlanRunView[];
  related: RunSetsByStep;
  runMenu?: RunMenu;
  onShown?: (runs: readonly string[]) => () => void;
}) {
  const [rowId, setRowId] = useState(step.sweeps[0]?.id);
  const [columnId, setColumnId] = useState(step.sweeps[1]?.id);
  const y = step.sweeps.find(({ id }) => id === rowId) ?? step.sweeps[0];
  const x = step.sweeps.find(({ id }) => id === columnId && id !== y?.id) ?? step.sweeps.find(({ id }) => id !== y?.id);
  const pivot = useMemo(() => y && x ? groupPivotRows(rows, y.id, x.id) : null, [rows, y, x]);
  const selected = new Set(useSelectedRuns(step).map(({ id }) => id));
  if (!y || !x || !pivot) return null;
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-2">
        <label className="flex items-center gap-2">
          <StudioName id="rows" />
          <Select aria-label={studioName("rows")} value={y.id} onValueChange={setRowId}
            items={step.sweeps.map(({ id, label }) => ({ value: id, label }))} />
        </label>
        <label className="flex items-center gap-2">
          <StudioName id="columns" />
          <Select aria-label={studioName("columns")} value={x.id} onValueChange={setColumnId}
            items={step.sweeps.filter(({ id }) => id !== y.id).map(({ id, label }) => ({ value: id, label }))} />
        </label>
      </div>
        <Table aria-label={studioName("pivot")} held={1}
          columns={[{ least: "6rem", greatest: "16rem" }, ...x.values.map(() => ({ least: "6rem" }))]}
          box={{ axis: "both", className: "max-h-96 rounded-surface border border-shell-divider" }}>
          <thead><tr>
            <TableHeaderCell scope="col">{y.label}</TableHeaderCell>
            {x.values.map((value) => <TableHeaderCell key={value.id} scope="col">{value.label}</TableHeaderCell>)}
          </tr></thead>
          <tbody>
            {y.values.map((row) => (
              <tr key={row.id}>
                <TableRowHeader>{row.label}</TableRowHeader>
                {x.values.map((column) => {
                  const cell: readonly PlanRunView[] = pivot.groups.get(row.id)?.get(column.id) ?? [];
                  const count = new Map<StudioResultState | undefined, number>();
                  for (const run of cell) count.set(run.state, (count.get(run.state) ?? 0) + 1);
                  const labels = [...count].flatMap(([status, amount]) => !status ? [] : cell.length > 1
                    ? `${amount} ${studioRunStatus(status)}`
                    : studioRunStatus(status));
                  const failure = cell.length === 1 && cell[0].state === "failed" ? studioRunReason(cell[0]) : undefined;
                  return (
                    <TableCell key={column.id}>
                      {cell.length > 0 && (
                        <Button
                          variant="ghost"
                          aria-label={studioAccessibleName("select", [row.label, column.label, ...labels].join(" · "))}
                          aria-description={failure}
                          {...failure && appTip(studioRunReason(cell[0]))}
                          pressed={cell.every(({ id }) => selected.has(id))}
                          className="-ml-control-inline gap-2"
                          {...selectionButton((extend) => onSelectionChange(cell.length === 1
                            ? selectRun(state, { stepId: step.id, runId: cell[0].id }, extend)
                            : selectSweepGroup(step.id, [{ sweepId: y.id, valueIds: [row.id] }, { sweepId: x.id, valueIds: [column.id] }])))}
                        >
                          {[...count].map(([status, amount]) => (
                            <span className="flex items-center gap-1" key={status ?? ""}>
                              {cell.length > 1 && <span>{amount}</span>}
                              <StudioRunStatus status={status} seen={sharedSeen(cell)} />
                            </span>
                          ))}
                        </Button>
                      )}
                    </TableCell>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </Table>
      {pivot.unplaced.length > 0 && (
        <StudioRunTable step={step} state={state} onSelectionChange={onSelectionChange} rows={pivot.unplaced} related={related}
          runMenu={runMenu} onShown={onShown} />
      )}
    </div>
  );
}

/** A reason a run names, which its row reveals. */
export interface RunMention {
  /** The name of what the reason is about. */
  readonly name: string;
  readonly place: StudioPlace | null;
  readonly detail: string;
  readonly problem?: Refusal;
}

/**
 * The Runs view's inspector: the step or chosen runs on a title line, the runs' reasons, the step's fields resolved for
 * them, then under a hairline the rows of what attaches to the step (exceptions, inputs) and the steps the runs relate to.
 * It is drawn from the top down: nothing is drawn below a region that is still loading, so nothing drawn moves.
 */
export function StudioStepInspector({
  plan, step, state, selectionKey, planned = true, awaiting = false, detail, fields, attachments, revealed, upstreamDetail,
  onReveal, onChooseStep, stepMenu,
}: Pick<RunSelectionProps, "step" | "state"> & {
  plan: PlanView;
  /** Names what the user selected, which an edit leaves the same. */
  selectionKey?: string;
  /** Whether the plan holds the step. */
  planned?: boolean;
  /** Whether results are still to be read. */
  awaiting?: boolean;
  stepMenu?: StepMenu;
  /** What a single chosen run's result adds to its reasons. */
  detail?: ReactNode;
  fields?: ReactNode;
  attachments?: ReactNode;
  /** A reason revealed at this step, drawn among its reasons. */
  revealed?: RunMention;
  upstreamDetail?: ReactNode;
  onReveal?: (run: PlanRunView, mention: RunMention) => void;
  onChooseStep: (stepId: string) => void;
}) {
  const selected = useSelectedRuns(step);
  const lineage = useMemo(() => indexPlanLineage(plan.edges), [plan.edges]);
  const roots = useMemo(() => selected.map(({ id }) => ({ stepId: step.id, runId: id })), [selected, step.id]);
  const chosen = state.selection?.kind !== "steps" && selected.length > 0;
  /** With the step selected its inputs' fields name what it is made from; with runs selected, the rows say which. */
  const upstream = useMemo(() => chosen ? lineage.upstream(roots) : noRuns, [chosen, lineage, roots]);
  const downstream = useMemo(() => lineage.downstream(roots), [lineage, roots]);
  const single = selected.length === 1;
  const choosesRuns = state.selection !== null && state.selection.kind !== "steps";
  /** Whether the status of the runs shown is still to be read; their line keeps its place meanwhile. */
  const countsUnread = awaiting && (!planned || selected.length === 0 || selected.some((run) => run.state === undefined));
  /** Whether the results of a run the user chose, which give its reasons, are still to be read. */
  const unread = awaiting && choosesRuns && (!planned || selected.some((run) => run.state === undefined));
  const reasonsArea = useRef<HTMLDivElement>(null);
  /** The height of the reasons last drawn, and the selection they are of. */
  const drawnReasons = useRef<{ key: string; height: number }>(undefined);
  const reasonsKey = JSON.stringify([step.id, selectionKey]);
  useLayoutEffect(() => {
    if (!unread) drawnReasons.current = { key: reasonsKey, height: reasonsArea.current!.getBoundingClientRect().height };
  });
  const height = drawnReasons.current?.key === reasonsKey ? drawnReasons.current.height : undefined;
  const counts = new Map<StudioResultState | undefined, number>();
  const reasons = new Set<string>();
  const mentions = new Map<string, { run?: PlanRunView; mention: RunMention }>();
  const openingErrors = new Set(chosen ? selected.flatMap((run) => run.openingErrors ?? []) : []);
  const validity = new Map<string, { state: StudioResultState; rows: StudioValidityRows }>();
  if (revealed) mentions.set(studioMentionReason(revealed.name, revealed.detail), { mention: revealed });
  for (const run of selected) counts.set(run.state, (counts.get(run.state) ?? 0) + 1);
  for (const run of chosen ? selected : []) {
    const named: RunMention[] = [
      ...(run.problems ?? []).map((problem) => ({ name: studioProblemName(problem), place: problem.at?.part ?? null, detail: studioProblemDetail(problem), problem })),
      ...run.change ? [{ name: studioPlaceName(run.change.place), place: run.change.place, detail: studioChangeDetail(run.change) }] : [],
    ];
    for (const mention of named) mentions.set(studioMentionReason(mention.name, mention.detail), { run, mention });
    if (run.reason && !named.length && !run.results.some(({ validity }) => validity.reasons?.length)) reasons.add(run.reason);
    for (const { validity: { reasons: typed = [] }, notice } of run.results) {
      for (const reason of typed) {
        const rows = studioValidityReason(reason);
        validity.set(JSON.stringify(rows), { state: "stale", rows });
      }
      for (const rows of notice ? studioVersionNotice(notice) : []) {
        validity.set(JSON.stringify(rows), { state: "version", rows });
      }
    }
  }
  const title = chosen && single && step.runs.length > 1 ? `${stepName(step)} · ${selected[0].label}` : stepName(step);
  const related = upstream.size > 0 || downstream.size > 0;
  return <div className="studio-step-inspector grid min-w-0 grid-cols-[minmax(0,1fr)] content-start gap-2 text-sm [overflow-wrap:anywhere]">
    <CommandContextMenu commands={stepMenu && (() => stepMenu(step))} trigger={
      <span className={`flex min-w-0 items-center gap-1.5 justify-self-start rounded-sm ${focusRing}`} tabIndex={stepMenu ? 0 : undefined}>
        <StepKindMark kind={step.kind} /><h3 className="min-w-0 break-words font-semibold">{title}</h3>
      </span>} />
    {countsUnread ? <div data-status-unread="" className="flex min-h-row items-center"><NameLoading /></div>
      : <ul className="flex min-h-row min-w-0 flex-wrap items-center gap-x-3">
        {[...counts].map(([status, count]) => <li key={status ?? ""} className="inline-flex items-center gap-1">
          {!single && <span className="tabular-nums">{count}</span>}
          <StudioRunStatus status={status} />
        </li>)}
      </ul>}
    <div ref={reasonsArea} aria-busy={unread || undefined}
      className="grid min-w-0 grid-cols-[minmax(0,1fr)] content-start gap-2 empty:hidden">
      {unread ? height === undefined ? <StudioRegion state={{ kind: "loading" }} />
        : height > 0 && <div style={{ height }}><RegionSkeleton className="h-full" /></div> : <>
        {validity.size > 0 && <ul aria-label={studioName("reason")} className="divide-y divide-shell-divider border-y border-shell-divider">
          {[...validity].map(([key, { state, rows: { title, changes } }]) => <li key={key} className="py-1 text-xs">
            <div className="flex min-h-row items-center gap-1.5">
              <StatusMark status={state} label={studioRunStatus(state)} />
              <span className="font-medium">{title}</span>
            </div>
            {changes.length > 0 && <ul className="ps-[calc(1em+0.375rem)] text-shell-muted">
              {changes.map((change) => <li key={change} className="break-words">{change}</li>)}
            </ul>}
          </li>)}
        </ul>}
        {chosen && single && detail ? detail : reasons.size > 0 && <ul className="space-y-1 text-xs text-shell-muted">
          {[...reasons].map((reason) => <li key={reason}>{studioReason("observed", reason)}</li>)}
        </ul>}
        {mentions.size > 0 && <ul className="text-xs"
          aria-label={studioName([...mentions.values()].some(({ mention }) => mention.problem) ? "problems" : "changes")}>
          {[...mentions].map(([key, { run, mention }]) => <li key={key} className="break-words">
            <MentionRow name={mention.name} detail={mention.detail} placeShown={!namedByStep(mention)}
              onReveal={run && onReveal && (() => onReveal(run, mention))} />
          </li>)}
        </ul>}
        {openingErrors.size > 0 && <ul className="space-y-1 font-mono text-xs text-shell-muted">
          {[...openingErrors].map((line) => <li key={line}>{line}</li>)}
        </ul>}
      </>}
    </div>
    {fields}
    {(attachments || related) && <div className="grid gap-px border-t border-shell-divider pt-1">
      {attachments}
      {related && <ul>
        <StudioRunLineage plan={plan} upstream={upstream} downstream={downstream} single={single}
          upstreamDetail={upstreamDetail} onChoose={onChooseStep} />
      </ul>}
    </div>}
  </div>;
}

/** Whether a place is the step itself, which the inspector's title line already names. */
function namedByStep({ place, problem }: RunMention) {
  return !problem?.at?.document_pointer && (place === null || place.part === "step" && !place.field);
}

const lowRunCommands = new Set<StudioCommandId>(["openRun", "pivot", "runAgain", "runUntil", "resumeUntil", "runWithChanges"]);

/** The Runs header: Run and Stop are pinned, the Machine picker is normal, Open Run, Pivot, Run Again, Run with Changes and the Until commands are low. */
export function StudioRunControls({ commands = [], machine, combination, pivotCommand, pivotActive, sending = false }: {
  commands?: readonly StudioCommand[];
  machine?: BarControl;
  /** The Cross or Zip of the step's axes. */
  combination?: BarControl;
  pivotCommand?: StudioCommand;
  pivotActive?: boolean;
  /** Whether a Run is being submitted, until the plan that shows it is read. */
  sending?: boolean;
}) {
  const found = commands.find(({ id }) => id === "run");
  const run = found && sending ? { ...found, glyph: LoaderCircle } : found;
  const stop = commands.find(({ id }) => id === "stop");
  const rest = [...commands.filter((command) => command !== found && command !== stop), ...pivotCommand ? [pivotCommand] : []];
  const leading: BarEntry<StudioCommand>[] = [
    ...machine ? [{ control: machine, priority: "normal" as const }] : [],
    ...combination ? [{ control: combination, priority: "normal" as const }] : [],
  ];
  const entries: BarEntry<StudioCommand>[] = [
    ...rest.map((command) => ({ command: withGlyph(command), priority: lowRunCommands.has(command.id) ? "low" as const : "normal" as const })),
  ];
  return <CommandBar moreLabel={studioName("more")} leading={leading} entries={entries}
    pinned={run ? { action: withGlyph(run), counterpart: stop && withGlyph(stop) } : undefined}
    itemProps={(command) => ({
      ...commandAttributes(command),
      ...(command === pivotCommand ? { pressed: pivotActive } : {}),
      ...(command.id === "run" ? {
        focusableWhenDisabled: true,
        tabIndex: command.enabled ? undefined : -1,
        "aria-busy": sending || undefined,
        "data-run-sending": sending ? "" : undefined,
      } : {}),
    })} />;
}

function RunsContent({ plan, step, state, onSelectionChange, pivotActive, runMenu, axisMenu, choosing, sideRuns, onShown }: StudioRunsProps) {
  const lineage = useMemo(() => indexPlanLineage(plan.edges), [plan.edges]);
  const related = useMemo(() => lineage.related(lineageRoots(state)), [lineage, state]);
  const selection = { step, state, onSelectionChange };
  return <div className="flex h-full min-h-0 flex-col">
    <ScrollFade axis="both" className="min-h-0 flex-1">
      {pivotActive
        ? <StudioRunPivot {...selection} rows={step.runs} related={related} runMenu={runMenu} onShown={onShown} />
        : <StudioRunTable {...selection} rows={step.runs} related={related} runMenu={runMenu} axisMenu={axisMenu} fillSlot onShown={onShown}
          picking={choosing?.step === step.id && choosing.toggle ? { runs: choosing.runs, toggle: choosing.toggle } : undefined} />}
    </ScrollFade>
    {sideRuns && <ScrollFade axis="y" className="max-h-[40%] shrink-0">{sideRuns}</ScrollFade>}
  </div>;
}

export function StudioRuns(props: StudioRunsProps) {
  const region = useRegionPending(props.pending);
  return (
    <section aria-label={studioName("runs")} {...region} className="h-full min-h-0">
      <StudioRegionBoundary name="runs">
        <StudioRegion
          state={props.region}
          skeleton={<RegionSkeleton className="h-28" />}
          empty={<div className="h-12 rounded-surface border border-dashed border-shell-divider" />}
        >
          <RunsContent key={props.step.id} {...props} />
        </StudioRegion>
      </StudioRegionBoundary>
    </section>
  );
}

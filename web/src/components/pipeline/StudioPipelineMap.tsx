import clsx from 'clsx';
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, ChevronRight, ChevronsDownUp, ChevronsUpDown, Eye, EyeOff, Layers, ListPlus, Plus } from 'lucide-react';
import { replaceEqualDeep } from '@tanstack/react-query';
import { ReactFlowProvider, ViewportPortal, useReactFlow, useStore } from '@xyflow/react';
import {
  createContext,
  memo,
  useCallback,
  useContext,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type KeyboardEvent,
  type MouseEvent,
  type PointerEvent,
  type ReactNode,
  type Ref,
} from 'react';
import { appTip } from '@window-shell/browser/tooltip';
import { useRegionPending, type RegionPending } from '@/components/activity/StudioRegion';
import { Card, CardHead, cardTint, type CardStatus } from '@/components/ui/Card';
import { ScrollFade } from '@/components/ui/ScrollFade';
import { primaryText } from '@/components/ui/styles';
import { StepKindMark } from './StepKindMark';
import { SeenStatusMark, StatusMark, worstStatus, UnreadStatus } from '@/components/ui/StatusMark';
import {
  studioAccessibleName,
  studioCountOf,
  studioLastSeen,
  studioName,
  studioRunReason,
  studioRunStatus,
  studioStep,
  type StudioResultState,
} from '@/components/activity/studioVocabulary';
import { useCommandSource } from '@/features/projectWindow/heldGestures';
import { commandAttributes, keptCommand, unboundStudioCommand, type StudioCommand } from '@/features/projectWindow/studioCommands';
import { rulePickSurface, type ReferencePick, type RuleChoice } from '@/features/projectWindow/elementSelection';
import { StudioCanvas, type CanvasViewport } from '@/components/canvas/StudioCanvas';
import { Button, IconButton } from '@/components/ui/Button';
import { InlineEdit } from '@/components/ui/InlineEdit';
import { ListRow } from '@/components/ui/ListRow';
import { Tree, type TreeHandle, type TreeNode } from '@/components/ui/Tree';
import { Menu, MenuContent, MenuTrigger } from '@/components/ui/Menu';
import { useElementSize } from '@/hooks/useElementSize';
import { useLatest } from '@/hooks/useLatest';
import { sharedSeen, type PlanStepView, type PlanView, type RunAddress } from '@/features/pipeline/planView';
import {
  extendsSelection,
  emptyPipelineSelection,
  selectionButton,
  indexPlanLineage,
  lineageRoots,
  selectedRuns,
  selectStep,
  type MapWire,
  type PipelineSelection,
  type PipelineSelectionState,
  type RunSetsByStep,
} from '@/features/pipeline/selection';
import { PipelineRunMarks, type ApplyMapSelection, type AxisMenu, type PickRuns } from './PipelineRunMarks';
import { CommandContextMenu, CommandMenuItems, MenuRegion, type RunMenu, type StepMenu } from './CommandContextMenu';
import {
  compactMapCardWidth,
  focusedMapEdgePairs,
  fullMapFits,
  layoutPipelineMap,
  mapAnchor,
  mapCardWidth,
  mapEdgePair,
  mapStepLineage,
  orderedMapSweeps,
  type MapLayout,
  type MapPoint,
  type PipelineCardPresentation,
} from './pipelineMapLayout';
import {
  mapLegibleZoom,
  readerAnchor,
  unmeasuredFrame,
  type MapCardFrame,
  type MapPlacement,
  type MapPlacementInput,
  type MapWireStyle,
} from './pipelineMapPlacement';
import { roundedPath, type Box, type Point } from '@/components/canvas/cardGeometry';
import { useWireRouter, type Wire, type WireRouter } from '@/components/canvas/wireRouter';
import { useAppearance } from '@/appearance/appearance';
import { placePipelineMap } from '../canvas/layoutWorker';
import { everyGroup, isMapGroupId, mapGroupId, mapScene, samePath, stepName, type GroupPath, type MapFold, type MapGroup, type MapSceneEdge } from './mapGroups';
import { CollapsedGroupCard, FoldCard, foldNames, groupStep, MapGroupFrame } from './MapGroupCards';
import { mapInputRowId, mapInputRows } from './mapInputRows';
import { distinguishingLabels } from '@/features/pipeline/stepOrder';
import { StudioName } from '@/help/StudioName';
import { isolatePlan, isolationFolds, type MapIsolation } from './mapIsolation';
import { useStepMounted } from '@/project/projectState';

type StepRunSelection = Exclude<PipelineSelection, { kind: 'steps' }>;

export interface PipelineMapStepSource {
  stepId: string;
  selection: StepRunSelection | null;
}

export interface MapDocumentScope {
  readonly users: ReadonlySet<string>;
  readonly lit: ReadonlySet<string>;
}

type ChooseStep = (id: string, extend: boolean) => void;

/** How a step is drawn against the document view's scope, or, outside one, whether an edit of the selection reaches it. */
function documentLevel(scope: MapDocumentScope | undefined, step: string, reached = false) {
  return !scope ? reached ? 'lit' : undefined : scope.lit.has(step) ? 'lit' : scope.users.has(step) ? 'plain' : 'faint';
}

const documentLevelStyle = 'data-[document-scope=faint]:border-dashed';
const documentLitStyle = 'data-[document-scope=lit]:ring-1 data-[document-scope=lit]:ring-shell-muted';

function chooseMapStep(apply: ApplyMapSelection, toggle?: ChooseStep): ChooseStep {
  return (id, extend) => {
    if (toggle) toggle(id, extend);
    else apply((state) => selectStep(state, id, extend));
  };
}

export interface StudioPipelineMapProps {
  plan: PlanView;
  /** The variant the plan is of: each card reads its step of it. */
  variant: string;
  /** The runs a rule field being written chooses, boxed on their step's card; while they are picked, a press there toggles them. */
  choosing?: RuleChoice | null;
  state: PipelineSelectionState;
  onSelectionChange: (state: PipelineSelectionState) => void;
  documentScope?: MapDocumentScope;
  /** Outside a document view, the steps an edit of the selected step reaches besides it: those based on it. */
  reached?: ReadonlySet<string>;
  onChooseStep?: ChooseStep;
  mode?: 'map' | 'line';
  drawerOpen?: boolean;
  presentation?: Readonly<Record<string, PipelineCardPresentation>>;
  onPresentationChange?: (stepId: string, presentation: PipelineCardPresentation) => void | Promise<unknown>;
  newStepCommand?: (source?: PipelineMapStepSource, subject?: string) => StudioCommand | undefined;
  /** The commands in a card's head that each open a menu there: Add Sweep and Use Set. */
  cardMenuCommands?: (stepId: string, subject?: string) => readonly CardMenuCommand[];
  /** The open menu of one of a card's menu commands, anchored at its control in the card's head. */
  cardMenu?: CardMenu;
  problemSteps?: ReadonlySet<string>;
  onProblems?: (stepId: string, opener: HTMLButtonElement) => void;
  activeStepId?: string | null;
  viewportRef?: Ref<CanvasViewport>;
  runMenu?: RunMenu;
  axisMenu?: AxisMenu;
  /** Why an axis of a step cannot be used, which its label on the card marks. */
  axisRefusal?: (stepId: string, axis: string) => string | undefined;
  stepMenu?: StepMenu;
  /** An armed reference pick: a card it accepts fills the reference when its head is chosen. */
  pick?: ReferencePick | null;
  /** Wires dragged from a card's output to a card that takes it as one more selection of an input. */
  connect?: MapConnect;
  /** The commands on a wire: its context menu's. */
  wireMenu?: (wire: MapWire) => readonly StudioCommand[];
  rename?: MapStepRename;
  /** Go into a step: its views, with the keyboard in the slot that shows its Runs. */
  onEnterStep?: (stepId: string) => void;
  /** The shown revision's plan is being read. */
  pending?: RegionPending;
  /** The steps' groups; absent where they cannot be changed. */
  groups?: MapGroupControls;
  /** The map drawn with only one step's reach, the command that shows every step again, and each fold's that draws its steps. */
  isolation?: {
    readonly view: MapIsolation;
    readonly leave: StudioCommand;
    unfold(fold: MapFold): StudioCommand;
  } | null;
}

export interface MapConnect {
  accepts(source: string, target: string): boolean;
  connect(source: string, target: string): void;
}

export type MapRenameSurface = 'card' | 'line';

/** A step renamed in place: `editing` names the step whose name is being edited, and the surface it is edited on. */
export interface MapStepRename {
  readonly editing: { readonly stepId: string; readonly surface: MapRenameSurface } | null;
  setEditing(editing: MapStepRename['editing']): void;
  /** Returns false to refuse the name and stay in editing. */
  commit(stepId: string, name: string): boolean;
  /**
   * A step name to take keyboard focus once it is drawn: after a rename ends, when focus was not moved
   * elsewhere, or after history moves a rename (`force`).
   */
  readonly focus: { readonly stepId: string; readonly surface: MapRenameSurface; readonly force?: boolean } | null;
  focused(): void;
}

const renameFocusTarget: Record<MapRenameSurface, (stepId: string) => string> = {
  card: (stepId) => `[data-map-step="${stepId}"] button[data-canvas-focus]`,
  line: (stepId) => `[data-map-line-step="${stepId}"]`,
};

/** Focus the step name `rename.focus` asks for when this region draws it. */
function useRenameFocus(rename: MapStepRename | undefined, root: { readonly current: HTMLElement | null }) {
  useLayoutEffect(() => {
    const target = rename?.focus;
    const element = target && root.current?.querySelector<HTMLElement>(renameFocusTarget[target.surface](target.stepId));
    if (!element) return;
    const active = document.activeElement;
    if (target.force || !active || active === document.body) element.focus();
    rename.focused();
  });
}

function renamingStep(rename: MapStepRename | undefined, stepId: string, surface: MapRenameSurface) {
  return rename?.editing?.stepId === stepId && rename.editing.surface === surface ? rename : undefined;
}

/** Return goes into the step and F2 renames it; a double-click on its name renames it, elsewhere goes in. */
function stepGestures(
  rename: MapStepRename | undefined, enter: ((stepId: string) => void) | undefined,
  stepId: string, surface: MapRenameSurface, onKeyDown: ReturnType<typeof selectionButton>['onKeyDown'],
) {
  return {
    onKeyDown: (event: KeyboardEvent) => {
      if (event.key === 'F2' && rename) {
        event.preventDefault();
        rename.setEditing({ stepId, surface });
      } else if (event.key === 'Enter' && enter && !extendsSelection(event)) {
        event.preventDefault();
        enter(stepId);
      } else onKeyDown(event);
    },
    onDoubleClick: (event: MouseEvent) => {
      if (rename && event.target instanceof Element && event.target.closest('[data-step-name]')) rename.setEditing({ stepId, surface });
      else enter?.(stepId);
    },
  };
}

export type CardMenuId = 'newSweep' | 'useSet' | 'useSetInTrials';
export type CardMenuCommand = StudioCommand & { readonly id: CardMenuId };

export interface CardMenu {
  readonly stepId: string;
  readonly id: CardMenuId;
  readonly items: ReactNode;
  close(): void;
}

const emptyPresentation: PipelineCardPresentation = {};

/**
 * What the map's layout reads of its plan and its groups: their steps, wires and groups' state. A plan that differs in
 * no more than its statuses and runs has the same key, and is laid out as it was.
 */
function mapGraphKey(plan: PlanView, groups: readonly MapGroup[]) {
  const group = ({ path, collapsed, hidden, steps, groups }: MapGroup): unknown =>
    [path, collapsed, hidden, steps.map(({ id }) => id), groups.map(group)];
  return JSON.stringify([
    plan.steps.map(({ id, label, kind, group, adding, inputs }) => [id, label, kind, group, adding,
      inputs.map((input) => [input.id, input.sourceStepId, input.definition, mapInputRowId(input)])]),
    plan.edges.map(({ from, to }) => [from.stepId, to.stepId]),
    groups.map(group),
  ]);
}
const noGroups: readonly MapGroup[] = [];
const noFolds: readonly MapFold[] = [];

function stepRunSelection(selection: PipelineSelection | null, stepId: string) {
  return selection?.kind !== 'steps' && selection?.stepId === stepId ? selection : null;
}

function stepSelection(selection: PipelineSelection | null, stepId: string) {
  if (!selection) return null;
  if (selection.kind === 'steps') return selection.stepIds.includes(stepId) ? selection : null;
  return selection.stepId === stepId ? selection : null;
}

const statusClass = 'inline-flex items-center gap-1 whitespace-nowrap tabular-nums';

/**
 * A step's Can't run mark, the same on the full and the compact card: it opens the step's Problems when it has any, and
 * carries a refusal's text only when no Problems list states it.
 */
function CannotRunMark({ count, reason, onProblems }: {
  count: number;
  reason?: string;
  onProblems?: (opener: HTMLButtonElement) => void;
}) {
  const mark = <>{count > 0 && <>{count}{' '}</>}<StatusMark status="cannot_run" label={studioRunStatus('cannot_run')} /></>;
  const described = reason ? { 'aria-description': reason, ...appTip(studioRunReason({ reason })) } : {};
  return onProblems
    ? <Button variant="bare" size="content" className={statusClass} aria-haspopup="dialog" {...described}
      onClick={(event) => onProblems(event.currentTarget)}>{mark}</Button>
    : <span className={statusClass} {...described}>{mark}</span>;
}

function StatusCounts({ id, step: { statusCounts: counts, refusal, runs }, onProblems }: {
  id?: string;
  step: Pick<PlanStepView, 'statusCounts' | 'refusal' | 'runs'>;
  onProblems?: (opener: HTMLButtonElement) => void;
}) {
  const className = statusClass;
  const seen = counts ? undefined : sharedSeen(runs);
  const statuses = Object.entries(counts ?? {}) as [StudioResultState, number][];
  if ((onProblems || refusal) && counts?.cannot_run === undefined) statuses.push(['cannot_run', 0]);
  return (
    <span id={id} className="flex min-h-[max(1lh,1rem)] flex-wrap gap-x-2 gap-y-1 text-xs text-shell-muted">
      {seen ? <span className={className}>
        {/* The unshown count keeps the mark where the checked one will be. */}
        <span className="invisible">{runs.length}{' '}</span><SeenStatusMark status={seen.status} label={studioLastSeen(seen)} />
      </span> : !counts && <UnreadStatus className="h-[1lh] min-h-4 w-7" />}
      {statuses.map(([status, count]) => {
        if (status === 'cannot_run') {
          return count > 0 || onProblems || refusal
            ? <CannotRunMark key={status} count={count} reason={refusal?.reason} onProblems={onProblems} /> : null;
        }
        if (count <= 0) return null;
        return <span key={status} className={className}>
          {count}{' '}<StatusMark status={status} label={studioRunStatus(status)} />
        </span>;
      })}
    </span>
  );
}

function stepLabel(step: PlanStepView, count?: string | number) {
  return [step.label, studioStep(step.kind).name, count].filter((part) => part !== undefined).join(' ');
}

function StepName({ step, rename }: { step: PlanStepView; rename?: MapStepRename }) {
  return (
    <span className="studio-card__title flex min-w-0 items-center gap-1.5">
      <span className="studio-card__glyph"><StepKindMark kind={step.kind} /></span>
      {rename ? <StepNameEdit step={step} rename={rename} /> : <span data-step-name className={clsx(primaryText, 'font-medium')}>{step.label}</span>}
    </span>
  );
}

function StepNameEdit({ step, rename }: { step: PlanStepView; rename: MapStepRename }) {
  return <InlineEdit value={step.label} editing className="font-medium"
    aria-label={studioAccessibleName('rename', step.label)}
    onEditingChange={(next) => { if (!next) rename.setEditing(null); }}
    onCommit={(name) => rename.commit(step.id, name)} />;
}

function cardStatus(counts: PlanStepView['statusCounts'] = {}): CardStatus | undefined {
  const has = (...states: StudioResultState[]) => states.some((state) => (counts[state] ?? 0) > 0);
  if (has('running', 'starting', 'collecting', 'stopping')) return 'busy';
  if (has('failed', 'corrupt', 'cannot_run', 'blocked', 'interrupted')) return 'failure';
  const states = Object.keys(counts);
  return states.length && states.every((state) => state === 'succeeded') ? 'success' : undefined;
}

const cardMenuGlyphs: Record<CardMenuId, typeof Plus> = { newSweep: Plus, useSet: Layers, useSetInTrials: ListPlus };

function CardMenuControl({ command, menu }: { command: CardMenuCommand; menu?: CardMenu }) {
  const Glyph = cardMenuGlyphs[command.id];
  // The items stay while the menu closes: removing the chosen one would send focus back to the trigger, away from
  // where the choice put it.
  const items = useRef<ReactNode>(undefined);
  if (menu) items.current = menu.items;
  return (
    <Menu open={!!menu} onOpenChange={(open) => { if (open) command.run(); else menu?.close(); }}>
      <MenuTrigger render={<IconButton variant="default" size="mark" label={command.label} icon={<Glyph aria-hidden="true" />}
        className="studio-map-attention" {...commandAttributes(command)} disabled={!command.enabled} />} />
      <MenuContent aria-label={studioName(command.id)}>{items.current}</MenuContent>
    </Menu>
  );
}

/** A press on a card that lands on none of its own controls is a press on its head. */
const cardControl = 'button, a, input, select, textarea, [role="button"], [role="menuitem"], [role="menu"], [role="dialog"]';

/** What a card draws: its step's view, and the commands and refusals the window states of its step. */
export interface CardModel extends CardCommands {
  readonly step: PlanStepView;
}

/** What a card derives its commands from: the window's builders, and the selection. */
interface CardSource {
  readonly selection: PipelineSelection | null;
  readonly newStepCommand?: StudioPipelineMapProps['newStepCommand'];
  readonly cardMenuCommands?: StudioPipelineMapProps['cardMenuCommands'];
  readonly axisRefusal?: StudioPipelineMapProps['axisRefusal'];
}

/** A card's model: its view with the commands it derives, the one it held while nothing in it differs. */
function cardModel(step: PlanStepView, { selection, newStepCommand, cardMenuCommands, axisRefusal }: CardSource, held: CardModel | undefined): CardModel {
  const created = newStepCommand?.({ stepId: step.id, selection: stepRunSelection(selection, step.id) }, stepName(step));
  const newStep = created && keptCommand(held?.newStep, created);
  const menu = cardMenuCommands?.(step.id, stepName(step))?.map((command, at) => keptCommand(held?.menuCommands?.[at], command));
  const menuCommands = menu && menu.length === held?.menuCommands?.length && menu.every((command, at) => command === held.menuCommands![at])
    ? held.menuCommands : menu;
  const refusals = axisRefusal && Object.fromEntries(step.sweeps.flatMap(({ id }) => {
    const reason = axisRefusal(step.id, id);
    return reason === undefined ? [] : [[id, reason] as const];
  }));
  const axisRefusals = replaceEqualDeep(held?.axisRefusals, refusals);
  return held && held.step === step && held.newStep === newStep && held.menuCommands === menuCommands && held.axisRefusals === axisRefusals
    ? held : { step, newStep, menuCommands, axisRefusals };
}

/**
 * The models of a map's cards, by step. The map stages them as it draws, from its plan and the window's builders, and
 * tells a card once its model differs: a card draws again when what it shows changes, not when its map does.
 */
class MapCards {
  private readonly models = new Map<string, CardModel>();
  private readonly changed = new Set<string>();
  private readonly listeners = new Map<string, Set<() => void>>();

  stage(steps: readonly PlanStepView[], source: CardSource) {
    const shown = new Set<string>();
    for (const step of steps) {
      shown.add(step.id);
      const held = this.models.get(step.id);
      const model = cardModel(step, source, held);
      if (model === held) continue;
      this.models.set(step.id, model);
      this.changed.add(step.id);
    }
    for (const id of this.models.keys()) if (!shown.has(id)) this.models.delete(id);
  }

  /** Tells each card whose model the last stage changed. */
  flush() {
    const changed = [...this.changed];
    this.changed.clear();
    for (const id of changed) for (const listener of [...this.listeners.get(id) ?? []]) listener();
  }

  card = (id: string) => this.models.get(id);

  subscribe(id: string, listener: () => void) {
    let held = this.listeners.get(id);
    if (!held) this.listeners.set(id, held = new Set());
    held.add(listener);
    return () => {
      held.delete(listener);
      if (!held.size) this.listeners.delete(id);
    };
  }
}

const MapCardsContext = createContext<MapCards | null>(null);

/** The model of the card of step `id`. */
function useMapCard(id: string): CardModel {
  const cards = useContext(MapCardsContext);
  if (!cards) throw new Error('A step card is drawn outside its map.');
  const subscribe = useCallback((listener: () => void) => cards.subscribe(id, listener), [cards, id]);
  const model = useSyncExternalStore(subscribe, () => cards.card(id));
  if (!model) throw new Error(`The map draws no step ${id}.`);
  return model;
}

type StepCardProps = Omit<Parameters<typeof StepCardView>[0], 'step' | keyof CardCommands>;

/** The card of step `stepId` of `variant`: it reads its model by its address, and is drawn again only when that or its own props change. */
export const StepCard = memo(function StepCard({ variant, stepId, ...props }: StepCardProps & { variant: string; stepId: string }) {
  const address = { variant, step_id: stepId };
  useStepMounted(address);
  const { step, ...commands } = useMapCard(stepId);
  return <StepCardView step={step} {...commands} {...props} />;
});

/** A step's card, drawn from its view. */
export function StepCardView({
  step,
  selection,
  presentation,
  applySelection,
  chooseStep,
  level,
  documentView,
  onPresentationChange,
  newStep,
  menuCommands,
  cardMenu,
  onProblems,
  compact,
  dimmed,
  upstream,
  downstream,
  boxed,
  pickRuns,
  runMenu,
  axisMenu,
  axisRefusals,
  stepMenu,
  rename,
  pick,
  connectable,
  enterStep,
  hiddenSteps,
}: {
  step: PlanStepView;
  selection: PipelineSelection | null;
  presentation: PipelineCardPresentation;
  applySelection: ApplyMapSelection;
  chooseStep: ChooseStep;
  level?: ReturnType<typeof documentLevel>;
  /** Whether the map shows a document's users, which its cards choose among. */
  documentView?: boolean;
  onPresentationChange?: StudioPipelineMapProps['onPresentationChange'];
  newStep?: StudioCommand;
  menuCommands?: readonly CardMenuCommand[];
  cardMenu?: CardMenu;
  onProblems?: StudioPipelineMapProps['onProblems'];
  compact: boolean;
  dimmed: boolean;
  upstream?: ReadonlySet<string>;
  downstream?: ReadonlySet<string>;
  boxed?: ReadonlySet<string>;
  pickRuns?: PickRuns;
  runMenu?: RunMenu;
  axisMenu?: AxisMenu;
  axisRefusals?: Readonly<Record<string, string>>;
  stepMenu?: StepMenu;
  rename?: MapStepRename;
  pick?: ReferencePick | null;
  /** A wire can be dragged from the card's output. */
  connectable?: boolean;
  enterStep?: (stepId: string) => void;
  /** The steps in hidden groups: a row names each one the card reads. */
  hiddenSteps?: ReadonlySet<string>;
}) {
  const id = useId();
  const picked = { kind: 'step', step: step.id } as const;
  const pickable = pick ? pick.accepts(picked) : undefined;
  const sweeps = useMemo(() => orderedMapSweeps(step, presentation), [step, presentation]);
  const inputRows = useMemo(() => mapInputRows(step), [step]);
  const hiddenReads = useMemo(() => [...new Map(step.inputs
    .filter((input) => input.sourceStepId && hiddenSteps?.has(input.sourceStepId) && mapInputRowId(input) === null)
    .map((input) => [input.sourceStepId!, input.sourceLabel ?? input.sourceStepId!])).values()], [step, hiddenSteps]);
  const hiddenMark = <EyeOff aria-label={studioName('hiddenStep')} className="size-3 shrink-0" />;
  const arrange = useMemo(() => onPresentationChange &&
    ((order: string[]) => onPresentationChange(step.id, { ...presentation, sweepOrder: order })),
  [onPresentationChange, step.id, presentation]);
  const selected = useMemo(() => new Set(
    (compact ? [] : level === 'lit' ? step.runs : selectedRuns(step, selection)).map(({ id }) => id),
  ), [step, selection, level, compact]);
  const related = (upstream?.size ?? 0) + (downstream?.size ?? 0) -
    (upstream && downstream ? [...upstream].filter((id) => downstream.has(id)).length : 0);
  const problem = onProblems && ((opener: HTMLButtonElement) => onProblems(step.id, opener));
  const pending = useRegionPending(step.pending);
  const headSelection = selectionButton((extend) => {
    if (pickRuns) return;
    if (pick) {
      if (pickable) pick.choose(picked);
    } else chooseStep(step.id, extend);
  });
  return (
    <Card
      data-map-card
      data-canvas-item
      data-map-step={step.id}
      data-map-density={compact ? 'compact' : 'full'}
      data-map-selection={selection?.kind}
      data-map-related={related || undefined}
      data-map-dimmed={dimmed || undefined}
      data-document-scope={level}
      data-pick={pickable === undefined ? undefined : pickable ? 'allowed' : 'refused'}
      {...pickRuns && { [rulePickSurface]: '' }}
      {...pending}
      selected={selection?.kind === 'steps'}
      status={cardStatus(step.statusCounts)}
      tint={studioStep(step.kind).tint}
      role="article"
      aria-label={studioAccessibleName(step.kind, step.label)}
      className={`studio-map-card nopan pointer-events-auto text-sm focus-within:z-20 data-[map-dimmed=true]:border-dashed ${documentLevelStyle} ${!selection ? documentLitStyle : ''}`}
      style={{ width: compact ? compactMapCardWidth : mapCardWidth }}
      onClick={(event) => {
        if (event.target instanceof Element && event.target.closest(cardControl)) return;
        headSelection.onClick(event);
      }}
    >
      <span id={`${id}-summary`} className="sr-only">
        {sweeps.map((sweep) => `${sweep.label} ${sweep.values.length}`).join(' · ')}
      </span>
      <CardHead className="relative flex items-center">
        <span aria-hidden="true" data-map-anchor={mapAnchor(step.id, 'in')} className="pointer-events-none absolute -left-px top-1/2" />
        <span aria-hidden="true" data-map-anchor={mapAnchor(step.id, 'out')} className="pointer-events-none absolute -right-px top-1/2" />
        {connectable && <span aria-hidden="true" data-map-handle={step.id}
          className="studio-map-attention nopan absolute -right-1.5 top-1/2 z-10 size-3 -translate-y-1/2 cursor-crosshair rounded-full border border-shell-muted bg-shell-chrome" />}
        {renamingStep(rename, step.id, 'card') ? (
          <div className="studio-map-card__head flex w-full px-3 py-2"><StepName step={step} rename={rename} /></div>
        ) : <CommandContextMenu commands={stepMenu && (() => stepMenu(step, { start: () => rename?.setEditing({ stepId: step.id, surface: 'card' }), surface: 'card' }))}
          trigger={<Button
          variant="bare"
          size="content"
          align="start"
          data-canvas-focus
          className="studio-map-card__head flex min-w-0 flex-1 px-3 py-2"
          aria-label={studioAccessibleName('select', stepLabel(step))}
          aria-describedby={[`${id}-summary`, compact ? `${id}-status` : '', related ? `${id}-related` : ''].filter(Boolean).join(' ')}
          aria-current={selection?.kind === 'steps' ? 'step' : undefined}
          aria-pressed={documentView ? level === 'lit' : selection?.kind === 'steps'}
          {...headSelection}
          {...stepGestures(rename, pick ? undefined : enterStep, step.id, 'card', headSelection.onKeyDown)}
        >
          <StepName step={step} />
        </Button>} />}
        {!compact && !!menuCommands?.length && !renamingStep(rename, step.id, 'card') && (
          <span className="flex shrink-0 gap-1 pr-2">{menuCommands.map((command) =>
            <CardMenuControl key={command.id} command={command} menu={cardMenu?.id === command.id ? cardMenu : undefined} />)}</span>
        )}
      </CardHead>
      {related > 0 && <span id={`${id}-related`} className="sr-only">{studioCountOf(related, step.runs.length)}</span>}
      {compact ? <div className="space-y-2 px-3 pb-2">
        <StatusCounts id={`${id}-status`} step={step} onProblems={problem} />
        {related > 0 && <span aria-hidden="true" className="block border-t-[1.5px] border-dotted border-shell-foreground"
          style={{ width: `${100 * related / step.runs.length}%` }} />}
      </div> : <>
      {step.detail && <p data-map-detail className="-mt-1 truncate px-3 pb-1 text-xs">
        <span className="text-shell-muted"><StudioName id={step.detail.name} /></span> {step.detail.value}
      </p>}
      <div className="space-y-2 px-3 pb-2 empty:hidden">
        {(problem || step.refusal) && <div className="flex text-xs text-shell-muted">
          <CannotRunMark count={step.statusCounts?.cannot_run ?? 0} reason={step.refusal?.reason} onProblems={problem} />
        </div>}
        <PipelineRunMarks
          stepId={step.id}
          runs={step.runs}
          sweeps={sweeps}
          selection={selection}
          selected={selected}
          upstream={upstream}
          downstream={downstream}
          boxed={boxed}
          pickRuns={pickRuns}
          applySelection={applySelection}
          runMenu={runMenu}
          axisMenu={axisMenu}
          axisRefusals={axisRefusals}
          arrange={arrange}
        />
      </div>
      {inputRows.length + hiddenReads.length > 0 && (
        <ul className="divide-y divide-shell-divider border-t border-shell-divider">
          {hiddenReads.map((label) => (
            <li key={label} data-map-hidden-source className="flex items-center gap-1 px-3 py-1 text-xs text-shell-muted">
              <strong className="min-w-0 truncate font-medium">{label}</strong>{hiddenMark}
            </li>
          ))}
          {inputRows.map(({ id, sourceStepId, sourceLabel, subset }) => (
            <li key={id} className="relative px-3 py-1 text-xs text-shell-muted">
              <span aria-hidden="true" data-map-anchor={mapAnchor(step.id, 'in', id)} className="pointer-events-none absolute -left-px top-1/2" />
              <strong className="flex items-center gap-1 font-medium">{sourceLabel}{hiddenSteps?.has(sourceStepId) && hiddenMark}</strong>
              <div className="flex min-w-0 flex-wrap items-baseline gap-x-1">
                {subset.terms.length > 0 && <span className="min-w-0 break-words">{subset.terms.join(' · ')}</span>}
                <span className="shrink-0 whitespace-nowrap tabular-nums">
                  {!subset.count ? <UnreadStatus className="h-3 w-8" /> : studioCountOf(subset.count.chosen, subset.count.total)}
                </span>
              </div>
            </li>
          ))}
        </ul>
      )}
      {newStep && (
        <IconButton variant="default" size="mark" label={newStep.label} icon={<Plus aria-hidden="true" />}
          className="studio-card__attached studio-map-attention"
          {...commandAttributes(newStep)} disabled={!newStep.enabled} onClick={newStep.run} />
      )}
      </>}
    </Card>
  );
}

/** How wide a wire is to a pointer, wider than it is drawn. */
const wireHitWidth = 12;

function sameWire(a: MapWire, b: MapWire) {
  return a.source === b.source && a.reader === b.reader && a.inputId === b.inputId;
}

/** Where a wire is dropped: the card under the pointer, or none. */
function dropTarget(event: PointerEvent<Element>) {
  const card = document.elementFromPoint(event.clientX, event.clientY)?.closest<HTMLElement>('[data-map-step]');
  return card?.dataset.mapStep ?? null;
}

function sameFrame(frame: MapCardFrame, other: MapCardFrame | undefined) {
  return !!other && other.width === frame.width && other.height === frame.height &&
    other.anchors.size === frame.anchors.size &&
    [...frame.anchors].every(([anchor, { x, y }]) => other.anchors.get(anchor)?.x === x && other.anchors.get(anchor)?.y === y);
}

function sameFrames(a: ReadonlyMap<string, MapCardFrame>, b: ReadonlyMap<string, MapCardFrame>) {
  return a.size === b.size && [...a].every(([id, frame]) => sameFrame(frame, b.get(id)));
}

/** The latest placement of these cards; whether it is for the cards as they are now. */
function useMapPlacement(scene: MapPlacementInput | null, frames: ReadonlyMap<string, MapCardFrame>, style: MapWireStyle) {
  const request = useMemo(() => scene && { scene, frames, style }, [scene, frames, style]);
  const [placed, setPlaced] = useState<{ request: typeof request; placement: MapPlacement }>();
  useEffect(() => {
    if (!request) return;
    let wanted = true;
    void placePipelineMap(request.scene, request.frames, request.style).then((placement) => {
      if (wanted) setPlaced({ request, placement });
    });
    return () => { wanted = false; };
  }, [request]);
  return { placement: placed?.placement, current: !!request && placed?.request === request };
}

/** How the map's router keeps a selected step's own wires from the cards. */
const ownWiring = { clearance: 12, bend: 40 };
const ownWireGap = 6;

/**
 * The edges of `steps` that the placement draws within a wire between groups, each routed by `router` from card to card
 * over the placed cards.
 */
function routeOwnWires(
  router: WireRouter, edges: readonly MapSceneEdge[], steps: ReadonlySet<string>, placement: MapPlacement,
  frames: ReadonlyMap<string, MapCardFrame>,
): ReadonlyMap<string, readonly Point[]> {
  const own = edges.filter(({ id, from, to }) => (steps.has(from) || steps.has(to)) && !placement.wires.has(id));
  if (!own.length) return new Map();
  const cards = new Map<string, Box>([...placement.cards].flatMap(([id, { x, y }]) => {
    const frame = frames.get(id);
    return frame ? [[id, { x, y, width: frame.width, height: frame.height }] as const] : [];
  }));
  const at = (card: string, anchor: string) => {
    const place = placement.cards.get(card), offset = frames.get(card)?.anchors.get(anchor);
    return place && offset && { x: place.x + offset.x, y: place.y + offset.y };
  };
  const wires = new Map<string, Wire>();
  for (const edge of own) {
    const from = at(edge.from, mapAnchor(edge.from, 'out')), to = at(edge.to, readerAnchor(edge, frames.get(edge.to)));
    if (from && to) wires.set(edge.id, { net: edge.from, source: edge.from, target: edge.to, ends: { from, to, leaves: 1, enters: 1 } });
  }
  return router.route(cards, wires, false);
}

/** The point halfway along an orthogonal polyline. */
function halfway(points: readonly Point[]): Point {
  const lengths = points.slice(1).map((b, index) => Math.abs(b.x - points[index].x) + Math.abs(b.y - points[index].y));
  let rest = lengths.reduce((sum, length) => sum + length, 0) / 2;
  for (const [index, length] of lengths.entries()) {
    if (rest <= length) {
      const a = points[index], b = points[index + 1], share = length ? rest / length : 0;
      return { x: a.x + (b.x - a.x) * share, y: a.y + (b.y - a.y) * share };
    }
    rest -= length;
  }
  return points.at(-1)!;
}

/**
 * The map's wires: each wire the placement draws, along its route, and each of `ownSteps`' wires that the placement draws
 * within a wire between groups, routed by itself. While a step is selected the wires between groups fade.
 */
function MapWires({
  placement, frames, edges, ownSteps, strongEdges, selectedWire, selectWire, wireMenu, wire,
}: {
  placement: MapPlacement;
  frames: ReadonlyMap<string, MapCardFrame>;
  edges: readonly MapSceneEdge[];
  ownSteps: ReadonlySet<string>;
  strongEdges: ReadonlySet<string>;
  selectedWire?: MapWire;
  selectWire: (wire: MapWire) => void;
  wireMenu?: (wire: MapWire) => readonly StudioCommand[];
  wire?: { source: string; from: MapPoint; to: MapPoint };
}) {
  const byId = useMemo(() => new Map(edges.map((edge) => [edge.id, edge])), [edges]);
  const router = useWireRouter(ownWiring, ownWireGap);
  const own = useMemo(() => router ? routeOwnWires(router, edges, ownSteps, placement, frames) : new Map<string, readonly Point[]>(),
    [router, edges, ownSteps, placement, frames]);
  const drawn = [
    ...[...placement.wires.values()].map(({ id, points }) => ({ id, points })),
    ...[...own].map(([id, points]) => ({ id, points })),
  ];
  return (
    <svg aria-hidden="true" className="pointer-events-none absolute inset-0 h-full w-full overflow-visible">
      <defs>
        <linearGradient id="studio-map-turbo-edge" gradientUnits="userSpaceOnUse" x1={0} x2={placement.width || 1} y1={0} y2={0}>
          <stop offset="0%" style={{ stopColor: 'var(--turbo-start)' }} />
          <stop offset="100%" style={{ stopColor: 'var(--turbo-end)' }} />
        </linearGradient>
      </defs>
      {drawn.map(({ id, points }) => {
        if (points.length < 2) return null;
        const d = roundedPath(points);
        const edge = byId.get(id);
        if (!edge || edge.inputId === null && (edge.count > 1 || isMapGroupId(edge.from) || isMapGroupId(edge.to))) {
          const count = edge?.count ?? placement.wires.get(id)!.count;
          const middle = halfway(points);
          return <g key={id} data-map-edge={id} data-map-edge-count={count} data-map-emphasis={ownSteps.size ? 'faint' : undefined}
            className={ownSteps.size ? 'opacity-40' : undefined}>
            <path d={d} stroke="currentColor" fill="none" strokeWidth={1.5 + Math.min(count, 6) * 0.25} className="studio-map-edge text-shell-muted" />
            <text x={middle.x} y={middle.y} dy="0.35em" textAnchor="middle" paintOrder="stroke"
              className="fill-shell-foreground stroke-shell-surface text-xs tabular-nums" strokeWidth={4}>{count}</text>
          </g>;
        }
        const { from, to, inputId, definition } = edge;
        const shown: MapWire = { source: from, reader: to, inputId };
        const selected = !!selectedWire && sameWire(selectedWire, shown);
        return <g key={id}>
          <path d={d} stroke="currentColor" fill="none" strokeDasharray={definition ? '4 3' : undefined}
            data-map-edge={id} data-map-edge-kind={definition ? 'definition' : 'product'}
            data-map-emphasis={selected || strongEdges.has(id) ? 'strong' : 'light'}
            data-map-selected={selected || undefined}
            className={`studio-map-edge ${selected ? 'text-shell-foreground' : strongEdges.has(id) ? 'text-shell-muted' : 'text-shell-divider'}`}
            strokeWidth={selected ? 2.5 : strongEdges.has(id) ? 2 : 1.5} />
          <CommandContextMenu commands={wireMenu && (() => wireMenu(shown))} onOpen={() => { if (!selected) selectWire(shown); }}
            trigger={<path d={d} stroke="transparent" fill="none" strokeWidth={wireHitWidth} data-map-wire-hit={id}
              className="nopan cursor-pointer" style={{ pointerEvents: 'stroke' }} onClick={() => selectWire(shown)} />} />
        </g>;
      })}
      {wire && <path data-map-wire={wire.source} stroke="currentColor" fill="none" strokeWidth={2}
        className="text-shell-muted" d={`M ${wire.from.x} ${wire.from.y} L ${wire.to.x} ${wire.to.y}`} />}
    </svg>
  );
}

/** A neighbour of a selected step, by the card it is drawn as. */
interface MapNeighbour {
  readonly card: string;
  readonly step: string;
  readonly name: string;
}

type MapSide = 'left' | 'right' | 'top' | 'bottom';

const sideGlyphs = { left: ArrowLeft, right: ArrowRight, top: ArrowUp, bottom: ArrowDown } as const satisfies Record<MapSide, unknown>;
const sidePlaces: Record<MapSide, string> = {
  left: 'left-2 top-1/2 -translate-y-1/2 flex-col items-start',
  right: 'right-2 top-1/2 -translate-y-1/2 flex-col items-end',
  top: 'top-2 left-1/2 -translate-x-1/2 flex-row',
  bottom: 'bottom-2 left-1/2 -translate-x-1/2 flex-row',
};

/**
 * The selected steps' neighbours whose cards lie wholly outside the map's region, each named at the region's edge on
 * the side it lies, in their order along that edge. Choosing a name goes to the step.
 */
function EdgeNames({ neighbours, placement, frames, width, height, goTo }: {
  neighbours: readonly MapNeighbour[];
  placement: MapPlacement;
  frames: ReadonlyMap<string, MapCardFrame>;
  width: number;
  height: number;
  goTo: (stepId: string) => void;
}) {
  const [x, y, zoom] = useStore((state) => state.transform);
  if (!width || !height) return null;
  const sides = new Map<MapSide, (MapNeighbour & { along: number })[]>();
  for (const neighbour of neighbours) {
    const at = placement.cards.get(neighbour.card), frame = frames.get(neighbour.card);
    if (!at || !frame) continue;
    const left = at.x * zoom + x, top = at.y * zoom + y;
    const right = left + frame.width * zoom, bottom = top + frame.height * zoom;
    if (right > 0 && left < width && bottom > 0 && top < height) continue;
    const middle = { x: (left + right) / 2, y: (top + bottom) / 2 };
    const across = middle.x < 0 ? -middle.x : Math.max(0, middle.x - width);
    const down = middle.y < 0 ? -middle.y : Math.max(0, middle.y - height);
    const side: MapSide = across >= down ? middle.x < 0 ? 'left' : 'right' : middle.y < 0 ? 'top' : 'bottom';
    sides.set(side, [...sides.get(side) ?? [], { ...neighbour, along: side === 'left' || side === 'right' ? middle.y : middle.x }]);
  }
  return <>{[...sides].map(([side, named]) => {
    const Glyph = sideGlyphs[side];
    return <div key={side} data-map-edge-names={side} className={`pointer-events-none absolute z-10 flex max-w-[40%] gap-1 ${sidePlaces[side]}`}>
      {named.sort((a, b) => a.along - b.along).map(({ card, step, name }) => (
        <Button key={card} size="mark" data-map-edge-name={card} className="pointer-events-auto max-w-full"
          aria-label={studioAccessibleName('select', name)} onClick={() => goTo(step)}>
          {(side === 'left' || side === 'top') && <Glyph aria-hidden="true" />}
          <span className="truncate">{name}</span>
          {(side === 'right' || side === 'bottom') && <Glyph aria-hidden="true" />}
        </Button>
      ))}
    </div>;
  })}</>;
}

const placeStyle = (at: MapPoint | undefined) => at ? { transform: `translate(${at.x}px, ${at.y}px)` } : { visibility: 'hidden' as const };

function MapDiagram({
  layout,
  groups,
  folds,
  groupCard,
  foldCard,
  frameCommands,
  card,
  fullSteps,
  clearSelection,
  goTo,
  strongEdges,
  viewportRef,
  wiring,
  selectedWire,
  selectWire,
  wireMenu,
  scene,
  shownStep,
  ownSteps,
  leave,
}: {
  layout: MapLayout;
  groups: readonly MapGroup[];
  /** The steps of an isolated map that are drawn as one card for each group and side. */
  folds: readonly MapFold[];
  groupCard: (group: MapGroup, compact: boolean) => ReactNode;
  foldCard: (fold: MapFold, within: GroupPath, compact: boolean) => ReactNode;
  frameCommands?: (group: MapGroup) => readonly StudioCommand[];
  /** Which arrangement `layout` draws: each keeps its own view. */
  scene: string;
  /** The step whose card, or the card that holds it, a change of selection brings on screen. */
  shownStep?: string;
  /** The steps whose own wires are each drawn by themselves, and whose neighbours off screen are named at its edge. */
  ownSteps: ReadonlySet<string>;
  /** The command that leaves an isolated map, drawn on it. */
  leave?: StudioCommand;
  card: (step: PlanStepView, compact: boolean) => ReactNode;
  /** In compact density, the steps whose cards stay full: the step whose runs a rule is picking. */
  fullSteps: ReadonlySet<string>;
  /** Choosing empty space clears the selection. */
  clearSelection: () => void;
  /** Choosing a neighbour's name at the edge goes to that step. */
  goTo: (stepId: string) => void;
  strongEdges: ReadonlySet<string>;
  viewportRef?: Ref<CanvasViewport>;
  /** A wire dragged from a card's handle: `start` with its card, `end` with the card it was dropped on. */
  wiring?: { start(source: string): void; end(source: string, target: string | null): void };
  /** The selected wire, drawn selected; `selectWire` selects one. */
  selectedWire?: MapWire;
  selectWire: (wire: MapWire) => void;
  wireMenu?: (wire: MapWire) => readonly StudioCommand[];
}) {
  const [grid, setGrid] = useState<HTMLDivElement | null>(null);
  const [wire, setWire] = useState<{ source: string; from: MapPoint; to: MapPoint }>();
  const { ref, width, height } = useElementSize<HTMLDivElement>();
  const { getViewport } = useReactFlow();
  const [frames, setFrames] = useState<ReadonlyMap<string, MapCardFrame>>(() => new Map());
  const [fullSeen, setFullSeen] = useState<ReadonlyMap<string, MapCardFrame>>(() => new Map());
  const style = useAppearance('wires');
  const visibleSize = useRef({ width: 0, height: 0 });
  if (width && height) visibleSize.current = { width, height };
  const view = useMemo(() => mapScene(layout, groups, folds), [layout, groups, folds]);
  // Each card as last drawn full: while every card is, these are the drawn frames, and the two placements are one.
  const fullFrames = useMemo(() => new Map([
    ...view.steps.map(({ id }) => id), ...view.collapsed.map(({ path }) => mapGroupId(path)), ...view.folds.map(({ fold }) => fold.id),
  ].map((id) => [id, fullSeen.get(id) ?? unmeasuredFrame])), [view, fullSeen]);
  const full = useMapPlacement(view, fullFrames, style).placement;
  const compact = !!full && !fullMapFits(full, visibleSize.current.width, visibleSize.current.height);
  const compactCard = (step: PlanStepView) => compact && !fullSteps.has(step.id);
  const { placement, current } = useMapPlacement(full ? view : null, frames, style);
  useLayoutEffect(() => {
    if (!grid) return;
    const measure = () => {
      const { zoom } = getViewport();
      const measured = new Map<string, MapCardFrame>();
      const fullMeasured = new Map<string, MapCardFrame>();
      for (const card of grid.querySelectorAll<HTMLElement>('[data-map-card]')) {
        const box = card.getBoundingClientRect();
        const anchors = new Map([...card.querySelectorAll<HTMLElement>('[data-map-anchor]')].map((anchor) => {
          const bounds = anchor.getBoundingClientRect();
          return [anchor.dataset.mapAnchor!, {
            x: Math.round((bounds.left - box.left) / zoom), y: Math.round((bounds.top - box.top) / zoom),
          }];
        }));
        const frame = { width: card.offsetWidth, height: card.offsetHeight, anchors };
        measured.set(card.dataset.mapStep!, frame);
        if (card.dataset.mapDensity === 'full') fullMeasured.set(card.dataset.mapStep!, frame);
      }
      setFrames((prior) => sameFrames(prior, measured) ? prior : measured);
      setFullSeen((prior) => [...fullMeasured].every(([id, frame]) => sameFrame(frame, prior.get(id)))
        ? prior : new Map([...prior, ...fullMeasured]));
    };
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(measure);
    for (const card of grid.querySelectorAll('[data-map-card]')) observer.observe(card);
    return () => observer.disconnect();
  }, [grid, view, compact, fullSteps, getViewport]);
  const bounds = useMemo(() => placement ? { x: 0, y: 0, width: placement.width, height: placement.height } : null,
    [placement]);
  const shownCard = shownStep && view.cardOf(shownStep);
  const shownPoint = shownCard ? placement?.cards.get(shownCard) : undefined;
  const shownFrame = shownCard ? frames.get(shownCard) : undefined;
  const shown = useMemo(() => shownStep && shownPoint && shownFrame
    ? { key: shownStep, rect: { ...shownPoint, width: shownFrame.width, height: shownFrame.height } } : null,
  [shownStep, shownPoint, shownFrame]);
  const neighbours = useMemo(() => {
    const names = new Map<string, string>([
      ...view.steps.map(({ id, label }) => [id, label] as const),
      ...view.collapsed.map((group) => [mapGroupId(group.path), group.name] as const),
      ...view.folds.map(({ fold, within }) => {
        const { group, count } = foldNames(fold, within);
        return [fold.id, group ? `${group} · ${count}` : count] as const;
      }),
    ]);
    const own = new Set([...ownSteps].map((id) => view.cardOf(id)));
    const byCard = new Map<string, MapNeighbour>();
    for (const id of ownSteps) {
      for (const step of [...layout.upstream.get(id) ?? [], ...layout.downstream.get(id) ?? []]) {
        const card = view.cardOf(step);
        if (card && !own.has(card) && !byCard.has(card)) byCard.set(card, { card, step, name: names.get(card) ?? step });
      }
    }
    return [...byCard.values()];
  }, [view, layout, ownSteps]);
  const local = (x: number, y: number) => {
    const origin = grid!.getBoundingClientRect();
    const { zoom } = getViewport();
    return { x: (x - origin.left) / zoom, y: (y - origin.top) / zoom };
  };
  const wireEvents = wiring && grid ? {
    onPointerDown: (event: PointerEvent<HTMLDivElement>) => {
      const handle = event.target instanceof Element ? event.target.closest<HTMLElement>('[data-map-handle]') : null;
      if (!handle || event.button !== 0) return;
      event.preventDefault();
      event.stopPropagation();
      handle.setPointerCapture(event.pointerId);
      const bounds = handle.getBoundingClientRect();
      const from = local(bounds.left + bounds.width / 2, bounds.top + bounds.height / 2);
      const source = handle.dataset.mapHandle!;
      setWire({ source, from, to: from });
      wiring.start(source);
    },
    onPointerMove: (event: PointerEvent<HTMLDivElement>) => {
      if (wire) setWire({ ...wire, to: local(event.clientX, event.clientY) });
    },
    onPointerUp: (event: PointerEvent<HTMLDivElement>) => {
      if (!wire) return;
      setWire(undefined);
      wiring.end(wire.source, dropTarget(event));
    },
    onPointerCancel: () => {
      if (!wire) return;
      setWire(undefined);
      wiring.end(wire.source, null);
    },
  } : undefined;
  return (
    <div ref={ref} className="relative min-h-0 min-w-0 flex-1" data-map-canvas>
      {leave && <Button {...commandAttributes(leave)} disabled={!leave.enabled} onClick={leave.run}
        className="absolute left-2 top-2 z-10"><StudioName id={leave.name} /></Button>}
      {placement && neighbours.length > 0 && <EdgeNames neighbours={neighbours} placement={placement} frames={frames}
        width={width} height={height} goTo={goTo} />}
      <StudioCanvas contentBounds={bounds} viewportRef={viewportRef} navigateContent minZoom={0.02} legibleZoom={mapLegibleZoom}
        refit="overflow" scene={scene} shown={shown} fitReady={current && !!width && !!height}
        elementsSelectable={false} nodesFocusable={false} edgesFocusable={false} onPaneClick={clearSelection}>
        <ViewportPortal>
          <div ref={setGrid} {...wireEvents} className="pointer-events-none relative isolate"
            style={{ width: placement?.width ?? 0, height: placement?.height ?? 0 }}>
            {view.frames.map((group) => {
              const id = mapGroupId(group.path);
              const box = placement?.frames.get(id);
              return box && <MapGroupFrame key={id} group={group} box={box} commands={frameCommands && (() => frameCommands(group))} />;
            })}
            {placement && <MapWires placement={placement} frames={frames} edges={view.edges} ownSteps={ownSteps}
              strongEdges={strongEdges} selectedWire={selectedWire} selectWire={selectWire} wireMenu={wireMenu} wire={wire} />}
            {view.steps.map((step) => {
              const at = placement?.cards.get(step.id);
              return (
                <div key={step.id} data-map-place={step.id} data-canvas-column={at && Math.round(at.x)}
                  className="absolute left-0 top-0" style={placeStyle(at)}>
                  {card(step, compactCard(step))}
                </div>
              );
            })}
            {view.collapsed.map((group) => {
              const id = mapGroupId(group.path);
              const at = placement?.cards.get(id);
              return (
                <div key={id} data-map-place={id} className="absolute left-0 top-0" style={placeStyle(at)}>
                  {groupCard(group, compact)}
                </div>
              );
            })}
            {view.folds.map(({ fold, within }) => (
              <div key={fold.id} data-map-place={fold.id} className="absolute left-0 top-0" style={placeStyle(placement?.cards.get(fold.id))}>
                {foldCard(fold, within, compact)}
              </div>
            ))}
          </div>
        </ViewportPortal>
      </StudioCanvas>
    </div>
  );
}

interface DrawerProps {
  selection: PipelineSelection | null;
  related: RunSetsByStep | null;
  focusedStepId?: string;
  chooseStep: ChooseStep;
  applySelection: ApplyMapSelection;
  documentScope?: MapDocumentScope;
  rename?: MapStepRename;
  enterStep?: (stepId: string) => void;
  stepMenu?: StepMenu;
}

const stepStatusClass = 'inline-flex items-center gap-1 rounded-sm tabular-nums';

function stepTrailing(step: PlanStepView, applySelection: ApplyMapSelection) {
  // One button throughout, so it keeps its focus while its status is read; a last-seen mark names it, or else its role.
  if (!step.refusal && !step.statusCounts) {
    const seen = sharedSeen(step.runs);
    return (
      <Button variant="bare" size="content" className={clsx(stepStatusClass, 'data-[disabled]:!opacity-100')} disabled
        aria-label={seen ? undefined : studioName('status')}>
        {seen ? <SeenStatusMark status={seen.status} label={studioLastSeen(seen)} /> : <UnreadStatus />}
      </Button>
    );
  }
  const worst = step.refusal ? { status: 'cannot_run' as const, count: step.statusCounts?.cannot_run ?? 0 }
    : worstStatus(step.statusCounts ?? {});
  if (!worst) return undefined;
  const shown = step.runs.length > 1 ? worst.count : undefined;
  return (
    <Button variant="bare" size="content" className={stepStatusClass}
      aria-description={step.refusal?.reason} {...step.refusal?.reason && appTip(studioRunReason({ reason: step.refusal.reason }))}
      onClick={(event) => {
        event.stopPropagation();
        const runIds = step.runs.filter(({ state }) => state === worst.status).map(({ id }) => id);
        applySelection(() => ({ selection: { kind: 'rows', stepId: step.id, runIds }, focus: null }));
      }}>
      {shown !== undefined && <>{shown}{' '}</>}<StatusMark status={worst.status} label={studioRunStatus(worst.status)} />
    </Button>
  );
}

/** A group heading's row id in the drawer; no step's key can take it. */
const groupId = (path: GroupPath) => '\u0000' + JSON.stringify(path);

/** A group's status counts, and the controls that collapse and hide it on the map. */
function GroupTrailing({ group, commands }: { group: MapGroup; commands: readonly StudioCommand[] }) {
  const counts = groupStep(group).statusCounts;
  const toggles = commands.filter(({ id }) => id === 'collapseGroup' || id === 'hideGroup');
  return (
    <span className="flex items-center gap-1.5 text-xs text-shell-muted">
      {counts ? (Object.entries(counts) as [StudioResultState, number][]).map(([status, count]) => count > 0 && (
        <span key={status} className="inline-flex items-center gap-1 tabular-nums">{count}<StatusMark status={status} label={studioRunStatus(status)} /></span>
      )) : <UnreadStatus />}
      {toggles.map((command) => {
        const Glyph = command.id === 'hideGroup' ? command.name === 'showGroup' ? EyeOff : Eye
          : command.name === 'expandGroup' ? ChevronsUpDown : ChevronsDownUp;
        return <IconButton key={command.id} variant="bare" size="mark" label={command.label} icon={<Glyph aria-hidden="true" />}
          {...commandAttributes(command)} pressed={command.name === 'showGroup' || command.name === 'expandGroup'}
          disabled={!command.enabled} onClick={(event) => { event.stopPropagation(); command.run(); }} />;
      })}
    </span>
  );
}

/** The groups of the map's steps, and how the map's drawer and cards change them. */
export interface MapGroupControls {
  readonly groups: readonly MapGroup[];
  commands(group: MapGroup): readonly StudioCommand[];
  rename(from: GroupPath, to: string): void;
  /** A group whose heading's name is put into editing once the heading is drawn. */
  readonly renaming: GroupPath | null;
  renamed(): void;
}

function MapDrawer({ steps, edges, groups, newStep, framed = false, pending, selection, related, focusedStepId, chooseStep, applySelection, documentScope, rename, enterStep, stepMenu }: DrawerProps & {
  steps: readonly PlanStepView[];
  groups?: MapGroupControls;
  edges: PlanView['edges'];
  newStep?: StudioCommand;
  framed?: boolean;
  pending?: RegionPending;
}) {
  const region = useRegionPending(pending);
  const tree = useRef<TreeHandle>(null);
  const commands = stepMenu && ((step: PlanStepView) =>
    stepMenu(step, { start: () => tree.current?.rename(step.id), surface: 'drawer' }));
  const shownGroups = groups?.groups ?? [];
  const headings = new Map(everyGroup(shownGroups).map((group) => [groupId(group.path), group]));
  useCommandSource(commands && (() => steps.forEach((step) => { if (!step.adding) commands(step); })));
  useCommandSource(groups && (() => headings.forEach((group) => groups.commands(group))));
  const renaming = groups?.renaming;
  useEffect(() => {
    if (!renaming || !headings.has(groupId(renaming))) return;
    tree.current?.rename(groupId(renaming));
    groups.renamed();
  });
  const menu = (commands || groups) && ((node: TreeNode) => {
    const group = headings.get(node.id);
    if (group && groups) return <CommandMenuItems commands={() => groups.commands(group)} />;
    const step = steps.find(({ id }) => id === node.id);
    return step && commands && <CommandMenuItems commands={() => commands(step)} />;
  });
  const distinct = useMemo(() => distinguishingLabels(steps, edges), [steps, edges]);
  const rows = (entries: readonly PlanStepView[]): TreeNode[] => entries.map((step) => {
    const { Icon } = studioStep(step.kind);
    const count = related?.get(step.id)?.size ?? 0;
    const linked = related && focusedStepId !== step.id;
    return {
      id: step.id, name: step.label, detail: distinct.get(step.id), glyph: <Icon aria-hidden="true" />,
      description: linked ? studioCountOf(count, step.runs.length) : undefined,
      muted: Boolean(linked && !count) || documentLevel(documentScope, step.id) === 'faint' || step.adding,
      disabled: step.adding,
      trailing: stepTrailing(step, applySelection),
    };
  });
  const heading = (group: MapGroup, hiddenAbove: boolean): TreeNode => ({
    id: groupId(group.path), name: group.name, muted: hiddenAbove || group.hidden, renamable: !!groups,
    children: [
      ...rows(steps.filter((step) => samePath(step.group ?? [], group.path))),
      ...group.groups.map((child) => heading(child, hiddenAbove || group.hidden)),
    ],
    trailing: groups && <GroupTrailing group={group} commands={groups.commands(group)} />,
  });
  const nodes: TreeNode[] = [
    ...rows(steps.filter(({ group }) => !group?.length)),
    ...shownGroups.map((group) => heading(group, false)),
  ];
  const selected = steps.filter(({ id }) => stepSelection(selection, id)).map(({ id }) => id);
  const choose = (chosen: string[]) => {
    const ids = [...new Set(chosen.flatMap((id) => headings.get(id)?.allSteps.map((step) => step.id) ?? [id]))];
    const before = new Set(selected);
    const after = new Set(ids);
    const changed = [...ids.filter((id) => !before.has(id)), ...selected.filter((id) => !after.has(id))];
    if (changed.length === 1 && before.size + after.size > 1) return chooseStep(changed[0], true);
    if (ids.length === 1) return chooseStep(ids[0], false);
    applySelection(() => ids.length
      ? { selection: { kind: 'steps', stepIds: ids }, focus: null } : { selection: null, focus: null });
  };
  return (
    <nav aria-label={studioName('steps')} {...region} className={`flex min-h-0 flex-col ${framed ? 'h-full' : 'w-52 shrink-0 border-r border-shell-divider bg-shell-sidebar'}`}>
      {newStep && (
        <div className="shrink-0 px-1 pt-1">
          <ListRow role="button" tabIndex={0} glyph={<Plus aria-hidden="true" />} name={<StudioName id="newStep" />}
            {...commandAttributes(newStep)} disabled={!newStep.enabled}
            onClick={newStep.run}
            onKeyDown={(event) => {
              if (event.key !== 'Enter' && event.key !== ' ') return;
              event.preventDefault();
              newStep.run();
            }} />
        </div>
      )}
      <ScrollFade axis="y" className="min-h-0 flex-1">
        <Tree ref={tree} aria-label={studioName('steps')} nodes={nodes} menu={menu} selected={selected} onSelectedChange={choose}
          onRename={(id, name) => {
            const group = headings.get(id);
            if (group) return groups?.rename(group.path, name);
            return rename?.commit(id, name);
          }} renameLabel={studioName('rename')}
          onActivate={(id) => { if (!headings.has(id)) enterStep?.(id); }}
          defaultExpanded={[...headings.keys()]} />
      </ScrollFade>
    </nav>
  );
}

export function StudioPipelineMapDrawer({ plan, state, onSelectionChange, newStepCommand, documentScope, onChooseStep, rename, onEnterStep, stepMenu, pending, groups }: Pick<
  StudioPipelineMapProps, 'plan' | 'state' | 'onSelectionChange' | 'newStepCommand' | 'documentScope' | 'onChooseStep' | 'rename' | 'onEnterStep' | 'stepMenu' | 'pending' | 'groups'
>) {
  const lineage = useMemo(() => indexPlanLineage(plan.edges), [plan.edges]);
  const applySelection: ApplyMapSelection = (change) => onSelectionChange(change(state));
  return <MapDrawer steps={plan.steps} edges={plan.edges} groups={groups} selection={state.selection} related={state.focus ? lineage.related(lineageRoots(state)) : null}
    focusedStepId={state.focus?.stepId} documentScope={documentScope} applySelection={applySelection}
    chooseStep={chooseMapStep(applySelection, onChooseStep)} rename={rename} enterStep={onEnterStep} stepMenu={stepMenu}
    newStep={newStepCommand?.() ?? unboundStudioCommand('newStep')} framed pending={pending} />;
}

/** A step being added, drawn where it will be until the plan that has it is read. */
function AddingCard({ step, compact }: { step: PlanStepView; compact: boolean }) {
  const { Icon, tint } = studioStep(step.kind);
  return <Card data-map-card data-map-step={step.id} data-map-density={compact ? 'compact' : 'full'} data-map-adding=""
    tint={tint} role="article" aria-busy="true" aria-label={studioAccessibleName(step.kind, step.label)}
    className="studio-map-card pointer-events-auto border-dashed text-sm opacity-60"
    style={{ width: compact ? compactMapCardWidth : mapCardWidth }}>
    <CardHead className="relative flex items-center gap-2 px-3 py-2">
      <span aria-hidden="true" data-map-anchor={mapAnchor(step.id, 'in')} className="pointer-events-none absolute -left-px top-1/2" />
      <Icon aria-hidden="true" className="size-4 shrink-0" />
      <span className={clsx(primaryText, 'font-medium')}>{step.label}</span>
    </CardHead>
  </Card>;
}

function MapLine({
  plan,
  layout,
  selection,
  chooseStep,
  documentScope,
  reached,
  rename,
  enterStep,
  stepMenu,
}: {
  plan: PlanView;
  layout: MapLayout;
  selection: PipelineSelection | null;
  chooseStep: ChooseStep;
  documentScope?: MapDocumentScope;
  reached?: ReadonlySet<string>;
  rename?: MapStepRename;
  enterStep?: (stepId: string) => void;
  stepMenu?: StepMenu;
}) {
  const selected = plan.steps.filter(({ id }) => stepSelection(selection, id));
  const center = selected.length === 1 ? selected[0] : null;
  const before = center ? plan.steps.filter(({ id }) => layout.upstream.get(center.id)?.has(id)) : [];
  const after = center ? plan.steps.filter(({ id }) => layout.downstream.get(center.id)?.has(id)) : [];
  const groups = documentScope ? [plan.steps] : [before, selected.length ? selected : plan.steps, after].filter((steps) => steps.length);
  const lineSelection = (stepId: string) => {
    const choose = selectionButton((extend) => chooseStep(stepId, extend));
    return { ...choose, ...stepGestures(rename, enterStep, stepId, 'line', choose.onKeyDown) };
  };
  return (
    <ScrollFade axis="x" className="flex items-center gap-2 p-2">
      {groups.map((steps, index) => (
        <div key={index} className="flex shrink-0 items-center gap-2">
          {index > 0 && <ChevronRight aria-hidden="true" className="h-4 w-4 text-shell-muted" />}
          {steps.map((step) => renamingStep(rename, step.id, 'line') ? (
            <span key={step.id} className="studio-card studio-map-line-step px-2 py-1 text-sm" style={cardTint(studioStep(step.kind).tint)}><StepName step={step} rename={rename} /></span>
          ) : (
            <CommandContextMenu key={step.id}
              commands={stepMenu && (() => stepMenu(step, { start: () => rename?.setEditing({ stepId: step.id, surface: 'line' }), surface: 'line' }))}
              trigger={<Button
              variant="bare"
              size="content"
              className={`studio-card studio-map-line-step px-2 py-1 text-sm ${documentLevelStyle} ${!stepSelection(selection, step.id) ? documentLitStyle : ''}`}
              data-map-line-step={step.id}
              style={cardTint(studioStep(step.kind).tint)}
              data-selected={stepSelection(selection, step.id)?.kind === 'steps' || undefined}
              aria-label={studioAccessibleName('select', stepLabel(step))}
              aria-current={stepSelection(selection, step.id) ? 'step' : undefined}
              aria-pressed={documentScope ? documentScope.lit.has(step.id) : undefined}
              data-map-selection={stepSelection(selection, step.id)?.kind}
              data-document-scope={documentLevel(documentScope, step.id, reached?.has(step.id))}
              {...lineSelection(step.id)}
            >
              <StepName step={step} />
            </Button>} />
          ))}
        </div>
      ))}
    </ScrollFade>
  );
}

/** What a card draws of the commands and refusals the window states of its step. */
interface CardCommands {
  readonly newStep?: StudioCommand;
  readonly menuCommands?: readonly CardMenuCommand[];
  readonly axisRefusals?: Readonly<Record<string, string>>;
}

export function StudioPipelineMap({
  plan,
  variant,
  state,
  onSelectionChange: selectionChanged,
  onChooseStep: stepChosen,
  documentScope,
  reached,
  mode = 'map',
  drawerOpen = false,
  presentation,
  onPresentationChange: presentationChanged,
  newStepCommand,
  cardMenuCommands,
  cardMenu,
  problemSteps,
  onProblems: problemsOpened,
  activeStepId,
  viewportRef,
  runMenu: runCommands,
  axisMenu: axisCommands,
  axisRefusal,
  stepMenu: stepCommands,
  rename,
  pick,
  choosing,
  connect,
  wireMenu,
  onEnterStep: stepEntered,
  pending,
  groups,
  isolation,
}: StudioPipelineMapProps) {
  const region = useRegionPending(pending);
  // A card is drawn again when what it shows changes, not when what its gestures do is stated anew.
  const onSelectionChange = useLatest(selectionChanged)!;
  const onChooseStep = useLatest(stepChosen);
  const onPresentationChange = useLatest(presentationChanged);
  const onProblems = useLatest(problemsOpened);
  const runMenu = useLatest(runCommands);
  const axisMenu = useLatest(axisCommands);
  const stepMenu = useLatest(stepCommands);
  const onEnterStep = useLatest(stepEntered);
  const setEditing = useLatest(rename?.setEditing);
  const commitName = useLatest(rename?.commit);
  const nameFocused = useLatest(rename?.focused);
  const cardRename = useMemo((): MapStepRename | undefined => setEditing && commitName && nameFocused && {
    editing: null, setEditing, commit: commitName, focus: null, focused: nameFocused,
  }, [setEditing, commitName, nameFocused]);
  const [cards] = useState(() => new MapCards());
  cards.stage(plan.steps, { selection: state.selection, newStepCommand, cardMenuCommands, axisRefusal });
  useLayoutEffect(() => cards.flush());
  const [wiringFrom, setWiringFrom] = useState<string | null>(null);
  const wirePick = useMemo<ReferencePick | null>(() => wiringFrom && connect ? {
    accepts: (target) => target.kind === 'step' && connect.accepts(wiringFrom, target.step),
    choose: () => {},
  } : null, [wiringFrom, connect]);
  const wiring = useMemo(() => connect && {
    start: setWiringFrom,
    end: (source: string, target: string | null) => {
      setWiringFrom(null);
      if (target && connect.accepts(source, target)) connect.connect(source, target);
    },
  }, [connect]);
  const current = useRef(state);
  useLayoutEffect(() => { current.current = state; }, [state]);
  const applySelection = useCallback<ApplyMapSelection>((change) => {
    onSelectionChange(change(current.current));
  }, [onSelectionChange]);
  const chooseStep = useMemo(() => chooseMapStep(applySelection, onChooseStep), [applySelection, onChooseStep]);
  const clearFocus = useCallback(() => {
    if (current.current.focus) onSelectionChange({ ...current.current, focus: null });
  }, [onSelectionChange]);
  const clearSelection = useCallback(() => {
    const { selection, focus, wire } = current.current;
    if (selection || focus || wire) onSelectionChange(emptyPipelineSelection);
  }, [onSelectionChange]);
  const selectWire = useCallback((wire: MapWire) => onSelectionChange({ selection: null, focus: null, wire }), [onSelectionChange]);
  // The layout, and the steps it holds, are kept by the map's graph and its groups' state: a change of status or of
  // selection lays out nothing. A card reads its step from `cards`, never from the layout.
  const graph = mapGraphKey(plan, groups?.groups ?? noGroups);
  const fullLayout = useMemo(() => layoutPipelineMap(plan), [graph]);
  const isolationKey = isolation && mode === 'map' ? JSON.stringify(isolation.view) : null;
  const isolatedPlan = useMemo(() => isolation && isolationKey !== null ? isolatePlan(plan, isolation.view, fullLayout) : null,
    [isolationKey, fullLayout]);
  const layout = useMemo(() => isolatedPlan ? layoutPipelineMap(isolatedPlan) : fullLayout, [isolatedPlan, fullLayout]);
  const isolated = isolatedPlan && isolation ? isolation.view : null;
  const scene = isolated ? JSON.stringify([isolated.stepId, isolated.reach]) : '';
  // An isolated map draws every group open, so that each step drawn as a card is.
  const drawnGroups = useMemo(() => {
    const opened = (each: readonly MapGroup[]): MapGroup[] => each.map((group) =>
      ({ ...group, collapsed: false, hidden: false, groups: opened(group.groups) }));
    return isolated ? opened(groups?.groups ?? noGroups) : groups?.groups ?? noGroups;
  }, [graph, isolated]);
  /** Each group as the plan now draws it, by its card's id: its steps' statuses. */
  const currentGroups = new Map(everyGroup(groups?.groups ?? noGroups).map((group) => [mapGroupId(group.path), group]));
  const root = useRef<HTMLElement>(null);
  useRenameFocus(rename, root);
  const selectedSteps = state.selection?.kind === 'steps' ? state.selection.stepIds
    : state.selection ? [state.selection.stepId] : [];
  const primaryStep = activeStepId ?? selectedSteps[0];
  const leaveIsolation = isolatedPlan ? isolation?.leave : undefined;
  const hiddenPrimary = !!primaryStep && !!isolatedPlan && !isolatedPlan.steps.some(({ id }) => id === primaryStep);
  // Choosing a step the isolated map does not draw shows every step, to show it.
  useEffect(() => { if (hiddenPrimary) leaveIsolation?.run(); }, [hiddenPrimary, leaveIsolation]);
  const ownKey = JSON.stringify(selectedSteps);
  const ownSteps = useMemo(() => new Set(JSON.parse(ownKey) as string[]), [ownKey]);
  // A selected step is drawn as its own card, so choosing a folded one unfolds it.
  const folds = useMemo(() => isolated ? isolationFolds(layout, isolated, ownSteps) : noFolds, [layout, isolated, ownSteps]);
  const fullSteps = useMemo(() => new Set(choosing?.step ? [choosing.step] : []), [choosing?.step]);
  const firstStep = newStepCommand?.();
  function insertAt(target: EventTarget) {
    const card = target instanceof Element ? target.closest<HTMLElement>('[data-map-step]') : null;
    const stepId = card?.dataset.mapStep;
    const source = stepId ? plan.steps.find(({ id }) => id === stepId) : undefined;
    const command = stepId ? newStepCommand?.({ stepId, selection: stepRunSelection(state.selection, stepId) },
      source && stepName(source)) : firstStep;
    command?.run();
  }
  const drawDrawer = drawerOpen && mode === 'map';
  const lineage = useMemo(() => indexPlanLineage(plan.edges), [plan.edges]);
  const focus = state.focus;
  const rootsKey = JSON.stringify(lineageRoots(state));
  // Keyed by the runs themselves: the selection arrives as a new object on every change.
  const roots = useMemo(() => JSON.parse(rootsKey) as RunAddress[], [rootsKey]);
  const upstream = useMemo(() => focus ? lineage.upstream(roots) : null, [lineage, focus, roots]);
  const downstream = useMemo(() => focus ? lineage.downstream(roots) : null, [lineage, focus, roots]);
  const related = useMemo(
    () => drawDrawer && focus ? lineage.related(roots) : null,
    [drawDrawer, lineage, focus, roots],
  );
  const ancestry = mapStepLineage(selectedSteps, layout.upstream, layout.downstream);
  const focusPairs = useMemo(
    () => focus && upstream && downstream ? focusedMapEdgePairs(plan.edges, roots, upstream, downstream) : null,
    [focus, roots, upstream, downstream, plan.edges],
  );
  const hiddenKey = JSON.stringify([...new Set(everyGroup(drawnGroups).filter(({ hidden }) => hidden)
    .flatMap((group) => group.allSteps.map(({ id }) => id)))].sort());
  const hiddenSteps = useMemo(() => new Set(JSON.parse(hiddenKey) as string[]), [hiddenKey]);
  const strongEdges = new Set(layout.edges.filter(({ from, to }) =>
    focusPairs ? focusPairs.has(mapEdgePair(from, to)) : !documentScope &&
      (ancestry.upstream.has(from) && ancestry.upstream.has(to) ||
        ancestry.downstream.has(from) && ancestry.downstream.has(to)),
  ).map(({ id }) => id));
  return (
    <MenuRegion value={{}}>
    <section
      ref={root}
      aria-label={studioName('pipelineMap')}
      {...region}
      className="relative flex h-full min-h-0 min-w-0 overflow-hidden bg-shell-surface"
      onKeyDown={(event) => {
        if (event.key === 'Escape' && state.focus) {
          event.stopPropagation();
          clearFocus();
        }
        if (mode === 'map' && (event.key === 'ContextMenu' || (event.key === 'F10' && event.shiftKey))) {
          event.preventDefault();
          insertAt(event.target);
        }
      }}
      onContextMenu={mode === 'map' ? (event) => {
        event.preventDefault();
        insertAt(event.target);
      } : undefined}
    >
      {!plan.steps.length ? null : mode === 'line' ? (
        <MapLine plan={plan} layout={fullLayout} selection={state.selection} chooseStep={chooseStep} documentScope={documentScope} reached={reached} rename={rename} enterStep={onEnterStep} stepMenu={stepMenu} />
      ) : (
        <>
          {drawDrawer && (
            <MapDrawer
              steps={plan.steps}
              edges={plan.edges}
              groups={groups}
              selection={state.selection}
              related={related}
              focusedStepId={state.focus?.stepId}
              chooseStep={chooseStep}
              applySelection={applySelection}
              documentScope={documentScope}
              newStep={firstStep}
              rename={rename}
              enterStep={onEnterStep}
              stepMenu={stepMenu}
            />
          )}
          <ReactFlowProvider><MapCardsContext.Provider value={cards}><MapDiagram layout={layout} scene={scene} shownStep={primaryStep} ownSteps={ownSteps} leave={leaveIsolation}
            groups={drawnGroups} folds={folds} frameCommands={isolated ? undefined : groups?.commands}
            foldCard={(fold, within, compact) => <FoldCard fold={fold} within={within} compact={compact} unfold={isolation!.unfold(fold)} />}
            goTo={(stepId) => chooseStep(stepId, false)}
            groupCard={(group, compact) => <CollapsedGroupCard group={group} compact={compact}
              status={<StatusCounts step={groupStep(currentGroups.get(mapGroupId(group.path)) ?? group)} />}
              selected={group.allSteps.every(({ id }) => selectedSteps.includes(id))}
              select={(extend) => applySelection((current) => ({
                selection: { kind: 'steps', stepIds: [...new Set([...extend && current.selection?.kind === 'steps' ? current.selection.stepIds : [],
                  ...group.allSteps.map(({ id }) => id)])] }, focus: null,
              }))}
              expand={() => groups?.commands(group).find(({ id }) => id === 'collapseGroup')?.run()}
              commands={groups && (() => groups.commands(group))} />}
            clearSelection={clearSelection} fullSteps={fullSteps}
            strongEdges={strongEdges} viewportRef={viewportRef} wiring={wiring}
            selectedWire={state.wire} selectWire={selectWire} wireMenu={wireMenu}
            card={(step, compact) => step.adding ? <AddingCard step={step} compact={compact} /> : (
              <StepCard
                variant={variant} stepId={step.id}
                selection={stepSelection(state.selection, step.id)}
                presentation={presentation?.[step.id] ?? emptyPresentation}
                applySelection={applySelection}
                chooseStep={chooseStep}
                level={documentLevel(documentScope, step.id, reached?.has(step.id))}
                documentView={!!documentScope}
                compact={compact}
                dimmed={!documentScope && selectedSteps.length > 0 &&
                  !ancestry.upstream.has(step.id) && !ancestry.downstream.has(step.id)}
                upstream={upstream?.get(step.id)}
                downstream={downstream?.get(step.id)}
                boxed={choosing?.step === step.id ? choosing.runs : undefined}
                pickRuns={choosing?.step === step.id ? choosing.toggle : undefined}
                onPresentationChange={onPresentationChange}
                cardMenu={cardMenu?.stepId === step.id ? cardMenu : undefined}
                onProblems={problemSteps?.has(step.id) ? onProblems : undefined}
                runMenu={runMenu}
                axisMenu={axisMenu}
                stepMenu={stepMenu}
                rename={renamingStep(rename, step.id, 'card') ? rename : cardRename}
                pick={wirePick ?? pick}
                connectable={!!connect && !pick && !compact}
                enterStep={onEnterStep}
                hiddenSteps={hiddenSteps}
              />
            )} /></MapCardsContext.Provider></ReactFlowProvider>
        </>
      )}
    </section>
    </MenuRegion>
  );
}

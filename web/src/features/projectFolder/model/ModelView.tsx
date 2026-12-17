import { holdsMissing, joinText, plainText, referentName, Shown, type ShownText } from '@/components/ui/ShownText';
import { useQueries, useQuery, type UseQueryResult } from '@tanstack/react-query';
import { MarkerType, type OnConnectStart } from '@xyflow/react';
import { Fragment, useCallback, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent, type ReactNode } from 'react';
import { useStore } from 'zustand';
import { componentsQuery } from '@/api/components';
import { modelEditRefusal } from '@/api/projectFolders';
import { answerKind, call } from '@/api/request';
import { shownError } from '@/api/shownErrors';
import { StudioRegion, studioReadState } from '@/components/activity/StudioRegion';
import {
  evaluateOrigin, studioAccessibleName, studioFormat, studioFormatParts, studioName, studioReason, type StudioNameId,
  studioProblemDetail,
} from '@/components/activity/studioVocabulary';
import { FieldProblem } from '@/components/ui/FieldProblem';
import { HelpText } from '@/help/HelpText';
import { declarationHelpId, helpAttributes, type HelpId } from '@/help/studioHelp';
import { baseChain, baseOf, documentPayload } from '../documentPayload';
import { labelOf } from '../memberLabels';
import { knownRun, pendingRun, type NamedRun } from '../namedRun';
import { savedRunId } from '../planShares';
import { canonicalJsonV2 } from '@/utils/canonicalJsonV2';
import { Box, House, Search, TriangleAlert, X } from 'lucide-react';
import { Button, IconButton } from '@/components/ui/Button';
import { carryKind } from '@/components/ui/carry';
import { Dialog } from '@/components/ui/Dialog';
import { Menu, MenuContent, MenuGroup, MenuGroupLabel, MenuItem } from '@/components/ui/Menu';
import { MentionRow } from '@/features/projectWindow/StudioProblems';
import { Inspector, InspectorAddRow } from '@/components/ui/Inspector';
import { Tree, type TreeHandle, type TreeNode } from '@/components/ui/Tree';
import { TextField } from '@/components/ui/TextField';
import { ChangeMark, type ChangeMarkProps } from '@/components/ui/ChangeMark';
import { DensityStrip } from '@/components/values/DrawParts';
import { ValueField, changeTip } from '@/components/values/ValueField';
import { fromFieldView, type SourceNaming } from '@/components/values/adapters/fieldView';
import { rawField } from '@/components/values/adapters/raw';
import type { ChangeSource, FieldModel } from '@/components/values/fieldModel';
import { canvasViewportCommands, type CanvasViewport } from '@/components/canvas/StudioCanvas';
import { bindStudioCommand, commandAttributes } from '@/features/projectWindow/studioCommands';
import type {
  AddModelAttachment, ChangeModelAttachment, ComponentDefinition, EvaluateModelRequest, JsonValue,
  RemoveModelAttachment, SetField,
  ModelAddress, ModelClipboard, ModelConnectionReview, ModelConnectionVerdict, ModelEditCommand, ModelFieldRequest, ModelPosition, ModelProjection,
  ModelRemovedElement, StoredModelDocument, StudioProjectRevision, StudioProjectSnapshot, StudioSavedTrainKey, StudioTrialAuthoring,
  StudioSetEntryRef, StudioSetViewEntry,
} from '@/generated/studioContracts';
import { StoredModelDocumentSchema } from '@/generated/studioContracts';
import { projectRead, type ProjectEditController } from '../projectEditController';
import { sendWithStore, type AskStore } from '../storeChoice';
import { editedElement } from '@/components/ui/ChoiceMenu';
import { ModelCanvas, type ModelCard, type ModelEdge } from './ModelCanvas';
import {
  attachmentFields, attachmentSources, operationOf, componentFields, elementFieldHelp, modelFields, readSource, sharedFields, sourceValueField,
  type AttachmentSource, type FieldChange,
} from './ModelInspector';
import { AttachmentSourceRow } from './AttachmentSourceRow';
import { interventionWindow, windowDescription } from './interventionWindow';
import { WindowEditor } from '../WindowEditor';
import { windowEpochs } from '../StudioTrialAuthoring';
import {
  addressKey, isTemplate, libraryEntries, newEquations, at, attachmentAddress, boundaryPorts, componentPorts, endKey, fieldAddress, graphKind, isEquations, modelPath,
  holds, modelRegistry, portId, portTypeLabel, registeredPorts, shortName, storedAttachment, wireEnd, withRemoved, chainItems,
  type Attachment, type Component, type LibraryEntry, type PhysicalInterior, type Port,
} from './modelGraph';
import { compactLayoutKey, modelLayout } from './modelLayout';
import { arranged as arrangedPlaces, arrangement } from './arrange';
import { placeGraph } from '@/components/canvas/layoutWorker';
import type { PlacementCard } from '@/components/canvas/graphPlacement';
import type { Point } from '@/components/canvas/cardGeometry';
import { timeText, useTimeUnit, type TimeUnit } from '@/components/timeline/timeText';
import { choosePick, clearSelection, selectElement, useModelSelection, type ElementSelectionStore } from '@/features/projectWindow/elementSelection';
import { Drawer, DrawerSection, focusInspectorField, type DrawerSections } from '@/features/projectWindow/DrawerForms';
import { LibraryList, type LibraryItem } from '@/features/projectWindow/LibraryList';
import { awaitedValue, commandQueue } from '../commandQueue';
import { changeRow, modelOutline, type OutlineChange, type OutlineGroup } from './modelOutline';
import { modelMemberKey } from '../memberKeys';
import { sweepValueRuns, type ConfirmRunRemoval } from '../runRemoval';
import { StudioName, studioLabel } from '@/help/StudioName';

type Operation = ModelEditCommand['operation'];
type Structural = NonNullable<ModelProjection['base_differences']>[number];
/** A structural difference drawn on the canvas, and whether it is the selected value's or the shown document's. */
type MarkedDifference = { difference: Structural; value: boolean };
const changeLetters = { added: 'A', removed: 'D', rewired: 'M' } as const;
const entryLetters = { added: 'A', changed: 'M', removed: 'D' } as const;
const noNames: ReadonlySet<string> = new Set();
const noVariables: StudioTrialAuthoring['variables'] = [];
type Difference = AddModelAttachment | ChangeModelAttachment | RemoveModelAttachment | SetField;
type Props = {
  model?: { id: string; value: StoredModelDocument };
  saved: StudioProjectSnapshot;
  editor: ProjectEditController;
  elements: ElementSelectionStore;
  active: boolean;
  /** Whether the Model's topology can be edited; an edit made while the workspace saves or loads runs when it settles. */
  topologyApplies: boolean;
  /**
   * Set when the Model's structure cannot be edited from the selection, with why, which the view's header says.
   */
  readOnly?: ModelReadOnly;
  /** Whether the Model's fields can be edited; an edit made while the workspace saves runs when it settles. */
  fieldEditable: boolean;
  fieldChosenSteps?: ReadonlySet<string>;
  /** Whether the plan read is of the shown revision, so that `fieldChosenSteps` names the steps it chooses. */
  planCurrent: boolean;
  fieldRows?: readonly string[];
  fieldAxes?: Record<string, string[]>;
  selectedSweepValues?: ReadonlyMap<string, ReadonlySet<string>>;
  confirmRunRemoval: ConfirmRunRemoval;
  /** Asks where an edit that reaches beyond the selection is written. */
  askStore: AskStore;
  /**
   * The Evaluate step `step` whose Model the view shows, at `run` in `scope`. While its run is pending, reads of it wait
   * and the view keeps what it drew; edits of it wait, and its field commands are not enabled.
   */
  evaluate?: { step: string; run: Exclude<NamedRun, undefined>; scope: EvaluateModelRequest['scope'] };
  problem?: { address: ModelAddress; reason: string };
  /** The plan's Problems in the Model; one that needs an unavailable package names it, and stands for the member. */
  problems?: readonly { address: ModelAddress; reason: string; package?: string }[];
  /** The run whose Model the view projects; while it is pending, as `evaluate`'s run. */
  projectionRun?: NamedRun;
  /** Writes a term on the port at `address` into the Objective of `projectionRun`'s step; answers with a refusal. */
  relate?: (address: ModelAddress) => Promise<string | undefined>;
  path: readonly string[];
  /** Sets the path shown in `document`, the shown Model when absent. */
  setPath(path: string[], document?: string): void;
  sections: DrawerSections;
  /** Opens Problems showing only those inside the element. */
  openProblems?: (element: ModelAddress, opener: HTMLElement) => void;
  sourceNaming: SourceNaming;
  /** The step's trial: the epochs an intervention's Window names and the Task variables a source can read. */
  trial?: StudioTrialAuthoring;
  /** The Set entry in scope: the view shows the Model with it applied, and an edit is stored on it. */
  entry?: ModelEntryScope;
};

/**
 * A Set entry in scope on the step. `runs` is set when the selection is the one run of the entry, used across runs: the
 * view then reads and edits that run, which names the entry and keeps the run's other changes. Otherwise it names the entry.
 */
export interface ModelEntryScope {
  readonly ref: StudioSetEntryRef;
  readonly runs: boolean;
  readonly set: string;
  readonly label: string;
  /** The entry's changes and variables as the Set's projection on the step gives them, once read. */
  readonly projected?: StudioSetViewEntry;
  leave(): void;
}
const sourceAttachment = '@source';
const componentCarry = carryKind<LibraryItem>('component');

/** The input ports of component `id` that a wire among `wires` feeds. */
function wiredPorts(wires: Record<string, { target: { owner: string; component?: string; port: string } }> | undefined, id: string) {
  return new Set(Object.values(wires ?? {}).flatMap(({ target }) => target.owner === 'component' && target.component === id ? [target.port] : []));
}
/** The id of the card a Library drag draws where it would be placed. */
const carriedCard = 'carried:library';
const emptyPath: string[] = [];
const inputCard = '@inputs';
const outputCard = '@outputs';
const emptyPorts: Port[] = [];
let clipboard: ModelClipboard | undefined;

function idFor(end: { owner: string; component?: string }) {
  return end.owner === 'component' ? end.component! : end.owner === 'outputs' ? outputCard : inputCard;
}

/**
 * Whether no projection of the saved revision has been read yet: it is being read, it is held until the revision's plan
 * is read, or only an earlier revision's is shown.
 */
export function projectionPending(read: Pick<UseQueryResult, 'isFetching' | 'isPending' | 'isPlaceholderData'>) {
  return read.isFetching || read.isPending || read.isPlaceholderData;
}

/** Whether two read bodies read the same subject, whatever revision each reads it at. */
function sameSubject(previous: unknown, next: object | false | undefined) {
  if (!previous || typeof previous !== 'object' || !next) return false;
  const { revision: _previous, ...a } = previous as { revision?: string };
  const { revision: _next, ...b } = next as { revision?: string };
  return JSON.stringify(a) === JSON.stringify(b);
}

/** The runs an Evaluate Model edit is for, as a model edit names them; `rows` are the runs of a selected value. */
function evaluateEditRuns(scope: EvaluateModelRequest['scope'], run: StudioSavedTrainKey, rows?: readonly string[]) {
  return {
    ...(scope.kind === 'variant' ? { variant: scope.variant } : {}),
    ...(scope.kind === 'rows' ? { rows: [...scope.rows] } : {}),
    ...(scope.kind === 'axis_value' ? { rows: rows?.length ? [...rows] : [run.row], axes: { [scope.axis]: [scope.value] } } : {}),
  };
}

function currentGraph(composites: string[]): ModelAddress {
  return { composites, element: { kind: 'graph' } };
}

function inGraph(address: ModelAddress, graph: ModelAddress) {
  return address.composites.length === graph.composites.length &&
    address.composites.every((id, index) => id === graph.composites[index]);
}

type PendingReview = { source: Port; reviewed: Promise<ModelConnectionReview>; request: AbortController };
/**
 * A connection being drawn from `source`: dragged by the pointer, picked by the keyboard, dropped on empty canvas to
 * search the components that fit it, or dropped on `target` before its review was made, which it then waits for.
 */
type Drawing = { source: Port; by: 'pointer' | 'keyboard' | 'search' } | { source: Port; by: 'drop'; target: Port };

/** The verdict on connecting to `target`, an input; a target the review does not name is not offered. */
function verdictOn(verdicts: ReadonlyMap<string, ModelConnectionVerdict> | undefined, target: Port) {
  return target.direction === 'input' ? verdicts?.get(endKey(wireEnd(target))) : undefined;
}

type Placing = { document: string; graph: string; id: string; component: Component; position: ModelPosition; flipped: boolean };

/** The port an empty boundary handle stands for until a wire to it adds the port. */
const newPort = '__new_port__';

/** The edits made on a graph's canvas that store the arrangement it was shown in, when it stored none. */
const layoutEdits = new Set<Operation['op']>([
  'place_cards', 'add_component', 'insert_component', 'insert_physical_component', 'delete', 'cut', 'paste', 'duplicate',
  'group', 'ungroup', 'connect', 'connect_task_signal', 'connect_physical', 'bring_signal_in', 'route_wire',
]);

function positionAt(index: number): ModelPosition {
  return { x: 245 + 235 * (index % 4), y: 38 + 160 * Math.floor(index / 4) };
}

/** An attachment's mark: a Delay's time, of the steps the service pairs it with, empty when it pairs to none. */
function attachmentMark(item: Attachment, steps: number | null | undefined, step: number | null | undefined, unit: TimeUnit) {
  if (item.kind === 'hold') return '⊓';
  if (item.kind !== 'delay') return item.kind === 'probe' ? '⌖' : '◇';
  return steps == null || step == null ? '' : timeText(steps * step, step, unit);
}

function attachmentName(item: Attachment) {
  if (item.kind === 'hold') return studioName('hold');
  if (item.kind === 'probe') return item.label;
  if (item.kind === 'delay') return studioName('delay');
  const operation = operationOf(item);
  return operation ? studioName(operation) : item.operation;
}

function AttachmentTitle({ item }: { item: Attachment }) {
  const help = item.kind === 'intervention' ? operationOf(item) : item.kind === 'probe' ? 'addProbe' : item.kind;
  return <span {...helpAttributes(help)}>{attachmentName(item)}</span>;
}

/** The help of what declares a component: a leaf's component type, or Equations. */
function componentHelp(item: Component): HelpId | undefined {
  if (item.kind === 'leaf') return declarationHelpId(item.type);
  return isEquations(item) ? 'equations' : undefined;
}

function searchable({ name, group }: Pick<LibraryEntry, 'name' | 'group'>, query: string) {
  return (name + ' ' + group).toLowerCase().includes(query.toLowerCase().trim());
}

function signalFits(source: Port, target: Port) {
  if (typeof source.type === 'string' || typeof target.type === 'string') return false;
  const left = source.type;
  const right = target.type;
  if (left.base && right.base && left.base !== right.base || left.unit && right.unit && left.unit !== right.unit) return false;
  const shape = right.shape;
  return !left.shape || !shape || (left.shape.length === shape.length && left.shape.every((axis, index) =>
    typeof axis !== 'number' || typeof shape[index] !== 'number' || axis === shape[index]));
}

function LeafChoices({ entries, query, choose, disabled }: {
  entries: readonly LibraryEntry[]; query: string; choose(entry: LibraryEntry): void; disabled: boolean;
}) {
  const categoryId = useId();
  const groups = new Map<string, LibraryEntry[]>();
  for (const entry of entries) {
    if (!searchable(entry, query)) continue;
    const group = groups.get(entry.group) ?? [];
    if (!groups.has(entry.group)) groups.set(entry.group, group);
    group.push(entry);
  }
  return <>{[...groups].map(([category, items], index) => <section key={category} aria-labelledby={`${categoryId}-${index}`} className="space-y-0.5">
    <h3 id={`${categoryId}-${index}`} className="px-2 pt-1 text-xs text-shell-muted"
      {...helpAttributes(items[0].groupHelp)}>{category}</h3>
    {items.map((entry) => <Button key={entry.id} variant="ghost" align="start" className="w-full"
      aria-label={studioAccessibleName('add', entry.name)} disabled={disabled || !!entry.definition.placement_reason}
      aria-description={entry.definition.placement_reason ?? undefined}
      onClick={() => choose(entry)}>
      <span {...helpAttributes(entry.equations ? undefined : declarationHelpId(entry.definition.name))}>{entry.name}</span>
    </Button>)}
  </section>)}</>;
}

/**
 * Why the Model's structure cannot be edited: it is the Model of `step`, which selects it (no step when none edits it);
 * or an edit would leave out `left`, steps that use the Model but are taken out of the edit, which `restore` puts back.
 */
export type ModelReadOnly =
  | { readonly kind: 'editedIn'; readonly step?: { readonly label: string; select(): void } }
  | { readonly kind: 'leavesOut'; readonly left: readonly string[]; restore(): void };

export function useStoredModelView({ model, saved, editor, elements: state, active, readOnly, topologyApplies, fieldEditable, fieldChosenSteps, planCurrent, fieldRows, fieldAxes, selectedSweepValues, confirmRunRemoval, askStore, evaluate: evaluateRuns, problem, problems, projectionRun, relate, path, setPath, sections, openProblems, sourceNaming, trial, entry }: Props) {
  /** The entry in scope when the request names it rather than the selected runs. */
  const entryRef = entry && !entry.runs ? entry.ref : undefined;
  const evaluate = entryRef ? undefined : evaluateRuns;
  const selected = useModelSelection(state, model?.id);
  const variables = useMemo(() => {
    const task = trial?.variables ?? noVariables;
    const own = entry?.projected?.variables?.map(({ key, variable }) => ({ id: key, name: variable.label })) ?? [];
    return own.length ? [...own, ...task.filter(({ id }) => !own.some((item) => item.id === id))] : task;
  }, [trial, entry?.projected]);
  const epochs = useMemo(() => trial ? windowEpochs(trial) : [], [trial]);
  const variableRef = (id: string) => referentName(variables.find((variable) => variable.id === id), id);
  const pick = useStore(state, (current) => current.pick);
  const reveal = useStore(state, (current) => current.reveal);
  const viewport = useRef<CanvasViewport>(null);
  const cursor = useRef<ModelPosition>(undefined);
  const dragSource = useRef<Port>(undefined);
  const [drawing, setDrawing] = useState<Drawing>();
  /** The review request for the drawn connection's current subject, until a connect takes it or its subject changes. */
  const pendingReview = useRef<PendingReview>(undefined);
  /** The pointer dropped the drawn connection on a target before its review was made; the drawing waits for it. */
  const droppedBeforeReview = useRef(false);
  const [run] = useState(commandQueue);
  const canvasArea = useRef<HTMLDivElement>(null);
  /** Where a command made from `from` asks where it is written: its field or canvas element, else the selected one. */
  const editedAt = (from: Element | null) => () => editedElement(from,
    canvasArea.current?.querySelector('.react-flow__node.selected, .react-flow__edge.selected') ?? canvasArea.current);
  /** Applies a Model command, asking at the edited element where it is written when the service asks. */
  const editModel = (from: Element | null, name: string, document: string, command: ModelEditCommand,
    reviewed: StudioProjectRevision, scope?: Parameters<ProjectEditController['editModel']>[4]) =>
    sendWithStore(askStore, editedAt(from), () => editor.flush(),
      (store_choice) => editor.editModel(name, document, command, reviewed, { ...scope, store_choice }),
      (result) => result.status === 'asked' ? result.store_choices : undefined);
  /** The runs the view is of are still to be named by the saved revision's plan. */
  const runsPending = (evaluate ? evaluate.run : projectionRun) === pendingRun;
  const evaluateRun = evaluate && knownRun(evaluate.run);
  const viewRun = knownRun(projectionRun);
  /** The run an edit made here is stored on the step of, once it is known. */
  const subjectRun = evaluateRun ?? viewRun;
  /** The run the view was last of; while the saved revision's plan has yet to name a run, the fields drawn are of it. */
  const lastSubject = useRef(subjectRun);
  if (subjectRun) lastSubject.current = subjectRun;
  const subjectId = subjectRun && JSON.stringify(subjectRun);
  const [plan] = useState(() => awaitedValue<{ revision: string; chosenSteps: ReadonlySet<string>; subject?: StudioSavedTrainKey }>());
  useEffect(() => {
    plan.set(planCurrent && !runsPending
      ? { revision: saved.revision, chosenSteps: fieldChosenSteps ?? new Set(), subject: subjectRun } : undefined);
  }, [plan, planCurrent, runsPending, saved.revision, fieldChosenSteps, subjectId]);
  const [modelIssue, setIssue] = useState<{ document: string; address?: ModelAddress; reason: string }>();
  const issue = modelIssue?.document === model?.id ? modelIssue : undefined;
  const [libraryItem, setLibraryItem] = useState<LibraryEntry>();
  const [search, setSearch] = useState<ModelPosition>();
  const [searchText, setSearchText] = useState('');
  const [locked, setLocked] = useState(false);
  const [typesShown, setTypesShown] = useState(false);
  const [rename, setRename] = useState<string>();
  /** Where the interior Inputs card's empty handle opened the list of signals outside. */
  const [addPort, setAddPort] = useState<DOMRect>();
  /** Where a struct port's Add Term opened the list of its readable fields. */
  const [termFields, setTermFields] = useState<{ rect: DOMRect; port: ModelAddress; name: string; fields: readonly { label: string; address: ModelAddress }[] }>();
  /** The port a term was just written on, by address key, whose Objective mark shows the add. */
  const [termAdded, setTermAdded] = useState<string>();
  /** Writes a term reading `address` on the port at `port`: its refusal lands on the port, its success on its mark. */
  function relateOn(port: ModelAddress, address: ModelAddress) {
    if (!model || !relate) return;
    void relate(address).then((reason) => {
      setIssue(reason ? { document: model.id, address: port, reason } : undefined);
      if (!reason) setTermAdded(addressKey(port));
    });
  }
  const [menu, setMenu] = useState<{ address: ModelAddress; x: number; y: number; point: ModelPosition }>();
  /** The answer to the drawn connection's review: what each target would do, by target end, and the components that fit. */
  const [reviewed, setReviewed] = useState<{ source: Port; verdicts: ReadonlyMap<string, ModelConnectionVerdict>; library: ModelConnectionReview['library'] }>();
  const review = drawing?.by === 'search' ? undefined : reviewed;
  const searchSource = drawing?.by === 'search' ? drawing.source : undefined;
  const searchLibrary = searchSource && reviewed?.library;
  /** The target end the connection being drawn is over, whose replacement is previewed. */
  const [previewTarget, setPreviewTarget] = useState<string>();
  const [held, setHeld] = useState<ReadonlyMap<string, ModelPosition>>();
  /** Each card's size and ports as the canvas last measured them, and the view's width over its height. */
  const [measured, setMeasured] = useState<{ cards: ReadonlyMap<string, PlacementCard>; aspectRatio: number }>({ cards: new Map(), aspectRatio: 1 });
  /** Components whose add is pending, drawn where they were placed under the id the add gives them. */
  const [placing, setPlacing] = useState<readonly Placing[]>([]);
  /** Where and how each component this view added was placed, by runtime key: its card keeps that until the Service spells it. */
  const landed = useRef(new Map<string, Pick<Placing, 'position' | 'flipped'>>());

  const registryQuery = useQuery({ ...componentsQuery, enabled: active && !!model });
  const registry = useMemo(() => modelRegistry(registryQuery.data ?? []), [registryQuery.data]);
  const readBody = evaluate && evaluateRun && { run: evaluateRun, scope: evaluate.scope, revision: saved.revision };
  /** The runs of the selected sweep values: a Model edit is stored on them, and their differences are drawn. */
  const valueRuns = entryRef ? { entry: entryRef }
    : !evaluate && fieldRows?.length && fieldAxes ? { rows: [...fieldRows], axes: fieldAxes } : undefined;
  /** The runs whose Model the view shows: a review of a connection reviews that Model. */
  const shownSelection = evaluate && evaluateRun ? { run: evaluateRun, evaluate_scope: evaluate.scope }
    : { ...(viewRun ? { run: viewRun } : {}), ...valueRuns };
  const projectionBody = model && !runsPending ? {
    ...(evaluate && evaluateRun ? { run: evaluateRun, evaluate_scope: evaluate.scope } : viewRun ? { run: viewRun } : {}),
    document: model.id, revision: saved.revision, ...valueRuns,
  } : undefined;
  const timeUnit = useTimeUnit();
  const projection = useQuery({
    queryKey: ['model-projection', saved.project_id, projectionBody],
    ...projectRead(editor, saved.revision, (signal) => call('readModelProjection', projectionBody!, { project: saved.project_id, signal })),
    enabled: active && !!projectionBody && (planCurrent || !('run' in projectionBody)),
    placeholderData: (previous, query) => runsPending || sameSubject(query?.queryKey[2], projectionBody) ? previous : undefined,
  });
  const projectedTexts = useRef<{ documents: ReadonlySet<string>; texts: ModelProjection['address_texts'] }>({ documents: new Set(), texts: {} });
  /**
   * Every compact text the Service has answered in this view. A text is a function of its address alone, so a text
   * answered for one run or revision stays good for the next, and the canvas keeps its places while a read is pending.
   */
  const addressTexts = useMemo(() => {
    if (!projection.data || !model) return projectedTexts.current.texts;
    const { documents, texts } = projectedTexts.current;
    projectedTexts.current = { documents: new Set([...documents, model.id]), texts: { ...texts, ...projection.data.address_texts } };
    return projectedTexts.current.texts;
  }, [projection.data, model?.id]);
  const projected = !!model && projectedTexts.current.documents.has(model.id);
  const projectedPorts = useMemo(() => new Map<string, Port['type']>([...projection.data?.ports ?? [], ...projection.data?.physical_ports ?? []]
    .map(({ address, type }) => [addressKey(address), type])), [projection.data]);
  /** The numeric fields under each struct-valued port, by port: Add Term on such a port relates one of them. */
  const readableFields = useMemo(() => {
    const found = new Map<string, { path: readonly (string | number)[]; address: ModelAddress }[]>();
    for (const { address, type } of projection.data?.ports ?? []) {
      const { element } = address;
      if (element.kind !== 'field' || element.parent.kind !== 'port' || typeof type === 'string') continue;
      if (type.base !== 'real' && type.base !== 'integer') continue;
      const key = addressKey(at(address, element.parent));
      found.set(key, [...found.get(key) ?? [], { path: element.path, address }]);
    }
    return found;
  }, [projection.data]);
  /** The Task signal each root input port reads, by the port's address key. */
  const readSignals = useMemo(() => new Map((projection.data?.task_inputs ?? []).map(({ signal_id, ...address }) =>
    [addressKey(address), signal_id] as const)), [projection.data]);
  /** A port read by a term of the selected step's Objective, itself or by a leaf under it, carries the Objective mark. */
  const markedPorts = useMemo(() => new Map([
    ...[...readSignals.keys()].map((key) => [key, 'task'] as const),
    ...(projection.data?.ports ?? []).filter(({ readers }) => readers?.length).map(({ address }) => {
      const { element } = address;
      return [addressKey(element.kind === 'field' && element.parent.kind === 'port' ? at(address, element.parent) : address), 'objective'] as const;
    }),
  ]), [projection.data, readSignals]);
  const attachments = useQuery({
    queryKey: ['model-evaluate-model', saved.project_id, readBody],
    ...projectRead(editor, saved.revision, (signal) => call('readEvaluateModel', readBody!, { project: saved.project_id, signal })),
    enabled: active && !!model && !!readBody && planCurrent,
    placeholderData: (previous, query) => runsPending || sameSubject(query?.queryKey[2], readBody) ? previous : undefined,
  });
  const effectiveModel = evaluate ? attachments.data?.resolved_model : projection.data?.resolved_model;
  const hasValue = !!valueRuns;
  /** What the shown document adds, removes and rewires from its base, then the selected value's from the document. */
  const marked = useMemo(() => {
    const found = new Map<string, MarkedDifference>();
    for (const difference of evaluate ? [] : projection.data?.base_differences ?? []) {
      found.set(addressKey(difference.address), { difference, value: false });
    }
    if (hasValue) for (const difference of projection.data?.value_differences ?? []) found.set(addressKey(difference.address), { difference, value: true });
    return found;
  }, [projection.data, evaluate, hasValue]);
  const removed = useMemo(() => [...marked.values()].flatMap(({ difference }) =>
    difference.change === 'removed' ? [difference] : []), [marked]);
  /**
   * Why an evaluation's Model cannot be drawn: the service refused the read, or the Problem that leaves it no Model.
   * It lands on the Model picker, and the view shows the read document.
   */
  const refused = evaluate && answerKind(attachments.error) === 'refused' ? shownError(attachments.error)
    : evaluate && attachments.data && !attachments.data.resolved_model ? attachments.data.problems?.[0] && studioProblemDetail(attachments.data.problems[0]) : undefined;
  /** Why the evaluation does not run the Model its picker names, whether or not that Model can be drawn. */
  const unfit = evaluate ? attachments.data?.problems?.find(({ at }) => at?.path === 'payload.trial_documents.model') : undefined;
  /** A selected value's Model is the one its runs read; what it removes from the document is drawn as a ghost. */
  const shownModel = evaluate && !refused ? effectiveModel : valueRuns && projection.data?.resolved_model || model?.value;
  const drawnModel = useMemo(() => shownModel && withRemoved(shownModel, removed), [shownModel, removed]);
  const drawnEffective = useMemo(() => effectiveModel && withRemoved(effectiveModel, removed), [effectiveModel, removed]);
  const resolved = useMemo(() => shownModel && modelPath(shownModel, path), [shownModel, path]);
  const currentPath = useMemo(() => resolved?.entries.map(({ id }) => id) ?? emptyPath, [resolved]);
  const graph = useMemo(() => currentGraph(currentPath), [currentPath]);
  const graphId = addressKey(graph);
  const owner = resolved?.owner;
  const interior = owner?.interior;
  const physical = interior?.physical_domain ?? null;
  const drawnInterior = drawnModel ? modelPath(drawnModel, currentPath).owner.interior : interior;
  /** The elements drawn only because they were removed: what is selected among them is shown, never edited. */
  const ghostKeys = useMemo(() => {
    const keys = new Set(removed.map(({ address }) => addressKey(address)));
    const live = interior as { components?: object; wires?: object; connections?: object } | undefined;
    const drawn = drawnInterior as typeof live;
    for (const [collection, kind] of [['components', 'component'], ['wires', 'wire'], ['connections', 'physical_connection']] as const) {
      for (const id of Object.keys(drawn?.[collection] ?? {})) {
        if (!(id in (live?.[collection] ?? {}))) keys.add(addressKey(at(currentGraph(currentPath), { kind, id })));
      }
    }
    return keys;
  }, [removed, interior, drawnInterior, currentPath]);
  const isGhost = (address: ModelAddress) => ghostKeys.has(addressKey(address));
  /** Whether `address`, in any graph, is drawn only because it was removed. */
  function isGhostAnywhere(address: ModelAddress): boolean {
    if (ghostKeys.has(addressKey(address))) return true;
    if (!shownModel) return false;
    const reached = modelPath(shownModel, address.composites);
    if (reached.entries.length !== address.composites.length) return true;
    const live = reached.owner.interior as { components?: object; wires?: object; connections?: object };
    const element = address.element;
    return element.kind === 'component' ? !(element.id in (live.components ?? {}))
      : element.kind === 'wire' ? !(element.id in (live.wires ?? {}))
      : element.kind === 'physical_connection' ? !(element.id in (live.connections ?? {})) : false;
  }
  /** An Evaluate edits the topology of one selected value's Model; the edit is stored on the value. */
  const editTopology = topologyApplies && (!evaluate || evaluate.scope.kind === 'axis_value');
  /** The runs an edit made here is stored on, for the run the plan names. */
  const selectedRuns = (subject: StudioSavedTrainKey) => evaluate?.scope.kind === 'axis_value'
    ? evaluateEditRuns(evaluate.scope, subject, fieldRows) : valueRuns;
  const selectedIds = new Set(selected.filter((item) => inGraph(item, graph)).map(addressKey));
  const selectedHere = selected.filter((item) => inGraph(item, graph) && !isGhost(item));
  const ghostSelection = selected.find((item) => inGraph(item, graph) && isGhost(item));
  const selection = selectedHere[0];
  const fieldOwners = selectedHere.length > 1
    ? selectedHere.every((item) => item.element.kind === 'component') ? selectedHere : []
    : selection?.element.kind === 'attachment' || selection?.element.kind === 'component' ? [selection]
    : !selection && !ghostSelection ? [graph] : [];
  const canEvaluate = Boolean(fieldEditable && (readBody || runsPending) && attachments.data?.editable);
  const canEditField = evaluate ? canEvaluate : fieldEditable;
  const fieldRun = runsPending ? lastSubject.current : subjectRun;
  const fieldBodies = model && shownModel && !libraryItem ? fieldOwners.map((owner) => ({
    document: model.id, owner, revision: saved.revision, run: fieldRun, evaluate_scope: evaluate?.scope,
    rows: evaluate || entryRef ? undefined : [...fieldRows ?? []],
    axes: evaluate || entryRef ? undefined : fieldAxes,
    entry: entryRef,
  })) : [];
  type FieldBody = typeof fieldBodies[number];
  const fieldQueries = useQueries({ queries: fieldBodies.map((fieldBody) => ({
    queryKey: ['model-fields', saved.project_id, fieldBody],
    ...projectRead(editor, fieldBody.revision, (signal) => call('readModelFields', fieldBody, { project: saved.project_id, signal })),
    enabled: active && !runsPending && (planCurrent || !fieldBody.run),
  })) });
  const fieldsError = fieldQueries.find((query) => query.error)?.error ?? null;
  /**
   * The fields read last for the same owners and runs stay shown while those of another revision or run are read.
   * They are kept here, not as each query's placeholder: `useQueries` gives a query of a new key no previous data.
   * Their origins name steps, axes and values of their own revision's plan, so they are shown only while that plan is.
   */
  const fieldsSubject = JSON.stringify(fieldBodies.map(({ document, owner, evaluate_scope, rows, entry: scoped }) =>
    [document, addressKey(owner), evaluate_scope, rows, scoped]));
  const readFields = fieldQueries.every((query) => query.data) ? fieldQueries.map((query) => query.data!) : undefined;
  const lastFields = useRef<{ subject: string; revision: string; fields: NonNullable<typeof readFields> }>(undefined);
  if (readFields) lastFields.current = { subject: fieldsSubject, revision: saved.revision, fields: readFields };
  const keptFields = lastFields.current?.subject === fieldsSubject ? lastFields.current : undefined;
  const fieldsData = readFields ?? keptFields?.fields;
  const originsNamed = planCurrent && (readFields !== undefined || keptFields?.revision === saved.revision);
  /**
   * Edits a projected field after the view's earlier commands, once the plan of the revision it edits is current: the
   * edit carries the steps that plan lights.
   */
  async function editField(fieldBody: FieldBody, address: ModelAddress, edit: NonNullable<ModelFieldRequest['edit']>) {
    if (!canEditField) return studioReason('unavailable', studioName('field'));
    const from = document.activeElement;
    return run(async () => {
      const { chosenSteps, subject } = await plan.next(({ revision }) => revision === editor.getSnapshot().saved.revision);
      // An edit made on a run the saved revision has since stopped naming is not applied to another run.
      if (fieldBody.run && savedRunId(fieldBody.run) !== (subject && savedRunId(subject))) return undefined;
      const current = editor.getSnapshot().saved;
      try {
        const result = await sendWithStore(askStore, editedAt(from), () => editor.flush(),
          (store_choice) => call('readModelFields', {
            ...fieldBody, revision: current.revision, address, edit, chosen_steps: [...chosenSteps], store_choice,
          }, { project: saved.project_id, signal: editor.signal }), (answer) => answer.store_choices);
        if (!result) return undefined;
        if (!result.command && !result.files?.length && !result.created?.length) return result.problems?.[0]?.reason;
        if (result.command) {
          if (result.files?.length && !await confirmRunRemoval(sweepValueRuns(result.removed_values))) return undefined;
          const applied = await editModel(from, 'Set Value', fieldBody.document, result.command, current, fieldBody.run && {
            step: fieldBody.run.step, chosen_steps: [...chosenSteps], files: result.files ?? [],
            ...(fieldBody.evaluate_scope ? evaluateEditRuns(fieldBody.evaluate_scope, fieldBody.run, fieldRows)
              : fieldBody.entry ? { entry: fieldBody.entry }
                : fieldBody.rows?.length && fieldBody.axes ? { rows: fieldBody.rows, axes: fieldBody.axes } : {}),
          });
          if (!applied) return undefined;
          follow(applied);
          return undefined;
        }
        if (await confirmRunRemoval(sweepValueRuns(result.removed_values))) {
          const variant = result.files?.find(({ address }) => address.kind === 'variant')?.address.id;
          const dependencies = variant ? current.file_revisions.map(({ address: file }) => file).filter((file) =>
            (file.kind === 'document' && file.id === fieldBody.document) ||
            (file.kind === 'step' && chosenSteps.has(file.id)) ||
            (file.kind === 'variant' && file.id !== variant))
            : [{ kind: 'document' as const, id: fieldBody.document },
              ...(fieldBody.run ? [{ kind: 'step' as const, id: fieldBody.run.step }] : []),
              ...(attachments.data?.source ? [{ kind: 'step' as const, id: attachments.data.source.reference.key }] : [])];
          const settled = await editor.storeEdit('Set Field', { files: result.files ?? [], created: result.created },
            { reviewedRevision: current.revision, dependencies });
          if (settled.status === 'refused') return shownError(settled.error);
        }
        return undefined;
      } catch (error) {
        const refusal = modelEditRefusal(error);
        return refusal ? studioProblemDetail(refusal) : shownError(error);
      }
    });
  }
  const fieldName = (address: ModelAddress) => address.element.kind === 'field' ? address.element.path.map(String).join('.') : addressKey(address);
  const shownChain = model ? baseChain(saved.project.documents, model.id) : [];
  const changedFrom: ChangeSource | undefined = evaluate ? { kind: 'evaluate', name: labelOf(saved.project.steps, evaluate.step) }
    : shownChain[1] === undefined ? undefined : { kind: 'base', name: labelOf(saved.project.documents, shownChain[1]) };
  const projectedEntries = fieldBodies.map((fieldBody, index) => (fieldsData?.[index]?.fields ?? []).map((field) => {
    const evaluateSource = attachments.data?.field_sources?.[addressKey(field.address)] ??
      attachments.data?.field_sources?.[addressKey(fieldBody.owner)] ?? attachments.data?.source ?? undefined;
    const model = fromFieldView(field, fieldsData![index]!, {
      id: addressKey(field.address),
      planSources: originsNamed && field.sources ? {
        ...sourceNaming, sources: field.sources.filter((source) => !(source.kind === 'document' && shownChain.includes(source.key))),
      } : undefined,
      changed: field.changed && changedFrom ? {
        from: changedFrom,
        reset: canEditField ? () => editField(fieldBody, field.address, { kind: 'reset' }) : undefined,
      } : undefined,
      source: originsNamed && evaluateSource ? evaluateOrigin(evaluateSource) : undefined,
      commit: canEditField ? (edit) => editField(fieldBody, field.address, edit) : undefined,
      rowSelection: !!fieldRows?.length,
      multipleRows: !evaluate && (fieldRows?.length ?? 0) > 1,
      selectedMembers: field.sweep ? selectedSweepValues?.get(field.sweep.id) : undefined,
    });
    const ownerAddress = at(field.address, field.address.element.kind === 'field' ? field.address.element.parent : field.address.element);
    const ownerElement = ownerAddress.element;
    const shown = drawnModel ?? shownModel;
    const declaration = ownerElement.kind === 'component' && shown
      ? modelPath(shown, ownerAddress.composites).owner.interior.components?.[ownerElement.id] : undefined;
    const help = declaration?.kind === 'leaf' && field.address.element.kind === 'field' && field.address.element.path[0] === 'fields'
      ? declarationHelpId(declaration.type, { section: 'params', name: field.address.element.path.slice(1).filter((part) => typeof part === 'string').join('.') })
      : field.address.element.kind === 'field' ? elementFieldHelp(field.address.element) : undefined;
    return {
      owner: addressKey(ownerAddress),
      field: { ...model, id: fieldName(field.address), help,
        reason: field.problems?.[0]?.reason ?? problems?.find(({ address }) => addressKey(address) === addressKey(field.address))?.reason,
        span: field.problems?.[0]?.span ?? undefined },
    };
  }));
  /** The fields a selected owner projects for itself; a composite's Inspector also lists those of its exposed members. */
  const projectedLists = projectedEntries.map((entries, index) => entries
    .filter(({ owner }) => owner === addressKey(fieldBodies[index]!.owner)).map(({ field }) => field));
  const memberFields = (member: ModelAddress) => fieldBodies.length === 1
    ? projectedEntries[0]!.filter(({ owner }) => owner === addressKey(member)).map(({ field }) => field) : [];
  const projectedFields = sharedFields(projectedLists);
  /** The density of the Random sample at `address`, where the selection shows its fields. */
  const densityOf = (address: ModelAddress) => fieldBodies.length === 1
    ? fieldsData?.[0]?.densities?.find((item) => addressKey(item.address) === addressKey(address))?.density : undefined;
  const fieldScope = JSON.stringify([saved.project_id, model?.id, fieldRows, fieldOwners.map(addressKey)]);
  const ownNames = projectedLists.map((list) => new Set(list.map(({ id }) => id.split('.').at(-1)!)));
  const projectedNames = new Set([...ownNames[0] ?? []].filter((name) => ownNames.every((names) => names.has(name))));
  /** The project's Problems in the shown Model, the graph's own among them: the list Problems shows. */
  const packaged = (problems ?? []).filter((item) => item.package != null);
  const graphProblems = (projection.data?.problems ?? []).filter((item) => !packaged.some(({ address }) => holds(address, item.address)));
  const modelProblems = [...new Map([...problems ?? [], ...graphProblems]
    .map((item) => [JSON.stringify([addressKey(item.address), item.reason]), item] as const)).values()];
  const addressedProblems = new Map<string, string>();
  for (const item of issue?.address ? [...modelProblems, { address: issue.address, reason: issue.reason }] : modelProblems) {
    let address = item.address;
    if (!currentPath.every((id, index) => address.composites[index] === id)) continue;
    const child = address.composites[currentPath.length];
    if (child) address = at(graph, { kind: 'component', id: child });
    else if (address.element.kind === 'field') address = at(address, address.element.parent);
    if (address.element.kind === 'attachment') address = at(address, address.element.parent);
    addressedProblems.set(addressKey(address), item.reason);
  }
  /** A wire's problem is its target's: the input whose type the wire does not fit carries it. */
  const targetProblems = new Map<string, string>();
  for (const [id, wire] of Object.entries(drawnInterior?.wires ?? {})) {
    const reason = addressedProblems.get(addressKey(at(graph, { kind: 'wire', id })));
    if (reason) targetProblems.set(endKey(wire.target), reason);
  }
  const portMap = useMemo(() => {
    const signals = projection.data?.task_signals ?? [];
    /** A root input port reads its Task signal by id, and is drawn by the signal's current name. */
    const signalOf = (port: Port) => currentPath.length ? undefined
      : readSignals.get(addressKey(at(graph, { kind: 'port', end: port.end })));
    const ports = (owner ? boundaryPorts(owner.ports) : emptyPorts).map((port) => {
      const signal = signals.find(({ id }) => id === signalOf(port));
      return signal ? { ...port, name: signal.label } : port;
    });
    const read = new Set(readSignals.values());
    const unused = currentPath.length ? [] : signals.filter((signal) => !read.has(signal.id)).map((signal): Port => ({
      end: { owner: 'inputs', port: `@task:${signal.id}` }, direction: 'output', name: signal.label,
      type: signal.type, taskSignal: signal.id,
    }));
    /** The empty handles that add a boundary port by wiring to them; an interior's Inputs card lists signals instead. */
    const grow = (owner: 'inputs' | 'outputs'): Port => ({
      end: { owner, port: newPort }, direction: owner === 'inputs' ? 'output' : 'input', name: studioName('addPort'), help: 'addPort', type: {}, growing: true,
    });
    /** The Inputs card lists the task's signals in the task's order, whether or not a port reads them yet. */
    const signalOrder = (port: Port) => signals.findIndex(({ id }) => id === (port.taskSignal ?? signalOf(port)));
    const inputs = [...ports.filter((port) => idFor(port.end) === inputCard), ...unused]
      .sort((a, b) => signalOrder(a) - signalOrder(b));
    const map = new Map<string, Port[]>([
      [inputCard, [...inputs, ...currentPath.length ? [] : [grow('inputs')]]],
      [outputCard, [...ports.filter((port) => idFor(port.end) === outputCard), grow('outputs')]],
    ]);
    for (const [id, component] of Object.entries(drawnInterior?.components ?? {})) {
      map.set(id, componentPorts(id, component, registry));
    }
    /** Whether an intervention acts where the port's signal leaves it. */
    const intervened = ({ end, direction }: Port) => {
      if (direction !== 'output' || (end.owner !== 'component' && end.owner !== 'inputs')) return false;
      const store = end.owner === 'component' ? drawnInterior?.components?.[end.component]?.attachments : drawnInterior?.attachments;
      return chainItems(store?.sources?.[end.port]).some(({ kind }) => kind === 'intervention');
    };
    for (const [id, items] of map) map.set(id, items.map((port) => {
      const key = addressKey(at(graph, { kind: 'port', end: port.end }));
      const type = projectedPorts.get(key);
      const mark = markedPorts.get(key) ?? (intervened(port) ? 'intervention' : undefined);
      return type || mark ? { ...port, type: type ?? port.type, mark } : port;
    }));
    return map;
  }, [owner, drawnInterior, registry, graph, projectedPorts, markedPorts, readSignals, currentPath.length, projection.data]);
  const entries = useMemo(() => libraryEntries(registryQuery.data ?? [], physical), [registryQuery.data, physical]);
  const entryOf = useMemo(() => new Map(entries.map((entry) => [entry.id, entry])), [entries]);
  const libraryItems = useMemo(() => entries.map(({ id, name, group, groupHelp, definition, equations }): LibraryItem => ({
    id, name, group, groupHelp, glyph: <Box />,
    refusal: definition.placement_reason ?? undefined,
    about: equations ? { inputs: [], outputs: [], parameters: [] } : {
      help: declarationHelpId(definition.name),
      inputs: registeredPorts(definition, 'inputs').map(({ label }) => label),
      outputs: registeredPorts(definition, 'outputs').map(({ label }) => label),
      parameters: (definition.param_schema ?? []).map(({ name }) => name),
    },
  })), [entries]);
  const layoutKey = useMemo(() => compactLayoutKey(addressTexts), [addressTexts]);
  const layout = modelLayout(model && saved.presentation?.documents?.[model.id], layoutKey);
  /** An element whose compact text the Service has not answered yet: its card waits, rather than drawing at a default place first. */
  const awaitingText = (address: ModelAddress) => projectionPending(projection) && layoutKey(address) === undefined;
  /**
   * Where each component without a saved position was first shown: it stays there, whatever is added or removed. A
   * boundary card's place follows from the components (`outputsAt`), so it is not held.
   */
  const shownAt = useRef(new Map<string, ModelPosition>());
  function cardPosition(address: ModelAddress, initial: () => ModelPosition) {
    const key = addressKey(address);
    const stored = held?.get(key) ?? layout.position(address);
    if (stored) return stored;
    const shown = JSON.stringify([saved.project_id, model?.id, key]);
    if (awaitingText(address)) return landed.current.get(key)?.position ?? initial();
    if (address.element.kind !== 'component') return initial();
    const first = shownAt.current.get(shown) ?? initial();
    if (interior) shownAt.current.set(shown, first);
    return first;
  }
  const collapsed = !!layout.collapsed(graph);
  const objects = Object.entries(interior?.components ?? {});
  /**
   * What Arrange lays out: the graph's drawn cards as measured, ghosts included, so that selecting a value that removes a
   * component moves nothing; none until every card of the graph is measured.
   */
  const toArrange = useMemo(() => {
    const ids = [inputCard, ...Object.keys(drawnInterior?.components ?? {}), outputCard];
    if (!ids.every((id) => measured.cards.has(id))) return undefined;
    const wires = [
      ...Object.values(drawnInterior?.wires ?? {}).map(({ source, target }) => ({
        source: { card: idFor(source), port: `output:${source.port}` }, target: { card: idFor(target), port: `input:${target.port}` },
      })),
      ...Object.values((drawnInterior as Partial<PhysicalInterior> | undefined)?.connections ?? {}).map(({ a, b }) => ({
        source: { card: idFor(a), port: `physical:${a.port}` }, target: { card: idFor(b), port: `physical:${b.port}` },
      })),
    ];
    return arrangement(ids.map((id) => measured.cards.get(id)!), wires, measured.aspectRatio);
  }, [drawnInterior, measured]);
  const arrange = useCallback(async () => toArrange && arrangedPlaces(await placeGraph(toArrange)), [toArrange]);
  /** The graph's latest arrangement laid out; the one before it stays shown until the next arrives. */
  const [latest, setLatest] = useState<{ graph: string; places: ReadonlyMap<string, Point> }>();
  const shownGraph = JSON.stringify([saved.project_id, model?.id, graphId]);
  const arranged = latest?.graph === shownGraph ? latest.places : undefined;
  useEffect(() => {
    let current = true;
    void arrange().then((places?: ReadonlyMap<string, Point>) => { if (current && places) setLatest({ graph: shownGraph, places }); });
    return () => { current = false; };
  }, [arrange, shownGraph]);
  const cardAddress = (id: string) => at(graph, id === inputCard ? { kind: 'inputs' } : id === outputCard ? { kind: 'outputs' } : { kind: 'component', id });
  /** A graph that stores no card's position is shown arranged until an edit on it stores that. */
  const unplaced = !!drawnInterior && [inputCard, outputCard, ...Object.keys(drawnInterior.components ?? {})]
    .every((id) => !layout.position(cardAddress(id)));
  /** The arrangement an edit stores: a ghost is not in the graph the edit changes, so it stores none. */
  const placements = (shown: ReadonlyMap<string, Point>) => [...shown].filter(([id]) => !isGhost(cardAddress(id)))
    .map(([id, position]) => ({ address: cardAddress(id), position }));
  /**
   * The Outputs card's place when none is stored: right of the grid columns the components without stored places fill.
   * Added and moved components store theirs, so it does not move as components are added. Ghosts count, so it does
   * not move when a selected value removes a component.
   */
  const gridColumns = Math.max(0, ...Object.keys(drawnInterior?.components ?? {}).map((id, index) =>
    layout.position(at(graph, { kind: 'component', id })) || awaitingText(at(graph, { kind: 'component', id })) ? 0 : index + 1));
  const outputsAt = { x: 245 + 235 * Math.max(1, Math.min(gridColumns, 4)), y: 38 };
  const placed = model ? placing.filter((item) => item.document === model.id && item.graph === graphId && !interior?.components?.[item.id]) : [];
  const mountKey = shownGraph;
  const handledReveal = useRef<typeof reveal>(undefined);
  useEffect(() => {
    if (!model || !active || !reveal || reveal.document !== model.id || handledReveal.current === reveal) return;
    handledReveal.current = reveal;
    if (!state.getState().reveal) return;
    state.setState({ reveal: null });
    setPath(reveal.address.composites);
  }, [active, model?.id, reveal, setPath, state]);
  useEffect(() => {
    if (resolved && active && path.length !== currentPath.length) setPath(currentPath);
  }, [resolved, active, currentPath, path, setPath]);
  const problemAddress = problem?.address;
  useEffect(() => {
    if (!model || !active || !problemAddress) return;
    const address = problemAddress.element.kind === 'field' ? at(problemAddress, problemAddress.element.parent) : problemAddress;
    setPath(address.composites);
    selectElement(state, { document: model.id, address });
  }, [model?.id, active, problemAddress, state]);
  useEffect(() => {
    if (!active) return;
    return () => { setDrawing(undefined); };
  }, [active, mountKey]);
  useEffect(() => {
    if (!active) return;
    return () => { state.setState({ pick: null }); };
  }, [active, mountKey, saved.revision, state]);
  /** The drawn connection's review waits while the runs it reviews are pending, and is made once for the runs then named. */
  const drawnSource = drawing && model && !locked && editTopology && !runsPending ? reviewedSource(drawing.source) : undefined;
  const reviewBody = drawnSource && model && {
    revision: saved.revision, document: model.id, graph, source: drawnSource, ...shownSelection,
    ...drawing!.source.growing ? { grow_source: true } : {},
  };
  const reviewSubject = reviewBody && JSON.stringify(reviewBody);
  useEffect(() => {
    if (!reviewBody || !model) return;
    const { source } = drawing!;
    const request = new AbortController();
    const answer = call('reviewModelConnections', reviewBody, { project: saved.project_id, signal: request.signal });
    const pending = { source, reviewed: answer, request };
    if (drawing!.by === 'drop') {
      void connectTo(pending, drawing!.target);
      endDrawing();
      return;
    }
    pendingReview.current = pending;
    void answer.then(({ targets, library }) => {
      if (!request.signal.aborted) setReviewed({ source, verdicts: new Map(targets.map((item) => [endKey(item.target), item])), library });
    }).catch((error) => { if (!request.signal.aborted) setIssue({ document: model.id, reason: shownError(error) }); });
    return () => {
      if (pendingReview.current?.request === request) {
        request.abort();
        pendingReview.current = undefined;
      }
      setReviewed(undefined);
    };
  }, [reviewSubject]);
  const keyboardDrawn = drawing?.by === 'keyboard' && reviewed;
  useEffect(() => {
    const pending = pendingReview.current;
    if (!keyboardDrawn || !model || !pending) return;
    state.setState({ pick: {
      accepts: (target) => target.kind === 'port' && target.document === model.id && inGraph(target.address, graph) &&
        verdictOn(keyboardDrawn.verdicts, target.port)?.reason === null,
      choose: (picked) => {
        if (picked.kind !== 'port' || picked.address.element.kind !== 'port') return;
        const { end } = picked.address.element;
        const target = portMap.get(idFor(end))?.find((item) => item.direction === 'input' && item.end.port === end.port);
        pendingReview.current = undefined;
        endDrawing();
        if (target) void connectTo(pending, target);
      },
    } });
  }, [keyboardDrawn]);

  /**
   * Applies a Model edit after the view's earlier commands; a refusal is answered with its reason and the element it
   * concerns. Whether the edit is allowed is decided when it is issued, the revision it edits when it runs.
   */
  async function attempt(name: string, operation: Operation, choose = true): Promise<{ address?: ModelAddress; reason: string } | null> {
    if (!model || !editTopology) return { reason: studioReason('unavailable', name) };
    const from = document.activeElement;
    const arrangement = unplaced && arranged && layoutEdits.has(operation.op)
      ? { op: 'place_cards' as const, placements: placements(arranged) } : undefined;
    return run(async () => {
        const { subject, chosenSteps } = await plan.next(({ revision }) => revision === editor.getSnapshot().saved.revision);
        const scope = subject && { step: subject.step, chosen_steps: [...chosenSteps], ...selectedRuns(subject) };
        const reviewed = editor.getSnapshot().saved;
        setIssue(undefined);
        try {
          const result = await editModel(from, name, model.id, { arrangement, operation }, reviewed, scope);
          if (!result) return null;
          if (result.status === 'asked') throw new Error('The edit was asked again where it applies.');
          const shown = follow(result);
          if (result.clipboard) clipboard = result.clipboard;
          if (choose && result.changed.length) {
            // A copy is selected as its cards, not the wires it brings between them.
            const selection = operation.op === 'delete' || operation.op === 'cut' || operation.op === 'ungroup' ? []
              : operation.op === 'group' ? result.changed.slice(-1)
                : operation.op === 'duplicate' || operation.op === 'paste'
                  ? result.changed.filter(({ element }) => element.kind === 'component') : result.changed;
            setSelection(selection, shown);
          }
          return null;
        } catch (error) {
          const refusal = modelEditRefusal(error);
          const part = refusal?.at?.part;
          return refusal ? { ...part?.part === 'model' && part.member && { address: part.member }, reason: studioProblemDetail(refusal) }
            : { reason: shownError(error) };
        }
    });
  }
  async function apply(name: string, operation: Operation, choose = true) {
    if (!model) return false;
    const refusal = await attempt(name, operation, choose);
    if (refusal) setIssue({ document: model.id, ...refusal });
    return !refusal;
  }

  async function applyEvaluate(name: string, difference: Difference, onField = false): Promise<string | undefined> {
    if (!model || !readBody || !attachments.data) {
      return studioReason('unavailable', name);
    }
    const from = document.activeElement;
    return run(async () => {
        setIssue(undefined);
        try {
          let changed: ModelAddress;
          let shown = model.id;
          const { scope } = readBody;
          const { chosenSteps } = await plan.next(({ revision }) => revision === editor.getSnapshot().saved.revision);
          const applied = await editModel(from, name, model.id, {
            operation: difference.op === 'set_field' ? difference : { op: 'set_attachment', difference },
          }, editor.getSnapshot().saved, {
            step: readBody.run.step, chosen_steps: [...chosenSteps], ...evaluateEditRuns(scope, readBody.run, fieldRows),
          });
          if (!applied) return undefined;
          if (applied.status === 'asked') throw new Error('The edit was asked again where it applies.');
          shown = follow(applied) ?? shown;
          const [first] = applied.changed;
          if (!first) throw new Error('The edit changed nothing.');
          changed = first;
          if (difference.op !== 'set_field') {
            selectElement(state, { document: shown, address: difference.op === 'remove' ? at(changed, { kind: 'graph' }) : changed });
          }
          return undefined;
        } catch (error) {
          if (onField) return shownError(error);
          setIssue({ document: model.id, reason: shownError(error) });
          return undefined;
        }
    });
  }

  function route(address: ModelAddress, points: ModelPosition[], name: string) {
    void apply(name, { op: 'route_wire', address, waypoints: points }, false);
  }

  function select(address: ModelAddress, extend = false) {
    setLibraryItem(undefined);
    if (model) selectElement(state, { document: model.id, address }, extend);
  }
  function setSelection(addresses: readonly ModelAddress[], document = model?.id) {
    if (document) state.setState({ selection: addresses.map((address) => ({ document, address })) });
  }
  /**
   * After an edit that made a document based on the shown one for the shown step, the view stays where it was in it.
   * Answers the document the view now shows.
   */
  function follow(applied: { status: string; created?: readonly string[]; members?: { documents: Record<string, unknown> } }) {
    if (!model || applied.status !== 'applied') return model?.id;
    const documents = applied.members?.documents;
    const next = applied.created?.find((name) => {
      const document = documents?.[name];
      return !!document && typeof document === 'object' && 'base' in document &&
        (document as { base: { document: string } }).base.document === model.id;
    });
    if (!next) return model.id;
    const from = model.id;
    state.setState(({ selection }) => ({ selection: selection.map((item) => item.document === from ? { ...item, document: next } : item) }));
    setPath(currentPath, next);
    return next;
  }
  /** A connection being drawn by a gesture still in progress; a search for one is ended by closing it. */
  const drawingGesture = drawing && drawing.by !== 'search';
  function clear() {
    if (pick || drawingGesture) {
      endDrawing();
      state.setState({ pick: null });
    } else clearSelection(state);
    setLibraryItem(undefined);
  }
  function go(path: string[]) {
    closeSearch();
    setMenu(undefined);
    setPath(path);
  }
  function enterComposite(id: string, subject?: string) {
    return bindStudioCommand('enter', () => go([...currentPath, id]), { subject, instance: id });
  }
  /** The source end a connection drawn from `port`, an output, is reviewed from, if one can be drawn from it. */
  function reviewedSource(port: Port) {
    if (port.direction !== 'output') return undefined;
    const source = port.taskSignal ? viewRun && { owner: 'task' as const, run: viewRun, signal: port.taskSignal } : wireEnd(port);
    return source && (source.owner === 'inputs' || source.owner === 'component' || source.owner === 'task') ? source : undefined;
  }
  function draw(source: Port, by: 'pointer' | 'keyboard' | 'search') {
    if (!model || locked || !editTopology || source.direction !== 'output') return;
    setDrawing({ source, by });
  }
  function endDrawing() {
    setDrawing(undefined);
    setPreviewTarget(undefined);
  }
  function closeSearch() {
    setSearch(undefined);
    setDrawing((current) => current?.by === 'search' ? undefined : current);
  }
  /** Connects the reviewed source to `target` when its review offers it: a mismatch is stored and marked, an occupied input's wire is replaced. */
  async function connectTo(pending: PendingReview, target: Port) {
    if (!model) return;
    let targets: ModelConnectionReview['targets'];
    try {
      ({ targets } = await pending.reviewed);
    } catch (error) {
      if (!pending.request.signal.aborted) setIssue({ document: model.id, reason: shownError(error) });
      return;
    }
    const right = wireEnd(target);
    const verdict = verdictOn(new Map(targets.map((item) => [endKey(item.target), item])), target);
    if (verdict?.reason !== null || (right.owner !== 'component' && right.owner !== 'outputs')) return;
    const { source } = pending;
    const left = wireEnd(source);
    if (source.taskSignal && viewRun) {
      void apply(studioName('bindSignal'), { op: 'connect_task_signal', graph, run: viewRun, signal: source.taskSignal, target: right,
        ...target.growing ? { grow_target: true } : {} });
    } else if (left.owner === 'component' || left.owner === 'inputs') {
      void apply(studioName('connectPorts'), { op: 'connect', graph, source: left, target: right,
        ...target.growing ? { grow_target: true } : {}, ...source.growing ? { grow_source: true } : {} });
    }
  }
  function keyboardConnect(port: Port) {
    draw(port, 'keyboard');
  }
  function openSearch(point = cursor.current ?? positionAt(objects.length), source?: Port) {
    if (!model || !editTopology) return;
    setSearchText('');
    setSearch(point);
    if (source) draw(source, 'search');
    else setDrawing(undefined);
  }
  function add(entry: LibraryEntry, point?: ModelPosition, from?: Port, to?: string) {
    const occupied = nodes.map((node) => node.position);
    let index = 0;
    let available = positionAt(index);
    while (occupied.some(({ x, y }) => Math.abs(x - available.x) < 196 && Math.abs(y - available.y) < 150)) {
      available = positionAt(++index);
    }
    const position = point ?? available;
    const source = from && wireEnd(from);
    const component = registered(entry);
    void place(drawn(entry), position, false, (id) => apply(studioName('addComponent'), {
      op: 'add_component', graph, position, id,
      ...(source && to && (source.owner === 'inputs' || source.owner === 'component')
        ? { connect_from: source, connect_to_port: to } : {}),
      component,
    })).then((ok) => { if (ok) closeSearch(); });
  }
  /** Draws `component` at `position` from now until `adding` it under the id it is given has been answered. */
  async function place(component: Component, position: ModelPosition, flipped: boolean, adding: (id: string) => Promise<boolean>) {
    if (!model) return false;
    const item = { document: model.id, graph: graphId, id: modelMemberKey(), component, position, flipped };
    setPlacing((prior) => [...prior, item]);
    const key = addressKey(at(graph, { kind: 'component', id: item.id }));
    landed.current.set(key, { position, flipped });
    try {
      const added = await adding(item.id);
      if (!added) landed.current.delete(key);
      return added;
    } finally {
      setPlacing((prior) => prior.filter((other) => other !== item));
    }
  }
  /**
   * The component an add or insert sends for `entry`: a template by its name, for the Service to instantiate; a new
   * Equations composite as itself.
   */
  function registered(entry: LibraryEntry) {
    const { definition } = entry;
    return isTemplate(definition) ? { kind: 'definition', definition: definition.name } as const : drawn(entry);
  }
  /** The card drawn for `entry` while its add is pending: a template is drawn as a composite with its ports. */
  function drawn(entry: LibraryEntry): Component {
    const { definition, equations } = entry;
    if (equations) return newEquations({ ...entry, equations });
    if (!isTemplate(definition)) return leaf(definition);
    const ports = (direction: 'inputs' | 'outputs') => Object.fromEntries(registeredPorts(definition, direction)
      .map(({ port, label }) => [port, { label, type: {} }]));
    return {
      kind: 'composite', label: shortName(definition.name), interior: { components: {}, wires: {} },
      ports: { inputs: ports('inputs'), outputs: ports('outputs') },
    };
  }
  function leaf(definition: ComponentDefinition) {
    return {
      kind: 'leaf', label: shortName(definition.name), type: definition.identity?.type_id ?? definition.name,
      revision: definition.revision, fields: { ...definition.default_params } as Record<string, JsonValue>,
    } as const;
  }
  function matchesSource(definition: ComponentDefinition, name: string, source: Port) {
    const target = definition.port_types?.inputs?.[name];
    if (typeof source.type === 'string' || target?.kind === 'conserving') return false;
    if (target?.dtype && source.type.base && target.dtype !== source.type.base) return false;
    const shape = source.type.shape;
    return !shape || !target?.shape || (shape.length === target.shape.length &&
      shape.every((axis, index) => typeof axis !== 'number' || axis === target.shape?.[index]));
  }
  /** The ports of a new `entry` that `edge` would run into and out of when it is split by one, or none if it cannot be. */
  function insertion(entry: LibraryEntry, edge: ModelEdge, id = 'new') {
    const { definition } = entry;
    const source = portAt(edge.source, edge.sourceHandle ?? null);
    const target = portAt(edge.target, edge.targetHandle ?? null);
    const candidate = componentPorts(id, drawn(entry), registry).filter((port) => !port.growing && !port.taskSignal);
    const inputs = candidate.filter((port) => port.direction === 'input');
    const outputs = candidate.filter((port) => port.direction === 'output');
    // A port whose type differs still receives the wire, which is stored with its Problem.
    const input = inputs.find((port) => source && matchesSource(definition, port.end.port, source)) ?? inputs[0];
    const output = outputs.find((port) => target && signalFits(port, target)) ?? outputs[0];
    return input && output ? { input, output } : undefined;
  }
  /**
   * The physical ports of a new `entry` that the two ends of the physical connection `edge` would join when it is split
   * by one, `a` the source's end; or none if it cannot be.
   */
  function physicalInsertion(entry: LibraryEntry, edge: ModelEdge, id = 'new') {
    const ends = [portAt(edge.source, edge.sourceHandle ?? null), portAt(edge.target, edge.targetHandle ?? null)];
    const candidate = componentPorts(id, drawn(entry), registry).filter((port) => port.direction === 'physical');
    const fits = (port: Port, end: Port | undefined) => !port.type || !end?.type || port.type === end.type;
    const a = candidate.find((port) => fits(port, ends[0]));
    const b = candidate.find((port) => port !== a && fits(port, ends[1]));
    return a && b ? { a, b } : undefined;
  }
  function insert(entry: LibraryEntry, point: ModelPosition, edge: ModelEdge, flipped: boolean) {
    const address = edge.data?.address;
    if (!model || !address) return;
    if (address.element.kind === 'physical_connection') {
      const ports = physicalInsertion(entry, edge);
      if (!ports) {
        add(entry, point);
        return;
      }
      const component = drawn(entry);
      void place(component, point, flipped, (id) => apply(studioName('insertComponent'), {
        op: 'insert_physical_component', address, component, position: point, flipped, id,
        a_port: ports.a.end.port, b_port: ports.b.end.port,
      }));
      return;
    }
    if (address.element.kind !== 'wire') return;
    const ports = insertion(entry, edge);
    if (!ports) {
      add(entry, point);
      return;
    }
    const { input, output } = ports;
    const component = registered(entry);
    void place(drawn(entry), point, flipped, (id) => apply(studioName('insertComponent'), {
      op: 'insert_component', address, component, position: point, flipped, id,
      input_port: input.end.port, output_port: output.end.port,
    }));
  }
  function portAt(node: string, handle: string | null) {
    return handle ? portMap.get(node)?.find((port) => portId(port) === handle) : undefined;
  }

  const connectStart: OnConnectStart = (_, { nodeId, handleId }) => {
    if (!model || !editTopology || locked || !nodeId) return;
    const port = portAt(nodeId, handleId);
    dragSource.current = port;
    if (port) draw(port, 'pointer');
  };
  function connect(sourceNode: string, sourceHandle: string | null, targetNode: string, targetHandle: string | null) {
    const a = portAt(sourceNode, sourceHandle), b = portAt(targetNode, targetHandle);
    if (!a || !b || locked) return;
    const left = wireEnd(a), right = wireEnd(b);
    const pending = pendingReview.current;
    if (a.direction === 'physical' && b.direction === 'physical' && physical &&
        (left.owner === 'component' || left.owner === 'boundary') && (right.owner === 'component' || right.owner === 'boundary')) {
      void apply(studioName('connectPorts'), { op: 'connect_physical', graph, connection: { a: left, b: right } });
    } else if (pending && portId(pending.source) === portId(a) && idFor(pending.source.end) === sourceNode) {
      pendingReview.current = undefined;
      void connectTo(pending, b);
    } else if (drawing && drawing.by === 'pointer' && portId(drawing.source) === portId(a) && idFor(drawing.source.end) === sourceNode) {
      droppedBeforeReview.current = true;
      setDrawing({ source: drawing.source, by: 'drop', target: b });
    }
  }

  /** The attachment chains of the shown graph's wires and ports, as `source` holds them, by owner. */
  function chains(source: typeof interior) {
    const found = new Map<string, readonly Attachment[]>();
    for (const [id, wire] of Object.entries(source?.wires ?? {})) {
      found.set(addressKey(at(graph, { kind: 'wire', id })), chainItems(wire.attachments));
    }
    for (const ports of portMap.values()) for (const port of ports) {
      if (port.direction === 'physical' || port.taskSignal || port.growing) continue;
      const address = at(graph, { kind: 'port', end: port.end });
      const end = port.end;
      const store = end.owner === 'component' ? source?.components?.[end.component]?.attachments : source?.attachments;
      found.set(addressKey(address), chainItems((port.direction === 'output' ? store?.sources : store?.sinks)?.[end.port]));
    }
    return found;
  }
  const effectiveInterior = effectiveModel ? modelPath(effectiveModel, currentPath).owner.interior : interior;
  const effective = chains(effectiveInterior);
  /** The document the shown one's differences are from. */
  const comparedName = baseOf(saved.project.documents, model?.id);
  const compared = (() => {
    const parsed = comparedName && StoredModelDocumentSchema.safeParse(documentPayload(saved.project.documents, saved.composed, comparedName));
    if (!parsed || !parsed.success) return undefined;
    const reached = modelPath(parsed.data, currentPath);
    return reached.entries.length === currentPath.length ? reached.owner.interior : null;
  })();
  const ownChains = compared !== undefined ? chains(model ? modelPath(model.value, currentPath).owner.interior : undefined) : undefined;
  const comparedChains = compared ? chains(compared) : undefined;
  /** The attachment at `address` is a difference of the shown document: absent from, or other than, the one it is from. */
  function fromDifference(address: ModelAddress) {
    const element = address.element;
    if (!ownChains || element.kind !== 'attachment') return false;
    const owner = addressKey(at(address, element.parent));
    const item = ownChains.get(owner)?.find(({ id }) => id === element.id);
    const was = comparedChains?.get(owner)?.find(({ id }) => id === element.id);
    return !!item && (!was || canonicalJsonV2(was) !== canonicalJsonV2(item));
  }

  /** The mark of the difference at `address`; its Reset restores what the document or value changed. */
  function changeMark(address: ModelAddress): ChangeMarkProps | undefined {
    const shown = marked.get(addressKey(address));
    const from = shown?.value ? model?.id : shownChain[1];
    if (!shown || !from) return undefined;
    return {
      letter: changeLetters[shown.difference.change], tip: changeTip({ kind: 'base', name: labelOf(saved.project.documents, from) }),
      reset: editTopology ? () => {
        void apply(studioName('reset'), { op: 'reset_difference', address }, false);
      } : undefined,
    };
  }
  /** The marks of the ports whose connection a rewired wire or physical connection of the shown graph changed, by card. */
  const portChanges = new Map<string, Map<string, ChangeMarkProps>>();
  for (const { difference } of marked.values()) {
    if (difference.change !== 'rewired' || !inGraph(difference.address, graph)) continue;
    const element = difference.address.element;
    const current = element.kind === 'wire' ? drawnInterior?.wires?.[element.id]
      : element.kind === 'physical_connection' && 'connections' in (drawnInterior ?? {})
        ? (drawnInterior as { connections?: Record<string, typeof difference.previous> }).connections?.[element.id] : undefined;
    const mark = changeMark(difference.address);
    if (!current || !mark) continue;
    const previous = difference.previous;
    const ends = 'source' in current && 'source' in previous
      ? [[current.source, previous.source, 'output'], [current.target, previous.target, 'input']] as const
      : 'a' in current && 'a' in previous ? [[current.a, previous.a, 'physical'], [current.b, previous.b, 'physical']] as const : [];
    for (const [now, was, direction] of ends) {
      if (canonicalJsonV2(now) === canonicalJsonV2(was)) continue;
      const card = portChanges.get(idFor(now)) ?? new Map<string, ChangeMarkProps>();
      portChanges.set(idFor(now), card.set(`${direction}:${now.port}`, mark));
    }
  }
  /** The attachments a document or value removed from the wire at `owner`, drawn where they were. */
  function removedAttachments(owner: ModelAddress) {
    return removed.flatMap(({ address, definition }) => address.element.kind === 'attachment' &&
      addressKey(at(address, address.element.parent)) === addressKey(owner)
      ? [{ ...definition as Exclude<Attachment, 'id'>, id: address.element.id } as Attachment] : []);
  }

  /**
   * The signals outside the current composite that its Inputs card can bring in, at each level around it. Signals whose
   * names collide are numbered in the order their cards sit, left to right and top to bottom.
   */
  function outsideSignals() {
    if (!model) return [];
    const signals = currentPath.flatMap((excluded, depth) => {
      const outerPath = currentPath.slice(0, depth);
      const outerGraph = currentGraph(outerPath);
      const outer = modelPath(model.value, outerPath).owner;
      const ports = [
        ...boundaryPorts(outer.ports).filter(({ direction }) => direction === 'output'),
        ...Object.entries(outer.interior.components ?? {}).filter(([id]) => id !== excluded).flatMap(([id, component]) =>
          componentPorts(id, component, registry).filter(({ direction }) => direction === 'output')),
      ];
      return ports.flatMap((port) => {
        const source = wireEnd(port);
        if (source.owner !== 'inputs' && source.owner !== 'component') return [];
        const owner = source.owner === 'component' ? outer.interior.components?.[source.component]?.label : undefined;
        const card = at(outerGraph, source.owner === 'component' ? { kind: 'component', id: source.component } : { kind: 'inputs' });
        return [{
          key: `${depth}:${endKey(source)}`, source, outerPath, position: layout.position(card),
          label: [...modelPath(model.value, outerPath).entries.map(({ name }) => name),
            [owner, port.name].filter(Boolean).join('.')].join(' › '),
        }];
      });
    });
    const named = new Map<string, typeof signals>();
    for (const signal of signals) named.set(signal.label, [...named.get(signal.label) ?? [], signal]);
    for (const same of named.values()) {
      if (same.length < 2) continue;
      same.sort((a, b) => (a.position?.x ?? Infinity) - (b.position?.x ?? Infinity) || (a.position?.y ?? Infinity) - (b.position?.y ?? Infinity))
        .forEach((signal, index) => { signal.label = `${signal.label} · ${index + 1}`; });
    }
    return signals;
  }

  function move(nodes: ModelCard[]) {
    const placements = nodes.filter((node) => !node.data.locked)
      .map((node) => ({ address: node.data.address, position: node.position }));
    if (!placements.length) return;
    const moved = placements.map(({ address, position }) => [addressKey(address), position] as const);
    setHeld((prior) => new Map([...prior ?? [], ...moved]));
    void apply(studioName('moveCard'), { op: 'place_cards', placements }, false).finally(() => setHeld((prior) => {
      const rest = new Map(prior);
      for (const [key, position] of moved) if (rest.get(key) === position) rest.delete(key);
      return rest.size ? rest : undefined;
    }));
  }

  /** The card of a component whose add is pending: the card it will be, which cannot be wired, edited or selected. */
  function placingCard(item: Placing): ModelCard {
    const card = makeCard(item.id, objects.length, item.component);
    return {
      ...card, position: item.position, draggable: false, selectable: false, selected: false,
      initialWidth: 1, initialHeight: 1,
      data: {
        ...card.data, ports: componentPorts(item.id, item.component, registry), flipped: item.flipped, locked: true,
        selected: false, problem: undefined, portProblems: undefined, portVerdicts: undefined,
        onPort: () => {}, keyboardConnect: () => {}, rename: undefined, renaming: false, enter: undefined,
      },
    };
  }

  /** The type's short name and the value of its headline field, as the card's header shows them. */
  function leafHeadline(component: Extract<Component, { kind: 'leaf' }>) {
    const type = registry.get(component.type);
    if (!type) return shortName(component.type);
    const { name, field } = type.headline;
    const value = field ? component.fields?.[field] ?? type.default_params?.[field] : undefined;
    return typeof value === 'number' || typeof value === 'string' ? `${name} · ${value}` : name;
  }

  function makeCard(id: string, index: number, definition?: typeof objects[number][1], ghost = false): ModelCard {
    const address = at(graph, definition ? { kind: 'component', id } : { kind: id === inputCard ? 'inputs' : 'outputs' });
    const key = addressKey(address);
    const wasAt = (marked.get(key)?.difference as ModelRemovedElement | undefined)?.position;
    const name = definition?.label ?? studioName(id === inputCard ? 'inputs' : 'outputs');
    const headline = definition?.kind === 'leaf' ? leafHeadline(definition)
      : definition?.kind === 'composite' ? graphKind(definition) : undefined;
    const ports = portMap.get(id) ?? emptyPorts;
    const problem = ghost ? undefined : addressedProblems.get(definition ? key : addressKey(graph));
    const enter = !ghost && definition?.kind === 'composite' ? enterComposite(id).run : undefined;
    return {
      id, type: 'modelCard', ariaLabel: name,
      domAttributes: {
        'aria-description': problem,
        ...(enter && { onKeyDownCapture: (event: KeyboardEvent<HTMLElement>) => {
          if (event.target !== event.currentTarget || event.key !== 'Enter') return;
          event.preventDefault();
          event.stopPropagation();
          enter();
        } }),
      },
      position: held?.get(key) ?? ((unplaced && arranged?.get(id)) || cardPosition(address, () => ghost && wasAt ? wasAt : definition ? positionAt(index)
        : id === inputCard ? { x: 18, y: 38 } : outputsAt)),
      selected: !!definition && selectedIds.has(key),
      hidden: !!definition && awaitingText(address) && !landed.current.has(key),
      draggable: !ghost && editTopology && !locked && !pick,
      selectable: !!definition && !pick,
      data: {
        address, name, headline, help: definition ? componentHelp(definition) : id === inputCard ? 'inputs' : 'outputs', ports, collapsed: !!definition && collapsed, flipped: awaitingText(address) ? landed.current.get(key)?.flipped : layout.flipped(address),
        locked: ghost || locked || !editTopology, physicalConnections: !!physical, stacked: definition?.kind === 'composite',
        ghost, change: definition && changeMark(address), portChanges: portChanges.get(id),
        selected: !!definition && selectedIds.has(key),
        holdsSelection: definition?.kind === 'composite' && selected.some((item) =>
          currentPath.every((parent, offset) => item.composites[offset] === parent) && item.composites[currentPath.length] === id),
        problem,
        onPort: (port) => { if (!ghost && !port.taskSignal && !port.growing) select(at(graph, { kind: 'port', end: port.end })); },
        keyboardConnect,
        canPick: pick && model && !ghost ? (port) => pick.accepts({ kind: 'port', document: model.id, address: at(graph, { kind: 'port', end: port.end }), port }) : undefined,
        cancelPick: pick ? clear : undefined,
        pickPort: pick && model && !ghost ? (port) => { choosePick(state, { kind: 'port', document: model.id, address: at(graph, { kind: 'port', end: port.end }), port }); } : undefined,
        portVerdicts: ghost || !review ? undefined : new Map(ports.filter((port) => port.direction === 'input').map((port) => {
          const verdict = verdictOn(review.verdicts, port);
          return [portId(port), { offered: verdict?.reason === null, note: verdict?.reason ?? verdict?.problem ?? undefined }];
        })),
        previewPort: (port) => setPreviewTarget(port?.direction === 'input' ? endKey(wireEnd(port)) : undefined),
        portProblems: new Map(ports.flatMap((port) => {
          const reason = addressedProblems.get(addressKey(at(graph, { kind: 'port', end: port.end })))
            ?? (port.direction === 'input' ? targetProblems.get(endKey(wireEnd(port))) : undefined);
          return reason ? [[portId(port), reason] as const] : [];
        })),
        enter,
        renaming: !ghost && rename === key, endRename: () => setRename(undefined),
        rename: (name) => { void apply(studioName('rename'), { op: 'rename', address, name }).then((ok) => { if (ok) setRename(undefined); }); },
        addPort: !definition && id === inputCard && currentPath.length && editTopology && !locked ? setAddPort : undefined,
        addTerm: relate && !ghost && id !== inputCard ? (port) => {
          if (port.taskSignal || port.growing || port.direction === 'physical' || definition && port.direction !== 'output') return undefined;
          const portAddress = at(graph, { kind: 'port', end: port.end });
          const own = projectedPorts.get(addressKey(portAddress));
          const numeric = typeof own === 'object' && (own.base === 'real' || own.base === 'integer');
          const fields = numeric ? [] : readableFields.get(addressKey(portAddress)) ?? [];
          return (rect) => {
            if (fields.length <= 1) relateOn(portAddress, fields[0]?.address ?? portAddress);
            else setTermFields({ rect, port: portAddress, name: port.name, fields: fields.map(({ path, address }) => ({ label: [port.name, ...path].join('.'), address })) });
          };
        } : undefined,
        termAdded: termAdded ? (port) => addressKey(at(graph, { kind: 'port', end: port.end })) === termAdded : undefined,
        endTermAdded: () => setTermAdded(undefined),
      },
    };
  }

  const ghostCards = Object.entries(drawnInterior?.components ?? {}).filter(([id]) => !interior?.components?.[id])
    .map(([id, component]) => makeCard(id, objects.length, component, true));
  const nodes = [makeCard(inputCard, 0), ...objects.map(([id, component], index) => makeCard(id, index, component)),
    ...ghostCards, ...placed.map(placingCard), makeCard(outputCard, 0)];
  /** A connected physical port faces the cards it is connected to, so that no connection runs behind its own card. */
  {
    const place = new Map(nodes.map((node) => [node.id, node.position.x]));
    const pull = new Map<string, Map<string, number>>();
    const physicalConnections = (drawnInterior as Partial<PhysicalInterior> | undefined)?.connections ?? {};
    for (const { a, b } of Object.values(physicalConnections)) {
      for (const [self, other] of [[a, b], [b, a]] as const) {
        const card = idFor(self), across = idFor(other);
        const offset = (place.get(across) ?? 0) - (place.get(card) ?? 0);
        const ports = pull.get(card) ?? new Map<string, number>();
        pull.set(card, ports);
        const key = `physical:${self.port}`;
        ports.set(key, (ports.get(key) ?? 0) + Math.sign(offset));
      }
    }
    for (const node of nodes) {
      const ports = pull.get(node.id);
      if (ports) node.data.portSides = new Map([...ports].filter(([, sum]) => sum).map(([key, sum]) => [key, sum < 0 ? 'left' : 'right']));
    }
  }
  const bundled = new Map<string, ModelEdge>();
  /** The wires the connection being drawn would replace at the target it is over. */
  const previewed = previewTarget ? review?.verdicts.get(previewTarget) : undefined;
  const replacing = previewed?.reason === null ? previewed.replaced ?? [] : [];
  /** One incoming wire keeps its identity, attachments and waypoints with the new source; several are all displaced. */
  const keptWire = replacing.length === 1 && replacing[0].address.element.kind === 'wire' ? replacing[0].address.element.id : undefined;
  const displaced = new Map(replacing.length > 1
    ? replacing.map(({ address, attachments }) => [addressKey(address), new Set(attachments.map(addressKey))]) : []);
  const makeEdge = (id: string, from: Parameters<typeof idFor>[0] & { port: string },
    to: Parameters<typeof idFor>[0] & { port: string }, type: ModelEdge['type'], preview?: 'kept'): ModelEdge => {
    const isPhysical = type === 'physical';
    const address = at(graph, { kind: isPhysical ? 'physical_connection' : 'wire', id });
    const key = addressKey(address);
    const source = idFor(from);
    const target = idFor(to);
    const shownWire = wireName(from, to);
    const wireLabel = plainText(shownWire);
    const ghost = ghostKeys.has(key);
    const displacedAttachments = displaced.get(key);
    const attached = (list: readonly Attachment[], removedHere: boolean) => list.map((item) => ({
      id: item.id, label: attachmentName(item), mark: attachmentMark(item, projection.data?.delay_steps?.[addressKey(attachmentAddress(address, item.id))], projection.data?.step_seconds, timeUnit),
      description: item.kind === 'delay' && item.delay !== undefined ? `${item.delay} · ${wireLabel}`
        : item.kind === 'intervention' ? `${windowDescription(item, epochs)} · ${wireLabel}` : wireLabel,
      delay: item.kind === 'delay', select: () => select(attachmentAddress(address, item.id)),
      initial: item.kind === 'delay' && item.initial_source?.kind === 'wire' && item.initial_source.source
        ? {
          card: idFor(item.initial_source.source), handle: `output:${item.initial_source.source.port}`,
          name: plainText(endLabel(item.initial_source.source, ' · ')),
          // An Initial that reads the wire's own source needs no line: the wire already runs from it.
          drawn: selectedIds.has(addressKey(attachmentAddress(address, item.id)))
            && (idFor(item.initial_source.source) !== source || item.initial_source.source.port !== from.port),
        } : undefined,
      drag: !removedHere && !ghost && model && editTopology && !locked ? { document: model.id, address: attachmentAddress(address, item.id) } : undefined,
      ghost: removedHere || ghost || !!displacedAttachments?.has(addressKey(attachmentAddress(address, item.id))),
      change: changeMark(attachmentAddress(address, item.id)),
    }));
    const drawnWire = drawnInterior?.wires?.[id];
    return {
      id, source, target, type, ariaLabel: studioAccessibleName('wire', wireLabel),
      domAttributes: preview || displacedAttachments || holdsMissing(shownWire) ? {
        ...preview || displacedAttachments ? { 'data-preview': preview ?? 'displaced' } : {},
        ...holdsMissing(shownWire) ? { 'aria-invalid': true } : {},
      } as NonNullable<ModelEdge['domAttributes']> : undefined,
      selectable: !ghost || marked.has(key),
      sourceHandle: `${isPhysical ? 'physical' : 'output'}:${from.port}`,
      targetHandle: `${isPhysical ? 'physical' : 'input'}:${to.port}`,
      markerEnd: isPhysical ? undefined : { type: MarkerType.Arrow, width: 12, height: 12, color: 'var(--text-muted)' },
      selected: selectedIds.has(key),
      data: {
        address, selected: selectedIds.has(key), waypoints: layout.waypoints(address), problem: ghost ? undefined : addressedProblems.get(key),
        ghost: ghost || !!displacedAttachments, change: marked.get(key)?.difference.change === 'rewired' ? undefined : changeMark(address),
        moveWaypoint: !ghost && editTopology && !locked ? (index, point) => {
          route(address, (layout.waypoints(address) ?? []).map((previous, offset) => offset === index ? point : previous), 'Move Waypoint');
        } : undefined,
        attachments: ghost ? attached(chainItems(drawnWire?.attachments), true)
          : [...attached(effective.get(key) ?? [], false), ...attached(removedAttachments(address), true)],
      },
    };
  };
  const connections = [
    ...Object.entries(drawnInterior?.wires ?? {}).map(([id, wire]) => id === keptWire && review
      ? makeEdge(id, review.source.end, wire.target, 'signal', 'kept') : makeEdge(id, wire.source, wire.target, 'signal')),
    ...('connections' in (drawnInterior ?? {}) ? Object.entries((drawnInterior as { connections?: Record<string, { a: Parameters<typeof makeEdge>[1]; b: Parameters<typeof makeEdge>[2] }> }).connections ?? {})
      .map(([id, connection]) => makeEdge(id, connection.a, connection.b, 'physical')) : []),
  ];
  const edges = connections.flatMap((edge) => {
    if (!collapsed || edge.source === edge.target || edge.source.startsWith('@') || edge.target.startsWith('@')) return [edge];
    const endpoints = edge.type === 'physical' ? [edge.source, edge.target].sort() : [edge.source, edge.target];
    const key = JSON.stringify([edge.type, ...endpoints]);
    const representative = bundled.get(key);
    if (!representative) {
      bundled.set(key, edge);
      return [edge];
    }
    if (representative.data) representative.data.bundleCount = (representative.data.bundleCount ?? 1) + 1;
    return [];
  });

  const element = selection?.element;
  const component = element?.kind === 'component' ? interior?.components?.[element.id] : undefined;
  const port = element?.kind === 'port' ? portMap.get(idFor(element.end))?.find((item) =>
    addressKey(at(graph, { kind: 'port', end: item.end })) === addressKey(selection!)) : undefined;
  const attachmentOwner = element?.kind === 'attachment' && selection ? at(selection, element.parent) : undefined;
  const attachment = element?.kind === 'attachment' && attachmentOwner
    ? effective.get(addressKey(attachmentOwner))?.find(({ id }) => id === element.id) : undefined;
  const ownerAddress = selection && (element?.kind === 'wire' || element?.kind === 'port') ? selection : attachmentOwner;
  const chain = ownerAddress && effective.get(addressKey(ownerAddress));
  function isAuthored(address: ModelAddress) {
    return fromDifference(address);
  }
  async function updateAttachment(address: ModelAddress, item: Attachment) {
    const difference = { op: 'change', address, attachment: storedAttachment(item) } as const;
    if (evaluate) return applyEvaluate(attachmentName(item), difference, true);
    return (await attempt(attachmentName(item), { op: 'set_attachment', difference }, false))?.reason;
  }
  function addAttachment(address: ModelAddress, kind: Attachment['kind']) {
    const list = effective.get(addressKey(address)) ?? [];
    const id = modelMemberKey();
    // A new delay's time and a new intervention's operands are the Service's defaults.
    const item: Attachment = kind === 'delay' ? { id, kind }
      : kind === 'hold' ? { id, kind }
      : kind === 'intervention' ? { id, kind, operation: 'scale' }
      : { id, kind, label: port?.name ?? 'Probe' };
    const difference = { op: 'add', address: attachmentAddress(address, id), after: list.at(-1)?.id ?? null, attachment: storedAttachment(item) } as const;
    if (evaluate) void applyEvaluate(studioAccessibleName('add', attachmentName(item)), difference);
    else void apply(studioAccessibleName('add', attachmentName(item)), { op: 'set_attachment', difference });
  }
  function removeAttachment(address: ModelAddress) {
    if (evaluate) void applyEvaluate(studioName('removeAttachment'), { op: 'remove', address });
    else void apply(studioName('removeAttachment'), { op: 'delete', selection: [address] });
  }
  /** Arms the crosshair to fill `source` with the signal of an output or an Input of the graph that holds it. */
  function armSource(owner: ModelAddress, source: AttachmentSource) {
    if (!model || !source.set) return;
    const set = source.set;
    state.setState({ pick: {
      accepts: (target) => target.kind === 'port' && target.document === model.id && inGraph(target.address, owner) &&
        target.port.direction === 'output' && !target.port.taskSignal && !target.port.growing &&
        (target.port.end.owner === 'component' || target.port.end.owner === 'inputs'),
      choose: (target) => { if (target.kind === 'port') void set({ kind: 'wire', port: target.address }); },
    } });
  }
  /** Operand `name`'s default for the operation of intervention `item` at `address`, as the Service gives it. */
  async function operandDefault(address: ModelAddress, item: Attachment, name: string) {
    const operation = item.kind === 'intervention' && operationOf(item);
    if (!projectionBody || !operation || address.element.kind !== 'attachment') return undefined;
    const { operands } = await call('readModelAttachmentDefaults', {
      ...projectionBody, owner: at(address, address.element.parent), operation,
    }, { project: saved.project_id, signal: editor.signal });
    return operands[name] && readSource(graph, operands[name]);
  }
  function attachmentCommands(address: ModelAddress) {
    const wire = address.element.kind === 'wire';
    const source = address.element.kind === 'port' &&
      (address.element.end.owner === 'inputs' || address.element.end.owner === 'component' && address.element.end.direction === 'output');
    const signalPort = address.element.kind === 'port' &&
      (address.element.end.owner !== 'component' || address.element.end.direction !== 'physical') &&
      address.element.end.owner !== 'boundary';
    if (!(wire || signalPort) || !(editTopology || canEvaluate)) return [];
    return [
      ...(wire && editTopology ? [bindStudioCommand('addDelay', () => addAttachment(address, 'delay'), { instance: addressKey(address) }),
        bindStudioCommand('addHold', () => addAttachment(address, 'hold'), { instance: addressKey(address) })] : []),
      ...(wire || source ? [bindStudioCommand('addIntervention', () => addAttachment(address, 'intervention'), { instance: addressKey(address) })] : []),
      bindStudioCommand('addProbe', () => addAttachment(address, 'probe'), { instance: addressKey(address) }),
    ];
  }

  const componentsOnly = selectedHere.length > 0 && selectedHere.every((item) => item.element.kind === 'component');
  /** Why the selected composite cannot be ungrouped, null when it can; undefined when nothing it reads says. */
  const ungrouping = component?.kind === 'composite' && selection
    ? projection.data?.ungroup?.find(({ address }) => addressKey(address) === addressKey(selection))?.reason : undefined;
  const viewportCommands = canvasViewportCommands(() => viewport.current, !!model);
  const collapse = bindStudioCommand('collapseAll', () => {
    void apply(studioName(collapsed ? 'expandAll' : 'collapseAll'), { op: 'collapse_graph', graph, collapsed: !collapsed }, false);
  }, { name: collapsed ? 'expandAll' : 'collapseAll', enabled: editTopology });
  const arrangeGraph = bindStudioCommand('arrange', async () => {
    const places = await arrange();
    if (!places) return;
    const rerouted = Object.keys(interior?.wires ?? {}).map((id) => at(graph, { kind: 'wire', id }))
      .filter((address) => layout.waypoints(address)?.length);
    void apply(studioName('arrange'), { op: 'place_cards', placements: placements(places), rerouted }, false);
  }, { enabled: editTopology && !locked && !!toArrange });
  const lock = bindStudioCommand('lock', () => setLocked((current) => !current), {
    name: locked ? 'unlock' : 'lock', enabled: editTopology,
  });
  const types = bindStudioCommand('portTypes', () => setTypesShown((current) => !current));
  const leave = currentPath.length ? bindStudioCommand('leave', () => go(currentPath.slice(0, -1))) : undefined;
  const attachmentsForSelection = ownerAddress && !attachment ? attachmentCommands(ownerAddress) : [];
  function topologyCommands(address: ModelAddress, point = cursor.current) {
    const targetElement = address.element;
    if (targetElement.kind === 'component') return [
      bindStudioCommand('flip', () => {
        const card = nodes.find((node) => addressKey(node.data.address) === addressKey(address));
        void apply(studioName('flip'), { op: 'place_cards', placements: [{ address, flipped: !card?.data.flipped }] }, false);
      }, { enabled: editTopology, instance: addressKey(address) }),
      ...(interior?.components?.[targetElement.id]?.kind === 'composite' ? [enterComposite(targetElement.id)] : []),
    ];
    if (targetElement.kind !== 'wire') return [];
    const routePoints = layout.waypoints(address) ?? [];
    return [
      bindStudioCommand('addWaypoint', () => {
        if (point) {
          route(address, [...routePoints, point], studioName('addWaypoint'));
          return;
        }
        const edge = connections.find((item) => item.id === targetElement.id);
        const source = nodes.find(({ id }) => id === edge?.source);
        const target = nodes.find(({ id }) => id === edge?.target);
        if (!source || !target) return;
        route(address, [...routePoints, {
          x: (source.position.x + target.position.x) / 2 + 90,
          y: (source.position.y + target.position.y) / 2 + 32,
        }], studioName('addWaypoint'));
      }, { enabled: editTopology, instance: addressKey(address) }),
      bindStudioCommand('removeWaypoint', () => {
        route(address, routePoints.slice(0, -1), studioName('removeWaypoint'));
      }, { enabled: editTopology && routePoints.length > 0, instance: addressKey(address) }),
    ];
  }
  const commands = [
    bindStudioCommand('addComponent', () => openSearch(), { enabled: editTopology && (registryQuery.isPending || entries.length > 0) }),
    ...(port?.direction === 'output' ? [bindStudioCommand('connectPorts', () => keyboardConnect(port),
      { enabled: editTopology && !locked })] : []),
    bindStudioCommand('modelSelectAll', () => setSelection(
      objects.map(([id]) => at(graph, { kind: 'component', id })),
    ), { enabled: !!objects.length }),
    bindStudioCommand('modelRemove', () => {
      if (selection?.element.kind === 'attachment') removeAttachment(selection);
      else void apply(studioName('modelRemove'), { op: 'delete', selection: [...selectedHere] });
    }, { enabled: selectedHere.length > 0 && (editTopology || canEvaluate && !!attachment) }),
    bindStudioCommand('modelRename', () => { if (selection) setRename(addressKey(selection)); }, { enabled: editTopology && !!component }),
    bindStudioCommand('modelDuplicate', () => void apply(studioName('modelDuplicate'), { op: 'duplicate', selection: [...selectedHere] }),
      { enabled: editTopology && componentsOnly }),
    bindStudioCommand('modelGroup', () => void apply(studioName('modelGroup'), { op: 'group', selection: [...selectedHere], name: studioName('modelGroup') }),
      { enabled: editTopology && componentsOnly && !physical }),
    bindStudioCommand('modelUngroup', () => { if (selection) void apply(studioName('modelUngroup'), { op: 'ungroup', address: selection }); },
      { enabled: editTopology && ungrouping === null, reason: editTopology && ungrouping ? ungrouping : undefined }),
    bindStudioCommand('modelCopy', () => void apply(studioName('modelCopy'), { op: 'copy', selection: [...selectedHere] }, false),
      { enabled: editTopology && componentsOnly }),
    bindStudioCommand('modelCut', () => void apply(studioName('modelCut'), { op: 'cut', selection: [...selectedHere] }),
      { enabled: editTopology && componentsOnly }),
    bindStudioCommand('modelPaste', () => { if (clipboard) void apply(studioName('modelPaste'), { op: 'paste', graph, clipboard }); },
      { enabled: editTopology && !!clipboard && (!!physical || !Object.keys(clipboard.connections).length) }),
    ...attachmentsForSelection,
    ...(selection ? topologyCommands(selection) : []),
    ...(leave ? [leave] : []),
    collapse, arrangeGraph, lock, types,
    ...viewportCommands,
  ];
  function contextual(event: MouseEvent, address: ModelAddress, point: ModelPosition) {
    if (address.element.kind === 'inputs' || address.element.kind === 'outputs' || isGhost(address)) return;
    event.preventDefault();
    event.stopPropagation();
    if (!selectedIds.has(addressKey(address))) select(address);
    setMenu({ address, x: event.clientX, y: event.clientY, point });
  }
  const fieldEditing = editTopology || canEvaluate;
  function rawChange(address: ModelAddress): FieldChange | undefined {
    if (!fieldEditing) return undefined;
    return async (path, value) => {
      const difference = { op: 'set_field', address: fieldAddress(address, ...path), value } as const;
      if (evaluate) return applyEvaluate(studioName('setValue'), difference, true);
      return (await attempt(studioName('setValue'), difference, false))?.reason;
    };
  }
  /** The name of a wire end: its owner's and its port's, each marked missing when the drawn graph lacks it. */
  function endLabel(end: { owner: string; component?: string; port: string }, separator = '.'): ShownText {
    const port = portMap.get(idFor(end))?.find((candidate) => candidate.end.port === end.port);
    const component = end.owner === 'component' ? drawnInterior?.components?.[end.component!] : undefined;
    const owner = end.owner === 'component' ? component ? component.label : { missing: end.component! }
      : studioName(end.owner === 'outputs' ? 'outputs' : 'inputs');
    return joinText([owner, referentName(port, end.port)], separator);
  }
  function wireName(source: Parameters<typeof endLabel>[0], target: Parameters<typeof endLabel>[0]): ShownText {
    return joinText([endLabel(source), endLabel(target)], ' → ');
  }
  const selectionKeys = selectedHere.map(addressKey);
  function attachmentRows(rows: readonly { owner: ModelAddress; item: Attachment; port?: string }[]) {
    if (!rows.length) return null;
    const byKey = new Map(rows.map((row) => [addressKey(attachmentAddress(row.owner, row.item.id)), row]));
    const nodes: TreeNode[] = [...byKey].map(([id, { owner, item, port }]) => ({
      id, name: attachmentName(item) + (isAuthored(attachmentAddress(owner, item.id)) ? ' ◇' : ''),
      detail: port, trailing: <span>{attachmentMark(item, projection.data?.delay_steps?.[addressKey(attachmentAddress(owner, item.id))], projection.data?.step_seconds, timeUnit)}</span>,
    }));
    return <Tree aria-label={studioName('attachment')} nodes={nodes} selected={selectionKeys.filter((key) => byKey.has(key))}
      onSelectedChange={(ids) => {
        const row = ids.length ? byKey.get(ids.at(-1)!) : undefined;
        if (row) select(attachmentAddress(row.owner, row.item.id));
      }} />;
  }
  function addRow(groups: readonly { label?: string; commands: ReturnType<typeof attachmentCommands> }[]) {
    const shown = groups.filter(({ commands }) => commands.length);
    if (!shown.length) return null;
    const items = (commands: ReturnType<typeof attachmentCommands>) => commands.map((command) =>
      <MenuItem key={command.id} {...commandAttributes(command)} onClick={command.run}>{command.label}</MenuItem>);
    return <InspectorAddRow {...studioLabel('addAttachment')}>
      {shown.map(({ label, commands }, index) => label
        ? <MenuGroup key={index}><MenuGroupLabel>{label}</MenuGroupLabel>{items(commands)}</MenuGroup>
        : items(commands))}
    </InspectorAddRow>;
  }
  // A field is keyed by the field it shows, never by where its value came from: when the projection takes over a
  // field first drawn from the raw document, the same instance stays, with any draft typed meanwhile.
  const rows = (scope: string, models: readonly FieldModel[]) =>
    models.map((field) => <ValueField key={JSON.stringify([scope, field.id.split('.').at(-1)])} model={field} />);
  const fields = (raw: readonly FieldModel[]) => rows(fieldScope, [...projectedFields, ...raw]);
  const fieldRegion = fieldBodies.length > 0 && <StudioRegion state={studioReadState(
    'field', fieldsData, fieldsError, () => { for (const query of fieldQueries) void query.refetch(); },
  )} />;
  const definitionOf = (item: Component | undefined) => item?.kind === 'leaf' ? registry.get(item.type) : undefined;
  const typeOf = (item: Component) => item.kind === 'composite' ? graphKind(item)
    : shortName(definitionOf(item)?.name ?? item.type);
  /** A component's title and type lines, each with the help of what declares it. */
  const componentTitle = (item: Component) => {
    const help = helpAttributes(componentHelp(item));
    const type = typeOf(item);
    return { name: <span {...help}>{item.label}</span>, type: type === item.label ? undefined : <span {...help}>{type}</span> };
  };
  const components = componentsOnly ? selectedHere.flatMap((address) => {
    const item = address.element.kind === 'component' ? interior?.components?.[address.element.id] : undefined;
    return item ? [{ address, item }] : [];
  }) : [];

  function componentInspector(address: ModelAddress, item: Component) {
    const signalPorts = (portMap.get(address.element.kind === 'component' ? address.element.id : '') ?? [])
      .filter((candidate) => candidate.direction !== 'physical' && !candidate.taskSignal && !candidate.growing);
    const ports = signalPorts.map((candidate) => ({ port: candidate, address: at(graph, { kind: 'port', end: candidate.end }) }));
    const attached = ports.flatMap(({ port: candidate, address: owner }) =>
      (effective.get(addressKey(owner)) ?? []).map((entry) => ({ owner, item: entry, port: candidate.name })));
    const add = addRow(ports.map(({ port: candidate, address: owner }) => ({ label: candidate.name, commands: attachmentCommands(owner) })));
    const parent = address.composites.length && owner && 'label' in owner ? owner : undefined;
    const exposure = parent && rawField({
      id: 'exposed', label: studioFormat('showOn', { name: parent.label }), type: { kind: 'boolean' }, value: item.exposed ?? false,
      change: editTopology && !evaluate ? async (value) => (await attempt(studioFormat('showOn', { name: parent.label }), {
        op: 'set_field', address: fieldAddress(address, 'exposed'), value: value === true,
      }, false))?.reason : undefined,
    });
    const density = densityOf(address);
    return <Inspector {...componentTitle(item)}
      attachments={(attached.length || add) && <>{attachmentRows(attached)}{add}</>}>
      {fieldRegion}
      {fields(componentFields(item, definitionOf(item), rawChange(address), projectedNames,
        wiredPorts(interior?.wires, address.element.kind === 'component' ? address.element.id : '')))}
      {density && <DensityStrip density={density} label={item.label} />}
      {exposure && rows(addressKey(address), [exposure])}
      {item.kind === 'composite' && memberSections(address, item)}
    </Inspector>;
  }

  /** The parameters of the members `composite` exposes, under each member's label, at the members' own addresses. */
  function memberSections(address: ModelAddress, composite: Extract<Component, { kind: 'composite' }>): ReactNode {
    const inside = [...address.composites, address.element.kind === 'component' ? address.element.id : ''];
    return Object.entries(composite.interior.components ?? {}).filter(([, member]) => member.exposed).map(([id, member]) => {
      const memberAddress = at(currentGraph(inside), { kind: 'component', id });
      const projected = memberFields(memberAddress);
      const names = new Set(projected.map((field) => field.id.split('.').at(-1)!));
      const heading = `${fieldScope}-member-${addressKey(memberAddress)}`;
      const density = densityOf(memberAddress);
      return <section key={id} aria-labelledby={heading} data-member={id} className="grid gap-1 border-t border-shell-divider pt-1">
        <span id={heading} className="text-xs text-shell-muted" {...helpAttributes(componentHelp(member))}>{member.label}</span>
        {rows(addressKey(memberAddress), [...projected, ...componentFields(member, definitionOf(member), rawChange(memberAddress), names,
          wiredPorts(composite.interior.wires, id))])}
        {density && <DensityStrip density={density} label={member.label} />}
        {member.kind === 'composite' && memberSections(memberAddress, member)}
      </section>;
    });
  }

  function attachmentInspector(address: ModelAddress, item: Attachment) {
    const change = fieldEditing ? (next: Attachment) => updateAttachment(address, next) : undefined;
    const byId = new Map(projectedFields.map((field) => [field.id, field]));
    const sources = attachmentSources(item, graph, change);
    const sourceRows = sources.map((source) => {
      const { read } = source;
      const linked: ShownText | undefined = read.kind === 'task' ? variableRef(read.variable)
        : read.kind === 'wire' ? read.port?.element.kind === 'port' ? endLabel(read.port.element.end) : '' : undefined;
      const field = byId.get(source.field) ?? sourceValueField(source);
      const set = source.set;
      return <AttachmentSourceRow key={JSON.stringify([addressKey(address), source.id, read.kind])} label={source.label} help={source.help} field={field}
        linked={linked} variables={variables} choose={set && ((variable) => void set({ kind: 'task', variable }))}
        pick={set && editTopology ? () => armSource(address, source) : undefined}
        clear={set && (source.clear ?? (async () => {
          const value = await operandDefault(address, item, source.id);
          if (value) await set(value);
        }))} />;
    });
    const consumed = new Set(sources.map(({ field }) => field));
    const ownFields = projectedFields.filter(({ id }) => !consumed.has(id) && !id.startsWith('window.'));
    const windowLabel = `${fieldScope}-window`;
    const window = item.kind === 'intervention' && <div className="grid gap-1">
      <span id={windowLabel} className="text-xs text-shell-muted"><StudioName id="window" /></span>
      <WindowEditor window={item.window} labelId={windowLabel} host={interventionWindow({
        item, epochs, change,
        projected: (site) => byId.get(['window', ...site].join('.')),
      })} />
    </div>;
    const order = canEvaluate && chain && chain.length > 1 && isAuthored(address) ? [rawField({
      id: 'after', ...studioLabel('after'), value: chain[chain.indexOf(item) - 1]?.id ?? sourceAttachment,
      type: { kind: 'choice', options: [{ value: sourceAttachment, ...studioLabel('source') },
        ...chain.filter((entry) => entry.id !== item.id).map((entry) => ({ value: entry.id, label: attachmentName(entry) }))] },
      change: (after) => applyEvaluate('Move Attachment',
        { op: 'change', address, attachment: storedAttachment(item), after: after === sourceAttachment ? null : String(after) }, true),
    })] : [];
    return <Inspector name={<AttachmentTitle item={item} />}>
      {fieldRegion}
      {rows(fieldScope, [...ownFields, ...attachmentFields(item, change, projectedNames)])}
      {sourceRows}
      {window}
      {rows(addressKey(address), order)}
    </Inspector>;
  }

  function ownerInspector(address: ModelAddress) {
    const list = effective.get(addressKey(address)) ?? [];
    const add = addRow([{ commands: attachmentCommands(address) }]);
    const attachmentsShown = (list.length || add) && <>{attachmentRows(list.map((item) => ({ owner: address, item })))}{add}</>;
    if (address.element.kind === 'port' && port) {
      const rename = editTopology && port.end.owner !== 'component' ? rawField({
        id: 'name', ...studioLabel('name'), type: { kind: 'string' }, value: port.name,
        change: async (name) => String(name).trim()
          ? (await attempt(studioName('rename'), { op: 'rename', address, name: String(name).trim() }, false))?.reason
          : studioReason('takesText', studioName('name')),
      }) : undefined;
      const reason = addressedProblems.get(addressKey(address))
        ?? (port.direction === 'input' ? targetProblems.get(endKey(wireEnd(port))) : undefined);
      const type = portTypeLabel(port);
      return <Inspector name={<span data-port-name {...helpAttributes(port.help)}>{port.name}</span>} type={type !== port.name ? type : undefined} attachments={attachmentsShown}>
        {reason && <MentionRow name={port.name} detail={reason} placeShown={false} />}
        {rename && rows(addressKey(address), [rename])}
      </Inspector>;
    }
    const wire = address.element.kind === 'wire' ? interior?.wires?.[address.element.id] : undefined;
    const reason = addressedProblems.get(addressKey(address));
    return <Inspector name={wire ? <Shown text={wireName(wire.source, wire.target)} /> : <StudioName id="wire" />}
      type={wire ? <StudioName id="wire" /> : undefined} attachments={attachmentsShown}>
      {reason && <MentionRow name={studioName('wire')} detail={reason} placeShown={false} />}
    </Inspector>;
  }

  /** What a removed element was, read-only. */
  function ghostInspector(address: ModelAddress) {
    const element = address.element;
    const scope = addressKey(address);
    if (element.kind === 'component') {
      const item = drawnInterior?.components?.[element.id];
      return item && <Inspector {...componentTitle(item)}>
        {rows(scope, componentFields(item, definitionOf(item), undefined, noNames))}
      </Inspector>;
    }
    if (element.kind === 'attachment') {
      const owner = at(address, element.parent);
      const item = [...removedAttachments(owner), ...owner.element.kind === 'wire'
        ? chainItems(drawnInterior?.wires?.[owner.element.id]?.attachments) : []].find(({ id }) => id === element.id);
      return item && <Inspector name={<AttachmentTitle item={item} />}>{rows(scope, attachmentFields(item, undefined, noNames))}</Inspector>;
    }
    const ends = element.kind === 'wire' ? drawnInterior?.wires?.[element.id] : undefined;
    return <Inspector name={ends ? <Shown text={wireName(ends.source, ends.target)} /> : <StudioName id="wire" />} type={ends ? <StudioName id="wire" /> : undefined} />;
  }

  const inspector = libraryItem ? <Inspector name={libraryItem.name}
    type={<span {...helpAttributes(libraryItem.groupHelp)}>{libraryItem.group}</span>}>
    {!libraryItem.equations && <HelpText id={declarationHelpId(libraryItem.definition.name)} />}
    {editTopology && <Button className="justify-self-start" onClick={() => add(libraryItem)}>{studioAccessibleName('add', libraryItem.name)}</Button>}
  </Inspector> : !model ? null
    : components.length > 1 ? <Inspector name={<span {...helpAttributes('components')}>
      {studioFormat('elementCount', { count: components.length, name: studioName('components').toLowerCase() })}
    </span>}>
      {fieldRegion}
      {fields(sharedFields(components.map(({ address, item }) =>
        componentFields(item, definitionOf(item), rawChange(address), projectedNames))))}
    </Inspector>
    : ghostSelection && !selection ? ghostInspector(ghostSelection)
    : component && selection ? componentInspector(selection, component)
    : attachment && selection ? attachmentInspector(selection, attachment)
    : ownerAddress ? ownerInspector(ownerAddress)
    : <Inspector name={resolved?.entries.at(-1)?.name ?? labelOf(saved.project.documents, model.id)}
      type={currentPath.length ? undefined : <StudioName id="model" />}>
      {fieldRegion}
      {fields(projectedFields.length ? [] : modelFields(model.value,
        editTopology && !fieldBodies.length && !currentPath.length
          ? async (path, value) => (await attempt(studioName('step'), {
            op: 'set_field', address: fieldAddress(graph, ...path), value,
          }, false))?.reason : undefined))}
    </Inspector>;

  const outlineTrees = useRef(new Map<OutlineGroup, TreeHandle>());
  const problemCount = (address: ModelAddress) => modelProblems.filter((item) => holds(address, item.address)).length;
  const entryChanges = useMemo(() => (entry?.projected?.changes ?? []).flatMap((change): OutlineChange[] => {
    // A change of training has no part of the Model to stand beside.
    if (!change.address) return [];
    const { element } = change.address;
    const address = element.kind === 'field' ? at(change.address, element.parent) : change.address;
    const parts = [...change.attachment ? [studioName(change.attachment as StudioNameId)] : [], change.name,
      ...change.field?.length ? [change.field.join('.')] : []];
    return [{ address, name: parts.join(' · '), trailing: <span className="flex shrink-0 items-center gap-1">
      {change.between_runs && <span className="text-shell-muted"><StudioName id="betweenRuns" /></span>}
      {change.problem && <FieldProblem reason={change.problem} />}
      <ChangeMark letter={entryLetters[change.mark]} tip={studioName(change.mark)} />
    </span> }];
  }), [entry?.projected]);
  const outline = drawnModel && model && modelOutline({
    changes: entryChanges,
    model: drawnModel, effective: drawnEffective ?? undefined, registry, removed: (address) => isGhostAnywhere(address),
    attachmentName: (item, address) => attachmentName(item) + (isAuthored(address) ? ' ◇' : ''),
    trailing: (address) => {
      const count = problemCount(address);
      const change = changeMark(address);
      if (!count) return change && <ChangeMark {...change} />;
      return <Button variant="ghost" size="mark" className="gap-0.5 text-shell-status-failure"
        aria-label={studioAccessibleName('problems', count)} onClick={(event) => {
          event.stopPropagation();
          openProblems?.(address, event.currentTarget);
        }}><TriangleAlert aria-hidden /><span className="tabular-nums">{count}</span></Button>;
    },
  });
  const outlineTree = (id: string) => {
    const group = outline?.groupOf.get(id);
    return group && outlineTrees.current.get(group);
  };
  const outlineRow = (address: ModelAddress): string | undefined => {
    const key = addressKey(address);
    if (outline?.addresses.has(key)) return key;
    const element = address.element;
    if (element.kind === 'field' || element.kind === 'attachment') return outlineRow(at(address, element.parent));
    if (element.kind === 'port' && element.end.owner === 'component') return outlineRow(at(address, { kind: 'component', id: element.end.component }));
    const parent = address.composites.at(-1);
    return parent ? outlineRow({ ...address, composites: address.composites.slice(0, -1), element: { kind: 'component', id: parent } }) : undefined;
  };
  const pathKey = currentPath.join('\u0000');
  useEffect(() => {
    const id = currentPath.at(-1);
    if (!id) return;
    const row = addressKey({ ...graph, composites: currentPath.slice(0, -1), element: { kind: 'component', id } });
    outlineTree(row)?.open(row);
  }, [pathKey, !!outline]);
  const outlineCommands = (address: ModelAddress) => [
    ...commands.filter((command) => command.id.startsWith('model')).map((command) => command.id === 'modelRename'
      ? { ...command, run: () => { const row = addressKey(address); outlineTree(row)?.rename(row); } } : command),
    ...topologyCommands(address), ...attachmentCommands(address),
  ].filter((command) => command.enabled || command.reason !== undefined);

  return {
    documentId: model?.id,
    refusal: refused ?? (unfit && studioProblemDetail(unfit)),
    path: model && (!!entry || !!resolved?.entries.length || readOnly && !editTopology) && <>
      {entry && <span className="flex min-w-0 items-center gap-1" data-entry-scope>
        <span className="min-w-0 truncate">{entry.set} › {entry.label}</span>
        <IconButton {...studioLabel('leaveEntry')} icon={<X />} onClick={entry.leave} />
      </span>}
      {!!resolved?.entries.length && <nav className="flex min-w-0 items-center gap-1" aria-label={studioName('modelPath')}>
        <IconButton {...studioLabel('modelRoot')} icon={<House />} onClick={() => go([])} />
        {resolved.entries.map(({ id, name }, index) => <Button key={id} variant="ghost"
          onClick={() => go(currentPath.slice(0, index + 1))}>› {name}</Button>)}
      </nav>}
      {!entry && readOnly && !editTopology && <span className="min-w-0 truncate text-sm text-shell-muted" data-model-read-only>
        {readOnly.kind === 'leavesOut'
          ? studioFormatParts('structureReadOnlyLeavesOut', {
            step: <Button variant="bare" size="content" className="hover:underline" onClick={readOnly.restore}>
              {readOnly.left.length === 1 ? readOnly.left[0] : studioFormat('stepCount', { count: readOnly.left.length })}
            </Button>,
          }).map((part, index) => <Fragment key={index}>{part}</Fragment>)
          : readOnly.step
            ? studioFormatParts(canEditField ? 'structureReadOnlyIn' : 'readOnlyIn', {
              step: <Button variant="bare" size="content" className="hover:underline"
                onClick={readOnly.step.select}>{readOnly.step.label}</Button>,
            }).map((part, index) => <Fragment key={index}>{part}</Fragment>)
            : studioFormat(canEditField ? 'structureReadOnly' : 'readOnly')}
      </span>}
    </>,
    body: model ? <div className="flex h-full min-h-0 flex-col" onKeyDown={(event) => {
      if (event.key === 'Escape' && (pick || drawingGesture)) {
        event.stopPropagation();
        clear();
      }
    }}>
      {(issue && !issue.address || problem) && <p className="px-2 text-sm" role="alert">
        {issue && !issue.address ? issue.reason : problem?.reason}
      </p>}
      {evaluate && !refused && <StudioRegion state={studioReadState(
        'model', attachments.data, attachments.error, () => { void attachments.refetch(); },
      )} />}
      {(!projected || !evaluate && projection.error) && <StudioRegion state={studioReadState(
        'model', projection.data, projection.error, () => { void projection.refetch(); },
      )} />}
      {projected && <div ref={canvasArea} className="min-h-0 flex-1">
        <ModelCanvas key={mountKey} nodes={nodes} edges={edges} physical={!!physical} locked={locked} canEdit={editTopology}
          collapsed={collapsed} viewportRef={viewport} collapse={collapse} lock={lock} arrange={arrangeGraph} types={types} typesShown={typesShown}
          viewportCommands={viewportCommands} arranging={unplaced && !arranged} onMeasure={(cards, aspectRatio) => setMeasured({ cards, aspectRatio })}
          onCanvasPoint={(point) => { cursor.current = point; }}
          onSearch={openSearch} onNode={(node, extend) => {
            if (!pick && node.data.address.element.kind === 'component') select(node.data.address, extend);
          }} onEdge={(edge) => { if (!pick && edge.data && edge.selectable !== false) select(edge.data.address); }}
          onClear={clear} onBox={(cards) => setSelection(
            cards.filter((node) => node.data.address.element.kind === 'component').map((node) => node.data.address),
          )} onMove={move} onContext={contextual} onConnectStart={connectStart} onConnect={connect}
          onConnectHover={(node, handle) => {
            const port = handle ? portAt(node, handle) : undefined;
            setPreviewTarget(port?.direction === 'input' ? endKey(wireEnd(port)) : undefined);
          }}
          onConnectEnd={(point, valid, empty) => {
            const searching = !valid && empty && dragSource.current?.direction === 'output' && !dragSource.current.taskSignal;
            setPreviewTarget(undefined);
            if (searching) openSearch(point, dragSource.current);
            else if (!droppedBeforeReview.current) endDrawing();
            droppedBeforeReview.current = false;
            dragSource.current = undefined;
          }} libraryCarry={editTopology && !locked ? componentCarry : undefined}
          previewLibrary={(type, point, edge, reversed) => {
            const entry = entryOf.get(type);
            if (!model || !entry) return undefined;
            const kind = edge?.data?.address.element.kind;
            const signal = kind === 'wire' ? insertion(entry, edge!, carriedCard) : undefined;
            const conserving = kind === 'physical_connection' ? physicalInsertion(entry, edge!, carriedCard) : undefined;
            const ends = signal ? [signal.input, signal.output] : conserving ? [conserving.a, conserving.b] : undefined;
            const card = placingCard({ document: model.id, graph: graphId, id: carriedCard, component: drawn(entry), position: point,
              flipped: !!ends && reversed });
            if (!edge || !ends) return { cards: [card], wires: [] };
            const into = (id: string, source: string, sourceHandle: string | null | undefined, target: string,
              targetHandle: string | null | undefined): ModelEdge => ({
              id, source, sourceHandle, target, targetHandle, type: edge.type, markerEnd: edge.markerEnd,
              data: { address: edge.data!.address },
            });
            return { cards: [card], wires: [
              into('carried:into', edge.source, edge.sourceHandle, carriedCard, portId(ends[0])),
              into('carried:out', carriedCard, portId(ends[1]), edge.target, edge.targetHandle),
            ] };
          }}
          onLibraryDrop={(type, point, edge, reversed) => {
            if (locked) return;
            const entry = entryOf.get(type);
            if (!entry) return;
            if (edge) insert(entry, point, edge, reversed);
            else add(entry, point);
          }} onAttachmentDrop={(location, edge) => {
            const address = location.address;
            if (!editTopology || locked || !edge.data || location.document !== model.id || address.element.kind !== 'attachment' || !inGraph(address, graph)) return;
            const id = address.element.id;
            const destination = edge.data.address;
            const after = effective.get(addressKey(destination))?.filter((item) => item.id !== id).at(-1)?.id ?? null;
            void apply(studioName('moveAttachment'), { op: 'move_wire_attachment', address, destination, after })
              .then((ok) => { if (ok) select(attachmentAddress(destination, id)); });
          }} />
      </div>}
    </div> : null,
    drawer: model && <Drawer sections={sections}>
      {editTopology && <LibraryList sections={sections} section="model.library" name={<StudioName id="library" />} searchName="searchLibrary"
        state={studioReadState('library', registryQuery.data, registryQuery.error, () => { void registryQuery.refetch(); })}
        items={libraryItems} selected={libraryItem?.id} carried={componentCarry}
        onInspect={(id) => setLibraryItem(entryOf.get(id))}
        onPlace={(id) => { const entry = entryOf.get(id); if (entry) add(entry); }} />}
      <DrawerSection sections={sections} id="model.outline" name={studioName('outline')} help={'outline'}>
        {outline?.groups.map(({ group, nodes: rows }) => <DrawerSection key={group} sections={sections} id={`model.outline.${group}`}
          level="group" name={studioName(group)} help={group}>
          <Tree ref={(handle) => { if (handle) outlineTrees.current.set(group, handle); else outlineTrees.current.delete(group); }}
          aria-label={studioName(group)} nodes={rows}
          selected={selected.flatMap((address) => {
            const row = group === 'changes' ? changeRow(address) : outlineRow(address);
            return row && outline.groupOf.get(row) === group ? [row] : [];
          })}
          onSelectedChange={(ids) => {
            const chosen = ids.flatMap((id) => outline.addresses.get(id) ?? []);
            const last = chosen.at(-1);
            if (!last) return;
            setLibraryItem(undefined);
            if (last.composites.join('\u0000') !== currentPath.join('\u0000')) go(last.composites);
            setSelection(chosen);
          }}
          onActivate={(id) => {
            const address = outline.addresses.get(id);
            const element = address?.element;
            if (!address || !element) return;
            if (element.kind === 'component' && !isGhostAnywhere(address) &&
              modelPath(shownModel!, [...address.composites, element.id]).entries.length > address.composites.length) {
              go([...address.composites, element.id]);
            } else if (!outline.parents.has(id)) {
              focusInspectorField();
            }
          }}
          onRename={editTopology ? (id, name) => {
            const address = outline.addresses.get(id);
            if (!address || !name.trim()) return false;
            void apply(studioName('rename'), { op: 'rename', address, name: name.trim() });
          } : undefined}
          menu={(node) => {
            const address = outline.addresses.get(node.id);
            return address && outlineCommands(address).map((command) =>
              <MenuItem key={command.id} {...commandAttributes(command)} disabled={!command.enabled} onClick={command.run}>{command.label}</MenuItem>);
          }} />
        </DrawerSection>)}
      </DrawerSection>
    </Drawer>,
    inspector,
    commands,
    overlay: search ? <Dialog ariaLabel={studioName('addComponent')} onClose={closeSearch} manageFocus
      panelClassName="grid max-h-[70vh] w-[min(28rem,90vw)] gap-2 overflow-auto">
      <TextField data-dialog-autofocus aria-label={studioName('components')} leading={<Search />}
        value={searchText} onValueChange={setSearchText} />
      {searchSource ? searchLibrary?.flatMap(({ component, target_port: port }) => {
        const entry = entryOf.get(component);
        return entry && searchable(entry, searchText) ?
          <Button key={JSON.stringify([entry.id, port])} variant="ghost" align="start" disabled={!editTopology}
            onClick={() => add(entry, search, searchSource, port)}>{entry.name} · {port}</Button> : [];
      })
        : <LeafChoices entries={entries} query={searchText} choose={(entry) => add(entry, search)} disabled={!editTopology} />}
    </Dialog> : termFields ? <Menu open onOpenChange={(open) => { if (!open) setTermFields(undefined); }}>
      <MenuContent aria-label={studioAccessibleName('addTerm', termFields.name)} anchor={{ getBoundingClientRect: () => termFields.rect }}>
        {termFields.fields.map(({ label, address }) => <MenuItem key={label} onClick={() => {
          setTermFields(undefined);
          relateOn(termFields.port, address);
        }}>{label}</MenuItem>)}
      </MenuContent>
    </Menu> : addPort && model ? <Menu open onOpenChange={(open) => { if (!open) setAddPort(undefined); }}>
      <MenuContent aria-label={studioName('addPort')} anchor={{ getBoundingClientRect: () => addPort }}>
        {outsideSignals().map(({ key, label, source, outerPath }) => <MenuItem key={key} onClick={() => {
          setAddPort(undefined);
          void apply(studioName('bringSignal'), { op: 'bring_signal_in', source_graph: currentGraph(outerPath), source, destination: graph }, false);
        }}>{label}</MenuItem>)}
      </MenuContent>
    </Menu> : menu && <Menu open onOpenChange={(open) => { if (!open) setMenu(undefined); }}>
      <MenuContent aria-label={studioName('modelCommands')} anchor={{
        getBoundingClientRect: () => DOMRect.fromRect({ x: menu.x, y: menu.y, width: 0, height: 0 }),
      }}>
        {[...commands.filter((command) => command.id.startsWith('model')),
          ...topologyCommands(menu.address, menu.point), ...attachmentCommands(menu.address)]
          .filter((command) => command.enabled || command.reason !== undefined).map((command) =>
          <MenuItem key={command.id} {...commandAttributes(command)} disabled={!command.enabled}
            onClick={() => { setMenu(undefined); command.run(); }}>{command.label}</MenuItem>)}
      </MenuContent>
    </Menu>,
  };
}

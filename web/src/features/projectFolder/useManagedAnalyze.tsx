import { keepPreviousData, useQuery, useQueryClient } from '@tanstack/react-query';
import { UnreadStatusWord } from '@/components/activity/StudioRunStatus';
import type { ShownPlan } from './shownPlan';
import { HelpText } from '@/help/HelpText';
import { declarationHelpId, helpAttributes } from '@/help/studioHelp';
import { baseChain, baseOf, documentPayload, stepDocument } from './documentPayload';
import { compositeInterior, elementsOfKind, isComposite, isOperation } from './analysisElements';
import { Boxes, ChartLine, Database, Sigma, Table2 } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { StudioRegion, StudioRegionBoundary, studioRegionIssue, type StudioRegionState } from '@/components/activity/StudioRegion';
import { call } from '@/api/request';
import { readStudioAnalyze } from '@/api/studioAnalyze';
import type { HeldRun } from '@/features/projectWindow/heldGestures';
import { studioAccessibleName, studioFormat, studioName, studioProblemDetail, studioRunStatus } from '@/components/activity/studioVocabulary';
import { CanvasStrip } from '@/components/canvas/CanvasStrip';
import { canvasViewportCommands, type CanvasViewport } from '@/components/canvas/StudioCanvas';
import { Button } from '@/components/ui/Button';
import { carryKind } from '@/components/ui/carry';
import { Dialog } from '@/components/ui/Dialog';
import { Inspector } from '@/components/ui/Inspector';
import { TextField } from '@/components/ui/TextField';
import { humanizeLabel } from '@/components/values/humanizeLabel';
import { SettingsForm } from '@/components/values/SettingsForm';
import { setIn } from '@/components/values/adapters/jsonSchema';
import { fromParamSchema } from '@/components/values/adapters/paramSchema';
import { isRecord } from '@/components/values/adapters/raw';
import { listedValues } from '@/components/values/adapters/listedValues';
import { declaredSettingKinds, settingChoiceField } from '@/components/values/adapters/settingChoices';
import { Drawer, type DrawerSections } from '@/features/projectWindow/DrawerForms';
import { LibraryList, type LibraryItem } from '@/features/projectWindow/LibraryList';
import { bindStudioCommand } from '@/features/projectWindow/studioCommands';
import {
  AnalysisDocumentSchema, type AnalysisDocument, type InputBinding, type JsonValue, type OperationElement,
  type PresentationPosition, type StudioAnalyzeChange, type StudioAnalyzeDeclare, type StudioDirectSettingChoices, type StudioProjectSnapshot, type Refusal,
  type StudioJobSubmission, type StudioSavedLightResult, type StudioSavedTrainKey, type SubsetTerms, type TrialMeanSelection,
} from '@/generated/studioContracts';
import {
  keepCommand, keepsMarkedResults, KeepRow, recompute, removeKept, removeKeptCommand, resultSize, stepKeeps, storeKeep,
  type AskKeptResults,
} from './resultKeeping';
import { authoredPointer } from './authoredEdits';
import { inputNameLines, inputNameText } from './inputName';
import { ManagedDocumentCanvas, type CanvasNode, type PortEnd, type Verdict } from './ManagedDocumentCanvas';
import {
  choosePick, useNamedSelection, usePick, type ElementSelectionStore,
} from '@/features/projectWindow/elementSelection';
import { outputName, type PlanStepView } from '@/features/pipeline/planView';
import { labelOf, shownDocuments } from './memberLabels';
import { AnalyzeElementInputs, roleReaders, sourceId } from './AnalyzeReferences';
import { SelectionRule } from './SelectionRule';
import { stepSelections } from './authoredInputs';
import { changedSelections, selectionProblems, withSubsetTerms } from './selectionEdits';
import { documentBinding, InputEditor } from './InputEditor';
import { prepareInputBinding, useAuthoringCatalog } from '@/api/studioAuthoring';
import {
  followedReference, followedValue, FollowedRows, inputFollows, memberText, roleSettings, valueText,
} from './followedBindings';
import { ProjectEditConflictError, type ProjectEditController, type ProjectEditSnapshot } from './projectEditController';
import type { ChangeMark, FieldModel } from '@/components/values/fieldModel';
import { savedRunKey, stepSourceRows } from './projectWindowPlan';
import { savedRunId } from './planShares';
import { placeElement, placedField, type Reveal } from './projectWindowProblems';
import { ProblemRow } from '@/features/projectWindow/StudioProblems';
import { SavedFigureResult } from './SavedLightProducts';
import { heldBindings, heldPartNames } from './figureNames';
import { FigureLayers, type FigureMemberEdit } from './FigureLayers';
import { holdsProducts, OperationProducts } from './OperationProducts';
import { newTable, SavedTableResult, TableFields, tableHeaders, tablePlaces, type RoleFields } from './TableView';
import { ElementRequests, requestMember } from './ElementRequests';
import type { GestureFailures } from './refusals';
import { StudioName } from '@/help/StudioName';

type Source = OperationElement['inputs'][string];
type View = NonNullable<AnalysisDocument['views']>[string];
type FigureView = Extract<View, { figure: unknown }>;
type TableView = Extract<View, { table: unknown }>;
const isTable = (view: View): view is TableView => 'table' in view;

/**
 * The job of the result of each Evaluate run wired into the run `id`, in the order of the Evaluate runs' ids: null where
 * it has no result.
 */
function evaluateResults(map: ShownPlan['window_map'], id: string | undefined) {
  const wired = new Set(map?.edges.filter(({ to_key }) => savedRunId(to_key) === id).map(({ from_key }) => savedRunId(from_key)));
  return (map?.evaluations ?? []).map(({ key, result }) => ({ run: savedRunId(key), job: result?.job_id ?? null }))
    .filter(({ run }) => wired.has(run)).sort((a, b) => a.run < b.run ? -1 : 1).map(({ job }) => job);
}

/**
 * What the step's authoring catalog depends on: the step's shape (its base, sweep, deltas and states input, which the
 * operations and their choices depend on), the saved project revision, since its Changed marks, input sources and
 * variable names read the document, its bases and the Task upstream, and `results`, the results of the Evaluate runs it
 * reads, whose saved states the input sources are checked against.
 */
function catalogBasis(
  { saved, draft }: Pick<ProjectEditSnapshot, 'saved' | 'draft'>, stepId: string | undefined, results: readonly (string | null)[],
) {
  const step = stepId ? draft.steps?.[stepId] : undefined;
  if (step?.kind !== 'analyze') return { shape: undefined, basis: JSON.stringify([]) };
  const shape = JSON.stringify([step.base, step.sweep, step.deltas, step.inputs?.states]);
  return { shape, basis: JSON.stringify([shape, saved.revision, results]) };
}
type RefusalPlace = 'dialog' | readonly [string, string];

const operationCarry = carryKind<LibraryItem>('operation');
/** The place, beside an element's roles, where a refusal of the release of its kept results lands. */
const keptPlace = ' kept';
/** The id an added element is drawn under until the Service names it. */
const addingElement = ' adding';
interface Placing {
  readonly scope: string;
  readonly kind: 'operations' | 'views';
  readonly id: string;
  readonly value: Readonly<Record<string, JsonValue>>;
  readonly point?: PresentationPosition;
  /** The gesture that made it. */
  readonly made: object;
  /** Whether its edit and its place were both stored. */
  readonly stored?: boolean;
}
const figureItem = 'velocity_summary';
const tableItem = 'table';
/** Where a refused edit of a figure's layers or data lands: beside its layers. */
const layersPlace = '/figure/layers';
/** Where a refused edit of a table lands: beside its rows and columns. */
const tablePlace = '/table';
const summaryTemplate = 'feedbax.VelocitySummary';

export function useManagedAnalyze({
  editor, key, keyPending = false, heldRun, projection, wholeStep, rows, axes, chosen, focusedView, reveal, savePositions, selection, sections, steps, failures, selectStep, mean,
  onSubmitted, askKeptResults, onReleased,
}: {
  /** Asks Stop Keeping Result what to do with the kept results of the nodes it marks. */
  askKeptResults: AskKeptResults;
  /** Called once kept results are removed from the Store. */
  onReleased(): void;
  /** Takes the submission Recompute Result admitted. */
  onSubmitted?(submission: StudioJobSubmission): void;
  /** The selected runs of the step, by row, when they are not the whole step; an input is then bound for them. */
  rows?: readonly string[];
  /** The sweep values the selected runs are exactly the runs of. */
  axes?: Readonly<Record<string, readonly string[]>>;
  /** The clock's Mean, which every figure draws while it is picked. */
  mean?: TrialMeanSelection;
  editor: ProjectEditController;
  /** The steps an edit of the shown document is made for, when other steps read it too; the step alone otherwise. */
  chosen?: ReadonlySet<string>;
  /** Where the step's refused gestures land. */
  failures: GestureFailures;
  selection: ElementSelectionStore;
  sections: DrawerSections;
  /** The project's steps, whose outputs the step's input roles can be bound to. */
  steps: readonly PlanStepView[];
  key?: StudioSavedTrainKey;
  /** The saved revision's plan has yet to name `key`'s run: the view keeps what it drew and reads nothing for it. */
  keyPending?: boolean;
  /** The saved revision's run of `key`'s key, once known: an edit made while `key` is pending is stored on it. */
  heldRun: HeldRun;
  projection?: ShownPlan;
  wholeStep: boolean;
  focusedView?: string | null;
  reveal?: Reveal;
  /** Selects a step, which a blocked input links to. */
  selectStep(step: string): void;
  /** Stores where the cards of `document` are placed. */
  savePositions(document: string, positions: Readonly<Record<string, PresentationPosition>>): Promise<unknown>;
}) {
  const { saved, draft, outside } = useSyncExternalStore(editor.subscribe, editor.getSnapshot);
  const step = key ? draft.steps?.[key.step] : undefined;
  const base = step?.kind === 'analyze' && step.base;
  const document = stepDocument(base);
  const authored = document ? documentPayload(draft.documents, saved.composed, document) : undefined;
  const parsed = document ? AnalysisDocumentSchema.safeParse(authored) : undefined;
  const analysis = parsed?.success ? parsed.data : undefined;
  const id = key ? savedRunId(key) : undefined;
  const scope = JSON.stringify([saved.project_id, id, document]);
  const liveScope = useRef(scope);
  liveScope.current = scope;
  const element = useNamedSelection(selection, document, reveal, placeElement(reveal?.place));
  const [dialog, setDialog] = useState<{ scope: string; mode: 'add'; point?: PresentationPosition }>();
  const [query, setQuery] = useState('');
  /** How many of its edits are waiting or in flight. */
  const [edits, setEdits] = useState(0);
  const busy = edits > 0;
  /** The refused gesture's own place, when it has one: the open dialog, a role field as `[element, role]`, or a key. */
  const [refusal, setRefusal] = useState<{ scope: string; at: RefusalPlace; reason: string }>();
  /** The operation or figure whose label is being edited on its canvas card. */
  const [naming, setNaming] = useState<{ scope: string; element: string }>();
  const cursor = useRef<{ scope: string; point: PresentationPosition }>(undefined);
  const results = useMemo(() => evaluateResults(projection?.window_map, id), [projection?.window_map, id]);
  const { shape: catalogShape, basis } = catalogBasis({ saved, draft }, key?.step, results);
  const authoring = useQuery({
    queryKey: ['studio-analyze', saved.project_id, id, basis],
    queryFn: async ({ signal }) => {
      const review = await readStudioAnalyze(saved.project_id, { revision: saved.revision, key: key! }, signal);
      const read = AnalysisDocumentSchema.safeParse(documentPayload(saved.project.documents, saved.composed, review.document));
      return { run: id, shape: catalogShape, review, analysis: read.success ? read.data : undefined };
    },
    enabled: !!document && !!key && !keyPending && key.variant === projection?.window_map?.variants[0]?.id,
    placeholderData: keepPreviousData,
    staleTime: 30_000,
    structuralSharing: false,
  });
  const catalog = authoring.data?.review;
  /** The document the catalog is of, as its revision stores it. */
  const catalogAnalysis = authoring.data?.analysis;
  const queries = useQueryClient();
  /** The catalog's lists of values, read of the saved revision's run once it is known. */
  const lists = listedValues({
    queries, scope: [saved.project_id, id], revision: saved.revision,
    read: async (address, range, signal) => {
      const run = key && await heldRun(key);
      if (!run) throw new ProjectEditConflictError();
      return (await call('readAnalyzeValues', { revision: saved.revision, key: run, address, range }, { project: saved.project_id, signal: signal ?? editor.signal })).choices;
    },
  });
  /** Whether its commands apply; a gesture made while the workspace is unsettled waits for it. */
  const bindApplies = !!step && wholeStep && !outside;
  const catalogReady = !!catalog && catalog.document === document && authoring.data?.shape === catalogShape;
  /** A catalog still being read may yet allow the edit; the workspace waits for it, so a command made then is held. */
  const editApplies = bindApplies && !!analysis && !!document && (authoring.isFetching || catalogReady);
  /** An input is bound for the whole step, or for the selected runs. */
  const canBind = !!step && (wholeStep || !!rows?.length) && !outside;
  const canEdit = bindApplies && !!analysis && !!document && catalogReady;
  const [inspected, setInspected] = useState<{ scope: string; id: string }>();
  /** The parameter Follow Run was asked for, by scope, element and name, until a setting is chosen or it is dropped. */
  const [pendingFollow, setPendingFollow] = useState<string>();
  /** The request of the selected element shown in the inspector, when the element maps over labels. */
  const [chosenRequest, setChosenRequest] = useState<{ scope: string; element: string; member: string }>();
  const opened = dialog?.scope === scope ? dialog : undefined;
  /** An element being added, drawn where it was put until it and its place are stored. */
  const [placing, setPlacing] = useState<Placing>();
  const placed = placing?.scope === scope ? placing : undefined;
  const placedAs = (kind: Placing['kind']) => placed?.kind === kind && !analysis?.[kind]?.[placed.id]
    ? { [placed.id]: placed.value } : undefined;
  const elements: NonNullable<AnalysisDocument['operations']> = { ...analysis?.operations, ...placedAs('operations') as AnalysisDocument['operations'] };
  const operations = elementsOfKind(elements, isOperation);
  /** The Analyses placed as elements, each drawn as one closed card. */
  const composites = elementsOfKind(elements, isComposite);
  const interior = (name: string) => compositeInterior(composites[name], draft.documents, saved.composed);
  const views: NonNullable<AnalysisDocument['views']> = { ...analysis?.views, ...placedAs('views') as AnalysisDocument['views'] };
  const figures = Object.fromEntries(Object.entries(views).filter(([, view]) => !isTable(view))) as Record<string, FigureView>;
  const tables = Object.fromEntries(Object.entries(views).filter(([, view]) => isTable(view))) as Record<string, TableView>;
  const definitions = new Map(catalog?.operations.map((operation) => [operation.key, operation]));
  const selected = element.selectedId;
  const operation = selected ? operations[selected] : undefined;
  const figure = selected ? figures[selected] : undefined;
  const table = selected ? tables[selected] : undefined;
  const inlineFigure = figure && 'data' in figure.figure;
  const resolvedFigures = new Map(projection?.window_map?.analysis_figures
    ?.filter(({ key }) => savedRunId(key) === id).map((view) => [view.name, view]));
  function figureDefinition(name: string, source: FigureView['figure']) {
    return resolvedFigures.get(name) ?? ('data' in source ? source : undefined);
  }
  const selectedFigure = selected && figure ? figureDefinition(selected, figure.figure) : undefined;
  const definition = operation && definitions.get(operation.operation);
  const declarations = analysis?.inputs ?? {};
  const bindings = step?.inputs ?? {};
  const declaredRoles = Object.entries(declarations).map(([name, declared]) => ({ name, definition: declared.kind === 'definition' }));
  /** The name of what role `role` is bound to, where it follows another role's run. */
  function followedName(role: string) {
    const follow = followedReference(bindings[role]);
    return follow && studioFormat('followedFrom', { role: humanizeLabel(follow.of) });
  }
  const figureRoles = (element: string) => catalog?.figure_roles?.[element] ?? {};
  const roles = figure || table ? Object.entries(selected ? figureRoles(selected) : {}).map(([name, label]) => ({ name, label, kind: 'dataset' as const }))
    : Object.entries(definition?.inputs ?? {}).map(([name, port]) => ({ name, label: port.label, kind: port.kind ?? 'dataset' }));
  const products = (operation: string) => Object.entries(definitions.get(operation)?.outputs ?? {})
    .map(([product, port]) => ({ product, label: port.label }));
  /** The name of `element`'s input `role`, as the Service gives it: an operation's registered port label, a figure's role name. */
  function roleLabel(element: string, role: string) {
    const reader = operations[element];
    return reader ? definitions.get(reader.operation)?.inputs[role]?.label : figureRoles(element)[role];
  }
  const outputs = Object.entries(operations).map(([name, value]) => ({
    element: name, name: value.label, products: products(value.operation),
  }));
  /** The Analysis document a card reads, when it reads one of its own. */
  function cardAnalysis(card: string) {
    const read = draft.steps?.[card];
    const source = read?.kind === 'analyze' ? stepDocument(read.base) : undefined;
    const parsed = source ? AnalysisDocumentSchema.safeParse(documentPayload(draft.documents, saved.composed, source)) : undefined;
    return parsed?.success ? parsed.data : undefined;
  }
  /** The other Analyze cards' operation outputs, which a dataset role can be bound to. */
  const cardOutputs = () => steps.filter((other) => other.kind === 'analyze' && other.id !== key?.step).flatMap((card) =>
    Object.entries(elementsOfKind(cardAnalysis(card.id)?.operations ?? {}, isOperation)).flatMap(([element, value]) =>
      products(value.operation).map(({ product, label }) => ({
        step: card.id, element, product, name: outputName(card.label, value.label, label),
      }))));
  /** A declared input is shown by what the step binds it to, as the Service names it. */
  const inputSources = (input: string) => (catalog && catalog.document === document ? catalog.input_names?.[input] : undefined) ?? [];
  const inputName = (input: string) => inputNameText(inputSources(input));
  const selectedInput = selected ? declarations[selected] : undefined;
  const authoringCatalog = useAuthoringCatalog().data;
  const inputRoles = authoringCatalog?.analyze_inputs;
  const figureEntries = authoringCatalog?.registries.figure_templates.entries;
  const figureTemplates = useMemo(() => figureEntries?.filter((entry) => 'settings_schema' in entry)
    .filter(({ key }) => key !== summaryTemplate) ?? [], [figureEntries]);
  const inputRole = selectedInput && inputRoles?.[selectedInput.kind];
  const armed = usePick(selection);
  const canvasPick = useMemo(() => armed && document ? {
    accepts: (id: string) => armed.accepts({ kind: 'element', address: { document, element: { kind: 'named', id } } }),
    choose: (id: string) => { choosePick(selection, { kind: 'element', address: { document, element: { kind: 'named', id } } }); },
  } : null, [armed, document, selection]);
  /** The plan's Problems, with those the card's own read adds, such as a states input that reads no Evaluate runs. */
  const cardProblems = (() => {
    const planned = projection?.window_map?.problems ?? [];
    const seen = new Set(planned.map((problem) => JSON.stringify(problem)));
    const current = (problem: Refusal) => {
      const name = placeElement(problem.at?.part);
      const view = name ? analysis?.views?.[name] : undefined;
      return !view || isTable(view) || JSON.stringify(view) === JSON.stringify(catalogAnalysis?.views?.[name!]);
    };
    return [...planned, ...(catalog?.problems ?? []).filter((problem) => current(problem) && !seen.has(JSON.stringify(problem)))];
  })();
  const diagnostics = cardProblems.filter(({ at = {} }) => id &&
    at.variant === key?.variant && at.step === key?.step && at.row === key?.row);
  const planned = new Map(projection?.window_map?.analysis_elements?.filter(({ key }) => savedRunId(key) === id)
    .map((item) => [item.name, item]));
  const catalogState: StudioRegionState = authoring.error
    ? { kind: 'failed', issue: studioRegionIssue('operations', authoring.error), retry: () => { void authoring.refetch(); } }
    : authoring.isLoading ? { kind: 'loading' } : { kind: 'result', missing: [] };

  function open(mode: 'add', point?: PresentationPosition) {
    if (!canEdit) return;
    setRefusal(undefined);
    setQuery('');
    setDialog({ scope, mode, point });
  }

  /** Runs an edit after the edits before it have saved; the controls stay editable meanwhile. */
  async function perform(work: (current: StudioProjectSnapshot) => Promise<unknown>, allowed = canEdit, at?: RefusalPlace) {
    if (!allowed) return;
    setEdits((count) => count + 1);
    failures.clear();
    setRefusal(undefined);
    try { await editor.command(work); }
    catch (cause) { failures.fail(cause, at && ((reason) => setRefusal({ scope, at, reason }))); }
    finally { setEdits((count) => count - 1); }
  }

  /**
   * Store `change` of the shown document for the chosen steps, as the service computes it, as one Undo entry, and give
   * the Service's review of it. The review is of this edit alone: the catalog is read again for the revision it saves.
   */
  async function save(current: StudioProjectSnapshot, label: string, change: StudioAnalyzeChange) {
    if (!key || liveScope.current !== scope) throw new ProjectEditConflictError();
    // The saved revision's run of the key; an edit made on a run that revision no longer names is not stored.
    const run = await heldRun(key);
    if (!run) throw new ProjectEditConflictError();
    const reviewed = await readStudioAnalyze(current.project_id, {
      revision: current.revision, key: run, change, chosen_steps: [...chosen ?? []],
    }, editor.signal);
    if (!reviewed.files?.length && !reviewed.created?.length) return reviewed;
    const stored = editor.storeEdit(label, { files: reviewed.files ?? [], created: reviewed.created ?? [] }, {
      reviewedRevision: current.revision,
    });
    await editor.flush();
    const settled = await stored;
    if (settled.status === 'refused') throw settled.error;
    return reviewed;
  }
  const ensured = (path: readonly string[]) => path.map((_, index) => ({
    op: 'ensure' as const, path: authoredPointer(path.slice(0, index + 1)), collection: 'object' as const,
  }));
  const set = (path: readonly string[], value: JsonValue): StudioAnalyzeChange => ({ kind: 'edit', edits: [
    ...ensured(path.slice(0, -1)), { op: 'replace', path: authoredPointer(path), value },
  ] });
  /** The member edits of a figure, written under the figure's place in the document. */
  const atFigure = (place: readonly string[], edits: readonly FigureMemberEdit[]): StudioAnalyzeChange => ({ kind: 'edit', edits: [
    ...ensured(place),
    ...edits.map((edit) => {
      const path = authoredPointer([...place, ...edit.path]);
      return edit.op === 'order' ? { op: 'order' as const, path, order: [...edit.order] }
        : edit.op === 'remove' ? { op: 'remove' as const, path } : { op: 'replace' as const, path, value: edit.value };
    }),
  ] });
  const changedPaths = new Set(catalog?.document === document ? catalog?.changed ?? [] : []);
  function changedAt(path: readonly string[]): ChangeMark | undefined {
    const pointer = authoredPointer(path);
    const base = baseOf(saved.project.documents, document);
    if (!changedPaths.has(pointer) || base === undefined) return undefined;
    return { from: { kind: 'base', name: labelOf(saved.project.documents, base) }, reset: canEdit ? async () => {
      try { await editor.command((current) => save(current, studioName('reset'), { kind: 'reset', paths: [pointer] })); return undefined; }
      catch (cause) { return cause instanceof Error ? cause.message : String(cause); }
    } : undefined };
  }
  /** Places an element named by the Service after what the Library says it is made from. */
  function add(kind: 'operations' | 'views', named: string, value: Readonly<Record<string, JsonValue>>, point?: PresentationPosition,
    undo: 'addOperation' | 'addFigure' | 'addTable' = kind === 'operations' ? 'addOperation' : 'addFigure') {
    let stored = false;
    const adding: Placing = { scope, kind, id: addingElement, value: { ...value, label: named }, point, made: {} };
    if (canEdit) setPlacing(adding);
    void perform(async (current) => {
      if (!document) throw new ProjectEditConflictError();
      const { id: name, label } = await editor.nameMember({ kind: 'element', document, family: kind, label: named }, current.revision);
      setPlacing((now) => now?.made === adding.made ? { ...adding, id: name, value: { ...value, label } } : now);
      await save(current, studioName(undo), set([kind, name], { ...value, label }));
      setDialog(undefined);
      if (liveScope.current === scope) {
        setInspected(undefined);
        element.onSelect(name);
      }
      // A narrowed edit leaves the step reading the document it created.
      const now = key && editor.getSnapshot().draft.steps?.[key.step]?.base;
      if (point) await savePositions(now && 'document' in now ? now.document : document!, { [name]: point });
      stored = !!point;
    }, canEdit, opened ? 'dialog' : undefined).finally(() => setPlacing((now) => now?.made !== adding.made ? now
      : stored ? { ...now, stored } : undefined));
  }
  const addFigure = (point?: PresentationPosition) => {
    if (catalog) add('views', humanizeLabel(figureItem), { figure: catalog.figure, inputs: {} }, point);
  };
  /** The dataset a new table reads: the selected operation's first output, else the last operation's, with its fields. */
  function tableSource() {
    const candidates = operation && selected ? [selected] : Object.keys(operations).reverse();
    for (const element of candidates) {
      const products = Object.keys(definitions.get(operations[element].operation)?.outputs ?? {});
      const product = products.find((name) => catalog?.operation_outputs?.[element]?.[name]);
      if (product) return { element, product, port: catalog!.operation_outputs![element][product] };
    }
    return undefined;
  }
  function newTableView() {
    const source = tableSource();
    const stored = source && newTable({ ...source.port.variables, ...source.port.selected_variables }, source.port.coordinates ?? {});
    return source && stored
      ? { table: stored, inputs: { [source.product]: { element: source.element, product: source.product } } } : undefined;
  }
  const addTable = (point?: PresentationPosition) => {
    const value = newTableView();
    if (value) add('views', studioName('table'), value as unknown as Record<string, JsonValue>, point, 'addTable');
  };
  const addOperation = (operation: string, point?: PresentationPosition) => {
    const entry = definitions.get(operation);
    if (entry) add('operations', entry.label, { operation, params: {}, inputs: {} }, point);
  };
  const addCommand = bindStudioCommand('addComponent', () => {
    if (focusedView === 'figures') addFigure();
    else open('add', cursor.current?.scope === scope ? cursor.current.point : undefined);
  }, { name: focusedView === 'figures' ? 'addFigure' : 'addOperation', enabled: editApplies });
  const addTableCommand = bindStudioCommand('addTable', () => addTable(), { enabled: editApplies && !!newTableView() });
  function wire(element: string, role: string, source: Source) {
    if (!key) return;
    void perform((current) => save(current, roleLabel(element, role)!, { kind: 'wire', element, role, source }), canEdit, [element, role]);
  }
  function declare(element: string, role: string, binding: StudioAnalyzeDeclare['binding']) {
    if (!key) return;
    void perform((current) => save(current, roleLabel(element, role)!, { kind: 'declare', element, role, binding }), canEdit, [element, role]);
  }
  function bind(role: string, binding: InputBinding) {
    if (!key) return;
    if (!wholeStep && rows?.length) {
      void perform(async (current) => {
        if (liveScope.current !== scope) throw new ProjectEditConflictError();
        const run = await heldRun(key);
        if (!run) throw new ProjectEditConflictError();
        const { files } = await prepareInputBinding(current.project_id, {
          step: key.step, revision: current.revision, run, rows: [...rows], role, binding,
          axes: Object.fromEntries(Object.entries(axes ?? {}).map(([axis, values]) => [axis, [...values]])),
        }, editor.signal);
        editor.editFiles(humanizeLabel(role), files, { reviewedRevision: current.revision });
        await editor.flush();
      }, canBind, [role, role]);
      return;
    }
    void perform(async (current) => {
      if (liveScope.current !== scope) throw new ProjectEditConflictError();
      const inputs = current.project.steps?.[key.step]?.inputs;
      editor.editFiles(humanizeLabel(role), [{ address: { kind: 'step', id: key.step }, patches: [{
        op: inputs && role in inputs ? 'replace' : 'add', path: authoredPointer(['inputs', role]), value: binding as JsonValue,
      }] }], { reviewedRevision: current.revision });
      await editor.flush();
    }, canBind, [role, role]);
  }

  const removeCommand = bindStudioCommand('modelRemove', () => {
    if (selected) void perform((current) => save(current, studioName('modelRemove'), { kind: 'remove', element: selected }));
  }, { enabled: editApplies && !!(operation || figure || table) });

  const shown = (name: string) => name in composites ? composites[name].label ?? interior(name).type
    : labelOf(name in operations ? operations : views, name);
  const nameApplies = bindApplies && !!analysis && !!document;
  const canName = nameApplies;
  const namingNow = naming?.scope === scope ? naming : undefined;
  function renameElement(name: string, label: string) {
    if (!document || label === shown(name)) return;
    void perform(async () => {
      await editor.memberCommand(studioAccessibleName('rename', shown(name)),
        { kind: 'rename', family: 'elements', document, member: name, label }, editor.getSnapshot().saved);
    }, canName);
  }
  const refused = !!key && !!projection?.window_map?.regroup_refused?.includes(key.step);
  const elementKeys = [...Object.keys(operations), ...Object.keys(views)];
  const chosenElements = element.selectedIds.filter((name) => elementKeys.includes(name));
  /** Split: the chosen operations and figures move to a new card beside this one, with the edge between them. */
  function splitCommand(elements: readonly string[]) {
    return bindStudioCommand('split', () => {
      if (!key) return;
      void perform(async () => {
        await editor.memberCommand(studioAccessibleName('split', labelOf(draft.steps, key.step)),
          { kind: 'split', member: key.step, elements: [...elements] }, editor.getSnapshot().saved);
        if (liveScope.current === scope) selectElement(null);
      }, canName);
    }, { subject: key && labelOf(draft.steps, key.step), enabled: nameApplies && !!key && !refused && elements.length > 0 && elements.length < elementKeys.length });
  }
  /** Whether the Store keeps operation `name`'s output: its own setting, else the step's. */
  const stepKeep = stepKeeps(projection?.window_map?.steps.find(({ step_id, variant }) => step_id === key?.step && variant === key?.variant));
  const keeps = (name: string) => operations[name]?.keep ?? stepKeep;
  const stepLabel = (id: string) => labelOf(draft.steps, id);
  /** Keep Result or Stop Keeping Result on operation `name`, written in the shown document for the chosen steps. */
  const keepElement = (name: string) => keepCommand({
    keeps: keeps(name), applies: nameApplies, subject: shown(name), instance: name, perform: (keep) => {
      if (!key) return;
      void perform(() => storeKeep(editor, {
        step: key.step, element: name, keep, chosen, stepLabel, ask: askKeptResults, released: onReleased,
        name: studioAccessibleName(keep ? 'keepResult' : 'stopKeepingResult', shown(name)),
      }), nameApplies, [name, keptPlace]);
    },
  });
  /** Remove Kept Result on operation `name`, marked not kept, while the Store keeps a result of it. */
  const removeKeptElement = (name: string) => keeps(name) ? undefined : removeKeptCommand({
    applies: nameApplies && !!key && keepsMarkedResults(projection?.window_map?.analysis_elements, key.step, name),
    subject: shown(name), instance: name,
    perform: () => { if (key) void perform(() => removeKept(editor, { step: key.step, element: name, released: onReleased }), nameApplies, [name, keptPlace]); },
  });
  /**
   * Recompute Result on element `name`'s `result`: an operation's output that was not kept, or what a figure's Mean
   * reads.
   */
  const recomputeResult = (name: string, result: StudioSavedLightResult) => {
    const element = planned.get(name);
    if (!element) return undefined;
    return bindStudioCommand('recomputeResult', () => {
      void perform(async () => {
        for (const submission of await recompute(editor, element.key, [result.request_id])) onSubmitted?.(submission);
      }, bindApplies);
    }, { subject: shown(name), instance: JSON.stringify([name, result.request_id]), enabled: bindApplies });
  };
  /** Recompute Result on operation `name`, when its `result`, by default the one shown for it, was not kept. */
  const recomputeElement = (name: string, result = planOf(name, name === selected ? chosenMember : undefined)?.result) =>
    result?.not_kept ? recomputeResult(name, result) : undefined;
  /** The commands on an operation or figure: its context menu, and the palette's for the selected one. */
  const elementCommands = (name: string) => [
    bindStudioCommand('renameElement', () => setNaming({ scope, element: name }),
      { subject: shown(name), instance: name, enabled: nameApplies }),
    splitCommand(chosenElements.includes(name) ? chosenElements : [name]),
    ...name in operations ? [keepElement(name), removeKeptElement(name), recomputeElement(name)].filter((command) => command !== undefined) : [],
  ];
  /** A refusal of Stop Keeping Result's or Remove Kept Result's release, stated on the node. */
  const keptRefusal = (name: string) => refusal?.scope === scope && refusal.at !== 'dialog' && refusal.at[0] === name &&
    refusal.at[1] === keptPlace ? refusal.reason : undefined;
  const problemOf = (name: string) => {
    const problem = diagnostics.find((item) => placeElement(item.at?.part) === name);
    return problem ? studioProblemDetail(problem) : keptRefusal(name);
  };
  /** The rows of an operation's or figure's card: the roles it reads, then the products it gives. */
  function elementPorts(name: string): CanvasNode['ports'] {
    const reader = operations[name];
    const roles = reader ? Object.entries(definitions.get(reader.operation)?.inputs ?? {}).map(([role, port]) => [role, port.label] as const)
      : Object.entries(figureRoles(name));
    return [
      ...roles.map(([id, label]) => ({ id, name: label, direction: 'input' as const })),
      ...reader ? products(reader.operation).map(({ product, label }) => ({ id: product, name: label, direction: 'output' as const })) : [],
    ];
  }
  const items: CanvasNode[] = [
    ...Object.keys(declarations).map((name): CanvasNode => {
      const followed = followedName(name);
      return {
        id: name, selectionId: name, name: followed ?? inputName(name), lines: followed ? undefined : inputNameLines(inputSources(name)),
        glyph: <Database />, source: true,
      };
    }),
    ...Object.keys(composites).map((name): CanvasNode => ({
      id: name, selectionId: name, name: shown(name), glyph: <Boxes />, problem: problemOf(name),
      ports: [
        ...interior(name).inputs.map((id) => ({ id, name: humanizeLabel(id), direction: 'input' as const })),
        ...interior(name).outputs.map((id) => ({ id, name: humanizeLabel(id), direction: 'output' as const })),
      ],
    })),
    ...[...Object.keys(operations).map((name) => [name, <Sigma />] as const),
      ...Object.entries(views).map(([name, view]) => [name, isTable(view) ? <Table2 /> : <ChartLine />] as const)].map(([name, glyph]): CanvasNode => ({
      id: name, selectionId: name, name: shown(name), glyph, ports: elementPorts(name), problem: problemOf(name), status: planned.has(name) ? planned.get(name)!.status ?? null : undefined,
      menu: () => elementCommands(name),
      naming: namingNow?.element === name ? {
        commit: (text) => renameElement(name, text), end: () => setNaming(undefined),
      } : undefined,
    })),
  ];
  /** The source a wire dragged from `from` reads: a declared input, or an operation's product. */
  const draggedSource = ({ node, handle }: PortEnd): Source | undefined => node in declarations ? { input: node }
    : (operations[node] || composites[node]) && handle !== null ? { element: node, product: handle } : undefined;
  const connect = canEdit && catalog?.document === document ? {
    verdict: (from: PortEnd, to: PortEnd): Verdict => {
      const source = draggedSource(from);
      const found = source && to.handle !== null
        ? catalog.sources[to.node]?.[to.handle]?.find((verdict) => sourceId(verdict.source) === sourceId(source)) : undefined;
      return found && !found.refused ? { fits: true } : { fits: false, reason: found?.refused ?? undefined };
    },
    make: (from: PortEnd, to: PortEnd) => {
      const source = draggedSource(from);
      const wired = (operations[to.node] ?? views[to.node])?.inputs[to.handle ?? ''];
      if (source && to.handle !== null && !(wired && sourceId(wired) === sourceId(source))) wire(to.node, to.handle, source);
    },
  } : undefined;
  /** Cards dropped where they were dragged, drawn there until the presentation holds them. */
  const [moved, setMoved] = useState<{ scope: string; positions: Readonly<Record<string, PresentationPosition>> }>();
  const move = canEdit && document ? (positions: Readonly<Record<string, PresentationPosition>>) => {
    setMoved({ scope, positions });
    savePositions(document, positions).catch((cause: unknown) => {
      setMoved((now) => now?.positions === positions ? undefined : now);
      failures.fail(cause);
    });
  } : undefined;
  const canvas = useRef<CanvasViewport>(null);
  /** A based document is laid out as its base is, where it does not place an element itself. */
  const storedPositions: Record<string, PresentationPosition> | undefined = document ? Object.assign({}, ...[...baseChain(draft.documents, document)].reverse()
    .map((name) => saved.presentation?.documents?.[name]?.positions)) : undefined;
  const placedAt = placed?.point && !storedPositions?.[placed.id] ? placed.point : undefined;
  const movedNow = moved?.scope === scope ? moved.positions : undefined;
  const positions = placedAt || movedNow ? { ...storedPositions, ...placedAt && { [placed!.id]: placedAt }, ...movedNow } : storedPositions;
  useEffect(() => {
    if (movedNow && Object.entries(movedNow).every(([id, at]) => storedPositions?.[id]?.x === at.x && storedPositions[id].y === at.y)) {
      setMoved(undefined);
    }
  }, [movedNow, storedPositions]);
  // An added element's place is drawn from the presentation once the presentation holds it.
  useEffect(() => {
    if (placing?.stored && !placedAt) setPlacing(undefined);
  }, [placing, placedAt]);
  const viewport = canvasViewportCommands(() => canvas.current, !!document);
  const connections = [...Object.entries(elements), ...Object.entries(views)].flatMap(([target, value]) =>
    Object.entries(value.inputs ?? {}).map(([role, source]) => ({
      id: JSON.stringify([target, role]), target, targetHandle: role,
      ...'input' in source ? { source: source.input } : { source: source.element, sourceHandle: source.product },
    })));
  /** What the data bound to the selected figure's `role` offers it. */
  function figurePort(role: string) {
    const source = figure?.inputs[role];
    return !source ? undefined : 'input' in source ? catalog?.figure_inputs?.[source.input]
      : source.product ? catalog?.figure_outputs?.[source.element]?.[source.product] : undefined;
  }
  /** The fields a table reads from its one input. */
  function fieldsOf(view: TableView): RoleFields {
    const source = Object.values(view.inputs)[0];
    const port = !source ? undefined : 'input' in source ? source.input === 'states' ? catalog?.states : undefined
      : source.product ? catalog?.operation_outputs?.[source.element]?.[source.product] : undefined;
    return { ...port?.variables, ...port?.selected_variables, ...port?.coordinates };
  }
  const tableFields: RoleFields = table ? fieldsOf(table) : {};
  const landed = refusal?.scope === scope ? refusal : undefined;
  const elementProblems = diagnostics.filter((item) => selected && placeElement(item.at?.part) === selected);
  /** The fields the inspector draws for the selected element, by the pointer a Problem names one with. */
  const drawnFields = new Set([
    ...roles.map(({ name }) => authoredPointer(['inputs', name])),
    ...table ? tablePlaces(table.table, tableFields).map((path) => authoredPointer(['table', ...path])) : [],
    ...(definition?.param_schema ?? []).map(({ name }) => authoredPointer(['params', name])),
  ]);
  const fieldProblem = (field: string) => {
    const problem = elementProblems.find((item) => placedField(item.at?.part) === field);
    return problem && studioProblemDetail(problem);
  };
  const roleRefusal = (element: string, role: string) =>
    landed && Array.isArray(landed.at) && landed.at[0] === element && landed.at[1] === role ? landed.reason
      : element === selected ? fieldProblem(authoredPointer(['inputs', role])) : undefined;
  /** A field the inspector draws, or a part of a parameter, which the parameter's field draws on that part. */
  const drawn = (field: string) => drawnFields.has(field) ||
    (definition?.param_schema ?? []).some(({ name }) => field.startsWith(authoredPointer(['params', name]) + '/'));
  /** The selected element's Problems that are not drawn on one of its fields. */
  const selectedProblems = elementProblems.filter((item) => !drawn(placedField(item.at?.part) ?? ''));
  const selectedElement = selected ? planned.get(selected) : undefined;
  const mapped = selectedElement && selectedElement.requests.length > 1;
  const chosenMember = chosenRequest?.scope === scope && chosenRequest.element === selected ? chosenRequest.member : undefined;
  /** The request whose status and result the inspector shows: the element's own, or the chosen one of a mapped element. */
  const planOf = (name: string, member: string | undefined) => {
    const element = planned.get(name);
    return element && element.requests.length > 1
      ? element.requests.find((request) => requestMember(request) === member)
      : element?.requests[0];
  };
  const selectedPlan = selected ? planOf(selected, chosenMember) : undefined;
  const selectedCommands = selected && (operation || figure || table) ? elementCommands(selected)
    : chosenElements.length ? [splitCommand(chosenElements)] : [];
  /** The view the Figures view draws: the selected one, else the first, so a window reopened there draws it. */
  const shownFigure = figure || table ? selected : Object.keys(views)[0];
  const shownPlan = shownFigure && planOf(shownFigure, shownFigure === selected ? chosenMember : undefined);
  const shownTable = shownFigure ? tables[shownFigure] : undefined;
  const shownStatus = selectedPlan ?? selectedElement;
  /** Each operation's request the Results read: the chosen one of the selected mapped operation, else its first with products. */
  const operationResults = Object.keys(operations).flatMap((name) => {
    const history = planOf(name, name === selected ? chosenMember : undefined) ?? planned.get(name)?.requests.find(holdsProducts);
    return history && holdsProducts(history)
      ? [{ name, label: shown(name), history, keeps: keeps(name), recompute: history.result ? recomputeElement(name, history.result) : undefined }] : [];
  });
  /**
   * The choices the Service offers the selected operation's setting: those under the value of the setting they depend
   * on, and none while it is unset.
   */
  function settingChoices(setting: string): StudioDirectSettingChoices | undefined {
    const choices = selected ? catalog?.choices?.[selected]?.[setting] : undefined;
    if (choices?.kind !== 'by_setting') return choices;
    const chosen = operation?.params?.[choices.setting];
    return typeof chosen === 'string' ? choices.by_value[chosen] : undefined;
  }
  /** The selected operation's settings as the catalog was read for them. */
  const catalogOperation = selected && catalogReady ? catalogAnalysis?.operations?.[selected] : undefined;
  const catalogParams = catalogOperation && isOperation(catalogOperation) ? catalogOperation.params : undefined;
  function writeParameter(path: readonly string[], value: JsonValue) {
    if (!operation || !selected) return;
    const [name, ...rest] = path;
    const next = setIn(operation.params?.[name], rest, value);
    void perform((current) => save(current, humanizeLabel(name), set(['operations', selected, 'params', name], next)));
  }
  const authoredFigure = figure && 'data' in figure.figure ? figure.figure : undefined;
  const figureValues = (selected ? catalog?.figure_values[selected] : undefined) ?? { layers: {}, color_scales: {}, panels: {} };
  const catalogView = selected && catalogReady && authoring.data?.run === id ? catalogAnalysis?.views?.[selected] : undefined;
  const catalogFigure = catalogView && 'figure' in catalogView && 'data' in catalogView.figure
    ? { figure: catalogView.figure, inputs: catalogView.inputs } : undefined;
  const layers = selected && authoredFigure && catalog && <StudioRegionBoundary key={JSON.stringify([scope, selected])} name="layers"><FigureLayers
    figure={authoredFigure} values={figureValues} roles={figureRoles(selected)} port={figurePort} lists={lists}
    bound={figure && catalogFigure
      ? heldBindings(catalog?.figure_bindings?.[selected] ?? {}, catalogFigure, { figure: authoredFigure, inputs: figure.inputs })
      : () => undefined}
    named={catalogFigure ? heldPartNames(figureValues, catalogFigure.figure, authoredFigure) : { layers: {}, scales: {}, panels: {} }}
    refusal={roleRefusal(selected, layersPlace)}
    reason={(path) => fieldProblem(authoredPointer(['figure', ...path]))}
    edit={canEdit ? (label, edits) => void perform(
      (current) => save(current, label, atFigure(['views', selected, 'figure'], edits)), canEdit, [selected, layersPlace],
    ) : undefined}
    addLayer={canEdit ? async (label, layer) => {
      let created: string | undefined;
      await perform(async (current) => {
        created = (await save(current, label, { kind: 'add_figure_layer', view: selected, layer }))?.created_layer ?? undefined;
      }, canEdit, [selected, layersPlace]);
      return created;
    } : undefined} /></StudioRegionBoundary>;
  const tableEditor = selected && table && <TableFields key={JSON.stringify([scope, selected])} table={table.table} fields={tableFields}
    values={catalog?.table_values[selected]}
    refusal={roleRefusal(selected, tablePlace)}
    problem={(path) => fieldProblem(authoredPointer(['table', ...path]))}
    edit={canEdit ? (label, edits) => void perform(
      (current) => save(current, label, atFigure(['views', selected, 'table'], edits)), canEdit, [selected, tablePlace],
    ) : undefined} />;
  const viewElement = figure ?? table;
  const stepView = key ? steps.find(({ id }) => id === key.step) : undefined;
  /** The runs a field shows what each receives for: the selected ones, else the step's. */
  const shownRuns = stepView?.runs.filter(({ id }) => !rows?.length || rows.includes(savedRunKey(id).row)) ?? [];
  /** What each shown run reads at role `role`, where the runs read different things: it follows, or a sweep sets it. */
  function resolvedRows(role: string) {
    const varies = !!followedReference(bindings[role]) ||
      [...stepView?.inputs ?? [], ...stepView?.followed ?? []].some(({ id }) => id.startsWith(role + ':'));
    return varies && projection && shownRuns.length > 0 ? <FollowedRows project={saved.project_id} revision={projection.revision}
      runs={shownRuns} label={humanizeLabel(role)} text={(read) => memberText(read.roles?.[role], steps)} /> : undefined;
  }
  /** The Train method settings schemas, by key, which list the settings a followed role's runs have. */
  const methodSchemas = new Map((authoringCatalog?.registries.training_methods.entries ?? []).flatMap((entry) =>
    'settings_schema' in entry ? [[entry.key, entry.settings_schema as JsonValue] as const] : []));
  /** The settings of the runs of each role a parameter can read from: the step's Model roles and its definition roles. */
  const followable = roleSettings({
    roles: Object.entries(declarations).filter(([, declared]) => declared.kind === 'definition' || declared.kind === 'model').map(([name]) => name),
    bindings, project: draft, composed: saved.composed, methods: methodSchemas,
  });
  const followAt = (name: string) => JSON.stringify([scope, selected, name]);
  /** Follow Run on parameter `name` of the selected operation: the field then offers the settings to read. */
  function followCommand(name: string) {
    return bindStudioCommand('followRun', () => setPendingFollow(followAt(name)), {
      enabled: canEdit && followable.length > 0, subject: humanizeLabel(name), instance: name,
    });
  }
  /** Follow Run on each parameter of the selected operation, for the palette. */
  const followCommands = operation && definition ? definition.param_schema.map(({ name }) => followCommand(name)) : [];
  /** Parameter `name` of the selected operation, read from another role's run or offered to be. */
  function followedParameter(name: string, field: FieldModel): FieldModel {
    if (!selected || !operation) return field;
    const follow = followedValue(operation.params?.[name]);
    const pending = !follow && pendingFollow === followAt(name);
    if (!follow && !followable.length) return field;
    const choiceId = (role: string, path: string) => JSON.stringify([role, path]);
    const groups = followable.map(({ role, settings }) => ({
      label: studioFormat('followedFrom', { role: humanizeLabel(role) }),
      choices: settings.map(({ path, label }) => ({ id: choiceId(role, path), label })),
    }));
    const setting = follow && followable.find(({ role }) => role === follow.of)?.settings.find(({ path }) => path === follow.value);
    const site = `operations.${selected}.params.${name}`;
    const element = selected;
    const offer = { kind: 'follow' as const, enabled: followable.length > 0 };
    const own = field.kinds.length ? field.kinds : [{ kind: 'value' as const, enabled: true }];
    /** A field with a kind menu lists From Run in it; a followed one has the menu to return to its own value. */
    const kinds = follow || pending || field.kinds.length > 1 ? [...own, offer] : field.kinds;
    return {
      ...field,
      ...follow && { kind: 'follow' as const, text: null, value: undefined },
      kinds,
      commands: () => [followCommand(name)],
      follow: {
        groups,
        pending,
        start: () => setPendingFollow(followAt(name)),
        chosen: follow && {
          id: choiceId(follow.of, follow.value),
          label: studioFormat('followedSetting', { role: humanizeLabel(follow.of), setting: setting?.label ?? follow.value }),
        },
        rows: follow && projection && shownRuns.length > 0 ? <FollowedRows project={saved.project_id} revision={projection.revision}
          runs={shownRuns} label={field.label} text={(read) => valueText(read.values?.[site])} /> : undefined,
        choose: canEdit ? (id) => {
          const [of, value] = JSON.parse(id) as [string, string];
          setPendingFollow(undefined);
          writeParameter([name], { of, value });
        } : undefined,
        release: () => {
          setPendingFollow(undefined);
          if (follow && canEdit) void perform((current) => save(current, field.label, { kind: 'edit', edits: [
            { op: 'remove', path: authoredPointer(['operations', element, 'params', name]) },
          ] }));
        },
      },
    };
  }
  const composite = selected ? composites[selected] : undefined;
  const compositeInspector = selected && composite && <Inspector name={shown(selected)}
    type={<span {...helpAttributes('composite')}>{interior(selected).type}</span>}>
    {selectedProblems.map((problem) => <ProblemRow key={JSON.stringify(problem)} problem={problem} />)}
  </Inspector>;
  const inspector = compositeInspector || selected && (operation || viewElement || selectedInput) && <Inspector name={operation || viewElement ? shown(selected) : inputName(selected)}
    type={operation ? <span {...helpAttributes(declarationHelpId(operation.operation))}>{definition?.label ?? operation.operation}</span>
      : figure ? <StudioName id="figures" /> : table ? <StudioName id="table" />
      : selectedInput!.kind === 'definition' ? <StudioName id="definitionRole" /> : humanizeLabel(selectedInput!.kind ?? 'dataset')}
    attachments={layers || tableEditor}>
    {selected && selectedInput && key && inputRole && <InputEditor label={humanizeLabel(selected)} role={inputRole}
      binding={step?.inputs?.[selected]} self={key.step} project={saved.project} documents={shownDocuments(draft)} steps={steps} picking={selection}
      refusal={roleRefusal(selected, selected)} outputs={cardOutputs()} onReveal={selectStep}
      follows={inputFollows({
        input: selected, definition: selectedInput.kind === 'definition', roles: declaredRoles, bindings, project: draft, plan: steps,
      })}
      followed={followedName(selected)} resolved={resolvedRows(selected)}
      selection={(index, reference) => {
        const binding = step?.inputs?.[selected];
        const listed = Array.isArray(binding);
        const subset = steps.find(({ id }) => id === key.step)?.inputs.find(({ id }) => id === (listed ? `${selected}.${index}` : selected))?.subset;
        const source = steps.find(({ id }) => id === reference.step);
        const where = reference.where ?? {};
        const problems = selectionProblems(cardProblems, key.step, key.variant, selected, index, listed);
        const write = (terms: SubsetTerms) => {
          const next = withSubsetTerms(reference, terms);
          bind(selected, listed ? changedSelections(stepSelections(binding)!, { kind: 'replace', index, reference: next }) : next);
        };
        return {
          problems,
          runs: source && projection && !('subset' in where) && <SelectionRule
            scope={{ project: saved.project_id, revision: projection.revision, variant: key.variant }} source={source}
            terms={where} planned={subset} picking={selection}
            disabled={!canBind} problem={problems.rule}
            pick={stepSourceRows(projection, source.id, key.variant)} onCommit={write} />,
        };
      }}
      onChange={canBind ? (gesture) => {
        if (gesture.kind === 'select' || gesture.kind === 'follow') bind(selected, gesture.binding);
        else if (gesture.kind === 'document') bind(selected, documentBinding(gesture.role, gesture.document));
      } : undefined} />}
    {selected && document && (operation ?? viewElement) && <AnalyzeElementInputs document={document} element={selected} roles={roles}
      inputs={(operation ?? viewElement)!.inputs} declarations={declarations} inputName={inputName} outputs={outputs} picking={selection}
      sources={catalog?.document === document ? catalog.sources[selected] ?? {} : {}}
      readers={inputRoles && key && roleReaders({
        roles: inputRoles, self: key.step, steps, project: saved.project, documents: shownDocuments(draft), inputs: step?.inputs ?? {},
      })}
      refusal={(role) => roleRefusal(selected, role)} onWire={canEdit ? (role, source) => wire(selected, role, source) : undefined}
      onDeclare={canEdit ? (role, binding) => declare(selected, role, binding) : undefined} />}
    {selectedProblems.map((problem) => <ProblemRow key={JSON.stringify(problem)} problem={problem} />)}
    {shownStatus && <p role="status">{shownStatus.status ? studioRunStatus(shownStatus.status) : <UnreadStatusWord />}
      {shownStatus.status === 'failed' && shownStatus.reason
        && <span className="block text-shell-muted">{shownStatus.reason}</span>}
    </p>}
    {operation && selected && <KeepRow field="keep" command={keepElement(selected)} keeps={keeps(selected)}
      size={selectedPlan?.result ? resultSize(selectedPlan.result) : undefined} />}
    {mapped && selected && <ElementRequests requests={selectedElement.requests} selected={chosenMember}
      onSelect={(member) => setChosenRequest(member === undefined ? undefined : { scope, element: selected, member })} />}
    {operation && definition && key && <div className="grid gap-1">
      <SettingsForm key={selected} schema={definition.parameter_json_schema} value={operation.params ?? {}} declaration={definition.key}
        projected={(path) => {
          // A parameter reads as authored: an unset one is drawn unset, not as its declared default.
          const schema = path.length === 1 && definition.param_schema.find(({ name }) => name === path[0]);
          if (!schema) return undefined;
          const value = operation.params?.[schema.name];
          const change = canEdit ? (next: JsonValue) => writeParameter(path, next) : undefined;
          const kinds = declaredSettingKinds(definition.inputs);
          const kind = kinds[schema.name];
          const within = Object.keys(kinds).some((setting) => setting.startsWith(schema.name + '.'));
          const root = definition.parameter_json_schema;
          const declared = isRecord(root.properties) ? root.properties[schema.name] ?? null : null;
          if (followedValue(value)) return followedParameter(schema.name, fromParamSchema(schema, undefined, change, { declaration: definition.key }));
          return followedParameter(schema.name, kind || within ? settingChoiceField({
            // A draft is held by field id, so it stays with this element.
            id: JSON.stringify([scope, selected, schema.name]), label: humanizeLabel(schema.name), kind, several: schema.type === 'array', value, change,
            choices: settingChoices(schema.name), listed: { lists, current: JSON.stringify(value) === JSON.stringify(catalogParams?.[schema.name]) }, nested: (part) => settingChoices([schema.name, ...part].join('.')),
            schema: { property: declared, root },
            reason: (part) => fieldProblem(authoredPointer(['params', schema.name, ...part])),
          }) : fromParamSchema(schema, value, change, { declaration: definition.key }));
        }}
        changed={(path) => changedAt(['operations', selected, 'params', ...path])}
        reason={(path) => fieldProblem(authoredPointer(['params', ...path]))}
        write={canEdit ? writeParameter : undefined} />
    </div>}
    {figure && selected && selectedFigure && <label className="grid gap-1">
      <StudioName id="caption" />
      <TextField key={JSON.stringify([saved.revision, selected, selectedFigure.caption])}
        defaultValue={selectedFigure.caption ?? ''} disabled={!canEdit || !inlineFigure}
        onBlur={({ currentTarget }) => {
          const caption = currentTarget.value;
          if (inlineFigure && caption !== (selectedFigure.caption ?? '')) {
            void perform((current) => save(current, studioName('caption'), set(['views', selected, 'figure', 'caption'], caption)));
          }
        }}
        onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); }} />
    </label>}
  </Inspector>;
  const library = useMemo((): LibraryItem[] => catalog ? [
    ...catalog.operations.map((entry) => ({
      id: entry.key, name: entry.label, group: studioName('operations'), groupHelp: 'operations' as const, glyph: <Sigma />, terms: entry.key,
      about: {
        help: declarationHelpId(entry.key), inputs: Object.keys(entry.inputs), outputs: Object.keys(entry.outputs),
        parameters: entry.param_schema.map(({ name }) => name),
      },
    })),
    { id: figureItem, name: humanizeLabel(figureItem), group: studioName('figures'), groupHelp: 'figures' as const, glyph: <ChartLine /> },
    { id: tableItem, name: studioName('table'), group: studioName('figures'), groupHelp: 'figures' as const, glyph: <Table2 /> },
    ...figureTemplates.map((entry) => ({
      id: entry.key, name: entry.label, group: studioName('figures'), groupHelp: 'figures' as const, glyph: <ChartLine />, terms: entry.key,
      about: { help: declarationHelpId(entry.key), inputs: [], outputs: [], parameters: [] },
    })),
  ] : [], [catalog, figureTemplates]);
  function selectElement(id: string | null, extend = false) {
    setInspected(undefined);
    element.onSelect(id, extend);
  }
  const shownItem = inspected?.scope === scope ? library.find((item) => item.id === inspected.id) : undefined;
  function place(id: string, point?: PresentationPosition) {
    if (id === figureItem) addFigure(point);
    else if (id === tableItem) addTable(point);
    else if (definitions.has(id)) addOperation(id, point);
    else {
      const template = figureTemplates.find(({ key }) => key === id);
      if (template) add('views', template.label, { figure: { template: id }, inputs: {} }, point);
    }
  }
  const libraryInspector = shownItem && <Inspector name={shownItem.name} type={<span {...helpAttributes(shownItem.groupHelp)}>{shownItem.group}</span>}>
    {(definitions.has(shownItem.id) || figureTemplates.some(({ key }) => key === shownItem.id)) && <HelpText id={declarationHelpId(shownItem.id)} />}
    {canEdit && <Button className="justify-self-start" onClick={() => place(shownItem.id)}>
      {studioAccessibleName('add', shownItem.name)}
    </Button>}
  </Inspector>;
  const drawer = <Drawer sections={sections}>
    <LibraryList sections={sections} section="analysis.library" name={<StudioName id="library" />} searchName="searchLibrary"
      state={catalogState} items={library} selected={shownItem?.id} carried={canEdit ? operationCarry : undefined}
      onInspect={(id) => setInspected({ scope, id })}
      onPlace={canEdit ? (id) => place(id) : undefined} />
  </Drawer>;
  const figureList = <ul className="space-y-2 p-2">{Object.entries(views).map(([name, view]) => {
    const caption = isTable(view) ? undefined : figureDefinition(name, view.figure)?.caption;
    const result = planned.get(name);
    return <li key={name} className="flex items-center gap-2">
      <Button pressed={shownFigure === name} data-element={name} onClick={() => selectElement(name)}>{shown(name)}</Button>
      {caption && <span>{caption}</span>}
      {result && <span>{result.status ? studioRunStatus(result.status) : <UnreadStatusWord />}</span>}
    </li>;
  })}</ul>;
  return {
    /** Whether no edit of its own is in flight and its catalog is read. */
    settled: !busy && !authoring.isFetching,
    /** The selected figure or table, which a new Report places. */
    selectedView: figure || table ? selected : undefined,
    inputName,
    analysis: {
      body: <CanvasStrip viewport={viewport}><div className="min-h-0 flex-1">
        <ManagedDocumentCanvas key={scope} selectedIds={element.selectedIds} onSelect={selectElement} items={items} connections={connections} viewportRef={canvas}
          positions={positions} pick={canvasPick} move={move} connect={connect}
          openAt={canEdit ? (point) => open('add', point) : undefined} placing={!!opened?.point}
          drop={canEdit ? { kind: operationCarry, place } : undefined}
          rememberPoint={(point) => { cursor.current = point ? { scope, point } : undefined; }} />
      </div></CanvasStrip>,
      drawer, inspector: libraryInspector || inspector,
    },
    figures: { body: <>{figureList}
      {shownPlan && !shownPlan.status ? <StudioRegion state={{ kind: 'loading' }} /> : shownTable ? <SavedTableResult key={JSON.stringify([scope, shownFigure])} history={shownPlan || undefined}
        name={shown(shownFigure!)}
        headers={tableHeaders(shownTable.table, catalog?.table_values[shownFigure!], fieldsOf(shownTable))} />
        : shownFigure && shownPlan && <SavedFigureResult key={JSON.stringify([scope, shownFigure])}
          history={shownPlan} name={shown(shownFigure)} project={saved.project_id} revision={saved.revision} mean={mean}
          recompute={shownPlan.result ? recomputeResult(shownFigure, shownPlan.result) : undefined} />}
    </>, drawer, inspector: libraryInspector || (viewElement ? inspector : undefined) },
    results: operationResults.length > 0 ? { body: <OperationProducts project={saved.project_id} operations={operationResults} />, drawer,
      inspector: libraryInspector || (operation ? inspector : undefined) } : undefined,
    commands: document && focusedView === 'analysis' ? [addCommand, removeCommand, ...selectedCommands, ...followCommands, ...viewport]
      : document && focusedView === 'figures' ? [addCommand, addTableCommand, removeCommand, ...selectedCommands]
      : document && focusedView === 'results' ? selectedCommands : [],
    overlay: opened && <Dialog ariaLabel={studioName('addOperation')}
      manageFocus panelClassName="flex max-h-[85vh] w-[min(26rem,90vw)] flex-col gap-3" onClose={() => setDialog(undefined)}>
      {landed?.at === 'dialog' && <p role="alert">{landed.reason}</p>}
      <TextField data-dialog-autofocus aria-label={studioName('operations')} value={query} onValueChange={setQuery} />
      <div className="grid min-h-0 overflow-y-auto">
        {catalog?.operations.filter(({ label }) => label.toLowerCase().includes(query.toLowerCase()))
          .map((entry) => <Button key={entry.key} variant="ghost" align="start" disabled={!canEdit}
            onClick={() => addOperation(entry.key, opened.point)}>
            <span {...helpAttributes(declarationHelpId(entry.key))}>{entry.label}</span>
          </Button>)}
      </div>
    </Dialog>,
  };
}

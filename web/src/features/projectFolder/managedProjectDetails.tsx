import type { SourceNaming } from '@/components/values/adapters/fieldView';
import { stepName } from '@/components/pipeline/mapGroups';
import { documentPayload } from './documentPayload';
import type { NamedRun } from './namedRun';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { useEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from 'react';
import { fetchSavedEvaluationReplay } from '@/api/jobs';
import type { MapDocumentScope } from '@/components/pipeline/StudioPipelineMap';
import { CanvasStrip } from '@/components/canvas/CanvasStrip';
import { canvasViewportCommands } from '@/components/canvas/StudioCanvas';
import { SceneAxesToggle, SceneCanvas, SceneDrawer, SceneElementInspector, SceneLayers, SceneTools, sceneContents, sceneDraws, type SceneAxes, type SceneMarking, type SceneRelate } from '@/components/scene/SceneRegion';
import { meanInitialPose, recordedStates, trialScene, type SceneReason, type SceneTrial, type StateValues } from '@/components/scene/trialScene';
import { emptyScene, fittedCamera, sceneElements, zoomScene, type Scene, type SceneCamera, type SceneLayer, type SceneTool, type SceneView } from '@/components/scene/sceneView';
import { atRest, useSceneGeometry, type SceneDraw } from '@/components/scene/useSceneGeometry';
import { ApiRequestError, answerKind } from '@/api/request';
import { studioRegionIssue, type StudioRegionIssue } from '@/components/activity/StudioRegion';
import type { PlanStepView, RunAddress } from '@/features/pipeline/planView';
import type { PipelineSelection } from '@/features/pipeline/selection';
import { bindStudioCommand, type StudioCommand } from '@/features/projectWindow/studioCommands';
import {
  DocumentReferenceSchema, StoredModelDocumentSchema,
  type EvaluateModelRequest, type StoredModelDocument, type StudioStepTrials, type StudioTrialName,
  type Refusal, type ModelAddress, type TrialRecord,
  type StudioSavedEvaluationReplayRequest, type StudioTrialAuthoring, type TrialMean, type TrialMeanOptions, type TrialMeanSelection,
} from '@/generated/studioContracts';
import type { EvaluationRow } from './shownPlan';
import { modelDocumentId, ownDefinition } from './authoredEdits';
import { placeMember, type Reveal } from './projectWindowProblems';
import { addressKey } from './model/modelGraph';
import type { ProjectEditController } from './projectEditController';
import { useResultHold } from './resultKeeping';
import type { StepTrials } from './useStepTrials';
import { useStoredModelView, type ModelEntryScope, type ModelReadOnly } from './model/ModelView';
import { useSetProjectionOn } from './set/SetView';
import type { DrawerSections } from '@/features/projectWindow/DrawerForms';
import type { ConfirmRunRemoval } from './runRemoval';
import type { AskStore } from './storeChoice';
import { modelDocumentSchemaId, stepKinds, type StepKind } from '@/generated/studioContracts';
import { elementKey, isModelAddress, selectedElement, type ElementAddress, type ElementSelectionStore } from '@/features/projectWindow/elementSelection';
import { useStore } from 'zustand';
import { shownReplicate, usePlayhead, type PlayheadStore, type TrialClock, type TrialShowing } from '@/components/timeline/trialClock';
import { problemPackage, studioProblemDetail } from '@/components/activity/studioVocabulary';

type DetailName = 'model' | 'scene';
const producesModel = (kind: StepKind | undefined) => !!kind && stepKinds[kind].produces_model;

export type StoredModel = { id: string; value: StoredModelDocument };

/** A document view's steps: `lit` are those an edit is made for. */
export interface NamedDocumentScope extends MapDocumentScope {
  readonly key: string;
  readonly document: string;
  readonly localVariant?: boolean;
}

export interface ManagedProjectDetail {
  readonly documentId?: string;
  /** Why the service refuses the view's read of its document, shown on the document's picker. */
  readonly refusal?: string;
  readonly body: ReactNode;
  readonly drawer?: ReactNode;
  readonly inspector?: ReactNode;
  readonly commands?: readonly StudioCommand[];
  readonly overlay?: ReactNode;
  readonly path?: ReactNode;
}

interface DetailInputs {
  readonly editor: ProjectEditController;
  readonly stepId: string | null;
  readonly selection: PipelineSelection | null;
  /** Whether the selection holds the step whole, which its structure edits need. */
  readonly wholeStep: boolean;
  /** Selects step `id`, where a refused edit can be made. */
  readonly selectStep: (id: string) => void;
  /** Puts every step taken out of document scope `key` back into it. */
  readonly restoreScope: (key: string) => void;
  readonly variantId: string | null;
  readonly focus: RunAddress | null;
  readonly activeView?: string;
  readonly step?: PlanStepView;
  /** The plan's steps, among which the steps that edit a Model are found. */
  readonly planSteps: readonly PlanStepView[];
  readonly evaluation?: EvaluationRow;
  /** Recompute Result on the outputs of `evaluation` that its Scene and replay read. */
  readonly recomputeEvaluation?: (evaluation: EvaluationRow) => void;
  /** What the clock gives the Scene to draw. */
  readonly sceneTrial: SceneTrial;
  /** Writes an Objective term from the Scene's places, where the step's Objective can be edited. */
  readonly relate?: SceneRelate;
  /** Changes a task variable's marker from the Scene's list, where the step's Task can be edited. */
  readonly marking?: SceneMarking;
  readonly sceneAxes: SceneAxes;
  /** The recorded checkpoints the Scene's trials can be read at, when there is a choice. */
  readonly checkpoints: ReturnType<typeof useSavedEvaluationScene>['checkpoints'];
  readonly namedRun: NamedRun;
  readonly selectedSweepValues: ReadonlyMap<string, ReadonlySet<string>>;
  readonly confirmRunRemoval: ConfirmRunRemoval;
  readonly askStore: AskStore;
  readonly fieldRows?: readonly string[];
  /** Whether one value of a named axis or a set's entry is selected, which a Model edit is then stored on. */
  readonly valueEditing?: boolean;
  readonly fieldAxes?: Record<string, string[]>;
  readonly documentScopes: Readonly<Record<'graph' | 'task', NamedDocumentScope | undefined>>;
  /** Whether the plan read is of the shown revision; a field edit waits for it, since it carries the steps that plan lights. */
  readonly planCurrent: boolean;
  readonly problemReveal?: Reveal;
  readonly elements: ElementSelectionStore;
  readonly modelPath?: { document: string; path: string[] };
  readonly setModelPath: (document: string, path: string[]) => void;
  readonly evaluateScope?: EvaluateModelRequest['scope'];
  /** The stored Model the step's Model and Scene show, `useStoredModel`. */
  readonly stored: StoredModel | undefined;
  readonly modelProblems?: readonly Refusal[];
  readonly drawerSections: DrawerSections;
  readonly openModelProblems?: (element: ModelAddress, opener: HTMLElement) => void;
  readonly sourceNaming: SourceNaming;
  /** The step's trial, whose epochs and Task variables the Model's attachments read. */
  readonly trial?: StudioTrialAuthoring;
  /** The Set entry in scope on the step, which the Model view shows applied. */
  readonly entry?: Omit<ModelEntryScope, 'projected'>;
}

const rootModelPath: string[] = [];

const noPose: StateValues = {};

/**
 * The text of a Scene diagnostic: for a build failure that refers to a Problem of the Model `document`, the reason Studio
 * shows for that Problem; otherwise the diagnostic's message.
 */
function sceneReason(problems: readonly Refusal[] | undefined, document: string | undefined): SceneReason {
  return (diagnostic) => {
    if (diagnostic.kind === 'state_not_retained') return diagnostic.message;
    const { cause } = diagnostic;
    if (cause.kind === 'message') return cause.message;
    const at = addressKey(cause.address);
    const problem = problems?.find((item) => {
      const member = placeMember(item.at?.part ?? null);
      return !!member && member.document === document && addressKey(member.address) === at && (cause.code == null || item.code === cause.code);
    });
    return problem && studioProblemDetail(problem);
  };
}

/**
 * What poses the Scene, every pose from retained samples while a result is shown: under Mean, the mean of the shown
 * trials' reset samples; for a recorded trial, each retained frame, beneath its reset sample; for a trial not yet run,
 * the Service's initial state of it. With nothing shown, the Model at rest.
 */
function sceneDraw({ source, picked }: SceneTrial, recorded: StateValues[] | undefined, meanInitial: StateValues | undefined): SceneDraw {
  if (source?.kind === 'recorded') {
    if (meanInitial) return { kind: 'recorded', result: source.result, poses: [meanInitial] };
    return recorded
      ? { kind: 'recorded', result: source.result, poses: recorded, initial: recorded[0] }
      : { kind: 'recorded', result: source.result, poses: [noPose] };
  }
  if (source?.kind === 'planned' && picked) {
    return { kind: 'planned', run: source.run, trial: picked.id, selection: source.selection, seed: source.seed };
  }
  return atRest;
}

const shownLayers = new Set<SceneLayer>();

/** The result a saved evaluation's views draw: its current one, else the one an edit put out of date. */
export function drawnEvaluation(evaluation: EvaluationRow | undefined) {
  const result = evaluation?.result ?? evaluation?.previous;
  return result ? { result, outOfDate: !evaluation!.result } : undefined;
}

/** The trials a saved evaluation recorded, in order with the Service's name of each, once `trials` has read them. */
export function recordedTrials(evaluation: EvaluationRow | undefined, trials: StudioStepTrials | undefined) {
  const result = drawnEvaluation(evaluation)?.result;
  return result && trials?.recorded[trials.results[result.job_id]];
}

/**
 * The recorded trials the clock reads, as the Scene draws them: every trial read (the one shown, or all of them under
 * All and Mean), the picked one among them, and their state times; or why they are not read.
 */
export type RecordedTrialRead =
  | { readonly kind: 'read'; readonly records: readonly TrialRecord[]; readonly picked: TrialRecord; readonly stateTime: readonly number[] }
  | { readonly kind: 'loading' }
  | { readonly kind: 'empty' }
  | { readonly kind: 'failed'; readonly issue: StudioRegionIssue; readonly retry: () => void }
  /** The trials read an output the Store does not keep and the Host does not hold. */
  | { readonly kind: 'notKept' };

type ReplaySelection = StudioSavedEvaluationReplayRequest['show'];

/** The trial records a replay reads for `showing`: the picked trial, or every trial (All and Mean). */
function recordsShown(showing: TrialShowing, trials: readonly StudioTrialName[] | undefined): ReplaySelection | undefined {
  if (showing.kind !== 'one') return { kind: 'trials' };
  const id = trials?.[showing.index]?.id;
  return id === undefined ? undefined : { kind: 'trial', id };
}

/**
 * The trials the saved evaluation recorded as `showing` shows them (the picked one; all of them with their aggregate;
 * all of them with each condition's Mean for `mean`), and their time on the window's playhead: the trial's time, or
 * under Mean the time from Align's epoch. All and Mean read the same records; a changed By or Align reads only the
 * Mean.
 */
export function useSavedEvaluationScene(projectId: string, revision: string, evaluation: EvaluationRow | undefined,
  trials: StepTrials, showing: TrialShowing | undefined, mean: TrialMeanSelection, playhead: PlayheadStore,
  pickedReplicate: TrialClock['replicate']) {
  const result = drawnEvaluation(evaluation)?.result;
  const jobId = result?.job_id;
  const replicate = shownReplicate(pickedReplicate, result?.replicates);
  const coordinates = result?.checkpoint_sources?.map(({ completed_updates }) => completed_updates);
  const [chosenCheckpoint, setCheckpoint] = useState<{ jobId: string; coordinate: number }>();
  const chosen = chosenCheckpoint?.jobId === jobId ? chosenCheckpoint?.coordinate : undefined;
  const checkpoint = chosen !== undefined && coordinates?.includes(chosen) ? chosen : coordinates?.[0];
  const all = showing?.kind === 'all';
  const averaging = showing?.kind === 'mean';
  const recorded = recordedTrials(evaluation, trials.data);
  const shown = jobId && showing ? recordsShown(showing, recorded) : undefined;
  /** Whether the shown trial's id is still to be read, before its record can be. */
  const naming = !!jobId && showing?.kind === 'one' && !recorded;
  const readable = !!shown && (!evaluation?.checkpoint_series || checkpoint !== undefined);
  const replayKey = replayQueryKey(projectId, revision, evaluation, jobId, checkpoint, replicate);
  const read = replayReader(projectId, revision, evaluation, jobId, checkpoint, replicate);
  const meanShown: ReplaySelection = { kind: 'mean', ...mean };
  const replay = useQuery({ queryKey: [...replayKey, shown], queryFn: read(shown!), enabled: readable });
  // A changed By or Align keeps the Mean drawn, and its fields open, until the new Mean is read.
  const averages = useQuery({
    queryKey: [...replayKey, meanShown], queryFn: read(meanShown), enabled: readable && averaging, placeholderData: keepPreviousData,
  });
  const aggregate = useQuery({ queryKey: [...replayKey, aggregateShown], queryFn: read(aggregateShown), enabled: readable && all });
  const records = replay.data?.drawn.kind === 'trials' ? replay.data.drawn.trials : undefined;
  const picked = records?.[showing && showing.kind !== 'one' ? showing.index : 0];
  const failed = (naming ? trials.error : null) ?? replay.error ?? (averaging ? averages.error : null);
  useResultHold(projectId, evaluation && [replay, averages, aggregate].some(({ data }) => data?.held)
    ? [evaluation.request_id] : []);
  const state: RecordedTrialRead = notKept(failed) ? { kind: 'notKept' } : failed
    ? { kind: 'failed', issue: studioRegionIssue('scene', failed), retry: () => {
      if (naming) return void trials.refetch();
      void replay.refetch();
      if (averaging) void averages.refetch();
    } }
    : replay.data && records && picked
      ? { kind: 'read', records, picked, stateTime: replay.data.state_time }
      : { kind: naming || replay.isFetching ? 'loading' : 'empty' };
  const batch = aggregate.data?.drawn.kind === 'aggregate' ? aggregate.data.drawn : undefined;
  const averaged: TrialMean | undefined = averaging && averages.data?.drawn.kind === 'mean' ? averages.data.drawn.mean : undefined;
  const meanOptions: TrialMeanOptions | undefined = replay.data?.mean_options;
  const timeScope = JSON.stringify(['recorded', jobId, averaging ? mean.align ?? null : null]);
  const replicates = result?.replicates != null && result.replicates > 1 && replicate !== undefined
    ? { count: result.replicates, selected: replicate } : undefined;
  const [time, setTime] = usePlayhead(playhead, timeScope);
  const chooseCheckpoint = (coordinate: number) => {
    if (jobId && coordinates?.includes(coordinate)) setCheckpoint({ jobId, coordinate });
  };
  const checkpoints = jobId && coordinates && coordinates.length > 1 && checkpoint !== undefined ? {
    choices: coordinates,
    selected: checkpoint,
    onSelect: chooseCheckpoint,
  } : undefined;
  return {
    read: state, aggregate: { data: batch, error: aggregate.error, refetch: aggregate.refetch }, mean: averaged, meanOptions,
    time, setTime, checkpoints, chooseCheckpoint, checkpoint, replicates,
  };
}

const aggregateShown: ReplaySelection = { kind: 'aggregate' };

/** Whether a read was refused because an output it reads is not kept and not held. */
function notKept(error: unknown) {
  return error instanceof ApiRequestError && error.refusals.some(({ code }) => code === 'output_not_kept');
}

/** The query key of a saved evaluation's replays at `checkpoint` and `replicate`, before the trials they show. */
function replayQueryKey(projectId: string, revision: string, evaluation: EvaluationRow | undefined,
  jobId: string | undefined, checkpoint: number | undefined, replicate: number | undefined) {
  return ['saved-evaluation-replay', projectId, revision, evaluation?.key, jobId, checkpoint, replicate] as const;
}

/** The read of a saved evaluation's replay of `show` at `checkpoint` and `replicate`. */
function replayReader(projectId: string, revision: string, evaluation: EvaluationRow | undefined,
  jobId: string | undefined, checkpoint: number | undefined, replicate: number | undefined) {
  return (show: ReplaySelection) => ({ signal }: { signal: AbortSignal }) => {
    if (!evaluation || !jobId) throw new Error('Select a saved Evaluate trial.');
    return fetchSavedEvaluationReplay(projectId,
      { revision, key: evaluation.key, job_id: jobId, show, checkpoint, ...replicate !== undefined && { replicate } }, signal);
  };
}

/**
 * The Objective terms over every trial the saved evaluation recorded at `checkpoint`: each term's mean value over the
 * trials it covers and the share it covers, when `enabled` and the evaluation has a result.
 */
export function useRecordedTerms(projectId: string, revision: string, evaluation: EvaluationRow | undefined,
  checkpoint: number | undefined, pickedReplicate: TrialClock['replicate'], enabled: boolean) {
  const result = drawnEvaluation(evaluation)?.result;
  const jobId = result?.job_id;
  const replicate = shownReplicate(pickedReplicate, result?.replicates);
  const query = useQuery({
    queryKey: [...replayQueryKey(projectId, revision, evaluation, jobId, checkpoint, replicate), aggregateShown],
    queryFn: replayReader(projectId, revision, evaluation, jobId, checkpoint, replicate)(aggregateShown),
    enabled: enabled && !!jobId && (!evaluation?.checkpoint_series || checkpoint !== undefined),
  });
  return query.data?.drawn.kind === 'aggregate' ? query.data.drawn.terms ?? {} : undefined;
}

/**
 * The Scene's part of the window's selection: the key of the selected element the Scene draws, or, for a field the Scene
 * does not draw, of its element.
 */
function useSceneSelection(elements: ElementSelectionStore, scene: Scene | null) {
  const first = useStore(elements, (current) => current.selection[0]);
  const named = first && !isModelAddress(first) ? first.element.id : undefined;
  const keys = first ? [elementKey(first), ...isModelAddress(first) ? [elementKey({ ...first, address: selectedElement(first.address) })] : []] : [];
  const drawn = scene ? new Set([...sceneElements(scene), ...scene.groups].map((item) => item.key)) : new Set<string>();
  return {
    selected: keys.find((key) => drawn.has(key)) ?? null,
    onSelect: (address: ElementAddress | null) => elements.setState({ selection: address ? [address] : [] }),
    selectedTerm: named,
  };
}

function useSceneDetail({ editor, activeView, sceneTrial, checkpoints, elements, drawerSections, relate, marking, sceneAxes, modelProblems, evaluation, step, recomputeEvaluation }: DetailInputs,
  model: StoredModel | undefined, scope: string, projectId: string, revision: string): ManagedProjectDetail {
  const visible = activeView === 'scene';
  const source = model && visible ? { document_id: model.id, revision } : null;
  const { picked, possible, frame, task, trails, failure, mean, reading } = sceneTrial;
  const recorded = useMemo(() => picked && recordedStates(picked), [picked]);
  const meanInitial = useMemo(() => mean && meanInitialPose(mean.value, possible), [mean?.value, possible]);
  const draw = sceneDraw(sceneTrial, recorded, meanInitial);
  const geometry = useSceneGeometry(projectId, source, draw);
  const posed = geometry?.at(draw.kind === 'recorded' ? Math.min(frame, draw.poses.length - 1) : 0);
  const rest = geometry?.initial();
  const sceneScope = JSON.stringify([scope, model?.id]);
  const [cameraState, setCamera] = useState<{ scope: string; value: SceneCamera }>();
  const [layerState, setLayers] = useState<{ scope: string; value: ReadonlySet<SceneLayer> }>();
  const camera = cameraState?.scope === sceneScope ? cameraState.value : fittedCamera;
  const onCameraChange = (value: SceneCamera) => setCamera({ scope: sceneScope, value });
  const hiddenLayers = layerState?.scope === sceneScope ? layerState.value : shownLayers;
  const [chosenTool, setTool] = useState<SceneTool>('select');
  const tool = relate ? chosenTool : 'select';
  const tools = relate && {
    select: bindStudioCommand('selectTool', () => setTool('select')),
    relate: bindStudioCommand('relate', () => setTool('relate')),
  };
  const reason = useMemo(() => sceneReason(modelProblems, model?.id), [modelProblems, model?.id]);
  const read = useMemo(() => posed?.kind === 'ready' && !reading ? trialScene({
    posed: posed.geometry, rest: rest?.kind === 'ready' ? rest.geometry : undefined, task, picked, possible, frame, trails, mean, reason,
  }) : null, [posed, rest, reading, task, picked, possible, frame, trails, mean, reason]);
  /** The last Scene drawn of this subject, which stays drawn while an edit or a new pick is read. */
  const drawnLast = useRef<{ scope: string; scene: Scene }>(undefined);
  useEffect(() => { if (read) drawnLast.current = { scope: sceneScope, scene: read }; });
  const scene = read ?? (drawnLast.current?.scope === sceneScope ? drawnLast.current.scene : null);
  const recompute = evaluation && recomputeEvaluation && bindStudioCommand('recomputeResult', () => recomputeEvaluation(evaluation),
    { subject: step && stepName(step), instance: evaluation.request_id });
  const view: SceneView = failure?.kind === 'notKept' ? { kind: 'notKept', recompute } : failure ?? (!posed ? { kind: 'empty' }
    : posed.kind === 'failed' ? {
      kind: 'failed', issue: studioRegionIssue('scene', posed.error),
      retry: answerKind(posed.error) === 'conflict' ? () => { void editor.readAgain().catch(() => {}); } : posed.retry,
    }
      : scene ? sceneDraws(scene) ? { kind: 'drawn', scene } : { kind: 'empty' } : { kind: 'loading' });
  const selection = useSceneSelection(elements, scene);
  const contents = sceneContents(view);
  const viewport = canvasViewportCommands(() => ({
    fitView: () => onCameraChange(fittedCamera),
    zoomIn: () => onCameraChange(zoomScene(camera, 1.2)),
    zoomOut: () => onCameraChange(zoomScene(camera, 1 / 1.2)),
  }), contents.navigable);
  return {
    documentId: model?.id,
    commands: tools ? [tools.select, tools.relate, ...viewport] : viewport,
    body: source ? <CanvasStrip viewport={viewport} tools={<>{tools && <SceneTools tool={tool} commands={tools} />}<SceneLayers layers={contents.layers}
      hidden={hiddenLayers} onToggle={(layer) => {
        const next = new Set(hiddenLayers);
        if (next.has(layer)) next.delete(layer);
        else next.add(layer);
        setLayers({ scope: sceneScope, value: next });
      }} /><SceneAxesToggle axes={sceneAxes} /></>}>
      <div className="min-h-0 flex-1">
        <SceneCanvas view={view} camera={camera} onCameraChange={onCameraChange} hiddenLayers={hiddenLayers} fitToSlot tool={tool} axes={sceneAxes.shown}
          onRelate={relate} {...selection} />
      </div>
    </CanvasStrip> : null,
    drawer: (scene || checkpoints) && <SceneDrawer sections={drawerSections} scene={scene ?? emptyScene} checkpoints={checkpoints}
      selected={selection.selected} onSelect={selection.onSelect} marking={marking} />,
    inspector: scene && selection.selected ? <SceneElementInspector scene={scene} selected={selection.selected} /> : null,
  };
}

/** The stored Model a step shows: its own, the Model its Evaluate subject trains, or the one its Train step names. */
export function useStoredModel(editor: ProjectEditController, step: PlanStepView | undefined, modelSource: string | undefined) {
  const { saved, draft } = useSyncExternalStore(editor.subscribe, editor.getSnapshot);
  const base = step ? ownDefinition(draft, step.id) : null;
  const trial = base?.trial_documents;
  const managedModel = trial && typeof trial === 'object' && !Array.isArray(trial) ? trial.model : undefined;
  const direct = DocumentReferenceSchema.safeParse(managedModel);
  const storedId = modelDocumentId(step?.documentIds) ?? modelSource ?? (direct.success && !direct.data.unresolved ? direct.data.document : undefined);
  const storedDocument = storedId ? saved.project.documents?.[storedId] : undefined;
  const storedPayload = storedId ? documentPayload(saved.project.documents, saved.composed, storedId) : undefined;
  return useMemo((): StoredModel | undefined => {
    if (!storedId || storedDocument?.schema !== modelDocumentSchemaId) return undefined;
    const result = StoredModelDocumentSchema.safeParse(storedPayload);
    return result.success ? { id: storedId, value: result.data } : undefined;
  }, [storedId, storedDocument, storedPayload]);
}

export function useManagedProjectDetails(input: DetailInputs): Record<DetailName, ManagedProjectDetail> {
  const { editor, stepId, selection, variantId, focus, activeView, stored } = input;
  const { saved, outside } = useSyncExternalStore(editor.subscribe, editor.getSnapshot);
  const subjectScope = JSON.stringify([saved.project_id, stepId, variantId]);
  const scope = JSON.stringify([subjectScope, selection, focus]);
  const storedId = stored?.id;
  const reveal = input.problemReveal;
  const revealedMember = placeMember(reveal?.place);
  const canEdit = input.wholeStep && !outside;
  const graphScope = input.documentScopes.graph;
  /** Whether the Model's topology commands apply; a gesture made while the workspace is unsettled waits for it. */
  const named = input.entry && !input.entry.runs;
  const entryRead = useSetProjectionOn(editor, stepId ?? '', activeView === 'model' ? input.entry?.ref.set : undefined);
  const entry = input.entry && {
    ...input.entry, projected: entryRead.data?.entries.find(({ key }) => key === input.entry!.ref.entry),
  };
  const topologyApplies = !!saved.presentation && !outside && (input.valueEditing || named ||
    canEdit && producesModel(input.step?.kind) &&
    !!graphScope && !graphScope.localVariant && graphScope.lit.size === graphScope.users.size);
  const editors = stored ? input.planSteps.filter((item) => producesModel(item.kind) && modelDocumentId(item.documentIds) === stored.id) : [];
  const editedIn = editors.find((item) => item.id === stepId) ?? editors[0];
  const settled = !!saved.presentation && !outside;
  const left = canEdit && graphScope && !graphScope.localVariant
    ? input.planSteps.filter(({ id }) => graphScope.users.has(id) && !graphScope.lit.has(id)) : [];
  const readOnly: ModelReadOnly | undefined = named ? undefined : editedIn?.id !== stepId
    ? { kind: 'editedIn', step: editedIn && { label: stepName(editedIn), select: () => input.selectStep(editedIn.id) } }
    : topologyApplies || !settled ? undefined
      : left.length && graphScope ? { kind: 'leavesOut', left: left.map(stepName), restore: () => input.restoreScope(graphScope.key) }
        : { kind: 'editedIn', step: { label: stepName(editedIn), select: () => input.selectStep(editedIn.id) } };
  const storedView = useStoredModelView({
    readOnly,
    model: activeView === 'model' ? stored : undefined, editor, saved, elements: input.elements,
    active: activeView === 'model',
    selectedSweepValues: input.selectedSweepValues,
    confirmRunRemoval: input.confirmRunRemoval,
    askStore: input.askStore,
    fieldChosenSteps: graphScope?.lit,
    planCurrent: input.planCurrent,
    fieldRows: input.fieldRows,
    fieldAxes: input.fieldAxes,
    fieldEditable: !outside && Boolean(input.namedRun && (named || (
      input.step?.kind === 'evaluate' ? input.evaluateScope
        : producesModel(input.step?.kind) && (saved.project.sweep ? canEdit && graphScope?.localVariant
          : canEdit || selection?.kind === 'values' || selection?.kind === 'rows')
    ))),
    projectionRun: named || producesModel(input.step?.kind) ? input.namedRun : undefined,
    relate: input.relate && ((address) => input.relate!({ kind: 'port', address })),
    topologyApplies,
    evaluate: input.step?.kind === 'evaluate' && input.namedRun && input.evaluateScope
      ? { step: input.step.id, run: input.namedRun, scope: input.evaluateScope } : undefined,
    problem: revealedMember && revealedMember.document === storedId
      ? { address: revealedMember.address, reason: reveal!.problem ? studioProblemDetail(reveal!.problem) : reveal!.reason } : undefined,
    problems: input.modelProblems?.flatMap((item) => {
      const member = placeMember(item.at?.part ?? null);
      const name = problemPackage(item);
      return member && member.document === storedId
        ? [{ address: member.address, reason: studioProblemDetail(item), ...name !== undefined && { package: name } }] : [];
    }),
    path: input.modelPath && input.modelPath.document === storedId ? input.modelPath.path : rootModelPath,
    setPath: (path, document = storedId) => { if (document) input.setModelPath(document, path); },
    sections: input.drawerSections,
    openProblems: input.openModelProblems,
    sourceNaming: input.sourceNaming,
    trial: input.trial,
    entry,
  });
  return {
    model: stored ? storedView : { body: null },
    scene: useSceneDetail(input, stored, JSON.stringify([scope, storedId]), saved.project_id, saved.revision),
  };
}

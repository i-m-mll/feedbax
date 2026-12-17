import { ProjectStateContext } from '@/project/projectState';
import { useCallback, useEffect, useId, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from 'react';
import { stepAddressId } from './planSteps';
import { resultsRead, type EvaluationRow, type ShownPlan } from './shownPlan';
import { editedRun, knownRun, namedRunOf, pendingRun, runOnceKnown } from './namedRun';
import { useStore } from 'zustand';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { approveSavedRun, dismissFailedOpening, fetchExecutionTargets, fetchStoppedCheckpoint, quoteSavedRun, runSavedTrain } from '@/api/jobs';
import { ApiRequestError, answerKind, isUnanswered, concernsProject, refusalMessage } from '@/api/request';
import { isStudioDefect, shownError } from '@/api/shownErrors';
import {
  prepareCheckpointRuleEdit, prepareSubsetToRows, prepareTrainStart, useAuthoringCatalog,
} from '@/api/studioAuthoring';
import { RegionSkeleton, StudioRegion, studioRegionIssue, type RegionPending, type StudioRegionState } from '@/components/activity/StudioRegion';
import {
  problemPackage, studioAccessibleName, studioCountOf, studioFormat, studioName, studioPlaceIsDocument, studioProblemDetail, studioProblemName, studioReason, studioStep,
} from '@/components/activity/studioVocabulary';
import { HeaderActivity } from '@/components/layout/HeaderActivity';
import {
  StudioPipelineMap, StudioPipelineMapDrawer, type CardMenu, type CardMenuCommand, type CardMenuId, type MapStepRename,
  type PipelineMapStepSource,
} from '@/components/pipeline/StudioPipelineMap';
import { canvasViewportCommands, type CanvasViewport } from '@/components/canvas/StudioCanvas';
import { useStepInsertMenu, type StepInsertion } from '@/components/pipeline/StepInsertMenu';
import { InspectorRow, StudioRunControls, StudioRuns, StudioStepInspector, type RunMention } from '@/components/pipeline/StudioRuns';
import type { RunMenu, StepMenu } from '@/components/pipeline/CommandContextMenu';
import type { ActivityResultState } from '@/components/activity/StudioActivity';
import { StudioLongRunConfirmation, StudioMachineApproval, studioRunMachineControl } from '@/components/pipeline/StudioRunMachine';
import { SweepExceptions } from '@/components/pipeline/SweepExceptions';
import { useDrawerSections, useFieldFocus, type FieldFocusRequest } from '@/features/projectWindow/DrawerForms';
import { FieldIntent } from '@/components/values/fieldIntent';
import { Button } from '@/components/ui/Button';
import { editedElement, useChoiceMenu } from '@/components/ui/ChoiceMenu';
import { Dialog } from '@/components/ui/Dialog';
import { PackageProblem } from '@/components/ui/FieldProblem';
import { Select } from '@/components/ui/Select';
import { NumberField } from '@/components/ui/NumberField';
import { TextField } from '@/components/ui/TextField';
import { humanizeLabel } from '@/components/values/humanizeLabel';
import type { PipelineCardPresentation } from '@/components/pipeline/pipelineMapLayout';
import { StepName } from '@/components/pipeline/StepName';
import { everyGroup, mapGroups, stepName, type GroupPath, type MapGroup, type OpenedGroups } from '@/components/pipeline/mapGroups';
import { groupCommands, renameGroup, stepGroupCommands, type GroupEditing } from './groupCommands';
import { useMapIsolation } from '@/components/pipeline/mapIsolation';
import { type PlanRunView, type PlanStepView, type PlanView } from '@/features/pipeline/planView';
import { FieldRow } from '@/components/ui/FieldRow';
import { labelOf, nameIn, shownDocuments, variantNames, type ShownDocuments, type VariantNames } from './memberLabels';
import { Shown, type TextPart } from '@/components/ui/ShownText';
import {
  coversStep, emptyPipelineSelection, selectRun, selectStep, selectSweepGroup, selectSweepValue, selectedRuns, type MapWire, type PipelineSelection, type PipelineSelectionState,
} from '@/features/pipeline/selection';
import { ProjectWindow, type SlotPinning } from '@/features/projectWindow/ProjectWindow';
import { ProjectSettingRows } from '@/features/projectWindow/StudioSettings';
import { useHeldGestures } from '@/features/projectWindow/heldGestures';
import { UnreadStatus } from '@/components/ui/StatusMark';
import { ProblemRow, StudioProblems, problemEntries, scopedProblems, type ProblemEntry } from '@/features/projectWindow/StudioProblems';
import { at, holds } from './model/modelGraph';
import { bindStudioCommand, commandAttributes, jobAllowsCommand, type StudioCommand } from '@/features/projectWindow/studioCommands';
import {
  noViews, pinProjectWindowSlot, projectWindowSlotView, showProjectWindowView, useProjectWindowState, type ProjectWindowSlot,
} from '@/features/projectWindow/projectWindowState';
import { pinnableViews, stepModelSource, usePinnedSubject } from './pinnedSlot';
import {
  AnalysisDocumentSchema, StepReferenceSchema, StudioProjectRenameSchema, type PresentationDocument, type PresentationPosition, type ProjectValueEdit,
  type StudioActivityJob, type StudioJobSubmission, type StudioMachineQuote, type StudioProjectOpened, type Refusal as StudioProblem,
  type LoadedModelReference, type StudioSavedTrainKey, type StepReference, type SubsetTerms,
  type StudioCheckpointRuleRequest, type JsonValue, type SweepExceptionTerms, type StudioPlanReviewSource, type StudioProjectWindowMapException, type ModelAddress, type PatchValue,
  type StudioClassField, type StudioProjectSnapshot, type StudioProjectFilePatch, type InputBinding, type Step, type StudioPlannedOutput,
  type KeptOutput, stepKinds,
  type RunsUnconfirmed,
} from '@/generated/studioContracts';
import { useConnection } from '@/api/connection';
import { useMachinesShown, useStudioJobActions, useStudioJobs } from '@/hooks/useStudioJobs';
import { authoredPointer, declarationAddress, ownDefinition, modelDocumentId, presentationAddress, trialDocumentId } from './authoredEdits';
import { withBaseDescendants } from './baseDescendants';
import { documentPayload, stepDocument } from './documentPayload';
import {
  keepCommand, keepsMarkedResults, KeepRow, recompute, removeKept, removeKeptCommand, stepKeeps, storeKeep, useKeptResultsDialog,
} from './resultKeeping';
import type { SceneMarking, SceneRelate } from '@/components/scene/SceneRegion';
import { reasonOf } from '@/components/values/fieldModel';
import { useManagedProjectDetails, useRecordedTerms, useStoredModel, type NamedDocumentScope } from './managedProjectDetails';
import { useTrialClock } from './useTrialClock';
import { declaredEvaluation, FigureClockContext, type DrawnFrom } from './figureClock';
import { drawnVariables } from './task/trialSample';
import { usePlayheadStore } from '@/components/timeline/trialClock';
import { planHolds, viewOffer } from './viewContent';
import {
  choosePick, clearSelection, isModelAddress, selectElement, useChoosing, useElementSelectionStore, usePick, type PickTarget,
} from '@/features/projectWindow/elementSelection';
import { createCheckpointTrain } from './createCheckpointTrain';
import { analyzeInput, createAnalyze, createReport, isReportViewSource, type ReportViewSource } from './createManagedStep';
import { createSynthesize, createTrain } from './createModelStep';
import { againBlock, runBlockReason, runExpansion, runHold, runReadiness } from './runReadiness';
import { trainingDocumentId } from './trainingDocument';
import {
  authoredTrialDomain, checkpointLabel, createEvaluation, editableCheckpointRule, storedCheckpointRule, objectiveEdits, evaluateSubject, statedObjective, evaluateSubjectEdits, exactCheckpoint,
  managedTrialKind, evaluationSubjects, authoredTrialSet, selectionCheckpoints, type CheckpointRange, type EditableCheckpointRule, type EvaluateSubject,
  type SelectionCheckpoint, type StoppedEvaluationSubject,
} from './evaluateAuthoring';
import { bindProjectEditor } from './openProjectEditor';
import { useStoreCollection } from './storeCollection';
import type { ProjectEditController } from './projectEditController';
import { stepSelections } from './authoredInputs';
import { followedReference, followedValue } from './followedBindings';
import { axisProblems, bestRankGroups, drawnPlanView, patchedStep, PlanViews, planVariants, savedRunKey, stepSourceRows, unvalued, withAuthoredSteps } from './projectWindowPlan';
import { savedRunId, sharesOf } from './planShares';
import { placeField, placeMember, placeView, removeGraphVariation, type Reveal } from './projectWindowProblems';
import { settledWindowSelection, useProjectWindowSelection } from './projectWindowSelection';
import { planWithRefusal, problemKey, type GestureFailures, type Refusal } from './refusals';
import { keptOutputName, SpaceRefusal } from './SpaceRefusal';
import { SubjectTask, TrialsEditor, type StepField } from './StudioEvaluateAuthoring';
import { SelectionRule } from './SelectionRule';
import { authoredSubset, baseRuleProblem, bindingEdit, connection, disconnection, exceptionRuleProblem, selectionProblems, inputAxisEdits, withSubsetTerms } from './selectionEdits';
import { InputEditor, type InputGesture } from './InputEditor';
import { SynthesisForm, withMethodLabels } from './SynthesisForm';
import { documentChoice } from './referenceChoices';
import { documentsOfRole } from './useProjectDocuments';
import { StudioEvaluationAttemptDetails } from './StudioEvaluationResults';
import { holdsProducts } from './OperationProducts';
import { outputName, OutputList, usePlannedOutputs, type OutputCommands } from './EvaluateOutputs';
import { focusedResult, SavedResults } from './SavedResults';
import { exportLoadedModel } from '@/api/projectFolders';
import { saveFile } from '@/components/ui/chooseFile';
import { filesRemoval, RunRemovalContext, useRunRemovalDialog } from './runRemoval';
import { AskStoreContext, askStoreWith, sendWithStore } from './storeChoice';
import {
  jsonPointerPath, StudioStepField, StudioTrainAuthoringForm, SweepFieldItems, useStepEditors, useTrainClassFields, useTrainFieldLabels,
} from './StudioTrainAuthoringForm';
import {
  TrialSweepItems, TrialObjectiveInspector, measureAnchor, TrialObjectiveTable, type TrialRuns, TrialTaskForm, TrialTaskOutline, useTrialAuthoring,
  type TrialChangeScope,
} from './StudioTrialAuthoring';
import { TrialTaskDocument, trialTaskInspector, unfedTasks } from './task/trialTask';
import { trainGuards } from './TrainGuards';
import { longRuns, useSideRuns, type LongRun } from './sideRuns';
import { documentFamily, fittedModel, useProjectDocuments, type DocumentRole } from './useProjectDocuments';
import { LoadedModelFacts } from './LoadedModelFacts';
import { useManagedAnalyze } from './useManagedAnalyze';
import { useKeptStepReads } from './stepReads';
import { useSavedPlan } from './useSavedPlan';
import { useStepTrials } from './useStepTrials';
import { viewName, stepReport, useManagedReport } from './useManagedReport';
import { ScrollFade } from '@/components/ui/ScrollFade';
import type { AxisMenu } from '@/components/pipeline/PipelineRunMarks';
import { UseSetItems, setAuthoring } from './setAuthoring';
import { setEntries, setSelection, shownSet, useSetShown } from './set/setShown';
import { setViewRegion } from './set/SetView';
import { entryValues, stepSetUses } from './set/setReads';
import { taskSetUses } from './task/taskSetUses';
import { atRest, useSceneGeometry } from '@/components/scene/useSceneGeometry';
import type { SceneTrial } from '@/components/scene/trialScene';
import { StudioName, studioLabel, studioTip } from '@/help/StudioName';

const noOpenedGroups: OpenedGroups = {};

type EditorSession = ReturnType<typeof bindProjectEditor>;
/** The Model's own initial state, at which the Scene's geometry tells whether the Model has anything to draw. */
/** What a Scene draws of a step the clock does not read: its Model at rest. */
const restTrial: SceneTrial = { picked: undefined, possible: [], reading: false, frame: 0, task: undefined, trails: false };
const slots = ['primary', 'secondary'] as const;
/** The anchor of an Evaluate's sampled number of trials, which the Trials editor draws. */
const trialCount = '/params/trial_set/count';

/** Whether a patch or sweep at `path` binds a step input (`inputs.<role>`), so that its value is an InputBinding. */
const bindsInput = (path: string) => /^inputs\.[^.]+$/.test(path);

/**
 * A patch's value as an exception shows it: a value read from another role's run by that run, an input binding by
 * what it reads (`stepName`, given for a value at an input binding, names a step), any other value as written.
 */
function valueText(value: JsonValue, stepName?: (id: string) => string) {
  const follow = followedValue(value) ?? followedReference(value);
  if (follow) return 'value' in follow ? studioFormat('followedSetting', { role: humanizeLabel(follow.of), setting: follow.value })
    : studioFormat('followedFrom', { role: humanizeLabel(follow.of) });
  const selections = stepName && stepSelections(value as InputBinding);
  if (selections) return selections.map(({ step }) => stepName(step)).join(', ');
  return typeof value === 'string' ? value : JSON.stringify(value);
}

/**
 * The label of the field a sweep exception patches, as the Service names it for the patch's path. A Train path the
 * Service does not name (the exception outlived its field) is drawn by its last segment; a Model target as written.
 */
function exceptionFieldLabel(path: string, labels: Readonly<Record<string, string>>, trainLabels: ReadonlyMap<string, string>) {
  return labels[path] ?? trainLabels.get(path) ?? (path.startsWith('{') ? path : humanizeLabel(path.split('.').at(-1)!));
}
/** A patch to a Set the runs use in trials (`set_fields.<name>…`), by the Set's label: the use, its removal, or a value. */
function trialSetPatchText(path: string, patch: PatchValue, set: string, stepName: (id: string) => string) {
  const whole = path.split('.').length === 2;
  if (!('value' in patch)) return studioFormat(whole ? 'setOutOfTrials' : 'setInTrials', { set }) + (whole ? '' : ` ${studioName('remove')}`);
  return whole ? studioFormat('setInTrials', { set }) : `${studioFormat('setInTrials', { set })} ${valueText(patch.value, stepName)}`;
}

/**
 * What an exception's patches change, one text each. A class chosen for the runs reads by the field and the class's
 * label (`Optimizer AdamW`); the parameters choosing it wrote are the class's and are not listed.
 */
function exceptionPatchTexts(
  patches: Readonly<Record<string, PatchValue | null>>, labels: Readonly<Record<string, string>>,
  trainLabels: ReadonlyMap<string, string>, classes: readonly StudioClassField[], stepName: (id: string) => string,
): string[] {
  const entries = Object.entries(patches);
  const chosen = classes.flatMap((field) => {
    const path = jsonPointerPath(field.id);
    for (const [at, patch] of entries) {
      const option = patch && 'value' in patch && at.startsWith(path + '.') && !at.slice(path.length + 1).includes('.')
        ? field.options.find(({ value }) => value === patch.value) : undefined;
      if (option) return [{ path, tag: at, text: `${field.label} ${option.label}` }];
    }
    return [];
  });
  return entries.flatMap(([path, patch]) => {
    const pick = chosen.find((entry) => path === entry.tag);
    if (pick) return [pick.text];
    if (!patch || chosen.some((entry) => path.startsWith(entry.path + '.'))) return [];
    if (path.startsWith('set_fields.')) return [trialSetPatchText(path, patch, labels[path] ?? studioName('set'), stepName)];
    return [`${exceptionFieldLabel(path, labels, trainLabels)} ${'value' in patch ? valueText(patch.value, bindsInput(path) ? stepName : undefined) : studioName('remove')}`];
  });
}

type WindowPanel = { kind: 'activity' } | {
  kind: 'problems';
  /** The step, the Model member of a step, or the unavailable package whose Problems the panel lists; null for all. */
  scope: { step: string; variant: string | null; element?: ModelAddress } | { package: string } | null;
  opener: HTMLElement | null;
};
export interface ProjectWindowCommandScope {
  readonly editor: ProjectEditController;
  readonly selection: PipelineSelectionState;
  readonly variantId: string | null;
  readonly plan: PlanView;
  readonly projection: ShownPlan | undefined;
  onSelectionChange(selection: PipelineSelectionState): void;
  selectCreatedStep(stepId: string, view?: 'model' | 'runs' | 'analysis' | 'document'): void;
}

export type ProjectWindowCommands = {
  onNewStep?: (source: PipelineMapStepSource, scope: ProjectWindowCommandScope) => void | Promise<void>;
};

async function checkpointNewStep(source: PipelineMapStepSource, scope: ProjectWindowCommandScope) {
  if (!scope.projection) return;
  const id = await createCheckpointTrain(scope.editor, source, scope.plan, scope.projection);
  scope.selectCreatedStep(id);
}


export default function StudioProjectWorkspace({
  document, onNewStep = checkpointNewStep,
}: { document: StudioProjectOpened } & ProjectWindowCommands) {
  const [load, setLoad] = useState<{ session: EditorSession } | { error: string }>();
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    try {
      const session = bindProjectEditor(document);
      setLoad({ session });
      return session.close;
    } catch (cause) {
      setLoad({ error: shownError(cause) });
    }
  }, [document, retry]);

  if (!load) return <main aria-busy="true" />;
  if ('error' in load) return (
    <main className="p-4"><p role="alert">{load.error}</p>
      <Button onClick={() => setRetry((attempt) => attempt + 1)}><StudioName id="retry" /></Button>
    </main>
  );
  return <ManagedProjectWindow session={load.session} onNewStep={onNewStep} />;
}

/** The key of a step being added, which no authored step can have. */
const addingStepId = ' adding';

function ManagedProjectWindow({ session, onNewStep }: { session: EditorSession } & ProjectWindowCommands) {
  const stoppedCheckpointId = useId();
  const { editor } = session;
  const snapshot = useSyncExternalStore(editor.subscribe, editor.getSnapshot);
  const { saved, configuration, pending, outside } = snapshot;
  const jobs = useStudioJobs();
  const connectionKind = useConnection().kind;
  const connected = connectionKind === 'connected';
  /** A window that cannot reach the service; one still connecting may yet, and a gesture made then waits. */
  const reachable = connectionKind !== 'unreachable';
  const queries = useQueryClient();
  const actions = useStudioJobActions();
  const [windowState, setWindowState, windowEdited] = useProjectWindowState(saved.project_id);
  const drawerSections = useDrawerSections(windowState, setWindowState);
  const setShown = useSetShown(windowState, setWindowState);
  const elements = useElementSelectionStore();
  const playhead = usePlayheadStore();
  const armedPick = usePick(elements);
  const choosing = useChoosing(elements);
  const mapPick = useMemo(() => armedPick && {
    accepts: armedPick.accepts, choose: (target: PickTarget) => { choosePick(elements, target); },
  }, [armedPick, elements]);
  const selectedElements = useStore(elements, (current) => current.selection);
  const mapViewport = useRef<CanvasViewport>(null);
  // Isolating a step selects it, so that the step a menu was opened on is the one isolated and shown.
  const mapIsolation = useMapIsolation((stepId) => {
    if (selection.stepId !== stepId) selection.select(selectStep(latestState.current, stepId));
  });
  const plans = useSavedPlan(editor);
  useKeptStepReads(saved.revision, connected);
  const namedDocuments = shownDocuments(snapshot.draft, plans.project.documents);
  const selection = useProjectWindowSelection(Object.keys(saved.project.steps ?? {})[0] ?? null, plans.inTurn);
  /** The failure of the last gesture that has no object of its own to land on. */
  const [commandError, setCommandError] = useState<unknown>();
  /** The last refused gesture, shown on the object it acted on. */
  const [refusal, setRefusal] = useState<Refusal>();
  /** The refusal of the selected Train step's authoring read, which is drawn on the step while it holds. */
  const [readRefusal, setReadRefusal] = useState<Refusal & { kind: 'step' }>();
  const commandFailed = (error: unknown) => {
    if (!isUnanswered(error)) setCommandError(error);
  };
  const [machines, setMachines] = useState<Readonly<Record<string, string>>>({});
  const { data: authoringCatalog, error: catalogError } = useAuthoringCatalog();
  const [machineQuote, setMachineQuote] = useState<StudioMachineQuote>();
  /** The long runs a Run waits for the user to confirm, and what starts them once confirmed. */
  const [longConfirmation, setLongConfirmation] = useState<{ runs: readonly LongRun[]; start(confirmed: readonly string[]): void }>();
  const [rename, setRename] = useState<{ name: string; revision: string }>();
  /** The update a Run Until or Resume Until being asked for stops at, while its dialog is open. */
  const [until, setUntil] = useState<{ command: 'runUntil' | 'resumeUntil'; update: number | null }>();
  const projectNameProblemId = useId();
  const projectNameProblem = refusal?.kind === 'projectName' && rename?.revision === saved.revision && !outside
    ? refusal.reason : undefined;
  /** How many of its edits are waiting or in flight. */
  const [edits, setEdits] = useState(0);
  /** A step being added, drawn on the map from the gesture until its gestures settle on a plan that has it. */
  const [adding, setAdding] = useState<{ kind: PlanStepView['kind']; after?: string; revision: string }>();
  const busy = edits > 0;
  const [renamingStep, setRenamingStep] = useState<MapStepRename['editing']>(null);
  const [stepFocus, setStepFocus] = useState<MapStepRename['focus']>(null);
  const [panel, setPanel] = useState<WindowPanel | null>(null);
  useEffect(() => {
    const openActivity = () => {
      delete document.documentElement.dataset.studioOpenActivity;
      setPanel({ kind: 'activity' });
    };
    window.addEventListener('studio-native-open-activity', openActivity);
    if (document.documentElement.dataset.studioOpenActivity) openActivity();
    return () => window.removeEventListener('studio-native-open-activity', openActivity);
  }, []);
  const [focusRequest, requestSlotFocus] = useState(0);
  const [pivotSlots, setPivotSlots] = useState<Partial<Record<ProjectWindowSlot, string>>>({});
  const [problemReveal, setProblemReveal] = useState<{
    revision: string;
    variant: string | null;
    runId: string | null;
    reveal: Reveal;
  }>();
  const [excludedUsers, setExcludedUsers] = useState<Readonly<Record<string, readonly string[]>>>({});
  /** The exception a field's source revealed, shown in its step's Exceptions while the revision stands. */
  const [exceptionReveal, setExceptionReveal] = useState<{ revision: string; step: string; id: string }>();
  /** A field of a step's definition to put the keyboard on once the Runs view's inspector shows it. */
  const [fieldFocus, setFieldFocus] = useState<FieldFocusRequest & { step: string }>();
  const [focusFirstModel, setFocusFirstModel] = useState<string>();
  const insertMenu = useStepInsertMenu();
  const latestRevision = useRef(saved.revision);
  latestRevision.current = saved.revision;
  const [resultAttempt, setResultAttempt] = useState<{ runId: string; jobId: string }>();
  const [reportChoices, setReportChoices] = useState<{ revision: string; figures: ReportViewSource[] }>();
  const [openCardMenu, setOpenCardMenu] = useState<{ step: string; id: CardMenuId }>();
  const submission = useRef<{ intent: string; token: string }>(undefined);
  const [runSending, setRunSending] = useState(false);
  const { shown } = plans;
  /** How the regions that draw the plan mark its pending read. */
  const planPending: RegionPending | undefined = !plans.waiting ? undefined : shown ? 'earlier' : 'first';
  useEffect(() => {
    if (adding && edits === 0 && plans.current) setAdding(undefined);
  }, [adding, edits, plans.current]);
  const refetchPlan = plans.refetch;
  const variants = useMemo(() => planVariants(shown), [shown]);
  const variant = selection.variantId ?? variants[0] ?? null;
  const missingVariant = selection.variantId !== null && !variants.includes(selection.variantId);
  /** The shown variant is the primary one, as it will be when none has been chosen before a plan names them. */
  const primaryVariant = shown ? variant !== null && variant === variants[0] : selection.variantId === null;
  /** Whether a command of the primary variant applies: until a plan names the variants it may, and a gesture waits. */
  const variantApplies = shown ? primaryVariant : true;
  const [planViews] = useState(() => new PlanViews());
  const plan = useMemo(() => {
    const read = drawnPlanView(plans.drawn, variant, planViews);
    const drawn = withMethodLabels(plans.whole ? read : withAuthoredSteps(read, plans.project, saved), plans.project, authoringCatalog);
    const { pending } = plans.drawn;
    return variant === null || !pending.size ? drawn : { ...drawn, steps: drawn.steps.map((step) => {
      const mark = pending.get(stepAddressId(variant, step.id))?.mark;
      return mark ? patchedStep(step, { pending: mark }) : step;
    }) };
  }, [plans.project, plans.drawn, plans.whole, saved, variant, authoringCatalog, planViews]);
  const shownPlan = useMemo(() => planWithRefusal(planWithRefusal(plan, readRefusal), refusal), [plan, readRefusal, refusal]);
  const activityResultState = useMemo<ActivityResultState>(() => {
    const states = new Map(plan.steps.flatMap(({ runs }) => runs.flatMap(({ state, results }) =>
      results.map(({ jobId }) => [jobId, state] as const))));
    return (job) => states.get(job.job_id);
  }, [plan]);
  const activityRunName = useMemo(() => {
    const map = shown?.window_map;
    const names = new Map(map?.rows.map(({ key, name }) => [savedRunId(key), name]));
    const requests = new Map(map?.requests?.filter(({ element }) => element == null)
      .map(({ key, request_id }) => [savedRunId(key), request_id]));
    return (job: StudioActivityJob) => job.project_id === saved.project_id && requests.get(job.run_key) === job.request_id
      ? names.get(job.run_key) : undefined;
  }, [shown, saved.project_id]);
  const runMenu: RunMenu = (runs) => {
    const owner = runs[0] && plan.steps.find(({ id }) => id === (JSON.parse(runs[0].id) as string[])[1]);
    return [
      ...owner && stepKinds[owner.kind].checkpoints && runUntilCommand ? [runUntilCommand] : [],
      ...owner && stepKinds[owner.kind].checkpoints && resumeUntilCommand ? [resumeUntilCommand] : [],
      ...owner ? [sets.duplicateRun(owner, runs)] : [],
      ...owner && stepKinds[owner.kind].checkpoints && runs.length === 1 ? [exportModel(runs[0])] : [],
      ...owner?.id === step?.id ? sideRuns.runMenu(runs) : [],
      ...runs.length === 1 && runs[0].failedOpening ? [dismissOpening(runs[0])] : [],
    ];
  };
  /** Dismiss on a run whose machine opening failed: its row of that opening ends. */
  function dismissOpening(run: PlanRunView) {
    return bindStudioCommand('dismiss', () => {
      void perform(async (current) => { await dismissFailedOpening(current.project_id, savedRunKey(run.id)); },
        (reason) => ({ kind: 'runs', reasons: { [run.id]: reason } }));
    }, { subject: run.label, instance: run.id });
  }
  /** Export: the Model and weights of a checkpointing run's latest successful update, as a model file. */
  function exportModel(run: PlanRunView) {
    const row = shown?.rows.find(({ key }) => savedRunId(key) === run.id);
    const result = row?.result;
    const updates = result?.progress?.completed;
    return bindStudioCommand('export', () => {
      if (!row || !result || !updates) return;
      void perform(async (current) => {
        const { archive, name } = await exportLoadedModel(current.project_id, {
          revision: current.revision, key: row.key, job_id: result.job_id, completed_updates: updates,
        }, editor.signal);
        await saveFile(archive, name);
      }, (reason) => ({ kind: 'runs', reasons: { [run.id]: reason } }));
    }, { subject: run.label, instance: run.id, enabled: !!updates });
  }
  const runRemoval = useRunRemovalDialog(plans.read);
  const keptResults = useKeptResultsDialog();
  const storeCollection = useStoreCollection({
    project: saved.project_id, signal: editor.signal, perform: (work) => void perform(work), changed: () => void refetchPlan(),
  });
  const choiceMenu = useChoiceMenu();
  const sets = setAuthoring({
    editor, project: saved.project, applies: !outside && reachable && variantApplies,
    perform, state: () => latestState.current, select: (next) => selection.select(next), confirmRemoval: runRemoval.confirm,
    ask: (anchor, choices) => askStore(anchor, choices), planStep: (id) => plan.steps.find((planned) => planned.id === id),
  });
  const axisProblem = (stepId: string, axis: string) => axisProblems(shown, stepId, axis, variant)[0];
  const axisRefusal = (stepId: string, axis: string) => {
    if (refusal?.kind === 'axis' && refusal.step === stepId && refusal.axis === axis) return refusal.reason;
    const problem = axisProblem(stepId, axis);
    return problem && studioProblemDetail(problem);
  };
  const axisMenu: AxisMenu = (stepId, axis) => {
    const planned = plan.steps.find(({ id }) => id === stepId);
    const values = planned?.sweeps.find(({ id }) => id === axis)?.values ?? [];
    const reads = planned?.sweeps.find(({ id }) => id === axis)?.reads;
    const subject = planned?.kind === 'evaluate' ? planned.inputs.find(({ id }) => id === 'subject')?.sourceStepId : undefined;
    const model = modelDocumentId(planned?.documentIds) ??
      (subject ? modelDocumentId(plan.steps.find(({ id }) => id === subject)?.documentIds) : undefined);
    const problem = axisProblem(stepId, axis);
    return {
      picker: sets.axisPicker(stepId, axis),
      open: reads?.kind === 'set' ? () => {
        if (selection.stepId !== stepId) selection.select(selectStep(latestState.current, stepId));
        setShown.open({ set: reads.set }, focusSlot);
      } : undefined,
      commands: sets.axisCommands(stepId, axis, {
        model: !!model, empty: !values.some(({ id }) => id !== unvalued),
        refused: problem?.code === 'models_differ' ? studioProblemDetail(problem) : undefined,
      }),
      removeValue: (value, label) => sets.removeValue(stepId, axis, value, label),
      refusal: axisRefusal(stepId, axis),
    };
  };
  const step = plan.steps.find(({ id }) => id === selection.stepId);
  const selectedOutputs = usePlannedOutputs(saved.project_id, shown?.revision, variant,
    step && saved.project.steps?.[step.id]?.kind === 'evaluate' ? step.id : undefined);
  const state = shown ? settledWindowSelection(plan, selection.pipeline) : selection.pipeline;
  const latestState = useRef(state);
  latestState.current = state;
  const savedFocus = windowState.focus;
  const savedStep = windowState.stepId;
  const restoredSelection = useRef(false);
  useEffect(() => {
    if (restoredSelection.current || !savedFocus && !savedStep) return;
    restoredSelection.current = true;
    if (selection.edited) return;
    if (savedFocus) selection.select(selectRun(emptyPipelineSelection, savedFocus));
    else if (savedStep && saved.project.steps?.[savedStep]) selection.select(selectStep(emptyPipelineSelection, savedStep));
  }, [savedFocus, savedStep, selection, saved.project.steps]);
  const selectedStep = selection.stepId;
  useEffect(() => {
    if (!selection.edited) return;
    setWindowState((current) => current.stepId === (selectedStep ?? undefined) ? current
      : { ...current, stepId: selectedStep ?? undefined });
  }, [selectedStep, selection.edited, setWindowState]);
  const focusStep = state.focus?.stepId;
  const focusRun = state.focus?.runId;
  useEffect(() => {
    if (!selection.edited) return;
    setWindowState((current) => current.focus?.stepId === focusStep && current.focus?.runId === focusRun ? current
      : { ...current, focus: focusStep === undefined || focusRun === undefined ? undefined : { stepId: focusStep, runId: focusRun } });
  }, [focusStep, focusRun, selection.edited, setWindowState]);
  /** The step is selected whole: alone, by all of its runs, or as the reader of a selected wire, whose editors write its definition. */
  const singleStep = !!step && (coversStep(step, state.selection) || !state.selection && state.wire?.reader === step.id);
  const wholeStep = singleStep && primaryVariant;
  /** The selected values as an edit names them; the runs an optional axis keeps are named by row. */
  const valueTerms = state.selection?.kind === 'values' && !state.selection.terms.some(({ valueIds }) => valueIds.includes(unvalued))
    ? state.selection.terms : undefined;
  /** The one value of a named axis or set entry selected on the step, which a Model edit is stored on. */
  const selectedValue = primaryVariant && valueTerms?.length === 1 && valueTerms[0].valueIds.length === 1 &&
    state.selection?.kind === 'values' && state.selection.stepId === step?.id
    ? { axis: valueTerms[0].sweepId, value: valueTerms[0].valueIds[0] } : undefined;
  const canAuthorSweep = (id: string) => primaryVariant && ownDefinition(saved.project, id, true) !== null;
  /** Why unavailable package `name` cannot be used, which its own Problem says. */
  function packageReason(name: string) {
    const problem = shown?.window_map?.problems.find((item) => item.code === 'package_unavailable' && item.package === name);
    if (!problem) throw new Error(`The plan names no Problem for package ${name}`);
    return studioProblemDetail(problem);
  }
  /** The plan's Problems on a step's Method and training fields, each with the anchor of the field it names. */
  const stepFieldProblems = (stepId: string) => (shown?.window_map?.problems ?? []).flatMap((problem) => {
    const at = problem.at ?? {};
    const target = at.step === stepId && (at.variant == null || at.variant === variant) &&
      (at.part?.part === 'method' || at.part?.part === 'training') ? placeField(at.part)?.target : undefined;
    return target ? [{ target, problem }] : [];
  });
  /** The mark of a field that needs unavailable package `name`, which reveals the package's own Problem. */
  const packageMark = (name: string) => <PackageProblem reason={packageReason(name)}
    onReveal={(opener) => setPanel({ kind: 'problems', scope: { package: name }, opener })} />;
  const authored = step && saved.project.steps?.[step.id];
  const subjectCheckpoint = authored?.kind === 'evaluate' ? exactCheckpoint(authored) : undefined;
  const authoring = step && (primaryVariant && ownDefinition(saved.project, step.id, true) !== null ||
    wholeStep && authored?.kind === 'train') &&
    state.selection ? {
    editor, stepId: step.id, step, selection: state.selection,
    onRefused: (reason: string | undefined) => setReadRefusal((current) => reason ? { kind: 'step', step: step.id, reason }
      : current?.step === step.id ? undefined : current),
    onChooseSweepValue: (sweepId: string, valueId: string, extend: boolean) => {
      selection.select(selectSweepValue(latestState.current, step.id, sweepId, valueId, extend));
    },
    reasons: new Map(stepFieldProblems(step.id).flatMap(({ target, problem }) => problemPackage(problem) === undefined
      ? [[target, studioProblemDetail(problem)] as const] : []).reverse()),
    marks: new Map(stepFieldProblems(step.id).flatMap(({ target, problem }) => {
      const name = problemPackage(problem);
      return name !== undefined ? [[target, packageMark(name)] as const] : [];
    })),
  } : null;
  const trainLabels = useTrainFieldLabels(editor, step?.kind === 'train' ? step.id : undefined);
  const trainingDocument = step?.kind === 'train' ? trainingDocumentId(step.documentIds) : undefined;
  const trainClasses = useTrainClassFields(editor, step?.kind === 'train' ? step.id : undefined);
  const runTarget: PipelineSelection = state.selection ?? { kind: 'steps', stepIds: plan.steps.map(({ id }) => id) };
  const runIds = new Set(plan.steps.flatMap((item) => selectedRuns(item, runTarget).map(({ id }) => id)));
  const shownResult = focusedResult(shown, step?.id, state.focus?.runId, runIds, resultAttempt);
  const { row, scene: sceneRows, evaluation: selectedEvaluation } = shownResult;
  /** The row of `plan`'s rows of the step that the focus or selection picks, else its first. */
  const pickedRow = (from: ShownPlan | undefined) => {
    const rows = from?.window_map?.rows.filter(({ key }) => key.step === step?.id && key.variant === variant) ?? [];
    const selected = rows.filter(({ key }) => runIds.has(savedRunId(key)));
    return { rows, selected, row: selected.find(({ key }) => savedRunId(key) === state.focus?.runId) ?? selected[0] ?? rows[0] };
  };
  const { selected: selectedDefinitionRows, row: namedRow } = pickedRow(shown);
  const namedRun = namedRunOf(namedRow, plans.current, !!step?.pending);
  /**
   * The run the window draws the step's views of: of the drawn plan, which draws a pending step from an earlier plan, so
   * the views stay while the saved revision's plan has yet to name the run.
   */
  const drawnRun = pickedRow(plans.drawn.plan).row?.key ?? namedRow?.key;
  /** The runs the shown plan names for a step, as last rendered; a held gesture reads them when it runs. */
  const shownRuns = useRef<(id: string) => StudioSavedTrainKey[]>(undefined);
  shownRuns.current = (id) => shown?.window_map?.rows.filter(({ key }) => key.step === id).map(({ key }) => key) ?? [];
  const { whenCurrent } = plans;
  /** The saved revision's run of `drawn`'s key, once that revision's step is known; an edit made on `drawn` applies to it. */
  const heldRun = useCallback((drawn: StudioSavedTrainKey) =>
    runOnceKnown(whenCurrent, (id) => shownRuns.current!(id), drawn), [whenCurrent]);
  /** While the selected step is pending in the saved revision's plan, what waits on its run asks for the step first. */
  const awaitedStep = plans.current && step?.pending && variant !== null ? { variant, step: step.id } : undefined;
  const { demand } = plans;
  useEffect(() => {
    if (!awaitedStep) return;
    const request = new AbortController();
    demand(awaitedStep.variant, awaitedStep.step, request.signal);
    return () => request.abort();
  }, [demand, awaitedStep?.variant, awaitedStep?.step]);
  const modelSource = stepModelSource(plan, step);
  const stored = useStoredModel(editor, step, modelSource);
  /** The Loaded Model the Model view shows in place of the step's Model, which the step does not read. */
  const [viewedLoaded, setViewedLoaded] = useState<{ step: string | undefined; document: string }>();
  const viewing = viewedLoaded?.step === step?.id ? viewedLoaded?.document : undefined;
  const viewedModel = useStoredModel(editor, undefined, fittedModel(viewing ? saved.project.documents?.[viewing] : undefined));
  const loaded = viewing && viewedModel ? { document: viewing, model: viewedModel } : undefined;
  const restGeometry = useSceneGeometry(saved.project_id, stored ? { document_id: stored.id, revision: saved.revision } : null, atRest)?.at(0);
  const scoredBy = authored?.kind === 'evaluate' ? evaluateSubject(authored) : undefined;
  /** An Evaluate is scored by the Objective of the Train that made its checkpoint, or by the one it names itself. */
  const scored = authored?.kind !== 'evaluate' || scoredBy?.kind === 'steps' || scoredBy?.kind === 'document' && !!scoredBy.objective;
  const operations = step?.kind === 'analyze' && drawnRun ? (shown?.window_map?.analysis_elements ?? []).flatMap(({ key, kind, requests }) =>
    kind === 'analyze' && savedRunId(key) === savedRunId(drawnRun) ? requests : []) : [];
  const operationProducts = operations.some(holdsProducts);
  const operationsUnread = operations.some((request) => !resultsRead(request));
  const views = !step ? noViews : viewOffer({
    step, trainingForm: !!trainingDocument && !!authoring, planRead: planHolds(shown, step.id), run: !namedRow ? 'none' : namedRow.resolved === false ? 'unresolved' : 'resolved',
    objective: scored, model: stored?.value,
    scenePlaces: restGeometry?.kind === 'ready' ? restGeometry.geometry.elements.length > 0 : undefined,
    runProblems: (drawnRun && step.runs.find(({ id }) => id === savedRunId(drawnRun))?.problems) ?? [],
    results: !!plans.error || shownResult.unread || operationsUnread || !!shownResult.row || !!shownResult.evaluation?.checkpoint_series ||
      !!shownResult.evaluation?.result || operationProducts,
    report: !!stepReport(snapshot, step?.id).report,
    sets: stepSetUses(step).length > 0,
  });
  /** The Set the Set view shows on the step, and the rows and entry in scope the selection gives it. */
  const setOnStep = step && shownSet(saved.project, step, setShown.shown);
  const setMarks = setSelection({ project: saved.project, composed: saved.composed, step, selection: state.selection, shown: setOnStep });
  /**
   * The entry in scope as every Model view of the step reads it; `[×]` in their headers leaves it. Where the step uses
   * the Set across runs and the selection is one run, the view edits that run; a family's runs are edited as the entry.
   */
  const scopeRuns = setMarks.scope && setMarks.axis !== undefined && step
    ? entryValues(step, setMarks.axis, setEntries(saved.project, saved.composed, setMarks.scope.set), setMarks.scope.entry) : [];
  const entryInScope = setMarks.scope && {
    ref: { set: setMarks.scope.set, entry: setMarks.scope.entry },
    runs: setMarks.scope.member !== undefined || scopeRuns.length === 1,
    set: labelOf(saved.project.documents, setMarks.scope.set),
    label: labelOf(setEntries(saved.project, saved.composed, setMarks.scope.set), setMarks.scope.entry),
    leave: () => chooseSetEntry(setMarks.scope!.set, null),
  };
  /** Selects `entry` of the shown Set: its runs, where the step uses the Set across runs, else the entry itself. */
  function chooseSetEntry(set: string, entry: string | null, member?: string) {
    if (!step) return;
    if (!setMarks.axis) {
      setShown.choose(entry === null ? { set } : { set, entry, ...member !== undefined && { member } });
      return;
    }
    const values = entry === null ? [] : entryValues(step, setMarks.axis, setEntries(saved.project, saved.composed, set), entry);
    selection.select(values.length ? selectSweepGroup(step.id, [{ sweepId: setMarks.axis, valueIds: values }])
      : selectStep(latestState.current, step.id));
    setShown.choose({ set });
  }
  const pins = windowState.secondaryView ? windowState.pins ?? {} : {};
  const preferredView = (slot: ProjectWindowSlot) => slot === 'primary' ? windowState.primaryView : windowState.secondaryView;
  /** The slot pinned to a step other than the selected one whose Scene is shown, which the clock reads. */
  const clockSlot = slots.find((slot) => pins[slot] && pins[slot].stepId !== step?.id && preferredView(slot) === 'scene');
  const held = {
    primary: usePinnedSubject({ editor, plan, shown, variant, pin: pins.primary, selectedStep: step?.id, clocked: clockSlot === 'primary' }),
    secondary: usePinnedSubject({ editor, plan, shown, variant, pin: pins.secondary, selectedStep: step?.id, clocked: clockSlot === 'secondary' }),
  };
  const clockSubject = clockSlot && held[clockSlot].step ? held[clockSlot] : undefined;
  const slotOffer = (slot: ProjectWindowSlot) => held[slot].step ? held[slot].views : views;
  const primaryView = projectWindowSlotView(windowState, 'primary', slotOffer('primary').available);
  const secondaryView = projectWindowSlotView(windowState, 'secondary', slotOffer('secondary').available);
  const focusSlot = secondaryView && windowState.focusedSlot === 'secondary' ? 'secondary' : 'primary';
  const focusView = focusSlot === 'secondary' ? secondaryView : primaryView;
  /** Whether the focused slot shows a pinned step other than the selected one, which the selection's commands do not reach. */
  const focusHeld = !!held[focusSlot].step;
  /** A pin follows the step's run once the saved revision's plan names it, and stays while it is pending. */
  const pinRun = namedRun !== pendingRun && namedRun && savedRunId(namedRun);
  useEffect(() => {
    setWindowState((current) => slots.reduce((next, slot) => {
      const pin = next.pins?.[slot];
      return pin && pin.stepId === step?.id && pinRun && pin.runId !== pinRun
        ? pinProjectWindowSlot(next, slot, { ...pin, runId: pinRun }) : next;
    }, current));
  }, [pinRun, setWindowState, step?.id]);
  const projectSteps = saved.project.steps;
  useEffect(() => {
    setWindowState((current) => slots.reduce((next, slot) => {
      const pin = next.pins?.[slot];
      return pin && !projectSteps?.[pin.stepId] ? pinProjectWindowSlot(next, slot, undefined) : next;
    }, current));
  }, [projectSteps, setWindowState]);
  const revealed = problemReveal?.revision === saved.revision && problemReveal.variant === variant &&
    problemReveal.reveal.step === step?.id && problemReveal.runId === (state.focus?.runId ?? null)
    ? problemReveal.reveal : undefined;
  /** A revealed field its view marks and focuses itself, instead of a banner; a step's own fields are in the inspector. */
  const fieldReveal = revealed && revealed.view === placeView(revealed.place) && placeField(revealed.place) ? revealed : undefined;
  /** The steps an edit of the selected step reaches outside a document view, drawn lit: it and the steps based on it. */
  const reachedSteps = wholeStep && step?.kind === 'train' ? withBaseDescendants(saved.project, [step.id]) : undefined;
  /**
   * The steps a view of the document the step reads in `field` lights: those that read it or a document based on it,
   * less those taken out. An edit there is made for the lit steps. From an Evaluate step the document's Train readers
   * are drawn as readers and are lit only when put in, and the step is lit even while it follows its subject's.
   */
  function documentScope(field: 'graph' | 'task' | 'objective' | 'training' | 'analysis'): NamedDocumentScope | undefined {
    const ids = step?.documentIds;
    const document = field === 'graph' ? modelDocumentId(ids)
      : field === 'task' || field === 'objective' ? trialDocumentId(ids, field)
          : field === 'analysis' ? ids?.payload : trainingDocumentId(ids);
    const evaluating = step?.kind === 'evaluate' && (field === 'graph' || field === 'task');
    const analyzing = step?.kind === 'analyze' && field === 'analysis';
    const producing = !!step && stepKinds[step.kind].produces_model;
    if (!document || !step || !singleStep || !shown || !producing && !evaluating && !analyzing) return undefined;
    const localVariant = Boolean(saved.project.sweep && !primaryVariant && field === 'graph');
    if (!localVariant && !wholeStep) return undefined;
    const family = documentFamily(saved.project, document);
    const users = new Set(plan.steps.filter(({ documentUses }) => documentUses?.some((used) => family.has(used)))
      .map(({ id }) => id));
    if (evaluating) users.add(step.id);
    if (!users.has(step.id)) return undefined;
    const key = JSON.stringify([step.id, document, variant]);
    if (localVariant) return { document, key, users, lit: users, localVariant };
    const toggled = excludedUsers[key] ?? [];
    const reader = (id: string) => evaluating && plan.steps.find((item) => item.id === id)?.kind !== 'evaluate';
    return { document, key, users, lit: new Set([...users].filter((id) =>
      id === step.id || (reader(id) ? toggled.includes(id) : !toggled.includes(id)))) };
  }
  /**
   * With one entry of a set selected, the steps that read the set or one based on it: an edit of the entry is made for
   * the lit ones, and a set based on it holds the edit when one is taken out.
   */
  function setScope(): NamedDocumentScope | undefined {
    const read = selectedValue && step && authored?.sweep?.axes?.[selectedValue.axis];
    if (!read || !('set' in read) || !step || !shown) return undefined;
    const family = documentFamily(saved.project, read.set);
    const users = new Set(Object.entries(saved.project.steps ?? {}).flatMap(([id, item]) =>
      Object.values(item.sweep?.axes ?? {}).some((other) => other && 'set' in other && family.has(other.set)) ? [id] : []));
    const key = JSON.stringify([step.id, read.set, variant]);
    const toggled = excludedUsers[key] ?? [];
    return { document: read.set, key, users, lit: new Set([...users].filter((id) => id === step.id || !toggled.includes(id))) };
  }
  const documentScopes = {
    graph: setScope() ?? documentScope('graph'), task: documentScope('task'),
    objective: documentScope('objective'), training: documentScope('training'), analysis: documentScope('analysis'),
  };
  const activeDocumentScope = windowState.mode === 'map' || focusHeld ? undefined
    : focusView === 'model' ? documentScopes.graph
      : focusView === 'task' || focusView === 'objective' || focusView === 'training' ? documentScopes[focusView]
        : focusView === 'analysis' || focusView === 'figures' ? documentScopes.analysis
          : undefined;
  function chooseMapStep(id: string, extend: boolean) {
    if (extend && activeDocumentScope && activeDocumentScope.users.size > 1) {
      if (activeDocumentScope.localVariant || id === step?.id || !activeDocumentScope.users.has(id)) return;
      const { key } = activeDocumentScope;
      setExcludedUsers((current) => {
        const ids = current[key] ?? [];
        return { ...current, [key]: ids.includes(id) ? ids.filter((excluded) => excluded !== id) : [...ids, id] };
      });
      return;
    }
    if (!extend) setExcludedUsers({});
    setResultAttempt(undefined);
    setProblemReveal(undefined);
    // An element is selected within the step it was chosen in; choosing another step shows that step.
    if (id !== step?.id) clearSelection(elements);
    selection.select(selectStep(state, id, extend));
  }
  const ready = Boolean(shown && !pending && !outside && connected && !plans.error);
  /**
   * Whether the plan's commands apply. Only lasting conditions count: a plan still loading or a window still
   * connecting leaves the workspace unsettled, and a gesture made then is held until it settles.
   */
  const applies = Boolean((shown || plans.waiting) && !outside && reachable && !plans.error);
  const guarded = authored?.kind === 'train' ? authored.guards ?? [] : [];
  const guards = trainGuards({
    stepId: step?.id ?? '', guards: guarded,
    problems: (shown?.window_map?.problems ?? []).filter(({ at }) => at?.step === step?.id &&
      (at?.variant == null || at.variant === variant)),
    edit: step && authored?.kind === 'train' && applies && wholeStep ? (name, next) => {
      void editor.edit({ kind: 'step', id: step.id }, name,
        next.length ? [{ op: guarded.length ? 'replace' : 'add', path: '/guards', value: [...next] }] : [{ op: 'remove', path: '/guards' }]);
    } : undefined,
  });
  /** The stopped attempt of a focused single run whose checkpoints an Evaluate can use, in the plan it was read from. */
  const stoppedAttempt = ({ row, attempt }: ReturnType<typeof focusedResult>, source: ShownPlan | undefined) =>
    !saved.project.sweep && windowState.mode !== 'map' &&
    state.selection?.kind === 'rows' && state.selection.runIds.length === 1 &&
    (primaryView === 'results' || secondaryView === 'results') && row && attempt?.status === 'stopped' &&
    source?.window_map?.rows.some(({ key, evaluation_conditions }) =>
      evaluation_conditions != null && savedRunId(key) === savedRunId(row.key))
      ? attempt.job_id : undefined;
  const checkpointAttempt = stoppedAttempt(shownResult, shown);
  const stoppedCheckpoint = useQuery({
    queryKey: ['stopped-checkpoint', saved.project_id, saved.revision, checkpointAttempt],
    queryFn: ({ signal }) => fetchStoppedCheckpoint(saved.project_id, saved.revision, checkpointAttempt!, signal),
    enabled: ready && checkpointAttempt !== undefined,
  });
  useEffect(() => {
    if (!ready || !focusFirstModel || step?.id !== focusFirstModel) return;
    requestSlotFocus((count) => count + 1);
    setFocusFirstModel(undefined);
  }, [ready, focusFirstModel, step?.id]);
  const names = useMemo(() => new Map([[saved.project_id, configuration.project]]), [saved.project_id, configuration.project]);

  const runRows = shown?.rows.filter(({ key }) => runIds.has(savedRunId(key))) ?? [];
  const evaluationRows = shown?.window_map?.evaluations?.filter(({ key }) => runIds.has(savedRunId(key))) ?? [];
  const authoredMap = shown?.window_map;
  const trainRuns = new Map(shown?.rows.map((row) => [savedRunId(row.key), row]));
  const runTargets = plan.steps.flatMap((item) => selectedRuns(item, runTarget).map(({ id }) => ({ stepId: item.id, runId: id })));
  const plannedRuns = runExpansion(plan, runTargets);
  const runnableSteps = new Set(plannedRuns.flatMap(({ step, run }) => run.onRun === 'submit' ? [step.id] : []));
  const machineKinds = [...new Set(plan.steps.filter(({ id }) => runnableSteps.has(id) || id === step?.id)
    .map(({ kind }) => kind))].sort();
  const requestedMachine = step ? machines[step.id] : undefined;
  /** Whether the Machine choices are open: they, and a chosen machine other than this Mac, read the machines. */
  const [machineChoicesShown, setMachineChoicesShown] = useState(false);
  const machinesShown = machineChoicesShown || (requestedMachine !== undefined && requestedMachine !== 'local');
  useMachinesShown(machinesShown);
  const machineCatalog = useQuery({
    queryKey: ['execution-targets', machineKinds],
    queryFn: ({ signal }) => fetchExecutionTargets(machineKinds, signal),
    enabled: machineKinds.length > 0 && machinesShown,
  });
  const machineCatalogVersion = jobs.data?.machine_catalog_version;
  useEffect(() => {
    if (machineCatalogVersion !== undefined) void queries.invalidateQueries({ queryKey: ['execution-targets'] });
  }, [machineCatalogVersion, queries]);
  const localMachine = machineCatalog.data?.default ?? 'local';
  const remoteMachine = requestedMachine && requestedMachine !== localMachine ? requestedMachine : undefined;
  const machineReady = !remoteMachine || !machineCatalog.isError && machineCatalog.data?.targets.some(({ profile, availability }) =>
    profile.id === remoteMachine && availability.state === 'ready');
  /** Whether the chosen machine's catalog is still being read, which leaves the workspace unsettled. */
  const machinePending = !!remoteMachine && machineCatalog.isFetching;
  const machineLabel = (id: string) =>
    machineCatalog.data?.targets.find(({ profile }) => profile.id === id)?.profile.label ?? studioName('machine');
  /**
   * The checks of the statuses Run reads: those of its target steps, compiled or not, and of every step their runs
   * expand to. A Run made before they are checked waits for them, and is dropped only when one's check fails.
   */
  const targetSteps = runTarget.kind === 'steps' ? runTarget.stepIds : [runTarget.stepId];
  const readChecks = variant === null ? [plans.complete ? 'checked' as const : 'pending' as const]
    : [...new Set([...targetSteps, ...plannedRuns.map(({ step: read }) => read.id)])].map((id) => plans.stepCheck(variant, id));
  const runChecked = readChecks.every((check) => check === 'checked');
  const readiness = shown && runChecked ? runReadiness({
    planned: plannedRuns, rented: remoteMachine, quoted: !!machineQuote,
    unreadyMachine: remoteMachine && !machinePending && !machineReady ? machineLabel(remoteMachine) : undefined,
    machineLabel,
  }) : undefined;
  const mapInputs = authoredMap?.steps.find(({ step_id, variant: id }) => step_id === step?.id && id === variant)?.inputs;
  /** Whether the first plan that holds the step is still to come, until which its fields show what its author wrote. */
  const stepUnplanned = !!step && (plans.waiting && !planHolds(shown, step.id) || !!step.pending);
  const authoredEditors = useStepEditors(editor, stepUnplanned && step?.kind === 'evaluate' ? step.id : undefined);
  /** Whether the read that says which fields the step has is still to come: the catalog's, or else the first of its plan. */
  const catalogUnread = !!step && !authoringCatalog && !catalogError;
  const subject = mapInputs?.find(({ id }) => id === 'subject');
  const boundByRank = new Map(authoredMap?.evaluations?.flatMap(({ key, bound_subject }) =>
    key.variant === variant && key.step === step?.id && bound_subject ? [[bound_subject.key, bound_subject]] : []));
  /** The attempts To Rows freezes a measured selection to: one per rank, each group's from one selection. */
  function freezeAttempts(inputId: string) {
    const groups = bestRankGroups(mapInputs?.find(({ id }) => id === inputId)?.subset);
    return groups.length && groups.every(({ ranks }) => {
      const snapshots = ranks.map((key) => boundByRank.get(key)?.selection_sha256);
      return snapshots.every(Boolean) && new Set(snapshots).size === 1;
    }) ? groups.flatMap(({ ranks }) => ranks.map((key) => boundByRank.get(key)!.consumer_job_id)) : undefined;
  }
  /** The editors of the step's own definition the Service says apply to it. */
  const editors = wholeStep && authored ? (stepUnplanned ? authoredEditors.data
    : authoredMap?.steps.find(({ step_id, variant: id }) => step_id === step?.id && id === variant)?.editors) ?? [] : [];
  const selections = authored?.kind === 'evaluate' ? evaluationSubjects(authored) : [];
  const evaluationSources = selections.flatMap((selection) => {
    const source = plan.steps.find(({ id }) => id === selection.reference.step);
    return source ? [{ ...selection, source }] : [];
  });
  const subjectRuns = editors.includes('subject_runs') && evaluationSources.length === selections.length ? evaluationSources : undefined;
  const trialSet = editors.includes('trials') ? authoredTrialSet(authored!) : undefined;
  const trialKind = !trialSet ? undefined : stepUnplanned ? trialSet.kind === 'sample' ? 'sampler' : 'fixed'
    : managedTrialKind(shown, step?.runs ?? []);
  const stepTrials = useStepTrials(editor, shown, plans.current,
    trialKind === 'fixed' && step && variant && !stepUnplanned ? { variant, step: step.id } : undefined);
  const trialsEditor = trialSet && {
    rule: trialSet, domain: trialKind === 'fixed' ? { kind: trialKind, conditions: stepTrials.data?.conditions }
      : trialKind ? { kind: trialKind } : authoredTrialDomain(trialSet),
  };
  const checkpointVariant = variant && saved.project.sweep?.rows?.[variant] ? variant : undefined;
  const evaluated = authored?.kind === 'evaluate' && !authored.deltas?.length ? authored : undefined;
  const subjectReferences = stepSelections(evaluated?.inputs?.subject);
  const listedSubject = Array.isArray(evaluated?.inputs?.subject);
  const localSubject = StepReferenceSchema.safeParse(evaluated?.inputs?.subject);
  /** A checkpoint axis or a variant's patch says the rule the plan read; otherwise the authored reference does. */
  const stepCheckpointRule = singleStep && (wholeStep && !saved.project.sweep || checkpointVariant)
    && localSubject.success && (localSubject.data.checkpoint != null || subject?.checkpoint_axis)
    ? editableCheckpointRule(subject?.checkpoint_axis || checkpointVariant ? subject?.checkpoint : localSubject.data.checkpoint)
    : undefined;
  const listedCheckpoints = wholeStep && !saved.project.sweep && listedSubject && subjectReferences &&
    !Object.values(evaluated?.sweep?.axes ?? {}).some((axis) => axis && 'checkpoint_rule' in axis)
    ? selectionCheckpoints(subjectReferences) : undefined;
  const stepLabel = (id: string) => {
    const planned = plan.steps.find((item) => item.id === id);
    if (!planned) throw new Error(`The plan has no step ${id}.`);
    return stepName(planned);
  };
  /** The rows of its producer that selection `index` of the step's input `role` reads. */
  function selectionRows(role: string, index: number) {
    const binding = authored?.inputs?.[role];
    const reference = stepSelections(binding)?.[index];
    if (!reference) return [];
    const members = mapInputs?.find(({ id }) => id === (Array.isArray(binding) ? `${role}.${index}` : role))?.subset?.members;
    const read = members && new Set(members.map(savedRunId));
    return shown?.window_map?.rows.filter(({ key }) =>
      key.step === reference.step && key.variant === variant && (!read || read.has(savedRunId(key)))) ?? [];
  }
  /** The updates every run that `selections` read has, among the runs whose extent the plan knows. */
  function checkpointRange(role: string, selections: readonly number[]): CheckpointRange | undefined {
    let range: CheckpointRange | undefined;
    for (const index of selections) {
      for (const { key, origin, target_total } of selectionRows(role, index)) {
        if (origin == null || target_total == null) continue;
        const step = stepLabel(key.step);
        range = {
          after: !range || origin > range.after.update ? { step, update: origin } : range.after,
          through: !range || target_total < range.through.update ? { step, update: target_total } : range.through,
        };
      }
    }
    return range;
  }
  const exactSources = selectedEvaluation?.result?.checkpoint_sources;
  const exactSource = subjectCheckpoint !== undefined && exactSources?.length === 1 ? exactSources[0] : undefined;
  const trialStep = !!step && stepKinds[step.kind].trial_documents;
  const selectedSweepValues = new Map<string, Set<string>>();
  if (state.selection && state.selection.kind !== 'steps') {
    for (const row of selectedDefinitionRows) {
      for (const [axis, { value_id }] of Object.entries(row.coordinates)) {
        const values = selectedSweepValues.get(axis) ?? new Set<string>();
        values.add(value_id);
        selectedSweepValues.set(axis, values);
      }
    }
  }
  // While the run is pending the trial scope stays the one drawn, so a step drawn with no run is not scoped to one.
  const trialSelection = trialStep && (namedRun === pendingRun ? drawnRun : namedRun) && variant !== null && state.selection;
  const modelProblems = shown?.window_map?.problems.filter(({ at = {} }) => placeMember(at.part ?? null) &&
    (at.step === step?.id || step?.kind === 'evaluate' && placeMember(at.part ?? null)?.document === modelSource) &&
    (at.variant == null || at.variant === variant) &&
    (!at.row || !drawnRun || at.step !== step?.id || at.row === drawnRun.row))
    .map((problem) => problem.code === 'missing_package' ? { ...problem, detail: packageReason(problem.package) } : problem);
  const axis = trialSelection && valueTerms?.length === 1 ? valueTerms[0] : undefined;
  const trialScope = trialSelection && (singleStep
    ? primaryVariant ? { kind: 'step' } as const : { kind: 'variant', variant } as const
    : state.selection?.kind === 'steps' ? undefined
    : axis?.valueIds.length === 1 ? { kind: 'axis_value', axis: axis.sweepId, value: axis.valueIds[0] } as const
      : selectedDefinitionRows.length ? { kind: 'rows', rows: selectedDefinitionRows.map(({ key }) => key.row) } as const
        : undefined);
  const evaluateScope = step?.kind === 'evaluate' ? trialScope : undefined;
  const wholeTrialStep = trialScope && (trialScope.kind === 'step' || trialScope.kind === 'variant');
  const trialEditScope = !trialScope ? undefined : trialScope.kind === 'variant' ? { kind: 'step' } as const : trialScope;
  const documentEditable = !outside;
  const trialEditable = documentEditable && Boolean(trialScope);
  const trialChangeScope: TrialChangeScope = () => trialEditScope;
  const askStore = askStoreWith(choiceMenu.ask, {
    step: stepLabel,
    run: (key) => {
      const row = shown?.window_map?.rows.find((planned) => savedRunId(planned.key) === savedRunId(key));
      if (!row) throw new Error(`The plan has no run ${savedRunId(key)}.`);
      return row.name;
    },
  });
  // A run whose own definition is refused has no Task or Objective to read; its views are dimmed by its problems.
  // While the run is pending the view keeps the trials it drew, reads them again once the run is named, and edits nothing.
  const trial = useTrialAuthoring(editor, saved.project_id, saved.revision, drawnRun,
    namedRun !== pendingRun && trialStep && namedRow?.resolved !== false,
    trialEditable ? heldRun : undefined, trialChangeScope, runRemoval.confirm, askStore);
  /** The jobs the shown figure was drawn from, whose recorded trials the clock offers for an Analyze. */
  const [figureDrawnFrom, declareFigureDrawnFrom] = useState<DrawnFrom>();
  const figureEvaluation = step?.kind === 'analyze' ? declaredEvaluation(shown, figureDrawnFrom) : undefined;
  const figureRun = clockSubject ? undefined : figureEvaluation?.key;
  const figureTrial = useTrialAuthoring(editor, saved.project_id, saved.revision, figureRun, plans.current && !!figureRun,
    undefined, trialChangeScope, runRemoval.confirm, askStore);
  const clockView = clockSubject ? clockSubject.trial : trial.view ?? figureTrial.view;
  const clockStep = clockSubject ? clockSubject.step : step;
  /** With no one run focused, an Evaluate's clock shows the first selected run that recorded trials. */
  const firstEvaluation = step?.kind === 'evaluate' ? sceneRows.filter(resultsRead).find((row) => row.result ?? row.previous) : undefined;
  const readFigure = figureEvaluation && resultsRead(figureEvaluation) ? figureEvaluation : undefined;
  const clockEvaluation = clockSubject ? clockSubject.evaluation : selectedEvaluation ?? firstEvaluation ?? readFigure;
  const clockTrials = useStepTrials(editor, shown, plans.current, clockEvaluation?.result ?? clockEvaluation?.previous ? clockEvaluation!.key : undefined);
  /** The runs the Inspector and the clock show, and a Best step's runs, whose ranks its subject names. */
  const detailRuns = JSON.stringify([...new Set([
    ...step && state.selection?.kind !== 'steps' ? selectedRuns(step, state.selection).map(({ id }) => id) : [],
    ...[selectedEvaluation, clockEvaluation].flatMap((item) => item ? [savedRunId(item.key)] : []),
    ...step?.kind === 'evaluate' && bestRankGroups(subject?.subset).length ? step.runs.map(({ id }) => id) : [],
  ])]);
  const { showDetails } = plans;
  useEffect(() => showDetails(JSON.parse(detailRuns) as string[]), [detailRuns, showDetails]);
  const trialClock = useTrialClock({
    windowState, setWindowState, projectId: saved.project_id, revision: saved.revision,
    planned: clockSubject || figureRun ? plans.current : namedRun !== pendingRun, view: clockView,
    taskDocument: clockView && (clockView.task_document ?? figureRun?.step ?? clockStep?.id),
    objectiveDocument: clockView && (clockView.objective_document ?? figureRun?.step ?? clockStep?.id),
    run: clockSubject ? clockSubject.namedRun : figureRun ?? drawnRun,
    stored: clockSubject ? clockSubject.stored : stored, evaluation: clockEvaluation, trials: clockTrials,
    sceneVisible: windowState.mode !== 'map' && [primaryView, secondaryView].includes('scene'), elements, playhead,
    openEntry: (entry) => setShown.open(entry, focusSlot),
    shelfView: windowState.mode === 'map' ? undefined : primaryView ?? undefined,
  });
  const evaluationReplay = trialClock.replay;
  const scoredEvaluation = step?.kind === 'evaluate' && selectedEvaluation?.status === 'succeeded' ? selectedEvaluation : undefined;
  const recordedTerms = useRecordedTerms(saved.project_id, saved.revision, scoredEvaluation, evaluationReplay.checkpoint, windowState.clock?.replicate,
    windowState.mode !== 'map' && [primaryView, secondaryView].includes('objective'));
  const documentBase = authored && stepDocument(authored.base);
  const pickDocument = useProjectDocuments({
    editor, documents: namedDocuments, stepId: step?.id, run: knownRun(namedRun), scope: trialEditScope,
    editable: documentEditable,
    selectable: new Set<DocumentRole>([
      ...!trialEditable ? [] : step?.kind === 'train' ? ['model', 'task', 'objective', 'training'] as const
        : step?.kind === 'synthesize' ? ['model', 'task', 'objective'] as const : ['model', 'task'] as const,
      ...documentEditable && wholeStep ? ['analysis', 'report'] as const : [],
    ]),
    onError: setCommandError,
    onLoaded: (document) => setViewedLoaded({ step: step?.id, document }),
  });
  const chosenAxis = evaluateScope && evaluateScope.kind === 'axis_value'
    ? authored?.sweep?.axes?.[evaluateScope.axis] : undefined;
  const checkpointScope = !saved.project.sweep && !subject?.checkpoint_axis && evaluateScope && (
    evaluateScope.kind === 'axis_value' && chosenAxis &&
      ('values' in chosenAxis && !('path' in chosenAxis))
      ? evaluateScope
      : evaluateScope.kind === 'rows' || evaluateScope.kind === 'axis_value'
        ? { kind: 'rows', rows: selectedDefinitionRows.map(({ key }) => key.row) } as const
        : undefined
  );
  const selectedRules = new Map(sceneRows.map((item) => [JSON.stringify(item.checkpoint_rule), item.checkpoint_rule]));
  const scopedRule = checkpointScope && selectedRules.size === 1
    ? editableCheckpointRule(selectedRules.values().next().value) : undefined;
  const unlisted = stepCheckpointRule || (!listedSubject ? scopedRule : undefined);
  const checkpointEditors: readonly SelectionCheckpoint[] | undefined = listedCheckpoints ??
    (unlisted ? [{ rule: unlisted, selections: [0] }] : undefined);
  const canSweepCheckpoint = Boolean(editedRun(namedRun, drawnRun) && subject?.can_sweep_checkpoint);
  function saveElementPositions(document: string, positions: Readonly<Record<string, PresentationPosition>>) {
    const { outside, saved } = editor.getSnapshot();
    const current = (outside ?? saved).presentation ?? {};
    const prior = current.documents?.[document];
    return session.savePresentation({
      ...current, documents: { ...current.documents, [document]: {
        ...prior, positions: { ...prior?.positions, ...positions },
      } },
    });
  }
  const objectiveDocument = trial.view && (trial.view.objective_document ?? step?.id);
  const relate: SceneRelate | undefined = step?.kind === 'train' && trial.relate && objectiveDocument &&
    trial.view?.objective_source?.kind !== 'train' ? async (first, second) => {
      const answer = await trial.relate!(first, second);
      if (!answer || 'refused' in answer) return answer?.refused;
      selectElement(elements, { document: objectiveDocument, element: { kind: 'named', id: answer.term, field: 'measure' } });
      setFieldFocus({ key: crypto.randomUUID(), step: step.id, target: measureAnchor(answer.term) });
      return undefined;
    } : undefined;
  const taskDocument = trial.view && 'variables' in trial.view.task ? trial.view.task_document ?? step?.id : undefined;
  const marking = useMemo((): SceneMarking | undefined => trial.commit && taskDocument ? {
    document: taskDocument,
    mark: async (variable, marker) => reasonOf(await trial.commit!(studioAccessibleName('set', studioName('marker')),
      { kind: 'structure', changes: [{ op: 'set_variable_marker', id: variable, marker }] })),
  } : undefined, [trial.commit, taskDocument]);
  const detailInputs = {
    editor, step, planSteps: plan.steps, stepId: step?.id ?? null, focus: state.focus, selection: state.selection, wholeStep: singleStep, relate, marking,
    selectStep: (id: string) => selection.select(selectStep(latestState.current, id)),
    restoreScope: (key: string) => setExcludedUsers(({ [key]: _restored, ...kept }) => kept),
    variantId: variant, evaluation: selectedEvaluation, sceneTrial: trialClock.scene, checkpoints: evaluationReplay.checkpoints,
    recomputeEvaluation: (evaluation: EvaluationRow) => void perform(async () => {
      for (const submission of await recompute(editor, evaluation.key, [evaluation.request_id])) applySubmission(submission);
    }).then(() => refetchPlan()),
    namedRun, documentScopes, planCurrent: plans.current, elements, trial: trial.view, valueEditing: !!selectedValue, evaluateScope: evaluateScope || undefined, stored, modelProblems, selectedSweepValues, confirmRunRemoval: runRemoval.confirm, askStore,
    drawerSections,
    sceneAxes: {
      shown: windowState.sceneAxes !== false,
      show: (shown: boolean) => setWindowState(({ sceneAxes: _shown, ...current }) => shown ? current : { ...current, sceneAxes: false }),
    },
    openModelProblems: (element: ModelAddress, opener: HTMLElement) => {
      const owner = modelProblems?.find((problem) => {
        const member = placeMember(problem.at?.part ?? null);
        return member && holds(element, member.address);
      });
      if (owner?.at?.step) setPanel({ kind: 'problems', scope: { step: owner.at.step, variant, element }, opener });
    },
    fieldRows: state.selection && !singleStep && state.selection.kind !== 'steps' ? selectedDefinitionRows.map(({ key }) => key.row) : undefined,
    fieldAxes: valueTerms && Object.fromEntries(valueTerms.map(({ sweepId, valueIds }) => [sweepId, [...valueIds]])),
    sourceNaming: { exceptions: exceptionMention },
    entry: entryInScope,
  };
  function setModelPath(slot: ProjectWindowSlot, document: string, path: string[]) {
    setWindowState((current) => ({
      ...current, modelPaths: { ...current.modelPaths, [slot]: { document, path } },
    }));
  }
  /** A slot's inputs: the selection's, or those of the step it is pinned to, which it shows without editing. */
  function slotDetailInputs(slot: ProjectWindowSlot) {
    const subject = held[slot];
    if (!subject.step && loaded) {
      return {
        ...detailInputs, focus: null, selection: null, wholeStep: false, namedRun: undefined, documentScopes: { graph: undefined, task: undefined },
        valueEditing: false, evaluateScope: undefined, stored: loaded.model, modelProblems: [],
        selectedSweepValues: new Map<string, Set<string>>(), fieldRows: undefined, fieldAxes: undefined, entry: undefined,
      };
    }
    if (!subject.step) {
      return clockSubject ? { ...detailInputs, sceneTrial: restTrial, checkpoints: undefined } : detailInputs;
    }
    const clocked = slot === clockSlot;
    return {
      ...detailInputs, step: subject.step, stepId: subject.step.id, focus: null, selection: null, wholeStep: false, evaluation: subject.evaluation, relate: undefined, marking: undefined,
      sceneTrial: clocked ? trialClock.scene : restTrial, checkpoints: clocked ? evaluationReplay.checkpoints : undefined,
      namedRun: undefined, documentScopes: { graph: undefined, task: undefined }, valueEditing: false, evaluateScope: undefined,
      stored: subject.stored, modelProblems: [], selectedSweepValues: new Map<string, Set<string>>(), fieldRows: undefined,
      fieldAxes: undefined, trial: subject.trial, entry: undefined,
    };
  }
  const primary = useManagedProjectDetails({ ...slotDetailInputs('primary'), activeView: windowState.mode === 'map' ? 'hidden' : primaryView ?? 'hidden',
    problemReveal: focusSlot === 'primary' && !held.primary.step ? revealed : undefined, modelPath: windowState.modelPaths?.primary,
    setModelPath: (document, path) => setModelPath('primary', document, path) });
  const secondary = useManagedProjectDetails({ ...slotDetailInputs('secondary'), activeView: windowState.mode === 'map' ? 'hidden' : secondaryView ?? 'hidden',
    problemReveal: focusSlot === 'secondary' && !held.secondary.step ? revealed : undefined, modelPath: windowState.modelPaths?.secondary,
    setModelPath: (document, path) => setModelPath('secondary', document, path) });
  const focusedDetail = windowState.mode !== 'map' && (focusView === 'model' || focusView === 'scene')
    ? (focusSlot === 'primary' ? primary : secondary)[focusView] : undefined;
  const analyze = useManagedAnalyze({
    editor, key: step?.kind === 'analyze' ? drawnRun : undefined, keyPending: namedRun === pendingRun, heldRun, projection: shown, wholeStep,
    rows: detailInputs.fieldRows, axes: detailInputs.fieldAxes,
    chosen: documentScopes.analysis?.lit,
    focusedView: windowState.mode === 'map' || focusHeld ? null : focusView, reveal: revealed, savePositions: saveElementPositions, selection: elements,
    sections: drawerSections, steps: plan.steps, failures: stepFailures(step?.kind === 'analyze' ? step.id : undefined),
    selectStep: (source) => selection.select(selectStep(state, source)),
    mean: trialClock.mean,
    onSubmitted: (submission) => {
      applySubmission(submission);
      void refetchPlan();
    },
    askKeptResults: keptResults.ask, onReleased: () => void refetchPlan(),
  });
  const pinnedAnalyzeInputs = (slot: ProjectWindowSlot) => ({
    editor, key: held[slot].step?.kind === 'analyze' ? held[slot].namedRun : undefined, heldRun, projection: shown, wholeStep: false,
    savePositions: saveElementPositions, selection: elements, sections: drawerSections, steps: plan.steps,
    failures: stepFailures(undefined), selectStep: (source: string) => selection.select(selectStep(state, source)),
    askKeptResults: keptResults.ask, onReleased: () => void refetchPlan(),
  });
  const pinnedAnalyze = {
    primary: useManagedAnalyze(pinnedAnalyzeInputs('primary')),
    secondary: useManagedAnalyze(pinnedAnalyzeInputs('secondary')),
  };
  const report = useManagedReport({
    editor, snapshot, plan, names: plans.names, projection: shown, variant, stepId: step?.kind === 'report' ? step.id : undefined,
    run: step?.kind === 'report' ? drawnRun : undefined,
    wholeStep, focused: windowState.mode !== 'map' && focusView === 'document',
    failures: stepFailures(step?.kind === 'report' ? step.id : undefined),
  });
  /** A window still connecting, at load or after a loss, has not settled; one that cannot reach the service has. */
  const workspaceSettled = connectionKind !== 'connecting' && !busy && !(pending && !snapshot.error) && !snapshot.saving &&
    !plans.waiting && !machinePending && analyze.settled;
  useHeldGestures(workspaceSettled, !!snapshot.error);
  /** The latest attempt of each selected Train run, and of each selected Evaluate run on a machine, as the check states it. */
  const selectedAttempts = state.selection ? [
    ...runRows.map(({ key, attempts }) => ({ run: savedRunId(key), attempt: attempts?.at(-1) })),
    ...evaluationRows.map(({ key, attempt }) => ({
      run: savedRunId(key), attempt: attempt?.target?.kind === 'session' ? attempt : undefined,
    })),
  ].flatMap(({ run, attempt }) => attempt ? [{ run, attempt }] : []) : [];
  const exactRow = row ?? (runRows.length === 1 && state.selection ? runRows[0] : undefined);
  const exactAttempt = exactRow?.attempts?.at(-1);
  const sideRunStep = step && stepKinds[step.kind].side_runs ? step : undefined;
  const selectedOne = step ? selectedRuns(step, state.selection) : [];
  /** Asks about the runs a refusal names, and starts again with those confirmed before and these. */
  const confirmLong = (refusal: RunsUnconfirmed, confirmed: readonly string[], start: (confirmed: readonly string[]) => void) =>
    setLongConfirmation({ runs: longRuns(refusal), start: (runs) => start([...confirmed, ...runs]) });
  const sideRuns = useSideRuns({
    editor, project: saved.project_id, step: sideRunStep, state, jobs: jobs.data?.jobs ?? [], earlier: jobs.data?.earlier ?? 0,
    unreadable: jobs.data?.unreadable ?? [], applies, busy, refusal, perform,
    shown: windowState.mode !== 'map' && slots.some((slot) => (slot === 'primary' ? primaryView : secondaryView) === 'runs' && !held[slot].step),
    select: (next) => selection.select(next),
    hold: sideRunStep && variant !== null ? runHold([plans.stepCheck(variant, sideRunStep.id)]) : undefined,
    run: selectedOne.length === 1 ? selectedOne[0] : undefined,
    confirmLong,
    stop, resume: (jobId, sideRun) => actions.resume({ project_id: saved.project_id, job_id: jobId, run_key: JSON.stringify([variants[0], sideRun.step, sideRun.row]) }), refresh: actions.refresh,
    describe: (patches) => exceptionPatchTexts(patches, {}, trainLabels, trainClasses, (id) => labelOf(saved.project.steps, id)),
    openResults: () => {
      setWindowState((current) => showProjectWindowView(current, 'results'));
      requestSlotFocus((count) => count + 1);
    },
  });

  /** Runs a gesture; a refusal lands on the object `refuse` names, and only a service failure reaches the bottom bar. */
  /**
   * Runs a gesture's edit once the edits before it have saved, with the project as then saved; the controls that made
   * it stay editable meanwhile.
   */
  async function perform(work: (current: StudioProjectSnapshot) => Promise<void>, refuse?: (reason: string) => Refusal | undefined) {
    setEdits((count) => count + 1);
    settled();
    try {
      await editor.command(work);
    } catch (cause) {
      failed(cause, refuse);
    } finally {
      setEdits((count) => count - 1);
    }
  }
  function settled() {
    setCommandError(undefined);
    setRefusal(undefined);
  }
  function failed(cause: unknown, refuse?: (reason: string) => Refusal | undefined) {
    const refused = !concernsProject(cause) && refuse?.(shownError(cause));
    if (refused) setRefusal(refused);
    else commandFailed(cause);
  }
  function refuseStep(stepId: string | undefined) {
    return (reason: string): Refusal | undefined => stepId ? { kind: 'step', step: stepId, reason } : undefined;
  }
  function stepFailures(stepId: string | undefined): GestureFailures {
    return {
      clear: settled,
      fail: (cause, land) => {
        if (land && !concernsProject(cause)) land(shownError(cause));
        else failed(cause, refuseStep(stepId));
      },
    };
  }

  const refuseRuns = (runIds: readonly string[]) => (reason: string): Refusal | undefined =>
    runIds.length ? { kind: 'runs', reasons: Object.fromEntries(runIds.map((id) => [id, reason])) } : undefined;
  const refuseField = (field: StepField) => {
    const stepId = step?.id;
    return (reason: string): Refusal | undefined => stepId ? { kind: 'field', step: stepId, field, reason } : undefined;
  };

  /**
   * A rejected run's refusal at its step goes on that step, once, or to its Problems when it names outputs that could be
   * not kept; any other reason, on its run.
   */
  function applySubmission(result: StudioJobSubmission) {
    const rejected = result.items.flatMap(({ disposition, run_key, reason }) =>
      disposition === 'rejected' && reason ? [[run_key, reason] as const] : []);
    const stepRefusal = rejected.map(([, reason]) => reason).find((reason) =>
      typeof reason !== 'string' && reason.at?.step != null && reason.at.row == null);
    if (stepRefusal && typeof stepRefusal !== 'string' && stepRefusal.code === 'no_space' && stepRefusal.outputs?.length) {
      setRefusal({ kind: 'space', variant: stepRefusal.at!.variant ?? variant!, step: stepRefusal.at!.step!, refusal: stepRefusal });
    } else if (stepRefusal && typeof stepRefusal !== 'string') {
      setRefusal({ kind: 'step', step: stepRefusal.at!.step!, reason: refusalMessage([stepRefusal]) });
    } else if (rejected.length) {
      setRefusal({ kind: 'runs', reasons: Object.fromEntries(rejected.map(([run, reason]) =>
        [run, typeof reason === 'string' ? reason : refusalMessage([reason])])) });
    }
    actions.refresh();
  }

  /**
   * Run on its targets; `confirmed` are the upstream long runs the user agreed to start. With `until`, each Train stops
   * at that update with a checkpoint. With `again`, the targets run even if their results are current.
   */
  function run(confirmed?: readonly string[], until?: number, again = false) {
    if (!ready || !shown || !runChecked || !readiness || machineQuote || !machineReady) return;
    if (again ? againBlock(readiness.block) : readiness.block) return;
    if (!confirmed && readiness.confirm.length) {
      setLongConfirmation({ runs: readiness.confirm.map(({ run }) => ({ id: run.id })), start: (runs) => run(runs, until, again) });
      return;
    }
    setLongConfirmation(undefined);
    const keys = runTargets.map(({ runId }) => savedRunKey(runId));
    const startLong = (confirmed ?? []).map(savedRunKey);
    const { revision } = shown;
    setRunSending(true);
    // Run is acknowledged until the plan read after the submission shows what it did.
    void perform(async () => {
      if (await editor.flush() !== revision) throw new Error('The project changed before the run was submitted.');
      const project = editor.getSnapshot().saved.project_id;
      if (remoteMachine) {
        setMachineQuote(await quoteSavedRun(project, { revision, run_keys: keys, target: remoteMachine, until }));
        return;
      }
      const intent = JSON.stringify([revision, keys, startLong, until, again]);
      const token = submission.current?.intent === intent ? submission.current.token : crypto.randomUUID();
      submission.current = { intent, token };
      const result = await runSavedTrain(project, {
        revision, run_keys: keys, token, ...(startLong.length ? { confirmed: startLong } : {}),
        ...until !== undefined && { until }, ...again && { again },
      });
      submission.current = undefined;
      if (!result.refused) applySubmission(result.answer);
      else {
        // The plan changed between the read and the click, or a run is long by its last duration: the Service names
        // the runs to confirm now.
        await refetchPlan();
        confirmLong(result.refusal, confirmed ?? [], (runs) => run(runs, until, again));
      }
    }, refuseRuns(runTargets.map(({ runId }) => runId))).then(() => refetchPlan()).finally(() => setRunSending(false));
  }

  /** Resume the selected stopped Train run, to update `until` when given. */
  function resume(until?: number) {
    if (!exactAttempt || !exactRow) return;
    const { job_id } = exactAttempt;
    const key = exactRow.key;
    void perform(async () => {
      if (!remoteMachine) {
        await actions.resume({ project_id: saved.project_id, job_id, run_key: JSON.stringify([key.variant, key.step, key.row]) }, until);
        return;
      }
      if (!shown || await editor.flush() !== shown.revision) throw new Error('The project changed before the run was submitted.');
      setMachineQuote(await quoteSavedRun(editor.getSnapshot().saved.project_id, {
        revision: shown.revision, run_keys: [key], target: remoteMachine, continues: job_id, until,
      }));
    }, refuseRuns([savedRunId(key)]));
  }

  function approveMachine() {
    if (!machineQuote) return;
    void perform(async () => {
      await approveSavedRun(saved.project_id, { quote: machineQuote.id });
      setMachineQuote(undefined);
      actions.refresh();
    }, (reason) => ({ kind: 'quote', reason }));
  }

  /** Stops `attempts`, each of the run `run`, which a refusal of it is shown on. */
  function stop(attempts: readonly { job_id: string; run: string }[], mode: 'checkpoint' | 'force') {
    const runOf = new Map(attempts.map(({ job_id, run }) => [job_id, run]));
    void perform(async () => {
      const result = await actions.stop([...runOf.keys()], mode);
      const refused = result.flatMap(({ job_id, error }) => error ? [[runOf.get(job_id)!, error.message] as const] : []);
      if (refused.length) setRefusal({ kind: 'runs', reasons: Object.fromEntries(refused) });
    }, refuseRuns([...runOf.values()]));
  }

  const problemPanel = panel?.kind === 'problems' ? panel : null;
  const problemScope = problemPanel?.scope;
  const planned = shown?.window_map?.problems ?? [];
  const unread = plans.resultsError instanceof ApiRequestError && plans.resultsError.refusals.length
    ? plans.resultsError.refusals : [resultsUnread];
  const problems = plans.resultsError ? [...planned, ...unread] : planned;
  const spaceRefusal = refusal?.kind === 'space' && refusal.variant === variant ? refusal : undefined;
  const problemSteps = new Set([...problems.flatMap(({ at }) =>
    at?.step && (at.variant == null || at.variant === variant) ? [at.step] : []), ...spaceRefusal ? [spaceRefusal.step] : []]);
  const shownProblems = problemScope ? scopedProblems(problems, 'package' in problemScope
    ? (problem) => problemPackage(problem) === problemScope.package
    : (problem) => problem.at?.step === problemScope.step &&
      (problem.at.variant == null || problem.at.variant === problemScope.variant) &&
      (!problemScope.element || holdsMember(problemScope.element, problem))) : problems;
  const problemCount = problemEntries(problems).length + (spaceRefusal ? 1 : 0);
  const spaceShown = spaceRefusal && (!problemScope || ('step' in problemScope && problemScope.step === spaceRefusal.step))
    ? spaceRefusal : undefined;
  /** Show Keep: the Keep of an output a space refusal names, with the keyboard on it. */
  const showKeepCommand = (output: KeptOutput) => bindStudioCommand('showKeep', () => {
    const { at } = output;
    const node = at.part?.part === 'analysis' ? at.part : undefined;
    selection.select(selectStep(latestState.current, at.step!), at.variant);
    const document = node && stepDocument(saved.project.steps?.[at.step!]?.base);
    if (node && document) selectElement(elements, { document, element: { kind: 'named', id: node.element } });
    setWindowState((window) => showProjectWindowView({ ...window, inspectorOpen: true }, node ? 'analysis' : 'runs', focusSlot));
    setFieldFocus({ key: crypto.randomUUID(), step: at.step!, target: node ? 'keep' : `keep:${output.output}` });
    setPanel(null);
  }, { subject: `${keptOutputName(output)} · ${stepLabel(output.at.step!)}`, instance: JSON.stringify([output.at, output.output]) });
  function openProjectProblems(opener: HTMLElement | null = null) {
    setPanel({ kind: 'problems', scope: null, opener });
  }
  function holdsMember(element: ModelAddress, problem: StudioProblem) {
    const member = placeMember(problem.at?.part ?? null);
    return !!member && holds(element, member.address);
  }
  function addressedStep(at: { step?: string | null; variant?: string | null } = {}) {
    return shown?.window_map?.steps.find(({ step_id, variant: scope }) =>
      step_id === at.step && scope === (at.variant ?? variant));
  }
  /** Show the place a reason names in its step's view, at the run the reason belongs to. */
  function reveal(at: { step?: string | null; variant?: string | null; row?: string | null } = {},
    { name, place, detail: reason, problem }: RunMention) {
    const destination = addressedStep(at);
    if (!destination) return;
    const { step_id: stepId, variant: scope, kind } = destination;
    const row = shown?.window_map?.rows.find(({ key }) =>
      key.step === stepId && key.row === at.row && key.variant === scope);
    const named = placeView(place);
    const view = kind === 'analyze' ? 'analysis' : kind === 'report' ? 'document'
      : stepKinds[kind].views.some((item) => item === named) ? named : 'runs';
    const runId = row ? savedRunId(row.key) : null;
    const field = view === named ? placeField(place) : null;
    selection.select(runId
      ? selectRun(state, { stepId, runId })
      : selectStep(state, stepId), scope);
    setExcludedUsers({});
    if (place?.part === 'set') setShown.choose({ set: place.set, ...place.entry && { entry: place.entry } });
    setProblemReveal({ revision: saved.revision, variant: scope, runId, reveal: { step: stepId, name, place, view, reason, problem } });
    setWindowState((current) => showProjectWindowView(field && view === 'runs' ? { ...current, inspectorOpen: true } : current, view, focusSlot));
    if (field) setFieldFocus({ key: crypto.randomUUID(), step: stepId, target: field.target });
    else requestSlotFocus((count) => count + 1);
    setPanel(null);
  }
  function revealProblem(problem: StudioProblem) {
    reveal(problem.at, { name: studioProblemName(problem), place: problem.at?.part ?? null, detail: studioProblemDetail(problem), problem });
  }
  function revealRunMention(run: PlanRunView, mention: RunMention) {
    if (mention.problem) return revealProblem(mention.problem);
    const [variantId, stepId, rowId] = JSON.parse(run.id) as [string, string, string];
    reveal({ variant: variantId, step: stepId, row: rowId }, mention);
  }
  const graphRepair = revealed?.problem && removeGraphVariation(saved.project, revealed.problem);
  function removeRefusedVariation() {
    if (!graphRepair || !revealed?.problem || !applies) return;
    const { step: stepId, variant: variantId } = revealed.problem.at ?? {};
    void perform(async (current) => {
      if (!await runRemoval.confirm((row) => row.key.step === stepId && (!variantId || row.key.variant === variantId))) return;
      editor.editFiles(studioName('removeVariation'), [graphRepair], { reviewedRevision: current.revision });
      await editor.flush();
    }, (reason) => ({ kind: 'problem', problem: problemKey(revealed.problem!), reason }));
  }
  function showRun(key: StudioSavedTrainKey, jobId?: string, view: 'runs' | 'results' | 'scene' = 'results') {
    const target = { stepId: key.step, runId: savedRunId(key) };
    setResultAttempt(jobId ? { runId: target.runId, jobId } : undefined);
    selection.select(selectRun(state, target), key.variant);
    setWindowState((current) => showProjectWindowView(current, view));
    requestSlotFocus((count) => count + 1);
  }
  function checkpointLineage() {
    if (!exactSource || !selectedEvaluation || !ready) return undefined;
    const targetId = savedRunId(selectedEvaluation.key);
    const producerIds = new Set(shown?.window_map?.edges
      .filter(({ to_key }) => savedRunId(to_key) === targetId)
      .map(({ from_key }) => savedRunId(from_key)));
    const producers = shown?.rows.filter((candidate) => producerIds.has(savedRunId(candidate.key)) &&
      candidate.request_id === exactSource.request_id &&
      candidate.attempts?.some(({ job_id }) => job_id === exactSource.job_id));
    const producer = producers?.length === 1 ? producers[0] : undefined;
    const label = checkpointLabel(exactSource.completed_updates);
    return <div className="ps-2">
      {producer ? <Button variant="ghost" className="-ml-control-inline" onClick={() => showRun(producer.key, exactSource.job_id)}>
        {label}
      </Button> : <span>{label}</span>}
    </div>;
  }

  async function openActivityRun(job: StudioActivityJob) {
    if (job.project_id !== saved.project_id) return false;
    if (job.kind === 'evaluate') {
      const match = shown?.window_map?.evaluations?.find(({ key, request_id }) =>
        savedRunId(key) === job.run_key && request_id === job.request_id);
      if (!match) return false;
      const view = match.result?.job_id !== job.job_id ? 'runs' : match.checkpoint_series ? 'results' : 'scene';
      showRun(match.key, undefined, view);
      return true;
    }
    const match = shown?.rows.find(({ key, attempts }) => savedRunId(key) === job.run_key &&
      attempts?.some(({ job_id }) => job_id === job.job_id));
    if (!match) return false;
    showRun(match.key, job.job_id);
    return true;
  }

  const present = saved.presentation;
  const presentation = useMemo(() => Object.fromEntries(Object.entries(present?.steps ?? {}).map(([id, value]) => [
    id, { sweepOrder: value.sweep_order },
  ])), [present]);
  async function changePresentation(stepId: string, next: PipelineCardPresentation) {
    const current = editor.getSnapshot().saved.presentation ?? {};
    const updated: PresentationDocument = {
      ...current, steps: { ...current.steps, [stepId]: {
        ...current.steps?.[stepId], sweep_order: [...(next.sweepOrder ?? [])],
      } },
    };
    settled();
    try {
      await session.savePresentation(updated);
    } catch (cause) {
      failed(cause, refuseStep(stepId));
    }
  }

  const projectFailure = snapshot.error ?? stoppedCheckpoint.error;
  const failureCause = commandError ?? (projectFailure && !isUnanswered(projectFailure) ? projectFailure : undefined);
  const failure = failureCause === undefined ? null : shownError(failureCause);
  const retryPlan = () => {
    void plans.refetch();
  };
  const planError = (name: 'runs' | 'pipelineMap' | 'results'): StudioRegionState | undefined => plans.error
    ? { kind: 'failed', issue: studioRegionIssue(name, plans.error), retry: retryPlan }
    : undefined;
  const planUnavailable: StudioRegionState | undefined = planError('runs') ??
    (!plans.drawn.plan ? { kind: 'loading' } : undefined);
  const mapUnavailable = planError('pipelineMap');
  const renderMap = (body: ReactNode) => mapUnavailable
    ? <StudioRegion state={mapUnavailable} />
    : body;
  function retry() {
    setCommandError(undefined);
    if (snapshot.error && snapshot.pending) void editor.flush().catch((error) => commandFailed(error));
    actions.refresh();
    void plans.refetch();
    if (checkpointAttempt) void stoppedCheckpoint.refetch();
  }
  async function moveHistory(action: 'undo' | 'redo') {
    try {
      const before = Object.keys(editor.getSnapshot().saved.project.steps ?? {});
      const changed = await editor[action]();
      // One step name leaving as another arrives is a step rename moving through history.
      const after = Object.keys(editor.getSnapshot().saved.project.steps ?? {});
      const left = before.filter((id) => !after.includes(id));
      const arrived = after.filter((id) => !before.includes(id));
      if (left.length === 1 && arrived.length === 1) {
        selection.renameStep(left[0], arrived[0]);
        setStepFocus({ stepId: arrived[0], surface: windowState.mode === 'details' ? 'line' : 'card', force: true });
      }
      if (changed?.addresses.length) {
        const address = changed.addresses[0];
        elements.setState({
          reveal: { document: changed.document, address },
          selection: changed.addresses.map((item) => ({ document: changed.document, address: item })),
        });
        if (focusView !== 'model') setWindowState((current) => showProjectWindowView(current, 'model', focusSlot));
      }
      await editor.flush();
    } catch (error) {
      commandFailed(error);
    }
  }

  const commandScope: ProjectWindowCommandScope = {
    editor, selection: state, variantId: variant, onSelectionChange: selection.select,
    plan, projection: shown,
    selectCreatedStep: (id, view = 'runs') => {
      selection.select(selectStep(state, id));
      if (view === 'model') setFocusFirstModel(id);
      if (view === 'runs') setFieldFocus({ key: crypto.randomUUID(), step: id });
      if (view === 'analysis' || view === 'document') requestSlotFocus((count) => count + 1);
      setWindowState((current) => showProjectWindowView(
        view === 'runs' ? { ...current, inspectorOpen: true } : current, view,
      ));
    },
  };

  function evaluateModel(source: PipelineMapStepSource, projection: ShownPlan, stopped?: StoppedEvaluationSubject) {
    void perform(async () => {
      const id = await createEvaluation(editor, source, plan, projection, stopped);
      commandScope.selectCreatedStep(id);
    }, refuseStep(source.stepId));
  }

  function openStepMenu(kinds: StepInsertion, after?: string) {
    const revision = saved.revision;
    const adds = (kind: string) => {
      if (latestRevision.current !== revision) return false;
      setAdding({ kind: kind as PlanStepView['kind'], after, revision });
      return true;
    };
    const { synthesize, ...rest } = kinds;
    insertMenu.open({
      ...Object.fromEntries(Object.entries(rest).map(([kind, create]) => [kind, () => { if (adds(kind)) create(); }])),
      ...synthesize && { synthesize: (method: string) => { if (adds('synthesize')) synthesize(method); } },
    });
  }

  const shownRow = shownResult.row;
  const stoppedCoordinate = checkpointAttempt !== undefined ? stoppedCheckpoint.data?.at ?? undefined : undefined;
  const stoppedSubject = shownRow && checkpointAttempt && stoppedCoordinate
    ? { runId: savedRunId(shownRow.key), jobId: checkpointAttempt, at: stoppedCoordinate } : undefined;
  // A gesture on it is held until the shown revision's plan is read, and authors from that plan.
  const stoppedNewStep = stoppedSubject && shown && shownRow && bindStudioCommand('newStep', () => {
    openStepMenu({
      evaluate: () => evaluateModel(
        { stepId: shownRow.key.step, selection: { kind: 'rows', stepId: shownRow.key.step, runIds: [stoppedSubject.runId] } },
        shown, stoppedSubject),
    }, shownRow.key.step);
  }, { enabled: applies && variantApplies });

  const evaluateInputs = authored?.kind === 'evaluate' ? authored : undefined;
  /** A selection of the subject, whose detail is drawn on its row of the subject field. */
  const subjectSelection = (id: string) => !!evaluateInputs && (id === 'subject' || id.startsWith('subject.'));
  /** The steps this step reads, each a link, and the inputs no field of the step draws, once the fields above them are drawn. */
  const listedInputs = step && !stepUnplanned ? step.inputs.filter(({ id, sourceStepId }) => !subjectSelection(id) &&
    (sourceStepId || !(evaluateInputs ? ['task', 'objective'] : authored?.kind === 'analyze' ? ['objective'] : []).includes(id))) : [];
  /** The roles the step binds by following another role's runs, which read no step of their own. */
  const followedInputs = step && !stepUnplanned ? (step.followed ?? []).filter(({ patched }) => !patched) : [];
  /** An input's checkpoint and selection; where a rule field draws the selection, only the ranks it has bound. */
  function inputDetail({ id, subset }: PlanStepView['inputs'][number], ruled = false) {
    return <>
      {id === 'subject' && subjectCheckpoint !== undefined &&
        <div className="px-control-inline text-shell-muted">{checkpointLabel(subjectCheckpoint)}</div>}
      {subset && (!ruled || subset.ranked) && <div className="px-control-inline text-shell-muted">
        {!ruled && <>{subset.terms.map((term) => `${term} · `)}{!subset.count
          ? <UnreadStatus className="h-3 w-10" /> : studioCountOf(subset.count.chosen, subset.count.total)}</>}
        {subset.memberGroups?.map(({ label, members }) => <div key={members[0]?.id} className="mt-1">
          {label && <div className="font-medium">{label}</div>}
          <ol aria-label={label ? studioAccessibleName('members', label) : studioName('members')}
            className="list-decimal space-y-0.5 ps-5">
            {members.map(({ id, label }) => <li key={id}>{label}</li>)}
          </ol>
        </div>)}
      </div>}
    </>;
  }

  const refusedAt = (field: StepField) =>
    refusal?.kind === 'field' && refusal.step === step?.id && refusal.field === field ? refusal.reason : undefined;

  /** The problems the plan reports on selection `index` of the step's input `role`, each on the field it names. */
  const inputProblems = (role: string, index: number) => step ? selectionProblems(shown?.window_map?.problems ?? [], step.id,
    variant ?? null, role, index, Array.isArray(authored?.inputs?.[role])) : undefined;
  /** Selection `index` of input `role` as its rule field edits it: its terms, unless a named subset holds them. */
  function selectionRuns(role: string, index: number, reference: StepReference, onCommit: (terms: SubsetTerms) => void,
    onToRows?: () => void) {
    const refused = refusedAt(`subset.${index}`);
    const problem = refused !== undefined ? { reason: refused } : inputProblems(role, index)?.rule;
    const source = plan.steps.find(({ id }) => id === reference.step);
    const where = reference.where ?? {};
    const planned = !stepUnplanned && shown && variant ? { shown, variant } : undefined;
    if (!source || !planned && !stepUnplanned || 'subset' in where) return undefined;
    const inputId = Array.isArray(authored?.inputs?.[role]) ? `${role}.${index}` : role;
    const subset = step?.inputs.find(({ id }) => id === inputId)?.subset;
    return <SelectionRule key={JSON.stringify([step?.id, role, index, source.id])}
      scope={{ project: saved.project_id, revision: planned?.shown.revision ?? saved.revision, variant: planned?.variant ?? '' }}
      source={source} terms={where} planned={planned ? subset : {}} picking={elements} disabled={!applies || !planned}
      problem={problem} onToRows={onToRows}
      pick={planned && stepSourceRows(planned.shown, source.id, planned.variant)} onCommit={onCommit} />;
  }
  const trainStart = authoring && authored?.kind === 'train' && step && readRefusal?.step !== step.id
    && modelDocumentId(step.documentIds);
  /** Whether only the plan says which checkpoint an Evaluate reads. */
  const checkpointPlanned = !!saved.project.sweep ||
    Object.values(authored?.sweep?.axes ?? {}).some((axis) => axis && 'checkpoint_rule' in axis);
  const startRole = stepKinds.train.inputs.checkpoint;
  const subjectRole = stepKinds.evaluate.inputs.subject;
  const startSelections = stepSelections(authored?.inputs?.checkpoint);
  const startCheckpoints = startSelections && selectionCheckpoints(startSelections);
  /** An input's drafts belong to the runs they were made on, so its editor is remade for another selection. */
  const inputEditorKey = JSON.stringify([variant, selection.pipeline]);
  /** The step's Start or Subject input, or, with `only`, that one selection of it alone. */
  const inputEditorOf = (only?: number) => step && (trainStart && startRole ? <InputEditor key={inputEditorKey} {...studioLabel('trainStart')} role={startRole} only={only}
    binding={authored?.inputs?.checkpoint} self={step.id} steps={plan.steps} project={saved.project} documents={namedDocuments} picking={elements}
    absent={documentChoice(namedDocuments, 'model', trainStart)} refusal={refusedAt('input')}
    onReveal={(source) => selection.select(selectStep(state, source))}
    selection={(index, reference) => ({
      problems: inputProblems('checkpoint', index),
      runs: wholeStep && selectionRuns('checkpoint', index, reference,
        (terms) => onCurrentPlan('startTrain')(withSubsetTerms(reference, terms), `subset.${index}`)),
    })}
    checkpoint={startCheckpoints && startSelections && {
      groups: startCheckpoints, disabled: !applies, refusal: refusedAt('checkpoint'),
      range: (selections) => checkpointRange('checkpoint', selections),
      onSave: (rule) => onCurrentPlan('startTrain')({ ...startSelections[0], checkpoint: storedCheckpointRule(rule) }, 'checkpoint'),
    }}
    onChange={applies ? onCurrentPlan('changeTrainStart') : undefined} />
    : evaluateInputs && subjectRole ? <InputEditor key={inputEditorKey} {...studioLabel('subject')} role={subjectRole} only={only}
      binding={evaluateInputs.inputs?.subject} self={step.id} steps={plan.steps} project={saved.project} documents={namedDocuments} picking={elements}
      refusal={refusedAt('input')} onReveal={(source) => selection.select(selectStep(state, source))}
      selection={(index, reference) => {
        const inputId = Array.isArray(evaluateInputs.inputs?.subject) ? `subject.${index}` : 'subject';
        const input = step.inputs.find(({ id }) => id === inputId);
        const attempts = freezeAttempts(inputId);
        return {
          problems: inputProblems('subject', index),
          runs: <>
            {stepUnplanned && (reference.where !== undefined || subjectCheckpoint !== undefined || checkpointPlanned)
              && <StudioRegion state={{ kind: 'loading' }} />}
            {!stepUnplanned && input && inputDetail(input, !!subjectRuns)}
            {subjectRuns && selectionRuns('subject', index, reference,
              (terms) => {
                const where = authoredSubset(terms);
                const path = subjectRuns[index].where;
                const edit = onCurrentPlan('editEvaluation');
                if (where) edit(`subset.${index}`, studioName('runs'), {
                  op: reference.where !== undefined ? 'replace' : 'add', path, value: where,
                });
                else if (reference.where !== undefined) edit(`subset.${index}`, studioName('runs'), { op: 'remove', path });
              },
              attempts ? () => onCurrentPlan('freezeEvaluationSubset')(inputId, reference.step, attempts, index) : undefined)}
          </>,
        };
      }}
      checkpoint={checkpointEditors && {
        groups: checkpointEditors, disabled: !applies, readOnly: Boolean(stepCheckpointRule && subject?.checkpoint_axis),
        refusal: refusedAt('checkpoint'), range: (selections) => checkpointRange('subject', selections),
        onSave: onCurrentPlan('editEvaluationCheckpoint'),
        onToSweep: canSweepCheckpoint
          ? () => onCurrentPlan('applyCheckpointSweepEdit')({ kind: 'to_sweep' }, editedRun(namedRun, drawnRun)) : undefined,
      }}
      onChange={applies && wholeStep ? onCurrentPlan('changeEvaluateSubject') : undefined} />
      : undefined);
  const inputEditor = !catalogUnread && inputEditorOf();
  /** A selected wire's Inspector: the wire, and what it stores, drawn by the reader's editor for that one selection. */
  function wireInspector({ source, inputId }: MapWire) {
    const input = step?.inputs.find(({ id }) => id === inputId);
    const [role, position] = inputId?.split('.') ?? [];
    const edits = role !== undefined && (trainStart ? role === 'checkpoint' : evaluateInputs ? role === 'subject' : false);
    return step && <section aria-label={studioName('wire')} className="grid min-w-0 content-start gap-3 text-sm">
      <h3 className="min-w-0 break-words font-semibold">{wireLabel({ source, reader: step.id, inputId })}</h3>
      {edits ? inputEditorOf(position === undefined ? 0 : Number(position))
        : input && <FieldRow label={input.id}>{inputDetail(input)}</FieldRow>}
    </section>;
  }
  const evaluatedSubject = evaluateInputs && evaluateSubject(evaluateInputs);
  const subjectDocuments = evaluatedSubject?.kind === 'document' ? evaluatedSubject : undefined;
  /** The Evaluate or Analyze whose Objective the step states, or else reads from the producer of its Model. */
  const objectiveRole = authored && stepKinds[authored.kind].inputs.objective;
  const objectiveReader = objectiveRole ? authored : undefined;
  const producedObjective = !evaluateInputs ? analyzedObjective() : evaluatedSubject?.kind === 'steps'
    ? trainDocuments(evaluatedSubject.selections[0]?.step).objective : undefined;
  const objectiveEditor = step && objectiveReader && objectiveRole && editors.includes('objective') && (
    stepUnplanned && !objectiveReader.inputs?.objective
      ? <FieldRow {...studioLabel('objective')}><div aria-busy="true"><RegionSkeleton className="h-control" /></div></FieldRow>
      : <InputEditor key={`${inputEditorKey}:objective`} {...studioLabel('objective')}
    role={objectiveRole} binding={objectiveReader.inputs?.objective} self={step.id} steps={plan.steps} project={saved.project}
    documents={namedDocuments} picking={elements} refusal={refusedAt('objective') ?? inputProblems('objective', 0)?.picker}
    absent={producedObjective === undefined ? undefined : documentChoice(namedDocuments, 'objective', producedObjective)}
    onChange={applies && wholeStep ? (gesture) => onCurrentPlan('chooseObjective')(
      gesture.kind === 'document' ? gesture.document : undefined) : undefined} />);

  function editStepInputs(name: string, patches: ProjectValueEdit[], reads: readonly string[], field: StepField = 'input') {
    if (!step || !applies) return;
    const files = [{ address: { kind: 'step' as const, id: step.id }, patches }];
    const dependencies = reads.map((id) => ({ kind: saved.project.steps?.[id] ? 'step' as const : 'document' as const, id }));
    void perform(async (current) => {
      if (!await runRemoval.confirm(filesRemoval(current.project_id, current.revision, files, editor.signal))) return;
      editor.editFiles(name, files, { reviewedRevision: current.revision, dependencies });
      await editor.flush();
    }, refuseField(field));
  }

  /** The subject `gesture` asks for: Train steps' checkpoints, or an initial Model document with its Task and Objective. */
  function changeEvaluateSubject(gesture: InputGesture) {
    if (!evaluateInputs) return;
    const name = studioName('subject');
    const current = evaluateSubject(evaluateInputs);
    if (gesture.kind === 'document') {
      const reads = gesture.role === 'loaded_model' ? 'loaded_model' : 'initial_model';
      const produced = trainDocuments(current?.kind === 'steps' ? current.selections[0]?.step : undefined);
      const next: EvaluateSubject = current?.kind === 'document' ? { ...current, reads, document: gesture.document }
        : { kind: 'document', reads, document: gesture.document, ...produced, objective: statedObjective(evaluateInputs) ?? produced.objective };
      return editStepInputs(name, evaluateSubjectEdits(evaluateInputs, next),
        [next.document, next.task, next.objective].filter((id): id is string => id !== undefined));
    }
    if (gesture.kind === 'documents') {
      const listed = Array.isArray(gesture.binding) ? gesture.binding : [gesture.binding];
      return editStepInputs(name, [
        bindingEdit(evaluateInputs.inputs, 'subject', gesture.binding),
        ...listed.length > 1 ? inputAxisEdits(evaluateInputs, 'subject') : [],
      ], [...new Set(listed.map(({ source }) => source.document))]);
    }
    if (gesture.kind !== 'select') return;
    const selections = stepSelections(gesture.binding) ?? [];
    if (current?.kind === 'document') {
      const [first] = selections;
      return first && editStepInputs(name, evaluateSubjectEdits(evaluateInputs, {
        kind: 'step', step: first.step, reads: first.checkpoint == null ? 'model' : 'checkpoint',
      }), [first.step]);
    }
    editStepInputs(name, [
      bindingEdit(evaluateInputs.inputs, 'subject', gesture.binding), ...selections.length > 1 ? inputAxisEdits(evaluateInputs, 'subject') : [],
    ], [...new Set(selections.map(({ step }) => step))]);
  }

  /** The Task and Objective a model-producing step reads, which an initial Model subject made from its selection declares. */
  function trainDocuments(id: string | undefined) {
    const documents = plan.steps.find((source) => source.id === id)?.documentIds;
    return {
      task: trialDocumentId(documents, 'task') ?? documentsOfRole(saved.project, 'task')[0],
      objective: trialDocumentId(documents, 'objective'),
    };
  }

  function chooseSubjectTask(document: string) {
    const current = evaluateInputs && evaluateSubject(evaluateInputs);
    if (current?.kind !== 'document') return;
    const next = { ...current, task: document };
    editStepInputs(studioName('task'), evaluateSubjectEdits(evaluateInputs!, next),
      [next.document, next.task, next.objective].filter((id): id is string => id !== undefined));
  }

  /** The one Objective the Models an Analyze reads were trained with, which its operations read when it states none. */
  function analyzedObjective() {
    if (authored?.kind !== 'analyze') return undefined;
    const producers = new Set(step?.inputs.flatMap(({ sourceStepId }) =>
      plan.steps.find(({ id }) => id === sourceStepId)?.kind === 'train' ? [trainDocuments(sourceStepId).objective] : []));
    return producers.size === 1 ? [...producers][0] : undefined;
  }

  /** States Objective `document` on the Evaluate or Analyze, or none, so that it reads its Model's producer's. */
  function chooseObjective(document: string | undefined) {
    if (!objectiveReader) return;
    editStepInputs(studioName('objective'), objectiveEdits(objectiveReader, document),
      document === undefined ? [] : [document], 'objective');
  }

  /**
   * Starts the Train step from `source`'s checkpoint as that step's continuation, or from its Model when `source` is
   * null. The service writes the step so that its runs keep their definition.
   */
  function startTrain(source: StepReference | LoadedModelReference | null, field: StepField) {
    if (!step || !applies) return;
    const stepId = step.id;
    void perform(async (current) => {
      const own = current.project.steps?.[stepId];
      if (!own) return;
      const { files } = await prepareTrainStart(current.project_id, stepId, { revision: current.revision, source }, editor.signal);
      if (!files.length || !await runRemoval.confirm(filesRemoval(current.project_id, current.revision, files, editor.signal))) return;
      const based = 'step' in own.base ? [own.base.step] : [];
      editor.editFiles(studioName('start'), files, {
        reviewedRevision: current.revision,
        dependencies: [
          ...[...new Set([...based, ...source && 'step' in source ? [source.step] : []])].map((id) => ({ kind: 'step' as const, id })),
          ...source && 'kind' in source ? [{ kind: 'document' as const, id: source.source.document }] : [],
        ],
      });
      await editor.flush();
    }, refuseField(field));
  }

  function changeTrainStart(gesture: InputGesture) {
    if (gesture.kind === 'select') startTrain(stepSelections(gesture.binding)?.[0] ?? null, 'input');
    else if (gesture.kind === 'absent') startTrain(null, 'input');
    else if (gesture.kind === 'document' && gesture.role === 'loaded_model') startTrain({ kind: 'loaded_model', source: { document: gesture.document } }, 'input');
  }

  function editEvaluation(field: Exclude<StepField, 'input' | 'checkpoint'>, name: string, patch: ProjectValueEdit) {
    if (!step || !applies) return;
    const dependencies = [...new Set(evaluationSources.map(({ source }) => source.id))]
      .map((id) => ({ kind: 'step' as const, id }));
    const files = [{ address: { kind: 'step' as const, id: step.id }, patches: [patch] }];
    void perform(async (current) => {
      if (!await runRemoval.confirm(filesRemoval(current.project_id, current.revision, files, editor.signal))) return;
      editor.editFiles(name, files, { reviewedRevision: current.revision, dependencies });
      await editor.flush();
    }, refuseField(field));
  }

  /** Saves a change to the selected Synthesize step's method or settings, confirming the runs it removes. */
  function editSynthesis(name: string, patches: ProjectValueEdit[]) {
    if (!step || authored?.kind !== 'synthesize' || !applies) return;
    const files = [{ address: { kind: 'step' as const, id: step.id }, patches }];
    void perform(async (current) => {
      if (!await runRemoval.confirm(filesRemoval(current.project_id, current.revision, files, editor.signal))) return;
      editor.editFiles(name, files, { reviewedRevision: current.revision });
      await editor.flush();
    }, refuseField('method'));
  }

  /**
   * The runs an exception applies to: its rule, and its rows by axis and values (`Seed 2`). Rows are read through their
   * coordinates; an axis whose every value is included says nothing and is left out.
   */
  function exceptionTerms(target: PlanStepView, where: SweepExceptionTerms | null | undefined) {
    const chosen = new Map<string, Set<string>>();
    const add = (axis: string, value: string) => chosen.set(axis, (chosen.get(axis) ?? new Set()).add(value));
    for (const row of where?.rows ?? []) {
      const coordinates = shown?.window_map?.rows.find(({ key }) => key.step === target.id && key.row === row)?.coordinates;
      for (const [axis, { axis_value }] of Object.entries(coordinates ?? {})) add(axis, axis_value);
    }
    return [...where?.rule ? [where.rule] : [], ...[...chosen].filter(([axis, values]) => {
      const all = target.sweeps.find(({ id }) => id === axis)?.values;
      return !all || all.some(({ id }) => !values.has(id));
    }).map(([axis, values]) => {
      const sweep = target.sweeps.find(({ id }) => id === axis);
      if (!sweep) throw new Error(`The plan has no axis ${axis} of step ${target.id}.`);
      const names = [...values].map((value) => sweep.values.find(({ id }) => id === value)?.valueLabel ?? axisValueText(target.id, axis, value));
      return `${sweep.label} ${names.join(', ')}`;
    })];
  }

  /** The name of the run a Report figure is read from, when its step has more than one run. */
  function stepExceptions(stepId: string, scope: string | null = variant) {
    return authoredMap?.steps.find(({ step_id, variant: id }) => step_id === stepId && id === scope)?.exceptions ?? [];
  }

  /** The runs an exception picks, as its row in Exceptions and a field's source read them (`Seed 2 · 2 runs`). */
  function exceptionRuns(target: PlanStepView, { count, rule }: StudioProjectWindowMapException) {
    return [
      ...exceptionTerms(target, rule.where),
      count === 1 ? studioFormat('oneRun') : studioFormat('runCount', { count }),
    ].join(' · ');
  }

  function exceptionMention(source: StudioPlanReviewSource) {
    const target = plan.steps.find(({ id }) => id === source.step);
    const scope = source.variant ?? variant;
    const exception = target && stepExceptions(target.id, scope).find(({ id }) => id === source.key);
    if (!target || !exception) return undefined;
    return { runs: exceptionRuns(target, exception), reveal: () => {
      selection.select(selectStep(state, target.id), scope);
      setExceptionReveal({ revision: saved.revision, step: target.id, id: exception.id });
      setWindowState((current) => showProjectWindowView({ ...current, inspectorOpen: true }, 'runs', focusSlot));
    } };
  }

  /** A sweep value as the value it sets, never its id. */
  function axisValueText(stepId: string, axis: string, valueId: string) {
    const coordinate = shown?.window_map?.rows.map(({ coordinates }) => coordinates[axis])
      .find((item) => item?.axis_value === valueId);
    const swept = saved.project.steps?.[stepId]?.sweep?.axes?.[axis];
    const binding = !!swept && 'path' in swept && swept.path !== undefined && bindsInput(swept.path);
    return coordinate ? valueText(coordinate.value, binding ? (id) => labelOf(saved.project.steps, id) : undefined) : valueId;
  }

  function removeSweepException(id: string) {
    if (!step || !applies || saved.project.sweep || !authored?.sweep?.exceptions?.[id]) return;
    void perform(async (current) => {
      editor.editFiles(studioName('removeException'), [{
        address: { kind: 'step', id: step.id },
        patches: [{ op: 'remove', path: authoredPointer(['sweep', 'exceptions', id]) }],
      }], { reviewedRevision: current.revision });
      await editor.flush();
    }, (reason) => ({ kind: 'exception', step: step.id, exception: id, reason }));
  }

  /** Writes `rule` as the rule of the step's exception `id`, keeping the rows it names. */
  function editExceptionRule(id: string, rule: string) {
    const exception = authored?.sweep?.exceptions?.[id];
    if (!step || !applies || saved.project.sweep || !exception) return;
    const { rule: _written, ...rest } = exception.where ?? {};
    const files = [{ address: { kind: 'step' as const, id: step.id }, patches: [{
      op: exception.where ? 'replace' as const : 'add' as const, path: authoredPointer(['sweep', 'exceptions', id, 'where']),
      value: rule ? { ...rest, rule } : rest,
    }] }];
    void perform(async (current) => {
      if (!await runRemoval.confirm(filesRemoval(current.project_id, current.revision, files, editor.signal))) return;
      editor.editFiles(studioName('runs'), files, { reviewedRevision: current.revision });
      await editor.flush();
    }, (reason) => ({ kind: 'exception', step: step.id, exception: id, reason }));
  }

  /** Writes `rule` as the rule by which the step keeps runs of its base step; an empty rule keeps every run. */
  function editBaseRuns(rule: string) {
    const base = authored?.base;
    if (!step || !applies || saved.project.sweep || !base || !('step' in base) || base.row != null) return;
    const where = rule.trim() ? { rule } : undefined;
    if ((base.where?.rule ?? '') === (where?.rule ?? '')) return;
    const files = [{ address: { kind: 'step' as const, id: step.id }, patches: [where
      ? { op: base.where ? 'replace' as const : 'add' as const, path: '/base/where', value: where }
      : { op: 'remove' as const, path: '/base/where' }] }];
    void perform(async (current) => {
      if (!await runRemoval.confirm(filesRemoval(current.project_id, current.revision, files, editor.signal))) return;
      editor.editFiles(studioName('editBaseRuns'), files, {
        reviewedRevision: current.revision, dependencies: [{ kind: 'step', id: base.step }],
      });
      await editor.flush();
    }, refuseField('baseRuns'));
  }

  /** Writes whether step `id` also takes the optional runs of its base step, such as its copies of a run. */
  function setBaseOptional(id: string, optional: boolean) {
    const base = saved.project.steps?.[id]?.base;
    if (!applies || saved.project.sweep || !base || !('step' in base) || base.row != null || (base.optional ?? false) === optional) return;
    const files = [{ address: { kind: 'step' as const, id }, patches: [optional
      ? { op: 'add' as const, path: '/base/optional', value: true }
      : { op: 'remove' as const, path: '/base/optional' }] }];
    void perform(async (current) => {
      if (!await runRemoval.confirm(filesRemoval(current.project_id, current.revision, files, editor.signal))) return;
      editor.editFiles(studioName(optional ? 'setBaseOptional' : 'excludeOptionalRuns'), files, {
        reviewedRevision: current.revision, dependencies: [{ kind: 'step', id: base.step }],
      });
      await editor.flush();
    }, refuseStep(id));
  }

  function freezeEvaluationSubset(inputId: string, source: string, attempts: string[], index: number) {
    if (!step || !variant || !applies) return;
    void perform(async (current) => {
      const reviewed = await prepareSubsetToRows(current.project_id, {
        revision: current.revision, variant, step: step.id, input: inputId, attempts,
      }, editor.signal);
      if (!await runRemoval.confirm(filesRemoval(saved.project_id, reviewed.revision, reviewed.files, editor.signal))) return;
      editor.editFiles(studioName('toRows'), reviewed.files, {
        reviewedRevision: reviewed.revision, dependencies: [{ kind: 'step', id: source }],
      });
      await editor.flush();
    }, refuseField(`subset.${index}`));
  }

  function editEvaluationCheckpoint(rule: EditableCheckpointRule, selections: readonly number[]) {
    if (!step || !subjectReferences || !checkpointEditors || !applies) return;
    if (checkpointScope && !listedSubject) {
      void applyCheckpointSweepEdit({ kind: 'set', scope: { ...checkpointScope,
        ...('rows' in checkpointScope && { rows: [...checkpointScope.rows ?? []] }),
      }, rule });
      return;
    }
    const name = 'Set Evaluate checkpoints';
    const stepId = step.id;
    const sources = [...new Set(selections.map((index) => subjectReferences[index].step))];
    const listed = listedSubject;
    const stored = storedCheckpointRule(rule);
    void perform(async (current) => {
      const dependencies = sources.map((id) => ({ kind: 'step' as const, id }));
      let address: { kind: 'step' | 'variant'; id: string } = { kind: 'step', id: stepId };
      let patches: ProjectValueEdit[] = listed
        ? selections.map((index) => ({ op: 'replace', path: `/inputs/subject/${index}/checkpoint`, value: stored }))
        : [{ op: 'replace', path: '/inputs/subject/checkpoint', value: stored }];
      if (checkpointVariant && !listed) {
        const row = current.project.sweep?.rows?.[checkpointVariant];
        if (!row) return;
        const key = `steps.${stepId}.inputs.subject.checkpoint`;
        address = { kind: 'variant', id: checkpointVariant };
        dependencies.push({ kind: 'step', id: stepId });
        patches = [row.patches
          ? { op: key in row.patches ? 'replace' : 'add', path: authoredPointer(['patches', key]), value: { value: stored } }
          : { op: 'add', path: '/patches', value: { [key]: { value: stored } } }];
      }
      const files = [{ address, patches }];
      if (!await runRemoval.confirm(filesRemoval(current.project_id, current.revision, files, editor.signal))) return;
      editor.editFiles(name, files, { reviewedRevision: current.revision, dependencies });
      await editor.flush();
    }, refuseField('checkpoint'));
  }

  async function applyCheckpointSweepEdit(edit: StudioCheckpointRuleRequest['edit'], drawn = editedRun(namedRun, drawnRun)) {
    if (!step || !subject || !drawn || !applies) return;
    const from = document.activeElement;
    await perform(async (current) => {
      const run = await heldRun(drawn);
      if (!run) return;
      const reviewed = await sendWithStore(askStore, () => editedElement(from, from), () => editor.flush(),
        (store_choice) => prepareCheckpointRuleEdit(current.project_id, {
          revision: current.revision, run, edit, store_choice,
        }, editor.signal), (answer) => answer.store_choices);
      if (!reviewed) return;
      if (!await runRemoval.confirm(filesRemoval(saved.project_id, reviewed.revision, reviewed.files, editor.signal))) return;
      editor.editFiles(edit.kind === 'to_sweep' ? 'Sweep Evaluate checkpoints' : 'Set Evaluate checkpoints',
        reviewed.files, { reviewedRevision: reviewed.revision,
          dependencies: [{ kind: 'step', id: subject.source_step_id }] });
      await editor.flush();
    }, refuseField('checkpoint'));
  }

  function replay(update: number, slot: ProjectWindowSlot) {
    evaluationReplay.chooseCheckpoint(update);
    setWindowState((current) => showProjectWindowView(current, 'scene', slot));
    requestSlotFocus((count) => count + 1);
  }

  /** The inspector's gestures as last rendered: one made while the plan is read runs on the render of the current plan. */
  const latestGestures = useRef({ changeEvaluateSubject, chooseSubjectTask, chooseObjective, editEvaluation, editEvaluationCheckpoint, editSynthesis,
    applyCheckpointSweepEdit, freezeEvaluationSubset, removeSweepException, editExceptionRule, editBaseRuns, replay, startTrain,
    changeTrainStart });
  latestGestures.current = { changeEvaluateSubject, chooseSubjectTask, chooseObjective, editEvaluation, editEvaluationCheckpoint, editSynthesis,
    applyCheckpointSweepEdit, freezeEvaluationSubset, removeSweepException, editExceptionRule, editBaseRuns, replay, startTrain,
    changeTrainStart };
  type InspectorGestures = typeof latestGestures.current;
  /** The run that edits of the whole of step `id` are made for, once the shown revision's plan is drawn. */
  const plannedRunOf = useRef<(id: string) => StudioSavedTrainKey | undefined>(undefined);
  plannedRunOf.current = (id) => shown?.window_map?.rows.find(({ key }) => key.step === id && key.variant === variant)?.key;
  const plannedRun = useCallback((id: string) =>
    new Promise<StudioSavedTrainKey | undefined>((resolve) => whenCurrent(() => resolve(plannedRunOf.current!(id)), id)), [whenCurrent]);
  /** The step the Inspector's gestures act on. */
  const gestureStep = useRef(step?.id);
  gestureStep.current = step?.id;
  /** `name`'s gesture, made now and run once the shown revision's plan is drawn, against that plan. */
  function onCurrentPlan<K extends keyof InspectorGestures>(name: K) {
    return (...args: Parameters<InspectorGestures[K]>) => plans.whenCurrent(() => {
      void (latestGestures.current[name] as (...gesture: Parameters<InspectorGestures[K]>) => unknown)(...args);
    }, gestureStep.current);
  }

  function chooseReportFigure(revision: string, figure: ReportViewSource) {
    setReportChoices(undefined);
    if (!primaryVariant || !ready || revision !== saved.revision) return;
    void perform(async () => {
      const id = await createReport(editor, revision, figure, figure.label);
      commandScope.selectCreatedStep(id, 'document');
    }, refuseStep(figure.key.step));
  }

  function stepInsertion(source?: PipelineMapStepSource): { kinds: StepInsertion; enabled: boolean } | undefined {
    if (!variantApplies) return undefined;
    /** The plan the insertion is read from: the last one while the current revision's loads, which is the current
     * one by the time a gesture made meanwhile runs. */
    const known = shown;
    if (!source) {
      const chosen = chosenInsertionSource();
      const fromChosen = chosen && stepInsertion(chosen);
      if (fromChosen) return fromChosen;
      const revision = saved.revision;
      return { kinds: {
        train: () => void perform(async () => {
          const id = await createTrain(editor, revision);
          commandScope.selectCreatedStep(id, 'model');
        }),
        synthesize: (method) => void perform(async () => {
          const id = await createSynthesize(editor, revision, method);
          commandScope.selectCreatedStep(id, 'model');
        }),
      }, enabled: applies };
    }
    const sourceStep = plan.steps.find(({ id }) => id === source.stepId);
    if (sourceStep?.kind === 'evaluate' && known) {
      const rows = source.selection ? selectedRuns(sourceStep, source.selection) : sourceStep.runs;
      const input = analyzeInput(sourceStep, rows, known);
      if (!input) return undefined;
      return { kinds: { analyze: () => void perform(async () => {
        const id = await createAnalyze(editor, known.revision, input);
        commandScope.selectCreatedStep(id, 'analysis');
      }, refuseStep(source.stepId)) }, enabled: applies };
    }
    if (sourceStep?.kind === 'analyze' && known) {
      const rows = new Set((source.selection ? selectedRuns(sourceStep, source.selection) : sourceStep.runs).map(({ id }) => id));
      const figures = (variant === null ? [] : sharesOf(known).steps.get(stepAddressId(variant, sourceStep.id))?.map.analysis_elements ?? [])
        .filter(isReportViewSource).filter(({ key }) => rows.has(savedRunId(key)));
      if (!figures.length) return undefined;
      // While the run is pending no figure is named by it; a single figure is still chosen.
      const run = knownRun(namedRun);
      const selected = step?.id === sourceStep.id && run && figures.find(({ key, name }) =>
        savedRunId(key) === savedRunId(run) && name === analyze.selectedView);
      return { kinds: { report: () => {
        const choice = selected || (figures.length === 1 ? figures[0] : undefined);
        if (choice) chooseReportFigure(saved.revision, choice);
        else setReportChoices({ revision: saved.revision, figures });
      } }, enabled: applies };
    }
    if (sourceStep?.kind === 'synthesize') {
      const runs = source.selection ? selectedRuns(sourceStep, source.selection) : sourceStep.runs;
      return known && managedTrialKind(known, runs)
        ? { kinds: { evaluate: () => evaluateModel(source, known) }, enabled: applies && variantApplies } : undefined;
    }
    if (!onNewStep || sourceStep?.kind !== 'train') return undefined;
    const runs = source.selection ? selectedRuns(sourceStep, source.selection) : sourceStep.runs;
    return {
      kinds: {
        train: () => void perform(async () => { await onNewStep(source, commandScope); }, refuseStep(source.stepId)),
        ...(known && managedTrialKind(known, runs) && { evaluate: () => evaluateModel(source, known) }),
      },
      enabled: applies && variantApplies,
    };
  }

  /** The step a New Step made with no source of its own inserts after: the one step selected, if any. */
  function chosenInsertionSource(): PipelineMapStepSource | undefined {
    return state.selection?.kind === 'steps'
      ? state.selection.stepIds.length === 1 ? { stepId: state.selection.stepIds[0], selection: null } : undefined
      : state.selection ? { stepId: state.selection.stepId, selection: state.selection } : undefined;
  }

  /** New Step offers the kinds its source step's runs allow, so one made while that step is pending waits for it. */
  function newStepCommand(source?: PipelineMapStepSource, subject?: string) {
    const insertion = stepInsertion(source);
    const from = (source ?? chosenInsertionSource())?.stepId;
    const awaited = from !== undefined && !!plan.steps.find(({ id }) => id === from)?.pending;
    return insertion && bindStudioCommand('newStep', () => openStepMenu(insertion.kinds, source?.stepId),
      { enabled: insertion.enabled, subject, instance: JSON.stringify(source ?? null), hold: awaited ? 'wait' : undefined });
  }

  function cardMenuCommands(stepId: string, subject?: string): CardMenuCommand[] {
    if (!canAuthorSweep(stepId)) return [];
    return [
      bindStudioCommand('newSweep', () => setOpenCardMenu({ step: stepId, id: 'newSweep' }), { enabled: applies, subject, instance: stepId }),
      sets.useSet(stepId, () => setOpenCardMenu({ step: stepId, id: 'useSet' }), subject),
      sets.useSetInTrials(stepId, () => setOpenCardMenu({ step: stepId, id: 'useSetInTrials' }), subject),
    ].filter((command) => !!command);
  }
  const sweepStep = openCardMenu?.step;
  const cardMenu: CardMenu | undefined = sweepStep && openCardMenu.id === 'useSet' ? {
    stepId: sweepStep, id: 'useSet',
    close: () => setOpenCardMenu(undefined),
    items: <UseSetItems editor={editor} step={sweepStep} choose={(set) => sets.applySet(sweepStep, set, () => {
      selection.select(selectStep(latestState.current, sweepStep));
    })} create={() => sets.newSet(sweepStep, 'across_runs', (set) => {
      selection.select(selectStep(latestState.current, sweepStep));
      setShown.open({ set }, focusSlot);
    })} />,
  } : sweepStep && openCardMenu.id === 'useSetInTrials' ? {
    stepId: sweepStep, id: 'useSetInTrials',
    close: () => setOpenCardMenu(undefined),
    items: <UseSetItems editor={editor} step={sweepStep} choose={(set) => sets.useInTrials(sweepStep, set)}
      create={() => sets.newTrialSet(sweepStep, (set) => setShown.open({ set }, focusSlot))} />,
  } : sweepStep ? {
    stepId: sweepStep, id: 'newSweep',
    close: () => setOpenCardMenu(undefined),
    items: <>
      <SweepFieldItems editor={editor} stepId={sweepStep} onChoose={(anchor) => {
        const current = latestState.current;
        if (current.selection?.kind !== 'values' || current.selection.stepId !== sweepStep) {
          selection.select(selectStep(current, sweepStep));
        }
        setOpenCardMenu(undefined);
        setWindowState((window) => showProjectWindowView({ ...window, inspectorOpen: true }, 'runs', focusSlot));
        setFieldFocus({ key: crypto.randomUUID(), step: sweepStep, target: anchor, kind: 'sweep' });
      }} />
      <TrialSweepItems editor={editor} project={saved.project_id} revision={saved.revision}
        run={plans.current ? shown?.window_map?.rows.find(({ key }) => key.step === sweepStep && key.variant === variant)?.key : undefined}
        onChoose={(anchor, view) => {
          selection.select(selectStep(latestState.current, sweepStep));
          setOpenCardMenu(undefined);
          setWindowState((window) => showProjectWindowView(window, view, focusSlot));
          setFieldFocus({ key: crypto.randomUUID(), step: sweepStep, target: anchor, kind: 'sweep' });
        }} />
    </>,
  } : undefined;

  const mapSurface = windowState.mode === 'details' ? 'line' : 'card';
  const renameStep: MapStepRename | undefined = documentEditable ? {
    editing: renamingStep,
    setEditing: (next) => {
      if (!next && renamingStep) setStepFocus(renamingStep);
      setRenamingStep(next);
    },
    commit: (from, name) => {
      const label = name;
      if (label === labelOf(saved.project.steps, from)) return true;
      const surface = renamingStep?.surface ?? mapSurface;
      void perform(async () => {
        await editor.memberCommand(studioAccessibleName('renameStep', labelOf(saved.project.steps, from)),
          { kind: 'rename', family: 'steps', member: from, label }, editor.getSnapshot().saved);
        setStepFocus({ stepId: from, surface });
      }, refuseStep(from));
      return true;
    },
    focus: stepFocus,
    focused: () => setStepFocus(null),
  } : undefined;
  const duplicateStep = documentEditable ? (from: string) => {
    void perform(async () => {
      const { member } = await editor.memberCommand(studioAccessibleName('duplicateStep', labelOf(saved.project.steps, from)),
        { kind: 'duplicate', family: 'steps', member: from }, editor.getSnapshot().saved);
      commandScope.selectCreatedStep(member);
    }, refuseStep(from));
  } : undefined;
  /**
   * Merge on a selection of two or more Analyze cards, offered on each of them: the others join the most upstream
   * card, the inverse of Split.
   */
  function mergeCommand(target: PlanStepView) {
    const chosen = state.selection?.kind === 'steps' ? state.selection.stepIds : [];
    const cards = plan.steps.filter(({ id }) => chosen.includes(id));
    const [member, ...others] = cards.map(({ id }) => id);
    const refused = new Set(shown?.window_map?.regroup_refused);
    return target.kind !== 'analyze' || !chosen.includes(target.id) || cards.length < 2 ? [] : [
      bindStudioCommand('merge', () => {
        void perform(async () => {
          await editor.memberCommand(studioAccessibleName('merge', cards[0].label),
            { kind: 'merge', member, others }, editor.getSnapshot().saved);
          selection.select(selectStep(latestState.current, member));
        }, refuseStep(member));
      }, {
        subject: cards.map(({ label }) => label).join(', '),
        enabled: !outside && cards.every(({ kind, id }) => kind === 'analyze' && !refused.has(id)),
      }),
    ];
  }
  /** Going into a step puts the keyboard in the slot that shows its views; a window showing only the map opens Runs. */
  const enterStep = (stepId: string) => {
    selection.select(selectStep(state, stepId));
    if (windowState.mode === 'map') setWindowState((current) => showProjectWindowView(current, 'runs', focusSlot));
    requestSlotFocus((count) => count + 1);
  };
  const openedGroups = windowState.groups ?? noOpenedGroups;
  const groups = useMemo(() => mapGroups(plan.steps, saved.presentation?.groups, openedGroups), [plan.steps, saved.presentation?.groups, openedGroups]);
  const [renamingGroup, setRenamingGroup] = useState<GroupPath | null>(null);
  const groupEditing: GroupEditing = {
    steps: plan.steps, groups, editable: documentEditable,
    regroup: (name, { steps: members, groups: list }) => {
      void perform(async (current) => {
        const files: StudioProjectFilePatch[] = [...members].map(([id, group]) => ({
          address: { kind: 'step', id }, patches: [!group.length ? { op: 'remove', path: '/group' }
            : { op: current.project.steps?.[id]?.group?.length ? 'replace' : 'add', path: '/group', value: [...group] }],
        }));
        const stored = !!current.presentation?.groups?.length;
        if (list && (stored || list.length)) files.push({ address: presentationAddress, patches: [list.length
          ? { op: stored ? 'replace' : 'add', path: '/groups', value: [...list] } : { op: 'remove', path: '/groups' }] });
        editor.editFiles(name, files, {
          reviewedRevision: current.revision, reviewedPresentationRevision: current.presentation_revision,
        });
        await editor.flush();
      }, refuseStep(members.keys().next().value));
    },
    present: (list) => {
      const current = editor.getSnapshot().saved.presentation ?? {};
      const { groups: _, ...rest } = current;
      settled();
      session.savePresentation(list.length ? { ...rest, groups: [...list] } : rest).catch((cause: unknown) => failed(cause));
    },
    startRename: setRenamingGroup,
    opened: openedGroups,
    open: (opened) => setWindowState(({ groups: _, ...current }) => Object.keys(opened).length ? { ...current, groups: opened } : current),
  };
  /** The groups whose steps are exactly the selected steps, as choosing a group's heading or card selects them. */
  const selectedGroups = useMemo(() => {
    const chosen = new Set(state.selection?.kind === 'steps' ? state.selection.stepIds : state.selection ? [state.selection.stepId] : []);
    return chosen.size ? everyGroup(groups).filter(({ allSteps }) => allSteps.length === chosen.size && allSteps.every(({ id }) => chosen.has(id))) : [];
  }, [groups, state.selection]);
  /** The steps a step's Group and Ungroup act on: the selected steps when it is one of them, else itself. */
  const groupedWith = (target: PlanStepView) => state.selection?.kind === 'steps' && state.selection.stepIds.includes(target.id)
    ? plan.steps.filter(({ id }) => (state.selection as { stepIds: readonly string[] }).stepIds.includes(id)) : [target];
  /** The step `id` is based on, when it is a Train or Evaluate step that keeps runs of it by rule rather than one row. */
  const basedOnRuns = (id: string) => {
    const authoredStep = saved.project.steps?.[id];
    const base = authoredStep?.base;
    return (authoredStep?.kind === 'train' || authoredStep?.kind === 'evaluate') && base && 'step' in base &&
      !base.unresolved && base.row == null ? base.step : undefined;
  };
  /** Include or Exclude Optional Runs on step `id`, when the step it is based on has optional runs. */
  const baseOptionalCommand = (id: string, subject: string) => {
    const baseStep = basedOnRuns(id);
    if (baseStep === undefined || !plan.steps.find(({ id: shownId }) => shownId === baseStep)?.optionalRuns) return undefined;
    const base = saved.project.steps?.[id]?.base;
    const optional = !!base && 'step' in base && base.optional === true;
    return bindStudioCommand('setBaseOptional', () => setBaseOptional(id, !optional), {
      name: optional ? 'excludeOptionalRuns' : 'setBaseOptional', subject, instance: id,
      enabled: applies && !saved.project.sweep,
    });
  };
  /**
   * Keep Result or Stop Keeping Result on Analyze step `target`, for its operations that set nothing; Stop Keeping Result
   * is refused on the step if a Train or Evaluate step reads one of them.
   */
  function stepKeepCommand(target: PlanStepView) {
    if (saved.project.steps?.[target.id]?.kind !== 'analyze') return undefined;
    return keepCommand({
      keeps: stepKeeps(addressedStep({ step: target.id, variant: null })), applies, subject: stepName(target), instance: target.id,
      perform: (keep) => void perform(() => storeKeep(editor, {
        step: target.id, keep, stepLabel, ask: keptResults.ask, released: () => void refetchPlan(),
        name: studioAccessibleName(keep ? 'keepResult' : 'stopKeepingResult', stepName(target)),
      }), refuseStep(target.id)),
    });
  }
  /**
   * Remove Kept Result on Analyze step `target` marked not kept: the kept results of its nodes marked not kept. While
   * the shown plan has none of its elements, whether it has kept results is not known and the command stays offered.
   */
  function stepRemoveKeptCommand(target: PlanStepView) {
    if (saved.project.steps?.[target.id]?.kind !== 'analyze' || stepKeeps(addressedStep({ step: target.id, variant: null }))) return undefined;
    const elements = shown?.window_map?.analysis_elements;
    const known = elements?.some(({ key }) => key.step === target.id);
    return removeKeptCommand({
      applies: applies && (!known || keepsMarkedResults(elements, target.id)), subject: stepName(target), instance: target.id,
      perform: () => void perform(() => removeKept(editor, { step: target.id, released: () => void refetchPlan() }), refuseStep(target.id)),
    });
  }
  /**
   * Keep Result or Stop Keeping Result on `output` of Evaluate step `target`, and Remove Kept Result on it when it is
   * not kept and a run of the step has a result. The runs' totals are always kept.
   */
  function outputCommands(target: PlanStepView, output: StudioPlannedOutput): OutputCommands {
    const subject = outputName(output);
    const instance = JSON.stringify([target.id, output.name]);
    const keep = keepCommand({
      keeps: output.kept, applies: applies && output.label !== undefined, subject, instance,
      perform: (keeping) => void perform(() => storeKeep(editor, {
        step: target.id, element: output.name, keep: keeping, stepLabel, ask: keptResults.ask,
        released: () => void refetchPlan(),
        name: studioAccessibleName(keeping ? 'keepResult' : 'stopKeepingResult', subject),
      }), refuseStep(target.id)),
    });
    if (output.kept) return { keep };
    const made = shown?.window_map?.evaluations?.some((row) => row.key.step === target.id && !!row.result);
    return {
      keep,
      removeKept: removeKeptCommand({
        applies: applies && !!made, subject, instance,
        perform: () => void perform(() => removeKept(editor, {
          step: target.id, element: output.name, released: () => void refetchPlan(),
        }), refuseStep(target.id)),
      }),
    };
  }
  /** The steps whose shown rows read `output` of Evaluate step `target`. */
  function outputReaders(target: PlanStepView, output: string) {
    const steps = new Set((shown?.window_map?.edges ?? [])
      .filter(({ from_key, outputs }) => from_key.step === target.id && from_key.variant === variant && outputs?.includes(output))
      .map(({ to_key }) => to_key.step));
    return [...steps].map(stepLabel);
  }
  /** The outputs of Evaluate step `target`, as Plan expects them, when it is the selected step. */
  const plannedOutputs = (target: PlanStepView) => target.id === step?.id ? selectedOutputs ?? [] : [];
  /** The commands on a step: its context menu, and the palette's for the selected step. */
  const stepCommands: StepMenu = (target, rename = {
    start: () => setRenamingStep({ stepId: target.id, surface: mapSurface }), surface: mapSurface,
  }) => [
    bindStudioCommand('renameStep', rename.start, {
      subject: stepName(target), instance: JSON.stringify([target.id, rename.surface]), enabled: !outside,
    }),
    bindStudioCommand('duplicateStep', () => duplicateStep?.(target.id), { subject: stepName(target), instance: target.id, enabled: !outside }),
    ...basedOnRuns(target.id) ? [bindStudioCommand('editBaseRuns', () => {
      selection.select(selectStep(latestState.current, target.id));
      setWindowState((window) => showProjectWindowView({ ...window, inspectorOpen: true }, 'runs', focusSlot));
      setFieldFocus({ key: crypto.randomUUID(), step: target.id, target: 'baseRuns' });
    }, { subject: stepName(target), instance: target.id, enabled: applies && !saved.project.sweep })] : [],
    ...[baseOptionalCommand(target.id, stepName(target)), stepKeepCommand(target), stepRemoveKeptCommand(target)]
      .filter((command) => command !== undefined),
    ...mergeCommand(target),
    ...stepGroupCommands(groupEditing, groupedWith(target)),
    ...mapIsolation.commands(target),
  ];
  /** What input `role` of `reader` is: its kind's, or for an Analyze the role its Analysis document declares. */
  function inputRoleOf(reader: Step, role: string) {
    if (reader.kind !== 'analyze') return stepKinds[reader.kind].inputs[role];
    const document = stepDocument(reader.base);
    const analysis = document && AnalysisDocumentSchema.safeParse(documentPayload(saved.project.documents, saved.composed, document));
    const declared = analysis && analysis.success ? analysis.data.inputs?.[role] : undefined;
    return declared ? authoringCatalog?.analyze_inputs[declared.kind] : undefined;
  }
  /** A wire dragged on the map from `source` to `target` adds a selection of `source` to an input of `target`. */
  function connectSteps(source: string, target: string) {
    const wire = connection(saved.project.steps, source, target, inputRoleOf);
    if (!wire || !applies) return;
    const files = [{ address: { kind: 'step' as const, id: target }, patches: wire.edits }];
    void perform(async (current) => {
      if (!await runRemoval.confirm(filesRemoval(current.project_id, current.revision, files, editor.signal))) return;
      editor.editFiles(studioAccessibleName('add', humanizeLabel(wire.role)), files, {
        reviewedRevision: current.revision, dependencies: wire.reads.map((id) => ({ kind: 'step' as const, id })),
      });
      await editor.flush();
    }, refuseStep(target));
  }
  const wireLabel = ({ source, reader }: MapWire) => studioFormat('wire', { source: stepLabel(source), reader: stepLabel(reader) });
  /** Removing a wire takes the source's selection out of the reader's input; a wire no input stores cannot be removed. */
  function disconnectSteps(wire: MapWire) {
    const removal = wire.inputId !== null && disconnection(saved.project.steps, wire.source, wire.reader, wire.inputId);
    if (!removal || !applies) return;
    const files = [{ address: { kind: 'step' as const, id: wire.reader }, patches: removal.edits }];
    void perform(async (current) => {
      if (!await runRemoval.confirm(filesRemoval(current.project_id, current.revision, files, editor.signal))) return;
      editor.editFiles(studioAccessibleName('remove', wireLabel(wire)), files, {
        reviewedRevision: current.revision, dependencies: removal.reads.map((id) => ({ kind: 'step' as const, id })),
      });
      await editor.flush();
      selection.select(selectStep(latestState.current, wire.reader));
    }, refuseStep(wire.reader));
  }
  const wireCommands = (wire: MapWire) => [bindStudioCommand('modelRemove', () => disconnectSteps(wire), {
    name: 'remove', subject: wireLabel(wire), instance: JSON.stringify(wire), enabled: applies,
    reason: wire.inputId === null ? studioReason('unselectedWire', stepLabel(wire.reader)) : undefined,
  })];
  // Once the saved revision holds the new step, the step is drawn from its document instead of the placeholder.
  const placeholder = adding?.revision === saved.revision ? adding : undefined;
  const mapPlan = useMemo(() => placeholder ? { ...shownPlan, steps: [...shownPlan.steps, {
    id: addingStepId, label: studioStep(placeholder.kind).name, kind: placeholder.kind, sweeps: [], runs: [], statusCounts: {},
    inputs: placeholder.after ? [{ id: 'source', label: 'source', sourceStepId: placeholder.after }] : [], adding: true,
  }] } : shownPlan, [placeholder, shownPlan]);
  const mapProps = {
    connect: applies ? {
      accepts: (source: string, target: string) => !!connection(saved.project.steps, source, target, inputRoleOf),
      connect: connectSteps,
    } : undefined,
    wireMenu: wireCommands,
    plan: mapPlan, variant: variant ?? '', state, problemSteps, rename: renameStep, onEnterStep: enterStep, stepMenu: stepCommands,
    onSelectionChange: (value: PipelineSelectionState) => {
      setResultAttempt(undefined);
      setProblemReveal(undefined);
      selection.select(value);
      if (value.wire && windowState.mode !== 'map') {
        setWindowState((current) => showProjectWindowView({ ...current, inspectorOpen: true }, 'runs', focusSlot));
      }
    },
    onProblems: (step: string, opener: HTMLButtonElement) => setPanel({ kind: 'problems', scope: { step, variant }, opener }),
    newStepCommand, cardMenuCommands, onChooseStep: chooseMapStep, runMenu, axisMenu, axisRefusal,
    documentScope: activeDocumentScope && activeDocumentScope.users.size > 1 ? activeDocumentScope : undefined,
    reached: activeDocumentScope ? undefined
      : reachedSteps && new Set([...reachedSteps].filter((id) => id !== step?.id)),
    pending: planPending,
    groups: {
      groups, commands: (group: MapGroup) => groupCommands(groupEditing, group),
      rename: (from: GroupPath, to: string) => renameGroup(groupEditing, from, to),
      renaming: renamingGroup, renamed: () => setRenamingGroup(null),
    },
  };
  const activity = bindStudioCommand('activity', () => setPanel((current) => current?.kind === 'activity' ? null : { kind: 'activity' }));
  const problemCommand = bindStudioCommand('problems', () => openProjectProblems());
  const retryCommand = bindStudioCommand('retry', retry);
  const block = applies ? readiness?.block : undefined;
  /** A Run waits for the checked statuses it reads, which say what it would do. */
  const runHeld = runHold(readChecks);
  const runCommand = bindStudioCommand('run', () => run(), {
    enabled: applies && !machineQuote && (runHeld === 'wait' || !!readiness && !readiness.block),
    hold: runHeld === 'wait' && !(applies && !machineQuote) ? undefined : runHeld,
    reason: block && runBlockReason(block),
    name: selectedAttempts.length === 1 && selectedAttempts[0].attempt.target?.kind === 'session' &&
      selectedAttempts[0].attempt.status === 'failed'
      ? 'rerun' : 'run',
  });
  const blockAgain = applies ? againBlock(readiness?.block) : undefined;
  const runAgainCommand = bindStudioCommand('runAgain', () => run(undefined, undefined, true), {
    enabled: applies && !machineQuote && !remoteMachine && (runHeld === 'wait' || !!readiness && !blockAgain),
    hold: runHeld === 'wait' && !(applies && !machineQuote && !remoteMachine) ? undefined : runHeld,
    reason: blockAgain && runBlockReason(blockAgain),
  });
  const nextStep = newStepCommand();
  const runCommands: StudioCommand[] = [runCommand, runAgainCommand];
  /** A command on the selected runs' attempts waits for the check that states them. */
  const attemptHold = (variant === null ? !plans.complete : targetSteps.some((id) => plans.stepCheck(variant, id) === 'pending'))
    ? 'wait' : undefined;
  for (const [id, mode] of [['stop', 'checkpoint'], ['forceStop', 'force']] as const) {
    const eligible = selectedAttempts.filter(({ attempt }) => jobAllowsCommand(attempt, id))
      .map(({ attempt: { job_id }, run }) => ({ job_id, run }));
    if (!eligible.length && id === 'forceStop') continue;
    runCommands.push(bindStudioCommand(id, () => stop(eligible, mode), {
      enabled: eligible.length > 0 || attemptHold === 'wait', hold: attemptHold,
    }));
  }
  const canResume = !!step && stepKinds[step.kind].checkpoints && !!exactAttempt && jobAllowsCommand(exactAttempt, 'resume');
  const resumeEnabled = !machineQuote && (!remoteMachine || machineReady);
  const runUntilCommand = step && stepKinds[step.kind].checkpoints ? bindStudioCommand('runUntil', () => setUntil({ command: 'runUntil', update: null }), {
    enabled: runCommand.enabled, reason: runCommand.reason,
  }) : undefined;
  const resumeUntilCommand = canResume
    ? bindStudioCommand('resumeUntil', () => setUntil({ command: 'resumeUntil', update: null }), { enabled: resumeEnabled, hold: attemptHold })
    : undefined;
  if (sideRuns.runWithChanges) runCommands.splice(1, 0, sideRuns.runWithChanges);
  if (step?.kind === 'train') {
    if (runUntilCommand) runCommands.splice(1, 0, runUntilCommand);
    if (canResume) runCommands.push(bindStudioCommand('resume', () => resume(), { enabled: resumeEnabled, hold: attemptHold }), resumeUntilCommand!);
    runCommands.push(bindStudioCommand('openRun', () => { if (exactRow) showRun(exactRow.key); }, { enabled: !!exactAttempt }));
  }
  const exactRun = exactRow && step?.runs.find(({ id }) => id === savedRunId(exactRow.key));
  if (exactRun?.failedOpening) runCommands.push(dismissOpening(exactRun));
  /** A slot's pin: unpin when pinned; else, on a view a pin keeps, pin to the selected step and its run. */
  function slotPinning(slot: ProjectWindowSlot): SlotPinning | undefined {
    const pin = pins[slot];
    const view = slot === 'primary' ? primaryView : secondaryView;
    if (pin) {
      return {
        command: bindStudioCommand('pin', () => setWindowState((current) => pinProjectWindowSlot(current, slot, undefined)),
          { name: 'unpin', instance: slot }),
        pinned: { label: stepLabel(pin.stepId), views: held[slot].step ? held[slot].views : undefined },
      };
    }
    if (!step || !view || !pinnableViews.has(view)) return undefined;
    const target = { stepId: step.id, ...pinRun && { runId: pinRun } };
    return { command: bindStudioCommand('pin', () => setWindowState((current) => pinProjectWindowSlot(current, slot, target)),
      { instance: slot }) };
  }
  function pivotCommand(slot: ProjectWindowSlot) {
    if (!step || step.sweeps.length < 2) return undefined;
    return bindStudioCommand('pivot', () => setPivotSlots((current) => ({
      ...current, [slot]: current[slot] === step.id ? undefined : step.id,
    })), { instance: slot });
  }
  const clearFocus = bindStudioCommand('clearFocus', () => selection.select({ ...state, focus: null }), { enabled: !!state.focus });
  const commands = [
    bindStudioCommand('rename', () => {
      void perform(async () => {
        // A refused pending save already went back to the gesture that made it.
        const revision = await editor.flush().catch((cause: unknown) => { if (answerKind(cause) === 'refused') return undefined; throw cause; });
        if (revision === undefined) return;
        setRename({ name: editor.getSnapshot().configuration.project, revision });
      });
    }, {
      enabled: !outside,
    }),
    ...sideRuns.runCommands ?? runCommands,
    ...sideRuns.commands,
    windowState.mode !== 'map' && focusView === 'results' && stoppedNewStep ? stoppedNewStep : nextStep,
    ...(focusedDetail?.commands ?? []),
    // After the focused view's commands, so its own F2 (a Model component's rename) comes first.
    ...(step ? stepCommands(step) : []),
    ...(step && saved.project.steps?.[step.id]?.kind === 'evaluate' ? plannedOutputs(step).flatMap((output) => {
      const { keep, removeKept } = outputCommands(step, output);
      return removeKept ? [keep, removeKept] : [keep];
    }) : []),
    ...selectedGroups.flatMap((group) => groupCommands(groupEditing, group)),
    ...(state.wire ? wireCommands(state.wire) : []),
    step && selectedRuns(step, state.selection).length > 0 && sets.duplicateRun(step),
    ...analyze.commands,
    ...report.commands,
    ...(spaceRefusal?.refusal.outputs ?? []).map(showKeepCommand),
    ...step ? cardMenuCommands(step.id) : [],
    windowState.mode !== 'map' && focusView === 'runs' && pivotCommand(focusSlot),
    bindStudioCommand('undo', () => { void moveHistory('undo'); }, {
      enabled: !!snapshot.undoName && !outside,
      subject: snapshot.undoName ?? undefined,
    }),
    bindStudioCommand('redo', () => { void moveHistory('redo'); }, {
      enabled: !!snapshot.redoName && !outside,
      subject: snapshot.redoName ?? undefined,
    }),
    // Escape takes the focus off a run first, then leaves an isolated map.
    ...(state.focus ? [clearFocus, mapIsolation.leave] : [mapIsolation.leave, clearFocus]),
    activity, problemCommand, ...storeCollection.commands,
    (failure && !isStudioDefect(failureCause) || plans.resultsError && !isStudioDefect(plans.resultsError)) && retryCommand,
  ].filter((command): command is StudioCommand => !!command);

  const projectSettings = <ProjectSettingRows settings={configuration.settings ?? {}} defaultDays={saved.default_keep_superseded_days} defaultRemovedDays={saved.default_keep_removed_days}
    steps={Object.keys(saved.project.steps ?? {}).map((id) => ({ id, label: labelOf(saved.project.steps, id) }))}
    change={(name, setting, value) => editor.edit(declarationAddress, name, [
      value === undefined ? { op: 'remove', path: `/settings/${setting}` } : { op: 'add', path: `/settings/${setting}`, value },
    ])} />;

  return (
    <ProjectStateContext.Provider value={plans.state}>
    <RunRemovalContext.Provider value={runRemoval.confirm}><AskStoreContext.Provider value={askStore}>
    <FigureClockContext.Provider value={{ clock: trialClock.figure, declare: declareFigureDrawnFrom }}>
      <ProjectWindow
        projectSettings={projectSettings}
        state={windowState} stateEdited={windowEdited} onStateChange={setWindowState} projectName={configuration.project}
        saveStatus={pending || snapshot.error ? studioName('edited') : undefined}
        views={views}
        pins={{ primary: slotPinning('primary'), secondary: slotPinning('secondary') }}
        commands={commands} mapCommands={canvasViewportCommands(() => mapViewport.current, plan.steps.length > 0)}
        focusRequest={focusRequest}
        onBack={setShown.back ?? selection.back} onForward={selection.forward}
        map={renderMap(<StudioPipelineMap {...mapProps}
          activeStepId={selection.stepId} viewportRef={mapViewport} isolation={mapIsolation.shown} cardMenu={cardMenu} pick={mapPick} choosing={choosing}
          presentation={presentation} onPresentationChange={changePresentation} />)}
        mapDrawer={renderMap(<StudioPipelineMapDrawer {...mapProps} />)}
        compactMap={renderMap(<StudioPipelineMap {...mapProps} mode="line" />)}
        variant={(variants.length > 1 || missingVariant) && <span className="flex min-w-0" {...studioTip('variant')}><Select aria-label={studioName('variant')}
          value={variant} disabled={!shown} onValueChange={selection.setVariant}
          items={[
            ...(missingVariant && variant ? [{ value: variant, label: variant, disabled: true }] : []),
            ...shown?.window_map?.variants.map(({ id, label }) => ({ value: id, label })) ?? [],
          ]} /></span>}
        overlay={<>
          {rename && <Dialog ariaLabel={studioName('rename')} manageFocus
            onClose={() => { if (!busy) setRename(undefined); }}
            panelClassName="w-[min(22rem,90vw)]">
            <form className="grid gap-2" onSubmit={(event) => {
              event.preventDefault();
              const checked = StudioProjectRenameSchema.safeParse(rename);
              if (!checked.success && checked.error.issues.some(({ path }) => path[0] === 'name')) {
                setRefusal({ kind: 'projectName', reason: studioReason('projectNameCharacters', studioName('project')) });
                return;
              }
              void perform(async () => {
                await editor.rename(rename.name, rename.revision);
                setRename(undefined);
              }, (reason) => ({ kind: 'projectName', reason }));
            }}>
              <label className="grid gap-1">
                <StudioName id="name" />
                <TextField data-dialog-autofocus value={rename.name} required
                  invalid={!!projectNameProblem}
                  aria-describedby={projectNameProblem ? projectNameProblemId : undefined}
                  onValueChange={(name) => {
                    setRename({ ...rename, name });
                    setRefusal((current) => current?.kind === 'projectName' ? undefined : current);
                  }} />
              </label>
              {rename.revision !== saved.revision || outside
                ? <div role="alert">{studioReason('nameChangedDuringEdit', studioName('project'))}</div>
                : projectNameProblem && <div id={projectNameProblemId} role="alert">{projectNameProblem}</div>}
              <Button type="submit" className="justify-self-end" disabled={!!outside || rename.revision !== saved.revision}>
                <StudioName id="rename" />
              </Button>
            </form>
          </Dialog>}
          {focusedDetail?.overlay}
          {analyze.overlay}
          {report.overlay}
          {longConfirmation && <StudioLongRunConfirmation busy={busy}
            runs={longConfirmation.runs.flatMap(({ id, reason }) => {
              const owner = plan.steps.find((item) => item.runs.some((candidate) => candidate.id === id));
              const found = owner?.runs.find((candidate) => candidate.id === id);
              if (!owner || !found) return [];
              const provenance = trainRuns.get(id)?.result?.provenance ?? trainRuns.get(id)?.previous?.provenance;
              return [{
                id, reason, label: owner.runs.length > 1 ? studioFormat('stepRun', { step: stepName(owner), run: found.label }) : stepName(owner),
                lastSeconds: provenance ? (Date.parse(provenance.ended_at) - Date.parse(provenance.started_at)) / 1000 : undefined,
              }];
            })}
            onStart={() => longConfirmation.start(longConfirmation.runs.map(({ id }) => id))} onCancel={() => setLongConfirmation(undefined)} />}
          {sideRuns.dialog}
          {until && <Dialog ariaLabel={studioName(until.command)} manageFocus
            onClose={() => { if (!busy) setUntil(undefined); }} panelClassName="w-[min(18rem,90vw)]">
            <form className="grid gap-2" onSubmit={(event) => {
              event.preventDefault();
              if (until.update === null) return;
              const update = until.update;
              setUntil(undefined);
              if (until.command === 'runUntil') run(undefined, update);
              else resume(update);
            }}>
              <label className="grid gap-1">
                <StudioName id="update" />
                <NumberField data-dialog-autofocus value={until.update} min={1} step={1}
                  onValueChange={(update) => setUntil({ ...until, update })} />
              </label>
              <Button type="submit" className="justify-self-end" disabled={until.update === null}>
                <StudioName id={until.command} />
              </Button>
            </form>
          </Dialog>}
          {machineQuote && <StudioMachineApproval quote={machineQuote} busy={busy}
            error={refusal?.kind === 'quote' ? refusal.reason : undefined}
            onApprove={approveMachine} onCancel={() => {
              setMachineQuote(undefined);
              setRefusal(undefined);
            }} />}
          {primaryVariant && reportChoices?.revision === saved.revision && <Dialog ariaLabel={studioName('report')} manageFocus
            onClose={() => setReportChoices(undefined)}
            panelClassName="grid w-[min(24rem,90vw)] gap-px p-1">
            {reportChoices.figures.map((figure) => <Button variant="ghost" align="start"
              key={JSON.stringify([figure.key, figure.name])}
              onClick={() => chooseReportFigure(reportChoices.revision, figure)}>
              {viewName(plans.names, plan, figure, false)}
            </Button>)}
          </Dialog>}
          {insertMenu.menu}
        </>}
        clock={trialClock.clock}
        shelf={trialClock.shelf}
        failure={failure && <div role="alert" className="flex min-w-0 items-center gap-1">
          <span className="min-w-0 break-words">{failure}</span>
          {!isStudioDefect(failureCause) &&
            <Button {...commandAttributes(retryCommand)} onClick={retryCommand.run}><StudioName id="retry" /></Button>}
        </div>}
        problems={<StudioProblems command={problemCommand} count={problemCount} open={!!problemPanel}
          opener={problemPanel?.opener ?? null} onClose={() => setPanel(null)}
          onOpen={(opener) => {
            if (problemPanel && !problemPanel.scope) {
              setPanel(null);
              opener.focus();
            } else {
              openProjectProblems(opener);
            }
          }}>
          {spaceShown && <SpaceRefusal refusal={spaceShown.refusal} stepName={stepLabel} show={showKeepCommand} />}
          <ProblemList entries={problemEntries(shownProblems)} refusal={refusal?.kind === 'problem' ? refusal : undefined} canReveal={(problem) => !!addressedStep(problem.at)}
            onChoose={revealProblem} showVariant={variants.length > 1 && !problemPanel?.scope} stepName={stepLabel}
            documentName={(problem, id) => problemDocumentName(plans.names, namedDocuments, problem, variant, id)}
            retry={plans.resultsError && !isStudioDefect(plans.resultsError) ? retryCommand : undefined} retryFor={unread} />
        </StudioProblems>}
        activity={<HeaderActivity placement="above" open={panel?.kind === 'activity'} command={activity}
          onToggle={activity.run}
          onClose={() => setPanel(null)} onOpenRun={openActivityRun} projectNames={names}
          resultState={activityResultState} runName={activityRunName} />}
        renderView={(view, slot) => {
          const details = slot === 'primary' ? primary : secondary;
          if (held[slot].step) {
            if (view === 'analysis' || view === 'figures') return pinnedAnalyze[slot][view];
            if (view === 'model' || view === 'scene') return { ...details[view], header: details[view].path };
            return { body: null };
          }
          const withProblem = (body: ReactNode) => revealed?.view === view && slot === focusSlot && !fieldReveal
            ? <ProblemDestination reveal={revealed} action={graphRepair && <Button
              disabled={!applies} onClick={removeRefusedVariation}>
              <StudioName id="removeVariation" />
            </Button>}>{body}</ProblemDestination> : body;
          if (view === 'analysis' || view === 'figures') {
            const detail = analyze[view];
            return { ...detail, body: withProblem(detail.body),
              inspector: detail.inspector && <FocusedFields className="contents"
                request={slot === focusSlot && fieldFocus?.step === step?.id && fieldFocus?.target === 'keep' ? fieldFocus : undefined}
                onFocused={() => setFieldFocus(undefined)}>{detail.inspector}</FocusedFields>,
              picker: view === 'analysis' && authored?.kind === 'analyze'
                ? pickDocument('analysis', documentBase, documentScopes.analysis) : undefined,
            };
          }
          if (view === 'set') {
            if (!step || !setOnStep) return { body: null };
            return setViewRegion({
              editor, project: saved.project, step, steps: plan.steps, shown: setOnStep, marks: setMarks, sets,
              choose: (entry, member) => chooseSetEntry(setOnStep.set, entry, member),
              show: setShown.choose,
              goToUse: (use) => setWindowState((current) => showProjectWindowView(current, use.use === 'across_runs' ? 'runs' : 'task', slot)),
              goToStep: (id) => selection.select(selectStep(latestState.current, id)),
              openChange: stored && ((entry, { address }) => {
                chooseSetEntry(setOnStep.set, entry);
                const beside = slot === 'primary' ? 'secondary' : 'primary';
                const { element } = address;
                setWindowState((current) => ({
                  ...showProjectWindowView(current, 'model', beside),
                  modelPaths: { ...current.modelPaths, [beside]: { document: stored.id, path: [...address.composites] } },
                }));
                selectElement(elements, {
                  document: stored.id, address: element.kind === 'field' ? at(address, element.parent) : address,
                });
              }),
              resets: trialStep ? trial.view?.resets : undefined,
            }, drawerSections);
          }
          if ((view === 'task' || view === 'objective') && trialStep) {
            if (!drawnRun) return { body: <StudioRegion state={{ kind: 'loading' }} /> };
            // A slot that names no document is chosen in its picker, which carries the plan's problem with it.
            const slotPath = `${step?.kind === 'synthesize' ? 'payload.' : 'payload.trial_documents.'}${view}`;
            const absent = shown?.window_map?.problems.find(({ code, at = {} }) => code === 'missing_document' &&
              at.step === step?.id && at.path === slotPath && (at.variant == null || at.variant === variant) &&
              (!at.row || at.row === drawnRun.row));
            if (absent) return { picker: pickDocument.missing(view, studioProblemDetail(absent)), body: null };
            if (trial.error || !trial.view) return { body: withProblem(
              <StudioRegion state={trial.error
                ? { kind: 'failed', issue: studioRegionIssue(view, trial.error), retry: trial.retry }
                : { kind: 'loading' }} />,
            ) };
            const value = trial.view;
            const commit = trial.commit;
            const first = selectedElements[0];
            const named = (document: string) => first && !isModelAddress(first) && first.document === document ? first.element : undefined;
            const choose = (document: string) => (id: string | null, field?: string) => id === null
              ? clearSelection(elements) : selectElement(elements, { document, element: { kind: 'named', id, field } });
            const runs: TrialRuns = {
              selected: !wholeTrialStep,
              values: (sweep) => new Set(step && state.selection && state.selection.kind !== 'steps'
                ? selectedRuns(step, state.selection).map((row) => row.values[sweep]).filter(Boolean) : []),
              choose: authoring?.onChooseSweepValue,
            };
            const objectiveDocument = value.objective_document ?? step?.id ?? '';
            const termElement = named(objectiveDocument);
            const term = termElement && !!value.objective?.terms?.[termElement.id]
              ? { term: termElement.id, field: termElement.field } : undefined;
            // An Evaluate of a checkpoint is scored by the Objective of the Train that made it, which it shows unedited.
            const train = value.objective_source?.kind === 'train' ? plan.steps.find(({ id }) => id === value.objective_source!.step) : undefined;
            const scoring = train ? undefined : commit;
            const termInspector = term && <TrialObjectiveInspector view={value} commit={scoring} selected={term} runs={runs}
              shown={trialClock.trial} />;
            if (view === 'task') {
              const document = value.task_document ?? step?.id ?? '';
              const selected = term ? undefined : named(document)?.id;
              const picker = pickDocument('task', value.task_document ?? undefined, documentScopes.task);
              const unfed = unfedTasks(value);
              const entries = { of: sets.entryTask, selected: step && sets.selectedEntry(step) };
              const setUses = taskSetUses({
                sets, editor, step, open: (set) => setShown.open({ set }, slot),
                setName: (key) => nameIn(variantNames(plans.names, value.run.variant).documents, key),
              });
              return {
                padded: true,
                picker: picker && { ...picker, documents: picker.documents.map((entry) => ({ ...entry, problem: unfed.get(entry.key) })) },
                body: withProblem('variables' in value.task
                  ? <FocusedFields className="contents" request={fieldFocus?.step === step?.id && fieldFocus?.target?.startsWith('task:') ? fieldFocus : undefined}
                    onFocused={() => setFieldFocus(undefined)}>
                    <TrialTaskDocument view={value} commit={commit} runs={runs} entries={entries} selected={selected} select={choose(document)}
                      sets={setUses.edits} uses={setUses.uses}
                      drawn={drawnVariables(trialClock.trial)} />
                  </FocusedFields>
                  : <TrialTaskForm view={value} commit={commit} />),
                drawer: <TrialTaskOutline sections={drawerSections} view={value} selected={selected} select={choose(document)} />,
                inspector: termInspector
                  || trialTaskInspector({
                    view: value, commit, runs, entries, sets: setUses.edits, uses: setUses.uses, selected, shown: trialClock.trial,
                  }),
              };
            }
            const picker = train ? undefined : pickDocument('objective', value.objective_document ?? undefined, documentScopes.objective);
            const scores = scoredEvaluation && recordedTerms
              ? { shown: trialClock.trial, run: recordedTerms, trials: scoredEvaluation.trials } : undefined;
            return {
              picker: picker && step?.kind === 'evaluate'
                ? { ...picker, choose: trialEditable ? (next) => chooseObjective(next) : undefined } : picker,
              header: train && <Button variant="bare" size="content" className="underline-offset-2 hover:underline"
                onClick={() => selection.select(selectStep(state, train.id))}><StepName step={train} /></Button>,
              body: withProblem(<FocusedFields className="contents" request={fieldFocus?.step === step?.id && fieldFocus?.target?.startsWith('objective:') ? fieldFocus : undefined}
                onFocused={() => setFieldFocus(undefined)}>
                <TrialObjectiveTable view={value} commit={scoring} addTerm={train ? undefined : trial.addTerm} selected={term} select={choose(objectiveDocument)} runs={runs} scores={scores} />
              </FocusedFields>),
              inspector: termInspector,
            };
          }
          if (view === 'training') {
            const scope = documentScopes.training;
            return {
              padded: true,
              picker: pickDocument('training', trainingDocument, scope),
              body: authoring ? withProblem(<StudioTrainAuthoringForm {...authoring} run={drawnRun}
                runPending={namedRun === pendingRun} plannedRun={plannedRun} heldRun={heldRun} trainingDocument chosen={scope ? [...scope.lit] : undefined}
                fieldRows={scope ? undefined : detailInputs.fieldRows} fieldAxes={scope ? undefined : detailInputs.fieldAxes} />)
                : null,
            };
          }
          if (view === 'model' || view === 'scene') {
            const scope = slot === focusSlot && view === focusView ? activeDocumentScope : undefined;
            const own = stored?.id;
            const picker = pickDocument('model', view === 'model' && loaded ? loaded.document : details[view].documentId, scope);
            const shows = picker && view === 'model' ? {
              ...picker,
              documents: picker.documents.map((entry) => ({ ...entry, unavailable: !entry.loaded && entry.key !== own && !picker.choose })),
              choose: (next: string) => {
                const document = saved.project.documents?.[next];
                if (fittedModel(document) !== undefined) return setViewedLoaded({ step: step?.id, document: next });
                setViewedLoaded(undefined);
                if (next !== own) picker.choose?.(next);
              },
            } : picker;
            const first = selectedElements[0];
            // A term the Scene's Relate wrote is selected there, and shown in its Inspector with its Measure focused.
            const term = view === 'scene' && trial.view && first && !isModelAddress(first) && first.document === objectiveDocument &&
              !!trial.view.objective?.terms?.[first.element.id] ? first.element : undefined;
            const inspector = term && trial.view ? <FocusedFields className="contents"
              request={fieldFocus?.step === step?.id && fieldFocus?.target?.startsWith('objective:') ? fieldFocus : undefined}
              onFocused={() => setFieldFocus(undefined)}>
              <TrialObjectiveInspector view={trial.view} commit={relate && trial.commit} selected={{ term: term.id, field: term.field }}
                shown={trialClock.trial} />
            </FocusedFields>
              : view === 'model' && loaded
                ? <><LoadedModelFacts project={saved.project} documents={namedDocuments} document={loaded.document} />{details[view].inspector}</>
                : details[view].inspector;
            return { ...details[view], inspector, picker: shows && { ...shows, refusal: shows.refusal ?? details[view].refusal },
              header: details[view].path, body: withProblem(details[view].body) };
          }
          if (!step) return { body: null };
          if (view === 'document') return { body: withProblem(report.body),
            picker: authored?.kind === 'report' ? pickDocument('report', documentBase) : undefined };
          if (view === 'runs') {
            const runSelection = { step: shownPlan.steps.find(({ id }) => id === step.id) ?? step, state,
              onSelectionChange: mapProps.onSelectionChange };
            const pivot = pivotCommand(slot);
            const pivotActive = pivotSlots[slot] === step.id;
            const exceptions = stepExceptions(step.id).map((exception) => {
              const where = exception.rule.where;
              const editable = !where?.rows && shown && variant;
              return { id: exception.id, text: [
                ...exceptionPatchTexts(exception.rule.patches ?? {}, exception.field_labels ?? {}, trainLabels, trainClasses,
                  (id) => labelOf(saved.project.steps, id)),
                ...editable ? [] : [exceptionRuns(step, exception)],
              ].join(' · '), rule: editable && <SelectionRule scope={{ project: saved.project_id, revision: shown.revision, variant }}
                source={step} terms={{ rule: where?.rule ?? '' }} ranked={false} picking={elements}
                planned={{ count: { chosen: exception.count, total: step.runs.length } }}
                problem={exceptionRuleProblem(shown.window_map?.problems ?? [], step.id, variant, exception.id)}
                disabled={!applies || !!saved.project.sweep}
                onCommit={({ rule }) => onCurrentPlan('editExceptionRule')(exception.id, rule ?? '')} /> };
            });
            const revealedException = exceptionReveal?.revision === saved.revision && exceptionReveal.step === step.id
              ? exceptionReveal.id : undefined;
            const baseStep = basedOnRuns(step.id);
            const baseView = baseStep !== undefined ? plan.steps.find(({ id }) => id === baseStep) : undefined;
            const baseRule = authored?.base && 'step' in authored.base ? authored.base.where?.rule ?? '' : '';
            const baseOptional = baseOptionalCommand(step.id, stepName(step));
            const baseRuns = baseStep !== undefined && shown && variant && <div data-field="baseRuns" className="contents">
              <SelectionRule scope={{ project: saved.project_id, revision: shown.revision, variant }}
                source={{ ...step, ruleAxes: { ...step.ruleAxes, ...baseView?.ruleAxes && Object.fromEntries(
                  Object.entries(baseView.ruleAxes).filter(([axis]) => step.ruleAxes?.[axis] !== undefined)) } }}
                terms={{ rule: baseRule }} ranked={false} base label={studioName('baseRuns')}
                actions={<>
                  {baseView && <Button variant="bare" size="content" className="underline-offset-2 hover:underline"
                    onClick={() => selection.select(selectStep(state, baseView.id))}><StepName step={baseView} /></Button>}
                  {baseOptional && <Button variant="bare" size="content" className="underline-offset-2 hover:underline"
                    {...commandAttributes(baseOptional)} disabled={!baseOptional.enabled} onClick={baseOptional.run}>
                    <StudioName id={baseOptional.name} /></Button>}
                </>}
                problem={refusedAt('baseRuns') !== undefined ? { reason: refusedAt('baseRuns')! }
                  : baseRuleProblem(shown.window_map?.problems ?? [], step.id, variant)}
                disabled={!applies || !!saved.project.sweep}
                onCommit={({ rule }) => onCurrentPlan('editBaseRuns')(rule ?? '')} />
            </div>;
            const ownFieldProps = authoring && { ...authoring, run: drawnRun, runPending: namedRun === pendingRun, plannedRun, heldRun,
              fieldRows: detailInputs.fieldRows, fieldAxes: detailInputs.fieldAxes };
            const ownFields = ownFieldProps && <StudioTrainAuthoringForm {...ownFieldProps}
              omitted={trialsEditor?.rule.kind === 'sample' ? [trialCount] : undefined} />;
            return {
              header: <StudioRunControls commands={sideRuns.runCommands ?? runCommands}
                machine={studioRunMachineControl({ catalog: machineCatalog.data, value: requestedMachine,
                  onShown: setMachineChoicesShown, disabled: machineCatalog.isLoading || !connected,
                  onChange: (value) => setMachines((current) => ({ ...current, [step.id]: value })) })}
                pivotCommand={pivot} pivotActive={pivotActive} sending={runSending}
                combination={sets.combination(step.id)} />,
              inspector: state.wire ? wireInspector(state.wire) : sideRuns.inspector || <StudioStepInspector plan={plan} step={step} state={state} onReveal={revealRunMention} stepMenu={stepCommands}
                onChooseStep={(stepId) => selection.select(selectStep(state, stepId))}
                revealed={fieldReveal?.view === 'runs'
                  ? { name: fieldReveal.name, place: fieldReveal.place, detail: fieldReveal.reason, problem: fieldReveal.problem } : undefined}
                upstreamDetail={checkpointLineage()}
                detail={selectedEvaluation?.checkpoint_series
                  ? <StudioEvaluationAttemptDetails evaluation={selectedEvaluation} stepName={stepLabel}
                    onShowStep={(stepId) => selection.select(selectStep(state, stepId))} /> : undefined}
                selectionKey={JSON.stringify([variant, selection.pipeline.selection])} planned={planHolds(shown, step.id)}
                awaiting={!plans.complete && !plans.error && !plans.resultsError}
                fields={(stepUnplanned || catalogUnread || authoring || inputEditor || baseRuns || trialsEditor || objectiveEditor || authored?.kind === 'synthesize' || authored?.kind === 'analyze') &&
                  <FocusedFields request={slot === focusSlot && fieldFocus?.step === step.id ? fieldFocus : undefined}
                    onFocused={() => setFieldFocus(undefined)}>
                    {authored?.kind === 'train' && ownFields}
                    {authored?.kind === 'train' && guards.section}
                    {authored?.kind === 'analyze' && <KeepRow command={stepKeepCommand(step)!} keeps={stepKeeps(addressedStep({ step: step.id, variant: null }))} />}
                    {catalogUnread && <StudioRegion state={{ kind: 'loading' }} />}
                    {authored?.kind === 'synthesize' && <SynthesisForm key={step.id} step={authored} refusal={refusedAt('method')}
                      mark={stepFieldProblems(step.id).flatMap(({ target, problem }) =>
                        target === '/method' ? [problemPackage(problem) ?? []].flat().map(packageMark) : [])[0]}
                      onEdit={applies && wholeStep ? onCurrentPlan('editSynthesis') : undefined} />}
                    {!catalogUnread && stepUnplanned && step.kind !== 'evaluate' && <StudioRegion state={{ kind: 'loading' }} />}
                    {inputEditor}
                    {baseRuns}
                    {subjectDocuments && <SubjectTask task={subjectDocuments.task} project={saved.project} documents={namedDocuments}
                      onChoose={applies && wholeStep ? onCurrentPlan('chooseSubjectTask') : undefined} />}
                    {authoredEditors.isLoading && <StudioRegion state={{ kind: 'loading' }} />}
                    {objectiveEditor}
                    {trialsEditor && <TrialsEditor key={step.id} initial={trialsEditor.rule}
                      domain={trialsEditor.domain} read={stepTrials} disabled={!applies} refusal={refusedAt('trials')}
                      count={ownFieldProps && <StudioStepField {...ownFieldProps} anchor={trialCount} {...studioLabel('sampleCount')} />}
                      onSave={(rule) => onCurrentPlan('editEvaluation')('trials', studioName('trials'),
                        { op: 'replace', path: '/base/inline/params/trial_set', value: rule })} />}
                    {authored?.kind === 'evaluate' && ownFields}
                    {authored?.kind === 'evaluate' && selectedOutputs === undefined && <StudioRegion state={{ kind: 'loading' }} />}
                    {authored?.kind === 'evaluate' && plannedOutputs(step).length > 0 && <OutputList outputs={plannedOutputs(step)}
                      readers={(output) => outputReaders(step, output)} commands={(output) => outputCommands(step, output)} />}
                  </FocusedFields>}
                attachments={(exceptions.length > 0 || listedInputs.length > 0 || followedInputs.length > 0) && <>
                  {exceptions.length > 0 && <SweepExceptions exceptions={exceptions} revealed={revealedException}
                    refusal={refusal?.kind === 'exception' && refusal.step === step.id
                      ? { id: refusal.exception, reason: refusal.reason } : undefined}
                    onRemove={applies && !saved.project.sweep ? onCurrentPlan('removeSweepException') : undefined} />}
                  {(listedInputs.length > 0 || followedInputs.length > 0) && <ul aria-label={studioName('inputs')}>{followedInputs.map(({ id, of }) =>
                    <li key={id}><InspectorRow>
                      <span className="text-shell-muted">{humanizeLabel(id)}</span>{' · '}{studioFormat('followedFrom', { role: humanizeLabel(of) })}
                    </InspectorRow></li>)}{listedInputs.map((input) => {
                    const source = input.sourceStepId && plan.steps.find((item) => item.id === input.sourceStepId);
                    const member = input.id.includes('.');
                    return <li key={input.id}>
                      <InspectorRow onClick={input.sourceStepId ? () => selection.select(selectStep(state, input.sourceStepId!)) : undefined}>
                        {/* A space holds the row's line until the input's name is read. */
                        step.kind === 'analyze' ? (member && source ? <StepName step={source} /> : analyze.inputName(input.id) || '\u00a0') : <>
                          <span className="text-shell-muted">{input.id}</span>
                          {source && <>{' · '}<StepName step={source} /></>}
                        </>}
                      </InspectorRow>
                      {inputDetail(input)}
                    </li>;
                  })}</ul>}
                </>} />,
              body: withProblem(<StudioRuns plan={shownPlan} {...runSelection}
                region={planUnavailable ?? (step.kind === 'train' || step.runs.length > 0
                  ? { kind: 'result', missing: [] } : { kind: 'empty' })}
                pending={planPending} pivotActive={Boolean(pivot) && pivotActive} runMenu={runMenu} axisMenu={axisMenu}
                choosing={choosing} sideRuns={sideRuns.section} onShown={plans.showDetails} />),
            };
          }
          const resultsFailure = planError('results');
          if (view === 'results' && analyze.results) return { ...analyze.results, padded: true, body: withProblem(analyze.results.body) };
          if (view === 'results') return {
            padded: true,
            body: <SavedResults shown={shown} current={plans.current} failure={resultsFailure} result={sideRuns.result ?? shownResult}
              project={saved.project_id}
              stopped={stoppedSubject && stoppedNewStep && <section aria-labelledby={stoppedCheckpointId}
                className="flex items-center gap-2">
                <h3 id={stoppedCheckpointId} className="font-semibold">{checkpointLabel(stoppedSubject.at)}</h3>
                <Button {...commandAttributes(stoppedNewStep)}
                  disabled={!stoppedNewStep.enabled} onClick={stoppedNewStep.run}><StudioName id="newStep" /></Button>
              </section>}
              onReplay={(update) => onCurrentPlan('replay')(update, slot)}
              outputs={step ? plannedOutputs(step) : []}
              stepLabel={stepLabel} onShowStep={(id) => selection.select(selectStep(state, id))} />,
          };
          return { body: null };
        }}
      />
      {runRemoval.dialog}
      {keptResults.dialog}
      {storeCollection.dialog}
      {choiceMenu.menu}
    </FigureClockContext.Provider></AskStoreContext.Provider></RunRemovalContext.Provider>
    </ProjectStateContext.Provider>
  );
}

/** The step's fields in the inspector, putting the keyboard on the requested one once it shows. */
function FocusedFields({ request, onFocused, children, className = 'grid content-start gap-3' }: {
  request: FieldFocusRequest | undefined; onFocused(): void; children: ReactNode; className?: string;
}) {
  const root = useRef<HTMLDivElement>(null);
  useFieldFocus(root, request, onFocused);
  const { key, target, kind } = request ?? {};
  const intent = useMemo(() => key && target && kind ? { key, target, kind } : undefined, [key, target, kind]);
  return <FieldIntent.Provider value={intent}>
    <div ref={root} className={className}>{children}</div>
  </FieldIntent.Provider>;
}

function ProblemDestination({ reveal, action, children }: { reveal: Reveal; action?: ReactNode; children: ReactNode }) {
  const reason = useRef<HTMLParagraphElement>(null);
  useEffect(() => {
    reason.current?.focus();
  }, [reveal]);
  return <div className="flex h-full min-h-0 flex-col">
    <div className="flex items-center justify-between gap-2 border-b border-shell-divider px-3 py-2 text-sm">
      <p ref={reason} tabIndex={-1}>
        <span className="font-medium">{reveal.name}</span>{' · '}{reveal.reason}
      </p>
      {action}
    </div>
    <ScrollFade className="flex-1">{children}</ScrollFade>
  </div>;
}

/**
 * The name of document `id` that `problem` is placed in, as the problem's variant labels it, or the key it is missing
 * by when the project lacks it.
 */
function problemDocumentName(
  names: VariantNames, documents: ShownDocuments, problem: StudioProblem, variant: string | null, id: string,
): TextPart {
  const scope = problem.at?.variant ?? variant;
  const label = scope === null ? documents[id]?.label : variantNames(names, scope).documents[id];
  if (label !== undefined) return label;
  if (!('missing_subject' in problem) || problem.missing_subject !== id) throw new Error(`The project holds no document ${id}.`);
  return { missing: id };
}

/** The document a problem's place is in, or else its step: what the Problems panel groups it under. */
function problemHolder(problem: StudioProblem): { kind: 'document' | 'step'; id: string } | null {
  const place = problem.at?.part;
  if (place && 'document' in place && place.document) return { kind: 'document', id: place.document };
  return problem.at?.step ? { kind: 'step', id: problem.at.step } : null;
}

/** Whether a problem is about its document as a whole, which the group heading naming that document already says. */
function namedByHolder(problem: StudioProblem, holder: string | null) {
  const place = problem.at?.part ?? null;
  return !!place && 'document' in place && place.document === holder && studioPlaceIsDocument(place) && !problem.at?.document_pointer;
}

/** The project's Problem while its plan has no results because reading them failed. */
const resultsUnread: StudioProblem = { code: 'results_unread' };

function ProblemList({ entries: listed, refusal, onChoose, canReveal, showVariant, stepName, documentName, retry, retryFor }: {
  entries: readonly ProblemEntry[];
  /** The problem whose repair was refused, and why. */
  refusal?: { problem: string; reason: string };
  onChoose(problem: StudioProblem): void;
  canReveal(problem: StudioProblem): boolean;
  showVariant: boolean;
  /** A step's label. */
  stepName(id: string): string;
  /** The name of document `id`, which `problem`'s place is in. */
  documentName(problem: StudioProblem, id: string): TextPart;
  /** Reads the results again, when reading them failed. */
  retry?: StudioCommand;
  /** The problems that say reading the results failed, which `retry` is offered beside. */
  retryFor: readonly StudioProblem[];
}) {
  const groups = new Map<string | null, { holder: ReturnType<typeof problemHolder>; entries: ProblemEntry[] }>();
  for (const entry of listed) {
    const holder = problemHolder(entry.problem);
    const key = holder && `${holder.kind}:${holder.id}`;
    if (!groups.has(key)) groups.set(key, { holder, entries: [] });
    groups.get(key)!.entries.push(entry);
  }
  return <div className="space-y-2">{[...groups].map(([key, { holder, entries }]) => {
    const first = entries.find(({ problem }) => canReveal(problem))?.problem;
    const named = holder && (holder.kind === 'step' ? stepName(holder.id) : documentName(entries[0].problem, holder.id));
    const name = named && <Shown text={[named]} />;
    return <section key={key ?? ''} data-holder={key ?? undefined}>
      {name && <h2 className="font-medium">{first
        ? <Button variant="ghost" size="content" className="rounded-control px-control-inline text-left font-medium"
          onClick={() => onChoose(first)}>{name}</Button>
        : name}</h2>}
      <ul>{entries.map(({ problem, runs }, index) => <li key={index} className="break-words">
        <ProblemRow problem={problem} refusal={refusal?.problem === problemKey(problem) ? refusal.reason : undefined}
          context={[problem.at?.step && !(holder?.kind === 'step' && holder.id === problem.at.step) ? stepName(problem.at.step) : null,
            showVariant ? problem.at?.variant : null,
            runs > 1 ? studioFormat('runCount', { count: runs }) : null].flatMap((part) => part ? [part] : [])}
          placeShown={(problem.at?.part != null || problem.at?.step != null) && !namedByHolder(problem, holder?.kind === 'document' ? holder.id : null)}
          onReveal={canReveal(problem) ? () => onChoose(problem) : undefined} />
        {retry && retryFor.includes(problem) &&
          <Button {...commandAttributes(retry)} onClick={retry.run}><StudioName id="retry" /></Button>}
      </li>)}</ul>
    </section>;
  })}</div>;
}

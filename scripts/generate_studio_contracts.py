"""Generate Studio frontend contracts from Python Pydantic models."""

# ruff: noqa: E402

from __future__ import annotations

import json
import sys
import types
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAliasType, Union, get_args, get_origin, get_type_hints
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, JsonValue, PlainSerializer
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from feedbax.contracts.loaded_model import LOADED_MODEL_SCHEMA_ID, ImportedModelProvenance, ModelFitReport
from feedbax.contracts.project import LoadedModelDocument
from feedbax.contracts.project_inputs import LoadedModelReference
from feedbax.contracts.project_storage import stored_project_value
from feedbax.studio.library import first_train_task
from feedbax.contracts.component import (
    ComponentDefinition,
    ComponentHeadline,
    ComponentIdentity,
    ComponentMigrationInfo,
    DynamicPortPolicy,
    PortType,
    PortTypeSpec,
)
from feedbax.contracts.domain import (
    DomainCompileReport,
    DomainDiagnostic,
    DomainMeta,
    DomainRegistryPayload,
    DomainTheme,
    EditorCapability,
)
from feedbax.contracts.acausal import (
    AcausalConnectionSpec,
    AcausalGraphSpec,
    JointDampingMode,
    MuscleWrap,
    MuJoCoAssetBinding,
    PlanarDynamicsSpec,
    PlanarWrapGeometry,
    RootFinderSpec,
    SolverConfigSpec,
    SpatialMusclePath,
    SpatialSite,
)
from feedbax.contracts.artifact_custody import ContentObjectRef, PortableContentObjectRef, StoreTransferProgress
from feedbax.contracts.execution_target import (
    CloseWhenIdle, ExecutionTargets, HostRuntime, KeepOpen, RunMemory, RunMemoryChange, LocalTarget, LocalTargetProfile, OffTarget, OpeningObservation, ReadyTarget, VenueObservation,
    SessionTarget, SessionTargetProfile, TargetOption, TargetRealization, UnreachableTarget,
    NoAccountTarget,
)
from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA, AnalysisDocument
from feedbax.contracts.figure_document import (
    STORED_FIGURE_DOCUMENT_SCHEMA_ID, FigureDocument, StoredFigureDocument,
)
from feedbax.contracts.dataset import TrialFigureTime
from feedbax.contracts.studio_figure import (
    FigureLayoutMeta, FigurePanelMeta, FigureProduct, FigureRun, FigureTraceMeta, PlotlyLayout, PlotlyTrace,
)
from feedbax.contracts.report_document import ReportDocument
from feedbax.contracts.table_document import TableContent, TableDocument, TablePort, TableProduct
from feedbax.contracts.dataset import DatasetDescriptor
from feedbax.contracts.studio_analyze import (
    StudioAnalyzeAuthoring, StudioAnalyzeRequest, StudioOperationDatasetPage,
)
from feedbax.contracts.rollout import RolloutSettings
from feedbax.contracts.studio_scene import (
    SceneAnchorGeometry,
    SceneLinkGeometry,
    SceneMuscleGeometry,
    ScenePlanarGeometry,
    ScenePointGeometry,
    SceneGeometryElement,
    SceneGeometryCannotBeBuilt,
    SceneGeometryMessage,
    SceneModelProblemCause,
    SceneStateNotRetained,
    SceneRecordedElement,
    SceneRestRequest,
    ScenePlannedRequest,
    SceneRecordedRequest,
    SceneRest,
    ScenePlanned,
    SceneUnposed,
    SceneRecorded,
    StudioSceneGeometryFrame,
    StudioSceneGeometryRequest,
    StudioSceneGeometryResponse,
)
from feedbax.contracts.representation import (
    RepresentationAnchorSpec,
    RepresentationElementSpec,
    RepresentationFrameProvider,
    RepresentationLiteralBinding,
    RepresentationMusclePathGeometrySpec,
    RepresentationMusclePathPointSpec,
    RepresentationMusclePathSpec,
    RepresentationParamPathBinding,
    RepresentationPlanarChainSpec,
    RepresentationReferencePoseSpec,
    RepresentationReachabilitySpec,
    RepresentationSpec,
    RepresentationStateAnchorSelectorBinding,
    RepresentationStyleSpec,
    RepresentationTrialSpecPathBinding,
    RepresentationValidationIssue,
)
from feedbax.contracts.graph import (
    AdditiveGraphChannelAdapterSpec,
    AdditiveGraphChannelTargetSpec,
    AnalysisInputConsumerSpec,
    AnalysisPageSpec,
    AssemblyViewUIState,
    BarnacleSpec,
    CanvasPositionSpec,
    CanvasSizeSpec,
    CanvasViewportSpec,
    ComponentSpec,
    DerivedDimensionRuleSpec,
    EdgeRouting,
    EdgeRoutingPoint,
    EdgeUIState,
    GraphMetadata,
    GraphSpec,
    GraphUIState,
    NodeUIState,
    ParamSchema,
    ParameterConstraintSpec,
    RetainedObservableSpec,
    RetainedObservableTargetSpec,
    RetentionPolicySpec,
    StudioBiomechanicsSpec,
    StudioArtifactRef,
    StudioCollectionRef,
    StudioInterventionTransformSpec,
    StudioInterventionValueBounds,
    StudioManifestRef,
    StudioSelectorRef,
    StudioTaskBinding,
    StudioTaskBindingSpec,
    StudioTaskDataSpec,
    StudioValueEnumerableSpec,
    StudioValueVariationSpec,
    StudioValidationIssue,
    StudioValidationState,
    StudioValueSpec,
    TapSpec,
    TapPositionSpec,
    TapTransform,
    TapUIState,
    UserPortSpec,
    ValidationError,
    ValidationResult,
    ValidationWarning,
    WireSpec,
)
from feedbax.contracts.array_values import (
    ConstantArrayValueSpec,
    SparseCooArrayValueSpec,
    SparseCooEntrySpec,
)
from feedbax.contracts.studio_api import (
    StudioErrorReport,
    StudioHelp,
    StudioHelpEdit,
    ComponentDetailResponse,
    DomainListResponse,
    ComponentListPayload,
    ComponentListResponse,
    PenzaiBuilderInfo,
    PenzaiBuilderListPayload,
    PenzaiBuilderListResponse,
    PenzaiInspectorPayload,
    PenzaiInspectorResponse,
    PenzaiNodeRequest,
    SuccessPayload,
    SuccessResponse,
    StudioTrajectorySampleAxis,
    StudioTrajectoryTrack,
    TrainingTrajectoryPayload,
)
from feedbax.contracts.base import ParentRef
from feedbax.contracts.train_guard import GuardValue, GuardViolation
from feedbax.contracts.result_keeping import (
    StudioKeptRemoved, StudioKeptResults, StudioRemoveKeptRequest,
    StudioMarkedNotKept, StudioMarkedNotKeptResult, StudioResultHoldRequest, StudioResultKeepEdit, StudioResultKeepHeldRequest,
    StudioResultKeepingRefusal, StudioResultKeepRequest, StudioResultKeepSaved, StudioResultNotKept, StudioResultRecomputed,
    StudioResultRecomputeRequest, StudioResultsKept,
)
from feedbax.contracts.side_run import (
    SideRunRecord, StudioSideRun, StudioSideRunLaunch, StudioSideRunLaunched, StudioSideRunPromoted,
    StudioSideRunRefusal, StudioSideRunRerun, StudioSideRuns,
)
from feedbax.contracts.receipt_validity import ReceiptValidity, VersionNotice
from feedbax.contracts.jobs import (
    GPU_COMPUTE_SLOTS,
    JobError,
    JobOutcome,
    JobProgress,
    JobReceipt,
    StudioActivityJob,
    StudioEventReset,
    StudioEventWatermark,
    StudioJobEvent,
    StudioJobEventHistory,
    StudioTrainMetricHistory,
    StudioTrainMetricInterval,
    StudioTrainMetricReading,
    StudioTrainMetricReduction,
    StudioTrainMetricSeries,
    TrainMetricValue,
    StudioJobResumeRequest,
    StudioJobSnapshot,
    StudioUnreadableJob,
    StudioJobStopItem,
    StudioJobStopRequest,
    StudioJobSubmission,
    StudioLocalSession,
    StudioRemoteSession,
    StudioVenueCursor,
    StudioVenueStream,
    StudioPlanRequestAddress,
    StudioPlanReviewEntry,
    StudioPlanReviewSource,
    StudioPlanMap,
    StudioProjectWindowMap,
    StudioSavedEvaluationRead,
    ReplayTrial,
    ReplayTrials,
    ReplayAggregate,
    ReplayMean,
    StudioSavedEvaluationReplayRequest,
    StudioEvaluationObjectiveSeries,
    StudioEvaluationObjectivePoint,
    StudioEvaluationObjectiveTerm,
    StudioEvaluationCheckpoint,
    StudioEvaluationCheckpointGap,
    StudioEvaluationCheckpointSeries,
    StudioTrialName,
    StudioStepTrials,
    StudioSavedEvaluationResult,
    StudioBoundBestSubject,
    StudioEvaluationResultDetail,
    StudioResultNotice,
    StudioRunDetail,
    StudioRunDetailsRead,
    StudioRunDetails,
    StudioSavedEvaluationRow,
    StudioSavedTrainAttempt,
    StudioSavedTrainChange,
    StudioSavedTrainKey,
    StudioSubmissionActor,
    StudioSavedTrainResult,
    StudioSavedTrainRow,
    StudioSavedTrainRunRequest,
    StudioSavedMachineQuoteRequest,
    StudioRunRefusal,
    StudioMachineApproval,
    StudioMachineApprovalReceipt,
    StudioSpendingBudget,
    StudioSpendingEveryRun,
    StudioSpendingGrant,
    RunPodAccountCandidate,
    RunPodAccountConnect,
    RunPodAccountConnected,
    RunPodAccountFacts,
    RunPodAccountNone,
    RunPodAccountOutcome,
    RunPodAccountProblem,
    RunPodMachine,
    RunPodMachineAdded,
    RunPodMachineOffer,
    RunPodMachineOffers,
    RunPodNoAccount,
    RunPodKeyMethod,
    RunPodEmailCodeMethod,
    RunPodEmailCode,
    RunPodEmailCodeSent,
    StudioMachineQuote,
    StudioMachineQuoteRow,
    StudioPlanStructure,
    StudioPlanStepAddress,
    StudioPlanStepCompiled,
    StudioRunFollowed,
    StudioRunFollowedMember,
    StudioPlanStepCheck,
    StudioPlanStepChecked,
    StudioPlanCheckFailed,
    StudioPlanStepFailure,
    StudioStoppedCheckpoint,
    StudioSeenRun,
    StudioLastSeen,
    StudioPlanTrainRow,
    StudioSavedTrainRuns,
    StudioTrainCheckpointSource,
    StudioSubmissionItem,
)
from feedbax.contracts.selection import (
    ManifestPredicate,
    SelectionPreview,
    SelectionSpec,
    TopKByMetricPerGroup,
)
from feedbax.contracts.value_schema import ValueSchema
from feedbax.contracts.model_address import (
    AttachmentElement,
    ComponentElement,
    ComponentPortAddress,
    ComponentPortEnd,
    FieldElement,
    GraphElement,
    InputBoundaryEnd,
    InputsElement,
    ModelAddress,
    OutputBoundaryEnd,
    OutputsElement,
    PhysicalBoundaryEnd,
    PhysicalConnectionElement,
    PortElement,
    WireElement,
)
from feedbax.contracts.model_document import (
    CompositeComponent,
    DelayAttachment,
    DelayInitialTask,
    DelayInitialValue,
    DelayInitialWire,
    HoldAttachment,
    GraphInterior,
    InputDefault,
    InterventionAttachment,
    LeafComponent,
    ModelDocument,
    ModelPhysicalConnection,
    ModelPortAttachments,
    ModelSignalSource,
    ModelPorts,
    ModelTime,
    ModelWire,
    ModelWorld,
    PhysicalInterior,
    PhysicalPort,
    ProbeAttachment,
    SignalInput,
    SignalOutput,
    SignalType,
)
from feedbax.contracts.model_attachment import AddModelAttachment, ChangeModelAttachment, RemoveModelAttachment
from feedbax.contracts.model_edit import (
    AddComponent,
    RegisteredComponent,
    AddPort,
    BringSignalIn,
    ConnectPhysical,
    ConnectSignal,
    ConnectTaskSignal,
    CopyComponents,
    CutComponents,
    DeleteElements,
    DuplicateComponents,
    AxisValueRuns,
    EvaluateModelRequest,
    ListedRuns,
    EvaluateModelState,
    StudioEvaluateValueSource,
    StepRuns,
    VariantRuns,
    GroupComponents,
    ModelClipboard,
    ModelConnectionReview,
    ModelConnectionReviewRequest,
    ModelConnectionVerdict,
    ModelWireReplacement,
    ModelGraphProblem,
    ModelUngroupEligibility,
    ModelLibraryConnection,
    ModelAddedElement,
    ModelPortProjection,
    ModelPhysicalPortProjection,
    ModelProjection,
    ModelProjectionRequest,
    ModelAttachmentDefaults,
    ModelAttachmentDefaultsRequest,
    ModelRemovedElement,
    ModelRewiredElement,
    ModelTaskInput,
    ModelTaskSignal,
    ResetDifference,
    TaskSignalSource,
    ModelEditApplied,
    ModelEditAsked,
    ModelEditCommand,
    ModelEditProblem,
    ModelEditRefused,
    ModelEditRequest,
    ModelEditResponse,
    ModelUndoRequest,
    ModelPosition,
    PlaceCards,
    CollapseGraph,
    InsertComponentOnWire,
    InsertComponentOnPhysicalConnection,
    MoveWireAttachment,
    MovePort,
    PasteComponents,
    PlaceCard,
    RemovePort,
    RenameElement,
    RouteWire,
    SetField,
    SetModelAttachment,
    UngroupComposite,
)
from feedbax.contracts.studio_refinements import (
    CROSS_FIELD_REFINEMENTS,
    REGISTERED_CONSTRAINT_VALIDATORS,
)
from feedbax.contracts.window_arrangement import (
    ProjectWindowModelPath, ProjectWindowRun, ProjectWindowView, SlotPin, TrialClock, TrialClockMean, TrialPick, TrialShowing,
    WindowArrangement,
)
from feedbax.contracts.trial_clock import (
    StudioSavedFigureMeanRequest,
    TrialBoundarySummary,
    TrialClockAlignment,
    TrialClockChoice,
    TrialClockSpan,
    TrialMean,
    TrialMeanCondition,
    TrialMeanEpoch,
    TrialMeanShelf,
    TrialMeanTermShare,
    TrialMeanOptions,
    TrialMeanSelection,
    TrialSeriesSummary,
)
from feedbax.contracts.trial_record import (
    TaskEpochShare,
    TaskSignalAggregate,
    TaskTimelineCue,
    TaskVariableRange,
    TrialAggregate,
    TrialAnchorPlace,
    TrialComputedPlace,
    TrialRelation,
    TrialSignalPlace,
    TrialVariablePlace,
    TrialReplayMean,
    StudioTrialReplayResponse,
    TrialRecord,
    TrialSetEntry,
    TrialStateTrack,
    TrialRecords,
    TrialTerm,
    TrialTermAggregate,
    TrialUnavailable,
)
from feedbax.web.api.execution import StudioRunTaskTrialSampleRequest, TaskTrialSampleRequest, TaskTrialSampleResponse
from feedbax.web.models.inspection import (
    CycleAnnotationModel,
    InlineTreescopeRequest,
    InspectionStatusResponse,
    TreescopeResponse,
)
from feedbax.web.models.statistics import (
    DiagnosticCheck,
    DiagnosticsResponse,
    GroupStatistics,
    HistogramBin,
    HistogramGroup,
    HistogramResponse,
    MetricSummary,
    ScatterPoint,
    ScatterResponse,
    StatisticsResponse,
    TimeseriesPercentiles,
    TimeseriesResponse,
)
from feedbax.web.models.trajectory import (
    DatasetInfo,
    FilterResult,
    TrajectoryData,
    TrajectoryMetadata,
)
from feedbax.contracts.expression_values import FieldTextResult, Problem
from feedbax.contracts.expression_site import ExpressionPartSite, SiteProjection
from feedbax.contracts.project_sweep import RangeValues, SampleValues
from feedbax.contracts.time_units import TimeValue
from feedbax.contracts.studio_field import (
    FieldKindEdit, FieldNameEdit, FieldResetEdit, FieldTextEdit, ModelDensity, ModelFieldRequest, ModelFieldResponse, ModelFieldView,
    StudioFieldView, StudioSweepList, StudioSweepRange, StudioSweepSampler, StudioSweepValue,
    TrainFieldRequest, TrainFieldResponse, TrainFieldView,
)
from feedbax.contracts.studio_authoring import (
    StudioAuthoringCatalog,
    StudioAuthoringSurface,
    StudioInputBindingEdit,
    StudioInputBindingRequest,
    StudioTrainAuthoring,
    StudioTrainAuthoringRequest,
    StudioTrainStartEdit,
    StudioTrainStartRequest,
)
from feedbax.contracts.studio_project import (
    AuthoredFileAddress,
    RemoveProjectValue,
    SetProjectValue,
    StudioAuthoredFileRevisionsUnavailable,
    StudioAuthoredFileRevision,
    StudioAuthoredFiles,
    StudioAuthoredFilesRead,
    StudioMemberCommand,
    StudioMemberCommandResult,
    StudioMemberName,
    StudioMemberNameRequest,
    StudioPresentationWrite,
    StudioProjectCreateFiles,
    StudioProjectDocument,
    StudioProjectExamples,
    StudioProjectList,
    StudioOpenedFolder,
    StudioProjectNew,
    StudioProjectPlanChanged,
    StudioProjectPatch,
    StudioProjectPatchBatch,
    StudioProjectFilePatch,
    StudioProjectRename,
    StudioProjectReplay,
    StudioProjectRevision,
    StudioProjectSnapshot,
)
from feedbax.contracts.studio_loaded_model import (
    StudioLoadedModelExportRequest, StudioLoadedModelImportQuery, StudioLoadedModelImportResult,
)
from feedbax.contracts.objective_document import (
    STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, ObjectiveDocument, StoredObjectiveDocument,
)
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID, SetDocument, SetEntry
from feedbax.contracts.stored_model import (
    STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredGraphInterior, StoredModelDocument, StoredModelPorts,
)
from feedbax.contracts.window import Window
from feedbax.contracts.training_document import TrainingDocument
from feedbax.contracts.request_specs import DocumentTrainingConfig, SynthesisRequestSpec, TrainContinuation, TrialDocuments
from feedbax.contracts.synthesis import SynthesisStepPayload
from feedbax.contracts.task_document import (
    BLANK_STORED_TASK, BLANK_TASK, STORED_TASK_DOCUMENT_SCHEMA_ID, PythonTaskSelection, SetInterventionKey,
    StoredTaskDocument, TaskDocument,
)
from feedbax.contracts.studio_trials import (
    StudioDocumentChoice, StudioDocumentChoiceRequest,
    StudioRelatePoint, StudioRelatePort, StudioTrialAuthoring, StudioTrialAuthoringRequest,
    StudioTrialExpressionMenuRequest, StudioTrialRelate, StudioTrialStructureDraw, StudioTrialStructureRequest,
    StudioValidationMembers, StudioValidationMembersRequest,
)
from feedbax.contracts.studio_checkpoint_rule import StudioCheckpointRuleEdit, StudioCheckpointRuleRequest
from feedbax.contracts.studio_subset import (
    StudioRunRuleCheck, StudioRunRuleRequest, StudioSubsetToRowsEdit, StudioSubsetToRowsRequest,
)
from feedbax.contracts.studio_sets import (
    StudioSetEdit, StudioSetEditRequest, StudioSetsOffered, StudioSetsOfferedRequest, StudioSetView, StudioSetViewRequest,
)
from feedbax.contracts.studio_removed_runs import StudioRemovedRuns, StudioRemovedRunsRequest
from scripts.studio_json_schema import emit_authored_contracts

OUTPUT = REPO_ROOT / "web" / "src" / "generated" / "studioContracts.ts"
NONE_TYPE = type(None)


JOB_MODELS = (
    KeepOpen, CloseWhenIdle, HostRuntime, RunMemory, RunMemoryChange, LocalTargetProfile, SessionTargetProfile, LocalTarget, TargetRealization, SessionTarget,
    ReadyTarget, OffTarget, UnreachableTarget, NoAccountTarget, TargetOption, ExecutionTargets, VenueObservation, OpeningObservation,
    GuardValue,
    GuardViolation,
    JobError,
    JobOutcome,
    JobProgress,
    JobReceipt,
    StudioSubmissionActor,
    StudioActivityJob,
    StudioEventReset,
    StudioEventWatermark,
    StudioJobEvent,
    StudioJobEventHistory,
    StudioTrainMetricReduction,
    StudioTrainMetricReading,
    StudioTrainMetricInterval,
    StudioTrainMetricSeries,
    StudioTrainMetricHistory,
    StudioJobResumeRequest,
    StudioJobSnapshot,
    StudioUnreadableJob,
    StudioJobStopItem,
    StudioJobStopRequest,
    StudioJobSubmission,
    StudioSavedEvaluationRead,
    ReplayTrial,
    ReplayTrials,
    ReplayAggregate,
    ReplayMean,
    StudioSavedEvaluationReplayRequest,
    StudioEvaluationObjectiveSeries,
    StudioEvaluationObjectivePoint,
    StudioEvaluationObjectiveTerm,
    StudioEvaluationCheckpoint,
    StudioEvaluationCheckpointGap,
    StudioEvaluationCheckpointSeries,
    StudioTrialName,
    StudioStepTrials,
    StudioSavedEvaluationResult,
    StudioBoundBestSubject,
    StudioEvaluationResultDetail,
    StudioResultNotice,
    StudioRunDetail,
    StudioRunDetailsRead,
    StudioRunDetails,
    StudioSavedEvaluationRow,
    StudioSavedTrainAttempt,
    StudioSavedTrainChange,
    StudioSavedTrainKey,
    StudioSavedTrainResult,
    StudioSavedTrainRow,
    StudioSavedTrainRunRequest,
    StudioSavedMachineQuoteRequest,
    StudioRunRefusal,
    SideRunRecord,
    StudioSideRun,
    StudioSideRunLaunch,
    StudioSideRunLaunched,
    StudioSideRunPromoted,
    StudioSideRunRefusal,
    StudioSideRunRerun,
    StudioSideRuns,
    StudioResultKeepRequest,
    StudioKeptResults,
    StudioResultKeepEdit,
    StudioRemoveKeptRequest,
    StudioKeptRemoved,
    StudioResultKeepHeldRequest,
    StudioResultsKept,
    StudioResultKeepSaved,
    StudioResultRecomputeRequest,
    StudioResultRecomputed,
    StudioResultHoldRequest,
    StudioResultKeepingRefusal,
    StudioResultNotKept,
    StudioMarkedNotKept,
    StudioMarkedNotKeptResult,
    StudioMachineApproval,
    StudioMachineApprovalReceipt,
    StudioSpendingBudget,
    StudioSpendingEveryRun,
    StudioSpendingGrant,
    RunPodAccountCandidate,
    RunPodAccountConnect,
    RunPodAccountConnected,
    RunPodAccountFacts,
    RunPodAccountNone,
    RunPodAccountOutcome,
    RunPodAccountProblem,
    RunPodMachine,
    RunPodMachineAdded,
    RunPodMachineOffer,
    RunPodMachineOffers,
    RunPodNoAccount,
    RunPodKeyMethod,
    RunPodEmailCodeMethod,
    RunPodEmailCode,
    RunPodEmailCodeSent,
    StudioMachineQuote,
    StudioMachineQuoteRow,
    StudioPlanStructure,
    StudioPlanStepAddress,
    StudioPlanStepCompiled,
    StudioRunFollowed,
    StudioRunFollowedMember,
    StudioPlanStepCheck,
    StudioPlanStepChecked,
    StudioPlanCheckFailed,
    StudioPlanStepFailure,
    StudioStoppedCheckpoint,
    StudioSeenRun,
    StudioLastSeen,
    StudioPlanTrainRow,
    StudioSavedTrainRuns,
    StudioPlanRequestAddress,
    StudioPlanReviewEntry,
    StudioPlanReviewSource,
    StudioTrainCheckpointSource,
    StudioLocalSession,
    StudioRemoteSession,
    StudioVenueCursor,
    StudioVenueStream,
    StoreTransferProgress,
    StudioSubmissionItem,
)

AUTHORED_CONTRACT_MODELS = (
    RolloutSettings,
    ReceiptValidity,
    VersionNotice,
    AnalysisDocument,
    FigureDocument,
    StoredFigureDocument,
    TaskDocument,
    StoredTaskDocument,
    StoredObjectiveDocument,
    StoredModelDocument,
    SetDocument,
    SetEntry,
    SetInterventionKey,
    PythonTaskSelection,
    ObjectiveDocument,
    Window,
    TrainingDocument,
    TrialDocuments,
    SynthesisRequestSpec,
    SynthesisStepPayload,
    ImportedModelProvenance,
    LoadedModelDocument,
    LoadedModelReference,
    ModelFitReport,
    StudioLoadedModelExportRequest,
    StudioLoadedModelImportQuery,
    StudioLoadedModelImportResult,
    StudioTrialAuthoring,
    StudioTrialAuthoringRequest,
    StudioDocumentChoiceRequest,
    StudioDocumentChoice,
    StudioTrialExpressionMenuRequest,
    StudioTrialStructureRequest,
    StudioTrialStructureDraw,
    StudioValidationMembersRequest,
    StudioValidationMembers,
    ExpressionPartSite,
    StudioTrialRelate,
    StudioRelatePoint,
    StudioRelatePort,
    StudioCheckpointRuleEdit,
    StudioCheckpointRuleRequest,
    StudioSubsetToRowsEdit,
    StudioSubsetToRowsRequest,
    StudioRunRuleRequest,
    StudioRunRuleCheck,
    StudioSetEditRequest,
    StudioSetEdit,
    StudioSetsOfferedRequest,
    StudioSetsOffered,
    StudioSetViewRequest,
    StudioSetView,
    StudioRemovedRuns,
    StudioRemovedRunsRequest,
    FieldTextResult,
    Problem,
    RangeValues,
    ReportDocument,
    TableContent,
    TableDocument,
    TablePort,
    TableProduct,
    SampleValues,
    SiteProjection,
    StudioAnalyzeAuthoring,
    DatasetDescriptor,
    StudioOperationDatasetPage,
    StudioAnalyzeRequest,
    StudioAuthoringCatalog,
    StudioAuthoringSurface,
    StudioInputBindingEdit,
    StudioInputBindingRequest,
    StudioTrainAuthoring,
    StudioTrainAuthoringRequest,
    StudioTrainStartEdit,
    StudioTrainStartRequest,
    AuthoredFileAddress,
    RemoveProjectValue,
    SetProjectValue,
    StudioAuthoredFileRevisionsUnavailable,
    StudioAuthoredFileRevision,
    StudioAuthoredFiles,
    StudioAuthoredFilesRead,
    StudioMemberCommand,
    StudioMemberCommandResult,
    StudioMemberName,
    StudioMemberNameRequest,
    StudioPresentationWrite,
    StudioProjectCreateFiles,
    StudioProjectDocument,
    StudioProjectExamples,
    StudioProjectList,
    StudioOpenedFolder,
    StudioProjectNew,
    StudioProjectPlanChanged,
    StudioPlanMap,
    StudioProjectWindowMap,
    StudioProjectPatch,
    StudioProjectPatchBatch,
    StudioProjectFilePatch,
    StudioProjectRename,
    StudioProjectReplay,
    StudioProjectRevision,
    StudioProjectSnapshot,
)


WINDOW_MODELS = (
    ProjectWindowModelPath, SlotPin, ProjectWindowRun, TrialShowing, TrialPick, TrialClockMean, TrialClock, WindowArrangement,
)

MODEL_TYPES: list[type[BaseModel]] = [
    *JOB_MODELS,
    *WINDOW_MODELS,
    ComponentPortEnd,
    ComponentPortAddress,
    InputBoundaryEnd,
    OutputBoundaryEnd,
    PhysicalBoundaryEnd,
    GraphElement,
    InputsElement,
    OutputsElement,
    ComponentElement,
    WireElement,
    PhysicalConnectionElement,
    PortElement,
    AttachmentElement,
    FieldElement,
    ModelAddress,
    SignalType,
    ModelTime,
    InputDefault,
    DelayAttachment,
    DelayInitialTask,
    DelayInitialValue,
    DelayInitialWire,
    HoldAttachment,
    InterventionAttachment,
    ProbeAttachment,
    SignalInput,
    SignalOutput,
    PhysicalPort,
    ModelPorts,
    ModelPortAttachments,
    ModelWire,
    ModelPhysicalConnection,
    LeafComponent,
    CompositeComponent,
    GraphInterior,
    PhysicalInterior,
    ModelWorld,
    ModelDocument,
    ModelPosition,
    AddComponent,
    RegisteredComponent,
    DeleteElements,
    ConnectSignal,
    ConnectTaskSignal,
    ConnectPhysical,
    AddPort,
    RemovePort,
    RenameElement,
    MovePort,
    SetField,
    BringSignalIn,
    ModelClipboard,
    CopyComponents,
    CutComponents,
    DuplicateComponents,
    AxisValueRuns,
    EvaluateModelRequest,
    ListedRuns,
    EvaluateModelState,
    StudioEvaluateValueSource,
    StepRuns,
    VariantRuns,
    AddModelAttachment,
    ChangeModelAttachment,
    RemoveModelAttachment,
    PasteComponents,
    PlaceCard,
    PlaceCards,
    CollapseGraph,
    InsertComponentOnWire,
    InsertComponentOnPhysicalConnection,
    MoveWireAttachment,
    RouteWire,
    SetModelAttachment,
    GroupComponents,
    UngroupComposite,
    ResetDifference,
    ModelEditCommand,
    ModelEditProblem,
    ModelEditRequest,
    ModelEditApplied,
    ModelEditAsked,
    ModelEditRefused,
    ModelEditResponse,
    ModelUndoRequest,
    ModelConnectionReviewRequest,
    TaskSignalSource,
    ModelConnectionVerdict,
    ModelWireReplacement,
    ModelGraphProblem,
    ModelUngroupEligibility,
    ModelLibraryConnection,
    ModelConnectionReview,
    ModelPortProjection,
    ModelPhysicalPortProjection,
    ModelAddedElement,
    ModelRemovedElement,
    ModelRewiredElement,
    ModelProjection,
    ModelProjectionRequest,
    ModelAttachmentDefaults,
    ModelAttachmentDefaultsRequest,
    ModelTaskInput,
    ModelTaskSignal,
    ModelFieldRequest,
    ModelDensity,
    ModelFieldResponse,
    FieldKindEdit,
    FieldNameEdit,
    FieldTextEdit,
    FieldResetEdit,
    StudioSweepValue,
    StudioSweepList,
    StudioSweepRange,
    StudioSweepSampler,
    TimeValue,
    StudioFieldView,
    ModelFieldView,
    TrainFieldView,
    TrainFieldRequest,
    TrainFieldResponse,
    SparseCooEntrySpec,
    SparseCooArrayValueSpec,
    ConstantArrayValueSpec,
    ParamSchema,
    ComponentSpec,
    AcausalConnectionSpec,
    RootFinderSpec,
    SolverConfigSpec,
    ContentObjectRef,
    PortableContentObjectRef,
    SpatialSite,
    SpatialMusclePath,
    MuJoCoAssetBinding,
    JointDampingMode,
    MuscleWrap,
    PlanarDynamicsSpec,
    PlanarWrapGeometry,
    AcausalGraphSpec,
    ParameterConstraintSpec,
    WireSpec,
    AdditiveGraphChannelTargetSpec,
    AdditiveGraphChannelAdapterSpec,
    DerivedDimensionRuleSpec,
    UserPortSpec,
    CanvasPositionSpec,
    CanvasSizeSpec,
    CanvasViewportSpec,
    TapPositionSpec,
    TapTransform,
    TapSpec,
    BarnacleSpec,
    RetentionPolicySpec,
    RetainedObservableTargetSpec,
    RetainedObservableSpec,
    AnalysisInputConsumerSpec,
    GraphMetadata,
    GraphSpec,
    EdgeRoutingPoint,
    EdgeRouting,
    EdgeUIState,
    NodeUIState,
    TapUIState,
    AssemblyViewUIState,
    GraphUIState,
    AnalysisPageSpec,
    StudioValidationIssue,
    StudioValidationState,
    StudioManifestRef,
    StudioArtifactRef,
    StudioCollectionRef,
    ValueSchema,
    StudioValueEnumerableSpec,
    StudioValueVariationSpec,
    StudioValueSpec,
    StudioSelectorRef,
    StudioInterventionValueBounds,
    StudioInterventionTransformSpec,
    StudioTaskDataSpec,
    StudioTaskBinding,
    StudioTaskBindingSpec,
    StudioBiomechanicsSpec,
    ValidationError,
    ValidationWarning,
    ValidationResult,
    PortType,
    PortTypeSpec,
    ComponentIdentity,
    ComponentMigrationInfo,
    DynamicPortPolicy,
    RepresentationParamPathBinding,
    RepresentationStateAnchorSelectorBinding,
    RepresentationTrialSpecPathBinding,
    RepresentationLiteralBinding,
    RepresentationReferencePoseSpec,
    RepresentationPlanarChainSpec,
    RepresentationMusclePathPointSpec,
    RepresentationMusclePathSpec,
    RepresentationMusclePathGeometrySpec,
    RepresentationFrameProvider,
    RepresentationAnchorSpec,
    RepresentationStyleSpec,
    RepresentationElementSpec,
    RepresentationReachabilitySpec,
    RepresentationSpec,
    RepresentationValidationIssue,
    EditorCapability,
    DomainTheme,
    DomainMeta,
    DomainDiagnostic,
    SceneAnchorGeometry,
    SceneLinkGeometry,
    SceneMuscleGeometry,
    ScenePlanarGeometry,
    ScenePointGeometry,
    SceneGeometryElement,
    SceneGeometryCannotBeBuilt,
    SceneGeometryMessage,
    SceneModelProblemCause,
    SceneStateNotRetained,
    SceneRecordedElement,
    SceneRestRequest,
    ScenePlannedRequest,
    SceneRecordedRequest,
    SceneRest,
    ScenePlanned,
    SceneUnposed,
    SceneRecorded,
    StudioSceneGeometryFrame,
    StudioSceneGeometryRequest,
    StudioSceneGeometryResponse,
    DomainRegistryPayload,
    StudioErrorReport,
    StudioHelp,
    StudioHelpEdit,
    DomainCompileReport,
    ComponentHeadline,
    ComponentDefinition,
    DocumentTrainingConfig,
    TrainContinuation,
    TaskTimelineCue,
    TrialBoundarySummary,
    TrialClockAlignment,
    TrialClockChoice,
    TrialClockSpan,
    TrialMean,
    TrialMeanCondition,
    TrialMeanEpoch,
    TrialMeanShelf,
    TrialMeanTermShare,
    TrialMeanOptions,
    TrialMeanSelection,
    TrialSeriesSummary,
    StudioSavedFigureMeanRequest,
    TrialFigureTime,
    FigureTraceMeta,
    FigurePanelMeta,
    FigureRun,
    FigureLayoutMeta,
    PlotlyTrace,
    PlotlyLayout,
    FigureProduct,
    TrialReplayMean,
    StudioTrialReplayResponse,
    TrialAnchorPlace,
    TrialComputedPlace,
    TrialRelation,
    TrialSignalPlace,
    TrialVariablePlace,
    TrialRecord,
    TrialSetEntry,
    TrialStateTrack,
    TrialRecords,
    TrialTerm,
    TrialTermAggregate,
    TrialUnavailable,
    TaskEpochShare,
    TaskSignalAggregate,
    TaskVariableRange,
    TrialAggregate,
    StudioRunTaskTrialSampleRequest,
    TaskTrialSampleRequest,
    TaskTrialSampleResponse,
    ParentRef,
    TopKByMetricPerGroup,
    ManifestPredicate,
    SelectionSpec,
    SelectionPreview,
    SuccessPayload,
    SuccessResponse,
    ComponentListPayload,
    ComponentListResponse,
    ComponentDetailResponse,
    DomainListResponse,
    PenzaiBuilderInfo,
    PenzaiBuilderListPayload,
    PenzaiBuilderListResponse,
    PenzaiNodeRequest,
    PenzaiInspectorPayload,
    PenzaiInspectorResponse,
    StudioTrajectorySampleAxis,
    StudioTrajectoryTrack,
    TrainingTrajectoryPayload,
    DatasetInfo,
    TrajectoryMetadata,
    FilterResult,
    TrajectoryData,
    MetricSummary,
    GroupStatistics,
    StatisticsResponse,
    TimeseriesPercentiles,
    TimeseriesResponse,
    HistogramBin,
    HistogramGroup,
    HistogramResponse,
    ScatterPoint,
    ScatterResponse,
    DiagnosticCheck,
    DiagnosticsResponse,
    CycleAnnotationModel,
    InlineTreescopeRequest,
    TreescopeResponse,
    InspectionStatusResponse,
]

REFINEMENT_HELPERS = """function hasDuplicate(values: readonly unknown[]): boolean {
  return new Set(values).size !== values.length;
}

function validDomainId(value: string): boolean {
  if (!value.startsWith('feedbax.domain.')) return false;
  const suffix = value.slice('feedbax.domain.'.length);
  return suffix.length > 0 && suffix.split('.').every((part) => part.length > 0);
}

function validGeneratedPortTemplate(value: string): boolean {
  return value.includes('{index}') && !/[{}]/.test(value.split('{index}').join(''));
}

function containsArrayValueEnvelope(value: unknown): boolean {
  if (Array.isArray(value)) return value.some(containsArrayValueEnvelope);
  if (value === null || typeof value !== 'object') return false;
  const record = value as Record<string, unknown>;
  if (
    record.schema_id === 'feedbax.spec.component_param.array_value' ||
    (typeof record.schema_version === 'string' &&
      record.schema_version.startsWith('feedbax.spec.component_param.array_value.'))
  ) return true;
  return Object.values(record).some(containsArrayValueEnvelope);
}

function containsNonFiniteNumber(value: unknown): boolean {
  if (typeof value === 'number') return !Number.isFinite(value);
  if (Array.isArray(value)) return value.some(containsNonFiniteNumber);
  if (value === null || typeof value !== 'object') return false;
  return Object.values(value as Record<string, unknown>).some(containsNonFiniteNumber);
}

function invalidTypedParamEnvelope(value: unknown): boolean {
  if (Array.isArray(value)) return value.some(invalidTypedParamEnvelope);
  if (value === null || typeof value !== 'object') return false;
  const record = value as Record<string, unknown>;
  const claimsArray =
    record.schema_id === 'feedbax.spec.component_param.array_value' ||
    (typeof record.schema_version === 'string' &&
      record.schema_version.startsWith('feedbax.spec.component_param.array_value.'));
  if (claimsArray) {
    return !SparseCooArrayValueSpecSchema.safeParse(record).success &&
      !ConstantArrayValueSpecSchema.safeParse(record).success;
  }
  const claimsValue =
    record.schema_id === 'feedbax.spec.studio.value' ||
    (typeof record.schema_version === 'string' &&
      (record.schema_version.startsWith('feedbax.spec.studio.value.') ||
        record.schema_version.startsWith('feedbax.studio.value.')));
  if (claimsValue) return !StudioValueSpecSchema.safeParse(record).success;
  return Object.values(record).some(invalidTypedParamEnvelope);
}

function arrayScalarInvalid(value: unknown, dtype: string, nonfinite: string): boolean {
  if (typeof value === 'string') return nonfinite !== 'allow' || !dtype.startsWith('float');
  if (typeof value === 'boolean') return dtype !== 'bool';
  if (dtype === 'bool') return true;
  if (typeof value !== 'number' || !Number.isFinite(value)) return true;
  const integerRanges: Record<string, readonly [number, number]> = {
    int8: [-128, 127], int16: [-32768, 32767], int32: [-2147483648, 2147483647],
    int64: [Number.MIN_SAFE_INTEGER, Number.MAX_SAFE_INTEGER], uint8: [0, 255],
    uint16: [0, 65535], uint32: [0, 4294967295],
    uint64: [0, Number.MAX_SAFE_INTEGER],
  };
  const integerRange = integerRanges[dtype];
  if (integerRange) {
    return !Number.isInteger(value) || value < integerRange[0] || value > integerRange[1];
  }
  const floatMax: Record<string, number> = {
    float16: 65504, float32: 3.4028234663852886e38, float64: Number.MAX_VALUE,
  };
  return dtype in floatMax && Math.abs(value) > floatMax[dtype];
}
"""

CONTRACT_MODEL_NAMES = [
    *(model.__name__ for model in JOB_MODELS),
    "WindowArrangement",
    "ModelAddress",
    "ModelDocument",
    "ModelEditRequest",
    "ModelEditResponse",
    "ModelConnectionReviewRequest",
    "ModelConnectionReview",
    "ModelProjectionRequest",
    "ModelProjection",
    "ModelAttachmentDefaultsRequest",
    "ModelAttachmentDefaults",
    "ModelFieldRequest",
    "ModelFieldResponse",
    "TrainFieldRequest",
    "TrainFieldResponse",
    "EvaluateModelRequest",
    "EvaluateModelState",
    "ModelUndoRequest",
    *(model.__name__ for model in AUTHORED_CONTRACT_MODELS),
    "ProjectValueEdit",
    "ComponentListResponse",
    "ComponentDetailResponse",
    "DomainListResponse",
    "DomainCompileReport",
    "StudioSceneGeometryRequest",
    "StudioSceneGeometryResponse",
    "StudioErrorReport",
    "StudioHelp",
    "StudioHelpEdit",
    "StudioTrialReplayResponse",
    "StudioSavedFigureMeanRequest",
    "FigureProduct",
    "PenzaiBuilderListResponse",
    "PenzaiInspectorResponse",
    "PenzaiNodeRequest",
    "SuccessResponse",
    "SelectionSpec",
    "SelectionPreview",
    "DatasetInfo",
    "TrajectoryMetadata",
    "FilterResult",
    "TrajectoryData",
    "StatisticsResponse",
    "TimeseriesResponse",
    "HistogramResponse",
    "ScatterResponse",
    "DiagnosticsResponse",
    "InlineTreescopeRequest",
    "TreescopeResponse",
    "InspectionStatusResponse",
    "StudioRunTaskTrialSampleRequest",
    "TaskTrialSampleRequest",
    "TaskTrialSampleResponse",
]

MIGRATION_OR_NORMALIZATION_VALIDATORS = {
    ("ComponentSpec", "validate_value_spec_params"),
    ("StudioValueSpec", "migrate_legacy_value_spec"),
    ("StudioTaskBinding", "reject_legacy_task_binding_field_names"),
    ("StudioTaskBindingSpec", "reject_legacy_task_binding_contract"),
    ("PortType", "migrate_legacy_signal_port"),
    ("ComponentDefinition", "migrate_legacy_definition"),
    ("SelectionSpec", "_normalize_mode_fields"),
    ("TaskTrialSampleRequest", "_normalize_model_without_period"),
}


def _is_union(annotation: Any) -> bool:
    return get_origin(annotation) in (Union, types.UnionType)


def _dedupe(items: list[str]) -> list[str]:
    result: list[str] = []
    for item in items:
        if item not in result:
            result.append(item)
    return result


def _literal_value(value: Any) -> str:
    if value is None:
        return "null"
    return json.dumps(value)


def _alias_value(annotation: Any) -> Any:
    """The annotation a `type` statement names, which Pydantic validates in its place."""
    while isinstance(annotation, TypeAliasType):
        annotation = annotation.__value__
    return annotation


def _unwrap_annotated(annotation: Any) -> Any:
    annotation = _alias_value(annotation)
    while get_origin(annotation) is Annotated:
        annotation = _alias_value(get_args(annotation)[0])
    return annotation


def _annotation_metadata(annotation: Any) -> tuple[Any, ...]:
    metadata: list[Any] = []
    annotation = _alias_value(annotation)
    while get_origin(annotation) is Annotated:
        args = get_args(annotation)
        annotation = _alias_value(args[0])
        for item in args[1:]:
            if isinstance(item, FieldInfo):
                metadata.extend(item.metadata)
            else:
                metadata.append(item)
    return tuple(metadata)


def _wire_annotation(annotation: Any) -> Any:
    """Use the serializer's declared wire type when it differs from the Python value."""
    for item in _annotation_metadata(annotation):
        if isinstance(item, PlainSerializer) and item.return_type is not PydanticUndefined:
            return item.return_type
    return annotation


def _unique_metadata(metadata: tuple[Any, ...]) -> tuple[Any, ...]:
    result: list[Any] = []
    seen: set[tuple[str, str]] = set()
    for item in metadata:
        key = (type(item).__name__, repr(item))
        if key not in seen:
            seen.add(key)
            result.append(item)
    return tuple(result)


def ts_type(annotation: Any) -> str:
    """Return a TypeScript type expression for a Python annotation."""

    if annotation is ModelSignalSource:
        return "ModelSignalSource"
    if annotation is TrainMetricValue:
        return "TrainMetricValue"
    annotation = _unwrap_annotated(_wire_annotation(annotation))
    if annotation is Any:
        return "unknown"
    if annotation is JsonValue:
        return "JsonValue"
    if annotation is NONE_TYPE:
        return "null"
    if annotation in (str, UUID, AwareDatetime):
        return "string"
    if annotation is int or annotation is float:
        return "number"
    if annotation is bool:
        return "boolean"
    if annotation is dict:
        return "Record<string, unknown>"
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation.__name__
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return " | ".join(_literal_value(member.value) for member in annotation)

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is list or (origin is tuple and len(args) == 2 and args[1] is Ellipsis):
        item = _unwrap_annotated(_wire_annotation(args[0])) if args else Any
        item_type = ts_type(args[0]) if args else ts_type(Any)
        if (
            _is_union(item)
            or (get_origin(item) is Literal and len(get_args(item)) > 1)
            or (isinstance(item, type) and issubclass(item, Enum) and len(item) > 1)
        ):
            return f"Array<{item_type}>"
        return f"{item_type}[]"
    if origin is dict:
        value = args[1] if len(args) == 2 else Any
        return f"Record<string, {ts_type(value)}>"
    if origin is tuple:
        if not args:
            return "unknown[]"
        return "[" + ", ".join(ts_type(arg) for arg in args) + "]"
    if origin is Literal:
        return " | ".join(_literal_value(arg) for arg in args)
    if _is_union(annotation):
        return " | ".join(_dedupe([ts_type(arg) for arg in args]))

    return "unknown"


def _apply_zod_constraints(
    schema: str,
    annotation: Any,
    metadata: tuple[Any, ...],
    *,
    context: str,
) -> str:
    base = _unwrap_annotated(annotation)
    for constraint in metadata:
        name = type(constraint).__name__
        if name in ("Strict", "IdentityUntaggedFamily"):
            continue  # Neither constrains the value: one is enforced by the type, the other names an encoding.
        if name == "AllowInfNan" and base is float and not constraint.allow_inf_nan:
            continue  # The float schema is already finite.
        if name == "Gt":
            schema += f".gt({_literal_value(constraint.gt)})"
        elif name == "Ge":
            schema += f".gte({_literal_value(constraint.ge)})"
        elif name == "Lt":
            schema += f".lt({_literal_value(constraint.lt)})"
        elif name == "Le":
            schema += f".lte({_literal_value(constraint.le)})"
        elif name == "MultipleOf":
            schema += f".multipleOf({_literal_value(constraint.multiple_of)})"
        elif name == "MinLen":
            schema += f".min({constraint.min_length})"
        elif name == "MaxLen":
            schema += f".max({constraint.max_length})"
        elif name in ("_PydanticGeneralMetadata", "StringConstraints"):
            values = {key: value for key, value in vars(constraint).items() if value is not None}
            if base is float and values.get("allow_inf_nan") is False:
                del values["allow_inf_nan"]  # The float schema is already finite.
            if base is str:
                for key, operation in (("min_length", "min"), ("max_length", "max")):
                    if key in values:
                        schema += f".{operation}({_literal_value(values.pop(key))})"
            unsupported = sorted(set(values) - {"pattern"})
            if unsupported:
                raise ValueError(
                    f"Unprojectable material Pydantic constraint at {context}: "
                    f"{name} fields {unsupported}"
                )
            pattern = values.get("pattern")
            if pattern is not None:
                if base is not str:
                    raise ValueError(
                        f"Pattern constraint at {context} is only supported for strings"
                    )
                schema += f".regex(new RegExp({_literal_value(pattern)}))"
        else:
            raise ValueError(
                f"Unprojectable material Pydantic constraint at {context}: {constraint!r}"
            )
    return schema


def zod_schema(
    annotation: Any,
    *,
    field: FieldInfo | None = None,
    context: str = "annotation",
) -> str:
    """Return a zod expression for a Python annotation."""

    annotation = _wire_annotation(annotation)
    annotation_metadata = _annotation_metadata(annotation)
    field_metadata = () if field is None else tuple(field.metadata)
    metadata = _unique_metadata(annotation_metadata + field_metadata)
    if annotation is ModelSignalSource:
        return "ModelSignalSourceSchema"
    if annotation is TrainMetricValue:
        return "trainMetricValueSchema"
    annotation = _unwrap_annotated(annotation)
    if annotation is Any:
        return "z.unknown()"
    if annotation is JsonValue:
        return "jsonValueSchema"
    if annotation is NONE_TYPE:
        return "z.null()"
    if annotation is UUID:
        return "z.string().uuid()"
    if annotation is AwareDatetime:
        return "z.string().datetime({ offset: true })"
    if annotation is str:
        return _apply_zod_constraints("z.string()", annotation, metadata, context=context)
    if annotation is int:
        schema = "z.number().int().safe()"
        return _apply_zod_constraints(schema, annotation, metadata, context=context)
    if annotation is float:
        schema = "z.number().finite()"
        return _apply_zod_constraints(schema, annotation, metadata, context=context)
    if annotation is bool:
        return "z.boolean()"
    if annotation is dict:
        return "z.record(z.string(), z.unknown())"
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return f"{annotation.__name__}Schema"
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        schemas = [f"z.literal({_literal_value(member.value)})" for member in annotation]
        return schemas[0] if len(schemas) == 1 else f"z.union([{', '.join(schemas)}])"

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is list:
        item = args[0] if args else Any
        schema = f"z.array({zod_schema(item, context=f'{context}[]')})"
        return _apply_zod_constraints(schema, annotation, metadata, context=context)
    if origin is dict:
        value = args[1] if len(args) == 2 else Any
        key = args[0] if args else str
        return (
            f"z.record({zod_schema(key, context=f'{context}.key')}, "
            f"{zod_schema(value, context=f'{context}.*')})"
        )
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            schema = f"z.array({zod_schema(args[0], context=f'{context}[]')})"
            return _apply_zod_constraints(schema, annotation, metadata, context=context)
        schema = (
            "z.tuple(["
            + ", ".join(
                zod_schema(arg, context=f"{context}[{index}]") for index, arg in enumerate(args)
            )
            + "])"
        )
        return _apply_zod_constraints(schema, annotation, metadata, context=context)
    if origin is Literal:
        schemas = [f"z.literal({_literal_value(arg)})" for arg in args]
        return schemas[0] if len(schemas) == 1 else f"z.union([{', '.join(schemas)}])"
    if _is_union(annotation):
        non_null = [arg for arg in args if arg is not NONE_TYPE]
        has_null = len(non_null) != len(args)
        if has_null and len(non_null) == 1:
            inner = zod_schema(non_null[0], context=context)
            inner = _apply_zod_constraints(
                inner,
                non_null[0],
                field_metadata,
                context=context,
            )
            return f"{inner}.nullable()"
        return f"z.union([{', '.join(zod_schema(arg, context=context) for arg in args)}])"

    return "z.unknown()"


def _wire_name(model: type[BaseModel], name: str) -> str:
    """The field's name as the model writes it: its alias when it serializes by alias."""
    field = model.model_fields[name]
    return field.alias if field.alias and model.model_config.get("serialize_by_alias") else name


def emit_interface(model: type[BaseModel]) -> str:
    if model.__pydantic_root_model__:
        return f"export type {model.__name__} = {ts_type(model.model_fields['root'].annotation)};"
    hints = model_type_hints(model)
    lines = [f"export interface {model.__name__} {{"]
    for name, field in model.model_fields.items():
        annotation = hints[name]
        optional = "?" if not field.is_required() else ""
        lines.append(f"  {_wire_name(model, name)}{optional}: {ts_type(annotation)};")
    if model.model_config.get("extra") == "allow":
        lines.append("  [property: string]: unknown;")
    lines.append("}")
    return "\n".join(lines)


def emit_schema(model: type[BaseModel]) -> str:
    _validate_model_validator_projection(model)
    if model.__pydantic_root_model__:
        field = model.model_fields["root"]
        schema = zod_schema(field.annotation, field=field, context=model.__name__)
        return f"export const {model.__name__}Schema: z.ZodType<{model.__name__}> = {schema};"
    hints = model_type_hints(model)
    lines = [
        f"export const {model.__name__}Schema: z.ZodType<{model.__name__}> = z.lazy(() =>",
        "  z",
        "    .object({",
    ]
    for name, field in model.model_fields.items():
        annotation = hints[name]
        schema = zod_schema(
            annotation,
            field=field,
            context=f"{model.__name__}.{name}",
        )
        if not field.is_required():
            schema = f"{schema}.optional()"
        lines.append(f"      {json.dumps(_wire_name(model, name))}: {schema},")
    extras = (
        ".catchall(jsonValueSchema)" if model.model_config.get("extra") == "allow" else ".strict()"
    )
    lines.extend(
        [
            "    })",
            f"    {extras}",
        ]
    )
    refinements = CROSS_FIELD_REFINEMENTS.get(model.__name__, ())
    if refinements:
        # The rules read a model as Python validates it, so an omitted field holds its default.
        defaults = _json_defaults(model)
        if defaults:
            lines.append("    .superRefine((input, ctx) => {")
            lines.append(f"      const value = {{ ...{json.dumps(defaults, separators=(', ', ': '))}, ...input }};")
        else:
            lines.append("    .superRefine((value, ctx) => {")
        for refinement in refinements:
            lines.extend(
                [
                    f"      if ({refinement.typescript_invalid}) {{",
                    "        ctx.addIssue({",
                    "          code: z.ZodIssueCode.custom,",
                    f"          message: {json.dumps(refinement.message)},",
                    "        });",
                    "      }",
                ]
            )
        lines.append("    })")
    lines.append(f") as unknown as z.ZodType<{model.__name__}>;")
    return "\n".join(lines)


def _json_defaults(model: type[BaseModel]) -> dict[str, Any]:
    """The JSON form of each optional field's default, as Python fills it in before validation runs."""
    defaults = {}
    for name, field in model.model_fields.items():
        if field.is_required():
            continue
        default = field.get_default(call_default_factory=True, validated_data={})
        if default is None:
            continue
        defaults[name] = default.model_dump(mode="json") if isinstance(default, BaseModel) else (
            [item.model_dump(mode="json") if isinstance(item, BaseModel) else item for item in default]
            if isinstance(default, (list, tuple)) else default.value if isinstance(default, Enum) else default
        )
    return json.loads(json.dumps(defaults, default=str))


def _validate_model_validator_projection(model: type[BaseModel]) -> None:
    decorators = model.__pydantic_decorators__
    constraint_validator_names = {
        name
        for name, decorator in decorators.model_validators.items()
        if decorator.info.mode == "after"
    }
    constraint_validator_names.update(decorators.field_validators)
    constraint_validator_names.update(
        name
        for name, decorator in decorators.model_validators.items()
        if decorator.info.mode == "before"
        and (model.__name__, name) not in MIGRATION_OR_NORMALIZATION_VALIDATORS
    )
    registered_names = REGISTERED_CONSTRAINT_VALIDATORS.get(model.__name__, frozenset())
    unregistered_names = constraint_validator_names - registered_names
    stale_names = registered_names - constraint_validator_names
    if unregistered_names:
        names = ", ".join(f"{model.__name__}.{name}" for name in sorted(unregistered_names))
        raise ValueError(
            "Unprojectable material Pydantic model constraint(s): "
            f"{names}. Add equivalent Python and TypeScript predicates to "
            "feedbax.contracts.studio_refinements.CROSS_FIELD_REFINEMENTS and register "
            "the exact Python validator name."
        )
    if stale_names:
        names = ", ".join(f"{model.__name__}.{name}" for name in sorted(stale_names))
        raise ValueError(
            f"Stale Studio constraint-validator registration(s): {names}. "
            "Update the shared refinement registry before generation."
        )
    if constraint_validator_names and model.__name__ not in CROSS_FIELD_REFINEMENTS:
        raise ValueError(
            f"Registered Python validators for {model.__name__} have no TypeScript refinements"
        )


def model_type_hints(model: type[BaseModel]) -> dict[str, Any]:
    """Resolve model type hints, each in its declaring class's module, including acausal forward references."""
    forward = {"ComponentSpec": ComponentSpec, "GraphMetadata": GraphMetadata, "AcausalGraphSpec": AcausalGraphSpec}
    return get_type_hints(model, localns=forward, include_extras=True)


def model_dependencies(model: type[BaseModel]) -> tuple[type[BaseModel], ...]:
    """Return Pydantic models referenced by a generated model's fields."""
    dependencies: list[type[BaseModel]] = []
    visited: dict[int, Any] = {}

    def collect(annotation: Any) -> None:
        annotation = _alias_value(_wire_annotation(annotation))
        # A recursive alias such as TrainMetricValue names itself; each annotation is read once.
        if id(annotation) in visited:
            return
        visited[id(annotation)] = annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            if annotation is not model and annotation not in dependencies:
                dependencies.append(annotation)
            return
        for argument in get_args(annotation):
            collect(argument)

    for annotation in model_type_hints(model).values():
        collect(annotation)
    return tuple(dependencies)


def generate() -> str:
    interfaces = "\n\n".join(emit_interface(model) for model in MODEL_TYPES)
    schemas = "\n\n".join(emit_schema(model) for model in MODEL_TYPES)
    authored_types, authored_schemas = emit_authored_contracts(AUTHORED_CONTRACT_MODELS, MODEL_TYPES)
    blank_stored_model = StoredModelDocument(
        step_seconds=TimeValue(value=0.01, unit="s"), ports=StoredModelPorts(), interior=StoredGraphInterior(),
    )
    blank_stored_objective = StoredObjectiveDocument(id="objective")
    acausal_report_defaults = {
        model.__name__: {
            name: field.get_default(call_default_factory=True)
            for name, field in model.model_fields.items()
            if not field.is_required()
        }
        for model in (
            AcausalGraphSpec,
            ComponentSpec,
            PortableContentObjectRef,
            GraphMetadata,
            MuJoCoAssetBinding,
            PlanarDynamicsSpec,
            PlanarWrapGeometry,
            RootFinderSpec,
            SolverConfigSpec,
            SpatialMusclePath,
        )
    }
    contract_entries = "\n".join(f"  {name}: {name}Schema," for name in CONTRACT_MODEL_NAMES)
    type_entries = "\n".join(f"  {name}: {name};" for name in CONTRACT_MODEL_NAMES)
    return (
        "/* eslint-disable */\n"
        "// Generated by scripts/generate_studio_contracts.py. Do not edit by hand.\n\n"
        "import { z } from 'zod';\n\n"
        "export type JsonPrimitive = string | number | boolean | null;\n"
        "export type JsonValue = JsonPrimitive | JsonValue[] | { [key: string]: JsonValue };\n"
        "class JsonValueSchema extends z.ZodType<JsonValue> {\n"
        "  _parse(input: z.ParseInput): z.ParseReturnType<JsonValue> {\n"
        "    switch (this._getType(input)) {\n"
        "      case z.ZodParsedType.string: return jsonString._parse(input);\n"
        "      case z.ZodParsedType.number: return jsonNumber._parse(input);\n"
        "      case z.ZodParsedType.boolean: return jsonBoolean._parse(input);\n"
        "      case z.ZodParsedType.null: return jsonNull._parse(input);\n"
        "      case z.ZodParsedType.array: return jsonArray._parse(input);\n"
        "      case z.ZodParsedType.object: return jsonObject._parse(input);\n"
        "      default: return invalidJsonValue._parse(input);\n"
        "    }\n"
        "  }\n"
        "}\n"
        "const jsonValueSchema: z.ZodType<JsonValue> = new JsonValueSchema({});\n"
        "const jsonString = z.string();\n"
        "const jsonNumber = z.number().finite();\n"
        "const jsonBoolean = z.boolean();\n"
        "const jsonNull = z.null();\n"
        "const jsonArray = z.array(jsonValueSchema);\n"
        "const jsonObject = z.record(jsonString, jsonValueSchema);\n"
        "const invalidJsonValue = z.never({ invalid_type_error: 'Expected a JSON value' });\n"
        "export type ParamValue = JsonPrimitive | unknown[] | Record<string, unknown>;\n"
        "export type TrainMetricValue = number | null | TrainMetricValue[];\n"
        "function isTrainMetricValue(value: unknown): value is TrainMetricValue {\n"
        "  return value === null || (typeof value === 'number' ? Number.isFinite(value)\n"
        "    : Array.isArray(value) && value.every(isTrainMetricValue));\n"
        "}\n"
        "class TrainMetricValueSchema extends z.ZodType<TrainMetricValue> {\n"
        "  _parse(input: z.ParseInput): z.ParseReturnType<TrainMetricValue> {\n"
        "    return isTrainMetricValue(input.data) ? z.OK(input.data) : trainMetricValueRefusal._parse(input);\n"
        "  }\n"
        "}\n"
        "const trainMetricValueSchema: z.ZodType<TrainMetricValue> = new TrainMetricValueSchema({});\n"
        "const trainMetricValueRefusal: z.ZodType<TrainMetricValue> = z.union([jsonNumber, jsonNull, z.array(trainMetricValueSchema)]);\n\n"
        f"{interfaces}\n\n"
        f"{authored_types}\n\n"
        f"export const acausalReportDefaults = {json.dumps(acausal_report_defaults, indent=2)};\n\n"
        f"export const blankTask = {json.dumps(BLANK_TASK.model_dump(mode='json'), indent=2)};\n"
        f"export const blankStoredModel = {json.dumps(stored_project_value(blank_stored_model), indent=2)} as const satisfies StoredModelDocument;\n"
        f"export const blankStoredTask = {json.dumps(stored_project_value(BLANK_STORED_TASK), indent=2)} as const satisfies StoredTaskDocument;\n"
        f"export const blankStoredObjective = {json.dumps(stored_project_value(blank_stored_objective), indent=2)} as const satisfies StoredObjectiveDocument;\n\n"
        f"export const modelDocumentSchemaId = {json.dumps(STORED_MODEL_DOCUMENT_SCHEMA_ID)};\n"
        f"export const taskDocumentSchemaId = {json.dumps(STORED_TASK_DOCUMENT_SCHEMA_ID)};\n"
        f"export const objectiveDocumentSchemaId = {json.dumps(STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID)};\n"
        f"export const setDocumentSchemaId = {json.dumps(SET_DOCUMENT_SCHEMA_ID)};\n"
        f"export const analysisDocumentSchemaId = {json.dumps(ANALYSIS_SCHEMA)};\n"
        f"export const figureDocumentSchemaId = {json.dumps(STORED_FIGURE_DOCUMENT_SCHEMA_ID)};\n"
        f"export const loadedModelDocumentSchemaId = {json.dumps(LOADED_MODEL_SCHEMA_ID)};\n\n"
        f"export const gpuComputeSlots = {GPU_COMPUTE_SLOTS};\n\n"
        f"export const projectWindowViews = {json.dumps(get_args(ProjectWindowView.__value__))} as const;\n\n"
        f"export const firstTrainTask: Document = {json.dumps(first_train_task().model_dump(mode='json', by_alias=True), indent=2)};\n\n"
        f"{REFINEMENT_HELPERS}\n"
        f"{schemas}\n\n"
        f"{authored_schemas}\n\n"
        "export const contractSchemas = {\n"
        f"{contract_entries}\n"
        "} as const;\n\n"
        "export type ContractName = keyof typeof contractSchemas;\n"
        "export interface ContractTypeMap {\n"
        f"{type_entries}\n"
        "}\n\n"
        "function formatPath(path: Array<string | number>): string {\n"
        "  return path.length === 0 ? '<root>' : path.join('.');\n"
        "}\n\n"
        "/** Every issue of `error`, and of each alternative of a union none of which matched. */\n"
        "function zodIssues(error: z.ZodError): z.ZodIssue[] {\n"
        "  return error.issues.flatMap((issue) =>\n"
        "    issue.code === 'invalid_union' ? [issue, ...issue.unionErrors.flatMap(zodIssues)] : [issue]);\n"
        "}\n\n"
        "/** A value that does not satisfy its contract, with every issue the check found. */\n"
        "export class ContractViolation extends Error {\n"
        "  readonly contract: ContractName;\n"
        "  readonly issues: readonly string[];\n\n"
        "  constructor(contract: ContractName, error: z.ZodError) {\n"
        "    const issues = [...new Set(zodIssues(error).map((issue) => `${formatPath(issue.path)} ${issue.message}`))];\n"
        "    super(`${contract}: ${issues.slice(0, 5).join('; ')}`);\n"
        "    this.name = 'ContractViolation';\n"
        "    this.contract = contract;\n"
        "    this.issues = issues;\n"
        "  }\n"
        "}\n\n"
        "export function parseContract<K extends ContractName>(\n"
        "  name: K,\n"
        "  value: unknown,\n"
        "): ContractTypeMap[K] {\n"
        "  const result = contractSchemas[name].safeParse(value);\n"
        "  if (!result.success) {\n"
        "    throw new ContractViolation(name, result.error);\n"
        "  }\n"
        "  return result.data as ContractTypeMap[K];\n"
        "}\n"
    )


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(generate(), encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

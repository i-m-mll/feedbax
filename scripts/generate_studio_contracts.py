"""Generate Studio frontend contracts from Python Pydantic models."""

# ruff: noqa: E402

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from datetime import timedelta
from enum import Enum
from pathlib import Path
import types
from typing import Any, Literal, NamedTuple, TypeAliasType, Union, get_args, get_origin

from fastapi import FastAPI
from fastapi.routing import APIRoute
from pydantic import BaseModel, TypeAdapter
from pydantic.json_schema import models_json_schema

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from feedbax.application.composition import load_application
from feedbax.application.stored_regions import StoredRegionRegistries
from feedbax.contracts.acausal import (
    AcausalGraphSpec, MuJoCoAssetBinding, PlanarDynamicsSpec, PlanarWrapGeometry, RootFinderSpec, SolverConfigSpec,
    SpatialMusclePath,
)
from feedbax.contracts.analysis_document import AnalysisDocument
from feedbax.contracts.array_values import ConstantArrayValueSpec, SparseCooArrayValueSpec
from feedbax.contracts.artifact_custody import PortableContentObjectRef
from feedbax.contracts.base import SharedModel
from feedbax.contracts.document_kinds import document_kinds
from feedbax.contracts.step_kinds import STEP_KINDS
from feedbax.contracts.graph import ComponentSpec, GraphMetadata, StudioValueSpec
from feedbax.contracts.jobs import (
    GPU_COMPUTE_SLOTS, StudioEventWatermark, StudioMachinesChanged, StudioPlanCheckFailed, StudioPlanStepChecked,
    StudioTrainMetricInterval,
)
from feedbax.contracts.expression_registry import FunctionInfo
from feedbax.contracts.expression_values import FieldTextResult
from feedbax.contracts.objective_document import StoredObjectiveDocument
from feedbax.contracts.project import LoadedModelDocument
from feedbax.contracts.project_storage import stored_project_value
from feedbax.contracts.refusal import Refusal, RefusalKind, SlotKind, declared_refusals
from feedbax.contracts.report_document import ReportDocument
from feedbax.contracts.service import (
    SHOWN_FAULT, SHOWN_TEMPLATE, ProjectTicketReady, ServicePaths, TicketOpening, TicketReady, TicketRefused,
)
from feedbax.contracts.set_document import SetDocument
from feedbax.contracts.stored_model import StoredGraphInterior, StoredModelDocument, StoredModelPorts
from feedbax.contracts.studio_field import StudioFieldView
from feedbax.contracts.studio_figure import FigureProduct
from feedbax.contracts.studio_analyze import StudioRemovedName
from feedbax.contracts.studio_project import (
    StudioProjectDocumentsChanged, StudioProjectReadAgain, StudioProjectRevision,
)
from feedbax.contracts.studio_refinements import CROSS_FIELD_REFINEMENTS
from feedbax.contracts.studio_trials import (
    StudioTrialStructureDraw, StudioTrialStructureRequest, StudioValidationMembers, StudioValidationMembersRequest,
)
from feedbax.contracts.table_document import TableContent, TableProduct
from feedbax.contracts.task_document import BLANK_STORED_TASK, BLANK_TASK, SetInterventionKey
from feedbax.contracts.time_units import TimeValue
from feedbax.contracts.trial_record import TrialRecord
from feedbax.contracts.window_arrangement import ProjectWindowView
from feedbax.contracts.window_picture import PICTURE_MAX_BYTES, PICTURE_MAX_PIXELS
from feedbax.desktop.last_seen import register_last_seen
from feedbax.desktop.preferences import PLAN_AFTER_UPDATE, register_preferences
from feedbax.desktop.release import SERVICE_PROTOCOL
from feedbax.desktop.remote_control import operations as REMOTE_RUNS
from feedbax.desktop.service_operations import SERVICE
from feedbax.desktop.shell_operations import SHELL_OPERATIONS
from feedbax.studio.library import first_train_task
from feedbax.validity.admission import LONG_RUN_THRESHOLD
from feedbax.web.api import BACKEND
from feedbax.web.app import create_app
from feedbax.web.reads import StudioRoute
from scripts.studio_json_schema import emit_contracts
from scripts.studio_rust import emit_rust

OUTPUT = REPO_ROOT / "web" / "src" / "generated" / "studioContracts.ts"
RUST_OUTPUT = REPO_ROOT / "desktop" / "src-tauri" / "src" / "contracts.rs"
PROTOCOL_OUTPUT = REPO_ROOT / "desktop" / "service_protocol.json"
NONE_TYPE = type(None)

# Types the generated module's preamble writes by hand.
HAND_WRITTEN = frozenset({"JsonValue"})

# What the page reads that no route of the served app declares: records sent on the event stream or as a refusal's
# body, every declared refusal, authored documents the page reads from files, the rules process's records, and the
# specs the refinement helpers below name.
ROOT_MODELS: tuple[type[BaseModel], ...] = (
    StudioEventWatermark, StudioMachinesChanged, StudioPlanCheckFailed, StudioPlanStepChecked,
    StudioProjectDocumentsChanged, StudioProjectReadAgain, StudioProjectRevision, StudioTrainMetricInterval, StudioFieldView, TrialRecord,
    AnalysisDocument, SetDocument, SetInterventionKey, ReportDocument, LoadedModelDocument, FigureProduct,
    TableContent, TableProduct, FieldTextResult, FunctionInfo, StudioRemovedName,
    StudioTrialStructureRequest, StudioTrialStructureDraw, StudioValidationMembersRequest, StudioValidationMembers,
    SparseCooArrayValueSpec, ConstantArrayValueSpec, StudioValueSpec, Refusal, *declared_refusals().values(),
    *(model for operation in SHELL_OPERATIONS.values() for model in (operation.request, operation.refusal)),
)


# What the desktop shell reads that no operation of the Service answers: the paths the launcher prints, and the lines
# of a ticket stream.
SHELL_ROOTS: tuple[type[BaseModel], ...] = (ServicePaths, TicketOpening, TicketReady, ProjectTicketReady, TicketRefused)


REFINEMENT_HELPERS = """function hasDuplicate(values: readonly unknown[]): boolean {
  return new Set(values).size !== values.length;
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

def _document_schema_ids() -> str:
    """One constant per document kind, named after the kind."""
    def camel(name: str) -> str:
        head, *rest = name.split("_")
        return head + "".join(part.title() for part in rest)

    return "".join(
        f"export const {camel(kind.name)}DocumentSchemaId = {json.dumps(kind.schema_id)};\n"
        for kind in document_kinds().values()
    )


def _step_kinds() -> str:
    """The step-kind record, one entry per kind, with what a kind's runs make read from the outputs table."""
    kinds = {
        kind: {
            "inputs": {name: role.model_dump(mode="json") for name, role in record.inputs.items()},
            "trial_documents": record.trial_documents,
            "sets_in_trials": record.sets_in_trials,
            "produces_model": record.produces_model,
            "checkpoints": record.checkpoints,
            "side_runs": record.side_runs,
            "sets_across_runs": record.sets_across_runs,
            "views": list(record.views),
        }
        for kind, record in STEP_KINDS.items()
    }
    return (
        "export interface StepKindRecord {\n"
        "  readonly inputs: { readonly [role: string]: InputRole };\n"
        "  readonly trial_documents: boolean;\n"
        "  readonly sets_in_trials: boolean;\n"
        "  readonly produces_model: boolean;\n"
        "  readonly checkpoints: boolean;\n"
        "  readonly side_runs: boolean;\n"
        "  readonly sets_across_runs: boolean;\n"
        "  readonly views: readonly ProjectWindowView[];\n"
        "}\n\n"
        f"export const stepKinds: Readonly<Record<StepKind, StepKindRecord>> = {json.dumps(kinds, indent=2)};\n"
    )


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


def _refusal_texts() -> str:
    """Each declared code's kind, text and parameter kinds, as the page formats them."""
    refusals = declared_refusals()
    texts = {
        code: {"kind": record.kind, "template": record.template, "slots": dict(record.slots)}
        for code, record in refusals.items()
    }
    def literals(alias: TypeAliasType) -> str:
        return " | ".join(json.dumps(value) for value in get_args(alias.__value__))

    return (
        f"export type RefusalKind = {literals(RefusalKind)};\n"
        f"export type RefusalSlot = {literals(SlotKind)};\n"
        "export interface RefusalText {\n"
        "  readonly kind: RefusalKind;\n"
        "  readonly template: string;\n"
        "  readonly slots: { readonly [parameter: string]: RefusalSlot };\n"
        "}\n\n"
        f"export const refusalTexts = {json.dumps(texts, indent=2, ensure_ascii=False)} as const satisfies "
        "Record<Refusal['code'], RefusalText>;\n\n"
        "/** The contract that checks each code's record. */\n"
        f"export const refusalContracts = {json.dumps({code: record.__name__ for code, record in refusals.items()}, indent=2)} "
        "as const satisfies Record<Refusal['code'], ContractName>;\n"
    )


def _operations() -> str:
    """The backend's table as the page's client reads it: each operation's contracts, scope and answers."""
    entries = {
        id: {
            "project": operation.in_project,
            "writes": operation.writes,
            "request": operation.request.__name__,
            "response": operation.response.__name__,
            "answers": [answer.model_fields["code"].default for answer in operation.answers],
        }
        for id, operation in BACKEND.items()
    }
    return (
        "export interface OperationEntry {\n"
        "  /** Asked of one project, named in the path. */\n"
        "  readonly project: boolean;\n"
        "  readonly writes: boolean;\n"
        "  readonly request: ContractName;\n"
        "  readonly response: ContractName;\n"
        "  /** The refusal codes the caller branches on, which it is returned as values. */\n"
        "  readonly answers: readonly Refusal['code'][];\n"
        "}\n\n"
        "/** Every operation of a project's backend, by id. */\n"
        f"export const operations = {json.dumps(entries, indent=2)} as const satisfies "
        "{ readonly [id: string]: OperationEntry };\n\n"
        "export type OperationId = keyof typeof operations;\n"
    )


def served_app() -> FastAPI:
    """The routes the desktop backend serves, without starting it."""
    app = create_app(projects_dir=Path())
    register_preferences(app, Path())
    register_last_seen(app, Path())
    return app


def _read_paths(app: FastAPI) -> list[str]:
    """The paths of the POST routes of ``app`` that only read, each parameter in braces."""
    return [route.path for route in app.routes if isinstance(route, StudioRoute) and route.is_read and "POST" in route.methods]


def _models_in(annotation: Any, aliases: frozenset[TypeAliasType] = frozenset()) -> Iterable[type[BaseModel]]:
    """The models an annotation names, through aliases (a recursive one read once), generics, unions and metadata."""
    if isinstance(annotation, TypeAliasType):
        if annotation not in aliases:
            yield from _models_in(annotation.__value__, aliases | {annotation})
    elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
    else:
        for argument in get_args(annotation):
            yield from _models_in(argument, aliases)


def contract_roots(app: FastAPI) -> tuple[type[BaseModel], ...]:
    """Each model an operation or another route of ``app`` reads or answers with, then the root set."""
    roots: dict[type[BaseModel], None] = {}
    for operation in BACKEND.values():
        roots.update(dict.fromkeys((operation.request, operation.response)))
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        params = (*route.dependant.body_params, *route.dependant.query_params)
        for annotation in (*(param.field_info.annotation for param in params), route.response_model):
            roots.update(dict.fromkeys(_models_in(annotation)))
    roots.update(dict.fromkeys(ROOT_MODELS))
    return tuple(roots)


def model_closure(roots: Iterable[type[BaseModel]]) -> tuple[type[BaseModel], ...]:
    """Every model the roots' validation reaches, read from the core schemas Pydantic built for them."""
    found: dict[type[BaseModel], None] = {}
    pending: list[Any] = [model.__pydantic_core_schema__ for model in roots]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            if node.get("type") == "model":
                found[node["cls"]] = None
            pending.extend(node.values())
        elif isinstance(node, list | tuple):
            pending.extend(node)
    return tuple(found)


def _union_members(annotation: Any, aliases: frozenset[TypeAliasType] = frozenset()) -> Iterable[tuple[type[BaseModel], ...]]:
    """The models of each union an annotation holds that has more than one, through aliases, generics and metadata."""
    if isinstance(annotation, TypeAliasType):
        if annotation not in aliases:
            yield from _union_members(annotation.__value__, aliases | {annotation})
        return
    arguments = get_args(annotation)
    if get_origin(annotation) in (Union, types.UnionType):
        members = tuple(model for argument in arguments for model in _models_in(argument, aliases))
        if len(members) > 1:
            yield members
    for argument in arguments:
        yield from _union_members(argument, aliases)


def _tags(members: tuple[type[BaseModel], ...]) -> set[str]:
    """The fields that tell a union's members apart: one value of `Literal` in each, a different one in every member."""
    def literal(model: type[BaseModel], name: str) -> object | None:
        annotation = model.model_fields[name].annotation
        return get_args(annotation)[0] if get_origin(annotation) is Literal and len(get_args(annotation)) == 1 else None

    shared = set.intersection(*(set(model.model_fields) for model in members))
    return {
        name for name in shared
        if all(literal(model, name) is not None for model in members)
        and len({literal(model, name) for model in members}) == len(members)
    }


class UnionTags(NamedTuple):
    """How the sent records' tagged unions are read: each tag the reader fills in, by record and field, and each
    member's tag that leaves its union unreadable."""

    filled: dict[str, dict[str, Any]]
    refused: list[str]


def _told_apart(members: tuple[type[BaseModel], ...], tags: set[str]) -> bool:
    """Whether strict schemas tell the members of a union of compiler values apart with no tag: each has a required field
    that no other member has, but at most one, which has none."""
    if not all(issubclass(member, SharedModel) and member.model_config.get("extra") == "forbid" for member in members):
        return False
    required = [{name for name, field in member.model_fields.items() if field.is_required()} - tags for member in members]
    for index, member in enumerate(members):
        others = set().union(*(set(other.model_fields) for other in members if other is not member))
        if required[index] and not required[index] - others:
            return False
    return sum(not fields for fields in required) <= 1


def union_tags(models: Iterable[type[BaseModel]]) -> UnionTags:
    """Read each tagged union a sent record holds. `sent_json` leaves out an unset field, so a member built without
    stating a defaulted tag is sent without it. A union is readable if a tag with no default tells its members apart,
    or if they are compiler values told apart by their fields; the reader then gives each its tag."""
    filled: dict[str, dict[str, Any]] = {}
    refused: dict[str, None] = {}
    for model in models:
        for field in model.model_fields.values():
            for members in _union_members(field.annotation):
                tags = _tags(members)
                if any(all(member.model_fields[tag].is_required() for member in members) for tag in tags):
                    continue
                defaulted = [
                    (member, tag) for tag in sorted(tags) for member in members if not member.model_fields[tag].is_required()
                ]
                if _told_apart(members, tags):
                    for member, tag in defaulted:
                        filled.setdefault(member.__name__, {})[tag] = member.model_fields[tag].default
                else:
                    refused.update((f"{member.__module__}.{member.__qualname__}.{tag}", None) for member, tag in defaulted)
    return UnionTags(filled, sorted(refused))


def sent_models(app: FastAPI) -> tuple[type[BaseModel], ...]:
    """Every record a process of Studio sends or reads: the page's, the shell's and the remote runs' commands'."""
    control = (*SERVICE.values(), *REMOTE_RUNS.values())
    return model_closure((
        *contract_roots(app), *SHELL_ROOTS,
        *(model for operation in control for model in (operation.request, operation.response)),
    ))


def generate() -> str:
    app = served_app()
    tags = union_tags(sent_models(app))
    if tags.refused:
        raise ValueError(f"A sent union's members cannot be told apart once `sent_json` leaves out their tags: {tags.refused}")
    roots = contract_roots(app)
    _, schema = models_json_schema([(model, "validation") for model in roots])
    definitions = {name: definition for name, definition in schema["$defs"].items() if name not in HAND_WRITTEN}
    refined = {model.__name__: model for model in model_closure(roots) if model.__name__ in CROSS_FIELD_REFINEMENTS}
    # A rule with only a TypeScript predicate exists for the page; one with a Python predicate may guard a model
    # that never crosses the wire.
    unnamed = sorted(
        name for name, refinements in CROSS_FIELD_REFINEMENTS.items()
        if name not in definitions and any(refinement.python_invalid is None for refinement in refinements)
    )
    if unnamed:
        raise ValueError(f"Studio refinements name no generated contract: {unnamed}")
    types, schemas = emit_contracts(
        definitions, {name: _json_defaults(refined[name]) for name in refined}, tags.filled,
    )
    contract_entries = "\n".join(f"  {name}: {name}Schema," for name in definitions)
    type_entries = "\n".join(f"  {name}: {name};" for name in definitions)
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
    return (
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
        "\n"
        f"{types}\n\n"
        f"export const acausalReportDefaults = {json.dumps(acausal_report_defaults, indent=2)};\n\n"
        f"export const blankTask = {json.dumps(BLANK_TASK.model_dump(mode='json'), indent=2)};\n"
        f"export const blankStoredModel = {json.dumps(stored_project_value(blank_stored_model), indent=2)} as const satisfies StoredModelDocument;\n"
        f"export const blankStoredTask = {json.dumps(stored_project_value(BLANK_STORED_TASK), indent=2)} as const satisfies StoredTaskDocument;\n"
        f"export const blankStoredObjective = {json.dumps(stored_project_value(blank_stored_objective), indent=2)} as const satisfies StoredObjectiveDocument;\n\n"
        f"{_document_schema_ids()}\n"
        f"{_refusal_texts()}\n"
        f"{_step_kinds()}\n"
        f"export const gpuComputeSlots = {GPU_COMPUTE_SLOTS};\n\n"
        f"export const defaultLongRunThreshold = {LONG_RUN_THRESHOLD.total_seconds():g};\n"
        f"export const defaultPlanAfterUpdate = {PLAN_AFTER_UPDATE / timedelta(days=1):g};\n\n"
        f"{_operations()}\n"
        "/** The paths of the POST requests that only read, as each route declares itself. */\n"
        f"export const readPaths: readonly string[] = {json.dumps(_read_paths(app), indent=2)};\n\n"
        f"export const projectWindowViews = {json.dumps(get_args(ProjectWindowView.__value__))} as const;\n\n"
        f"export const firstTrainTask: Document = {json.dumps(first_train_task(StoredRegionRegistries(load_application().bundle)).model_dump(mode='json', by_alias=True), indent=2)};\n\n"
        f"{REFINEMENT_HELPERS}\n"
        f"{schemas}\n\n"
        "export interface ContractTypeMap {\n"
        f"{type_entries}\n"
        "}\n\n"
        "export type ContractName = keyof ContractTypeMap;\n\n"
        "export const contractSchemas: { readonly [K in ContractName]: z.ZodType<ContractTypeMap[K], z.ZodTypeDef, unknown> } = {\n"
        f"{contract_entries}\n"
        "};\n\n"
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
        "  return result.data;\n"
        "}\n"
    )


def generate_rust() -> str:
    """The shell's records: every request and answer of the Service's operations, and the shell's root set."""
    roots = dict.fromkeys((
        *(model for operation in SERVICE.values() for model in (operation.request, operation.response)),
        *(model for operation in SHELL_OPERATIONS.values() for model in (operation.request, operation.refusal)),
        *SHELL_ROOTS,
    ))
    definitions = TypeAdapter(tuple[tuple(roots)]).json_schema(mode="validation")["$defs"]
    templates = {code: record.template for code, record in declared_refusals().items()} | {SHOWN_FAULT: SHOWN_TEMPLATE}
    paths = {id: operation.path for id, operation in SERVICE.items()}
    commands = {id: operation.command for id, operation in SHELL_OPERATIONS.items()}
    constants = {
        "SERVICE_PROTOCOL": (SERVICE_PROTOCOL, "The protocol of the Service and of the release manifest."),
        "PICTURE_MAX_PIXELS": (PICTURE_MAX_PIXELS, "The most pixels a picture of a window has."),
        "PICTURE_MAX_BYTES": (PICTURE_MAX_BYTES, "The largest PNG a picture of a window may be."),
    }
    return emit_rust(definitions, paths, commands, templates, lambda name: name == "JsonValue", constants)


def generated() -> dict[Path, str]:
    """Each generated file and its text."""
    protocol = json.dumps({"service_protocol": SERVICE_PROTOCOL}) + "\n"
    return {OUTPUT: generate(), RUST_OUTPUT: generate_rust(), PROTOCOL_OUTPUT: protocol}


def main() -> None:
    for path, text in generated().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

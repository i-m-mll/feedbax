"""Shared Python/Zod cross-field refinement declarations for Studio contracts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CrossFieldRefinement:
    """One stable rule with equivalent Python and generated TypeScript predicates."""

    rule_id: str
    message: str
    python_invalid: Callable[[Any], bool] | None
    typescript_invalid: str


_INTERIOR_IDS = CrossFieldRefinement(
    "model-interior.unique-ids",
    "element IDs must be unique within an interior",
    lambda value: (
        len(value.components) + len(value.wires) + len(getattr(value, "connections", {}))
        != len(value.components.keys() | value.wires.keys() | getattr(value, "connections", {}).keys())
    ),
    """(() => {
      const ids = [value.components, value.wires, "connections" in value ? value.connections : undefined]
        .flatMap((elements) => Object.keys(elements ?? {}));
      return new Set(ids).size !== ids.length;
    })()""",
)


def _duplicate_port_ids(value: Any) -> bool:
    ids = [
        identifier
        for ports in (value.inputs, value.outputs, value.physical)
        for identifier in (ports if isinstance(ports, dict) else (port.id for port in ports))
    ]
    return len(ids) != len(set(ids))


_PORT_IDS = CrossFieldRefinement(
    "model-ports.unique-ids",
    "port IDs must be unique within a port list",
    _duplicate_port_ids,
    """(() => {
      const ids = [value.inputs, value.outputs, value.physical]
        .flatMap((ports) => Array.isArray(ports) ? ports.map((port) => port.id) : Object.keys(ports ?? {}));
      return new Set(ids).size !== ids.length;
    })()""",
)
_COMPOSITE_PHYSICAL_INTERFACE = CrossFieldRefinement(
    "model-composite.physical-interface",
    "physical ports require an Equations or Mechanics interior",
    lambda value: value.interior.physical_domain is None and bool(value.ports.physical),
    "value.interior.physical_domain == null && Object.keys(value.ports.physical ?? {}).length > 0",
)
_ENTRY_PROJECTION = CrossFieldRefinement(
    "model-projection.entry-scope",
    "A Set entry is in scope on a run's step, in place of selected runs",
    lambda value: value.entry is not None and (value.run is None or bool(value.rows) or value.evaluate_scope is not None),
    "value.entry != null && (value.run == null || (value.rows ?? []).length > 0 || value.evaluate_scope != null)",
)
_ROOT_SIGNAL_INTERFACE = CrossFieldRefinement(
    "model-root.signal-interface",
    "the model root has signal ports only",
    lambda value: bool(value.ports.physical),
    "Object.keys(value.ports.physical ?? {}).length > 0",
)

_ROOT_MEMBERS_UNEXPOSED = CrossFieldRefinement(
    "model-root.unexposed-members",
    "a component at the model root is in no composite to show its parameters",
    lambda value: any(component.exposed for component in value.interior.components.values()),
    "Object.values(value.interior.components ?? {}).some((component) => component.exposed === true)",
)


_ONE_TRIAL_SOURCE = CrossFieldRefinement(
    "trial-source.exclusive",
    "Select one Task document or registered Python task.",
    lambda value: (value.task is None) == (value.python_task is None),
    "(value.task == null) === (value.python_task == null)",
)


def _scene_geometry_coverage(value: Any) -> bool:
    keys = {element.address.to_text(): element.diagnostic for element in value.elements}
    if len(keys) != len(value.elements):
        return True
    drawn = {key for key, diagnostic in keys.items() if diagnostic is None}
    frames = value.frames if value.kind == "recorded" else (value.frame,)
    return any(frame.geometry.keys() != drawn for frame in frames) or (
        value.kind == "recorded" and value.initial is not None and not value.initial.geometry.keys() <= drawn
    )


def _scene_geometry_rule(*, recorded: bool = False) -> CrossFieldRefinement:
    frames = "value.frames" if recorded else "[value.frame]"
    initial = (
        " || (value.initial != null && Object.keys(value.initial.geometry).some((key) => !drawn.has(key)))"
        if recorded else ""
    )
    return CrossFieldRefinement(
        "scene-geometry.element-coverage",
        "Every Scene element needs its geometry or one diagnostic.",
        _scene_geometry_coverage,
        """(() => {
          const addressKey = (address: ModelAddress) => JSON.stringify(
            { ...address, composites: address.composites ?? [] },
            (_key, item) => item && typeof item === 'object' && !Array.isArray(item)
              ? Object.fromEntries(Object.keys(item).sort().map((key) => [key, item[key]])) : item,
          );
          const keys = new Set(value.elements.map(({ address }) => addressKey(address)));
          if (keys.size !== value.elements.length) return true;
          const drawn = new Set(value.elements.flatMap(({ address, diagnostic }) => diagnostic ? [] : [addressKey(address)]));
          return SCENE_FRAMES.some(({ geometry }) => Object.keys(geometry).length !== drawn.size ||
            Object.keys(geometry).some((key) => !drawn.has(key)))SCENE_INITIAL;
        })()""".replace("SCENE_FRAMES", frames).replace("SCENE_INITIAL", initial),
    )


CROSS_FIELD_REFINEMENTS: dict[str, tuple[CrossFieldRefinement, ...]] = {
    "SceneRest": (_scene_geometry_rule(),),
    "ScenePlanned": (_scene_geometry_rule(),),
    "SceneUnposed": (_scene_geometry_rule(),),
    "SceneRecorded": (_scene_geometry_rule(recorded=True),),
    "StudioTrainMetricHistory": (
        CrossFieldRefinement(
            "train-metric-history.ordered-ends",
            "Train metric intervals must strictly advance the update coordinate",
            lambda value: any(end <= start for start, end in zip([value.start_exclusive, *value.ends], value.ends)),
            "value.ends.some((end, i) => end <= (i === 0 ? value.start_exclusive : value.ends[i - 1]))",
        ),
        CrossFieldRefinement(
            "train-metric-history.interval-lengths",
            "Train metrics must report every interval",
            lambda value: any(
                len(values) != len(value.ends) for item in value.metrics for values in (item.mean, item.min, item.max)
            ),
            "value.metrics.some(({ mean, min, max }) => [mean, min, max].some((values) => values.length !== value.ends.length))",
        ),
    ),
    "SessionTargetProfile": (
        CrossFieldRefinement(
            "target-profile.local-id",
            "The local target ID is reserved for This Mac",
            lambda value: value.id == "local",
            'value.id === "local"',
        ),
    ),
    "SessionTarget": (
        CrossFieldRefinement(
            "attempt-target.local-profile",
            "A session cannot run as This Mac",
            lambda value: value.profile == "local",
            'value.profile === "local"',
        ),
    ),
    "StudioSetFieldEntry": (
        CrossFieldRefinement(
            "studio-set.entry-label",
            "A Set entry row must have its label and the none row has no label.",
            lambda value: (value.entry is None) != (value.label is None),
            "(value.entry == null) !== (value.label == null)",
        ),
    ),
    "TaskTrialSampleRequest": (_ONE_TRIAL_SOURCE,),
    "AddSetEntry": (
        CrossFieldRefinement(
            "studio-set.add-entry-target",
            "An entry is added to the Set of an axis or to a named Set",
            lambda value: (value.axis is None) == (value.set is None),
            "(value.axis == null) === (value.set == null)",
        ),
    ),
    "SetEntryTask": (
        CrossFieldRefinement(
            "studio-set.entry-task-target",
            "An entry's Task variables are written to the Set of an axis or to a named Set",
            lambda value: (value.axis is None) == (value.set is None),
            "(value.axis == null) === (value.set == null)",
        ),
    ),
    "ModelProjectionRequest": (_ENTRY_PROJECTION,),
    "ModelConnectionReviewRequest": (_ENTRY_PROJECTION,),
    "ModelAttachmentDefaultsRequest": (_ENTRY_PROJECTION,),
    "TrialDocuments": (_ONE_TRIAL_SOURCE,),
    "PlaceCard": (
        CrossFieldRefinement(
            "place-card.places",
            "A placement gives a position, a flip, or both",
            lambda value: value.position is None and value.flipped is None,
            "value.position == null && value.flipped == null",
        ),
    ),
    "ExistingModelAttachment": (
        CrossFieldRefinement(
            "model-attachment.address",
            "Expected an attachment address",
            lambda value: value.address.element.kind != "attachment",
            'value.address.element.kind !== "attachment"',
        ),
    ),
    "ModelPorts": (_PORT_IDS,),
    "StoredModelPorts": (_PORT_IDS,),
    "GraphInterior": (_INTERIOR_IDS,),
    "PhysicalInterior": (_INTERIOR_IDS,),
    "StoredGraphInterior": (_INTERIOR_IDS,),
    "StoredPhysicalInterior": (_INTERIOR_IDS,),
    "CompositeComponent": (_COMPOSITE_PHYSICAL_INTERFACE,),
    "StoredCompositeComponent": (_COMPOSITE_PHYSICAL_INTERFACE,),
    "ModelDocument": (_ROOT_SIGNAL_INTERFACE, _ROOT_MEMBERS_UNEXPOSED),
    "StoredModelDocument": (_ROOT_SIGNAL_INTERFACE, _ROOT_MEMBERS_UNEXPOSED),
    "AdditiveGraphChannelTargetSpec": (
        CrossFieldRefinement(
            "additive-target.edge-source",
            "edge additive channel adapters require source_node and source_port",
            lambda value: value.kind == "edge"
            and (value.source_node is None or value.source_port is None),
            "value.kind === 'edge' && (value.source_node == null || value.source_port == null)",
        ),
        CrossFieldRefinement(
            "additive-target.input-source",
            "input additive channel adapters must not set source_node/source_port",
            lambda value: value.kind == "input"
            and (value.source_node is not None or value.source_port is not None),
            "value.kind === 'input' && (value.source_node != null || value.source_port != null)",
        ),
    ),
    "StudioValueEnumerableSpec": (
        CrossFieldRefinement(
            "value-enumerable.list-values",
            "sweep list enumerables require at least one value",
            lambda value: value.form == "list" and not value.values,
            "value.form === 'list' && (!value.values || value.values.length === 0)",
        ),
        CrossFieldRefinement(
            "value-enumerable.range-fields",
            "sweep range enumerables require start, stop, and count",
            lambda value: value.form == "range"
            and (value.start is None or value.stop is None or value.count is None),
            "value.form === 'range' && (value.start == null || value.stop == null || value.count == null)",
        ),
        CrossFieldRefinement(
            "value-enumerable.range-count",
            "sweep range count must be positive",
            lambda value: value.form == "range" and value.count is not None and value.count < 1,
            "value.form === 'range' && value.count != null && value.count < 1",
        ),
        CrossFieldRefinement(
            "value-enumerable.log-range",
            "log sweep ranges require positive start and stop",
            lambda value: value.form == "range"
            and value.scale == "log"
            and value.start is not None
            and value.stop is not None
            and (value.start <= 0 or value.stop <= 0),
            "value.form === 'range' && value.scale === 'log' && value.start != null && value.stop != null && (value.start <= 0 || value.stop <= 0)",
        ),
        CrossFieldRefinement(
            "value-enumerable.sampler-fields",
            "sweep sampler enumerables require sampler and n",
            lambda value: value.form == "sampler" and (value.sampler is None or value.n is None),
            "value.form === 'sampler' && (value.sampler == null || value.n == null)",
        ),
        CrossFieldRefinement(
            "value-enumerable.sampler-count",
            "sweep sampler n must be positive",
            lambda value: value.form == "sampler" and value.n is not None and value.n < 1,
            "value.form === 'sampler' && value.n != null && value.n < 1",
        ),
    ),
    "StudioValueVariationSpec": (
        CrossFieldRefinement(
            "value-variation.sweep-enumerable",
            "sweep variation requires an enumerable list, range, or sampler+n",
            lambda value: value.scope == "sweep" and value.enumerable is None,
            "value.scope === 'sweep' && value.enumerable == null",
        ),
        CrossFieldRefinement(
            "value-variation.non-sweep-enumerable",
            "enumerable payloads are only valid for sweep variation",
            lambda value: value.scope != "sweep" and value.enumerable is not None,
            "value.scope !== 'sweep' && value.enumerable != null",
        ),
        CrossFieldRefinement(
            "value-variation.run-policy",
            "run variation samples once and shares within the run",
            lambda value: value.scope == "run"
            and value.stochastic_policy not in (None, "shared_per_run"),
            "value.scope === 'run' && value.stochastic_policy != null && value.stochastic_policy !== 'shared_per_run'",
        ),
        CrossFieldRefinement(
            "value-variation.replicate-policy",
            "replicate variation resamples per replicate",
            lambda value: value.scope == "replicate"
            and value.stochastic_policy not in (None, "resample_per_replicate"),
            "value.scope === 'replicate' && value.stochastic_policy != null && value.stochastic_policy !== 'resample_per_replicate'",
        ),
    ),
    "StudioValueSpec": (
        CrossFieldRefinement(
            "value.schema-version",
            "unsupported StudioValueSpec schema version",
            lambda value: value.schema_version != "feedbax.spec.studio.value.v2",
            "value.schema_version !== 'feedbax.spec.studio.value.v2'",
        ),
        CrossFieldRefinement(
            "value.mode-alias",
            "StudioValueSpec mode must match value_form compatibility alias",
            lambda value: value.mode
            != ("constant" if value.value_form == "literal" else value.value_form),
            "value.mode !== (value.value_form === 'literal' ? 'constant' : value.value_form)",
        ),
        CrossFieldRefinement(
            "value.literal-sampling-scope",
            "literal fixed values must not carry a sampling_scope",
            lambda value: value.value_form == "literal"
            and value.variation.scope != "sweep"
            and value.sampling_scope not in (None, "fixed"),
            "value.value_form === 'literal' && value.variation.scope !== 'sweep' && value.sampling_scope != null && value.sampling_scope !== 'fixed'",
        ),
        CrossFieldRefinement(
            "value.distribution-run-policy",
            "run distribution specs sample once and share",
            lambda value: value.value_form == "distribution"
            and value.variation.scope == "run"
            and value.variation.stochastic_policy not in (None, "shared_per_run"),
            "value.value_form === 'distribution' && value.variation.scope === 'run' && value.variation.stochastic_policy != null && value.variation.stochastic_policy !== 'shared_per_run'",
        ),
        CrossFieldRefinement(
            "value.distribution-replicate-policy",
            "replicate distribution specs resample per replicate",
            lambda value: value.value_form == "distribution"
            and value.variation.scope == "replicate"
            and value.variation.stochastic_policy not in (None, "resample_per_replicate"),
            "value.value_form === 'distribution' && value.variation.scope === 'replicate' && value.variation.stochastic_policy != null && value.variation.stochastic_policy !== 'resample_per_replicate'",
        ),
    ),


    "WorkspaceDocument": (
        CrossFieldRefinement(
            "workspace-document.semantic-root",
            "WorkspaceDocument semantic_root must target /graph",
            lambda value: value.semantic_root.authored_path != "/graph",
            "value.semantic_root.authored_path !== '/graph'",
        ),
        CrossFieldRefinement(
            "workspace-document.anchor-revision",
            "WorkspaceDocument semantic anchors must target the semantic root revision",
            lambda value: any(
                anchor.semantic_document_sha256 != value.semantic_root.semantic_document_sha256
                for anchor in value.semantic_anchors.values()
            ),
            "Object.values(value.semantic_anchors).some((anchor) => anchor.semantic_document_sha256 !== value.semantic_root.semantic_document_sha256)",
        ),
    ),
}


CROSS_FIELD_REFINEMENTS["RemoveModelAttachment"] = CROSS_FIELD_REFINEMENTS["ExistingModelAttachment"]
CROSS_FIELD_REFINEMENTS["ChangeModelAttachment"] = CROSS_FIELD_REFINEMENTS["ExistingModelAttachment"]
CROSS_FIELD_REFINEMENTS["AddModelAttachment"] = (
    *CROSS_FIELD_REFINEMENTS["ExistingModelAttachment"],
    CrossFieldRefinement(
        "model-attachment.hold-owner",
        "A Hold requires a wire",
        lambda value: value.attachment.kind == "hold"
        and value.address.element.kind == "attachment" and value.address.element.parent.kind != "wire",
        'value.attachment.kind === "hold" && value.address.element.kind === "attachment"'
        ' && value.address.element.parent.kind !== "wire"',
    ),
)


def validate_cross_field_refinements(model_name: str, value: Any) -> None:
    """Run the registered Python side of one generated-contract rule set."""

    for refinement in CROSS_FIELD_REFINEMENTS[model_name]:
        if refinement.python_invalid is not None and refinement.python_invalid(value):
            raise ValueError(refinement.message)


def _typescript_refinement(
    rule_id: str,
    message: str,
    typescript_invalid: str,
) -> CrossFieldRefinement:
    return CrossFieldRefinement(rule_id, message, None, typescript_invalid)


CROSS_FIELD_REFINEMENTS.update(
    {
        "SparseCooArrayValueSpec": (
            _typescript_refinement(
                "array.sparse-entries",
                "sparse COO entries must match shape, coordinates, and dtype",
                "arrayScalarInvalid(value.fill, value.dtype, value.nonfinite) || value.entries.some((entry) => entry.coordinate.length !== value.shape.length || entry.coordinate.some((coordinate, axis) => coordinate >= value.shape[axis]) || arrayScalarInvalid(entry.value, value.dtype, value.nonfinite)) || new Set(value.entries.map((entry) => JSON.stringify(entry.coordinate))).size !== value.entries.length",
            ),
        ),
        "ConstantArrayValueSpec": (
            _typescript_refinement(
                "array.constant-value",
                "constant array value must match dtype and non-finite policy",
                "arrayScalarInvalid(value.value, value.dtype, value.nonfinite)",
            ),
        ),
        "AcausalConnectionSpec": (
            _typescript_refinement(
                "acausal-connection.distinct-endpoints",
                "AcausalConnectionSpec endpoints must be distinct",
                "value.a[0] === value.b[0] && value.a[1] === value.b[1]",
            ),
        ),
        "AcausalGraphSpec": (
            _typescript_refinement(
                "acausal-graph.spatial-asset",
                "A MuJoCo asset binding is required exactly for spatial multibody",
                "(value.physical_domain === 'spatial_multibody') !== (value.mujoco_asset != null)",
            ),
            _typescript_refinement(
                "acausal-graph.planar-dynamics",
                "Planar dynamics and substeps require planar multibody",
                "value.physical_domain !== 'planar_multibody' && "
                "(value.planar_dynamics != null || value.solver.planar_substeps != null)",
            ),
            _typescript_refinement(
                "acausal-graph.planar-wrap-geometries",
                "Wrap geometry overlays require a planar multibody graph",
                "value.physical_domain !== 'planar_multibody' && Object.keys(value.wrap_geometries ?? {}).length > 0",
            ),
            _typescript_refinement(
                "acausal-graph.no-array-params",
                "AcausalGraphSpec does not support component-param array value schemas",
                "Object.values(value.nodes ?? {}).some((node) => Object.values(node.params ?? {}).some(containsArrayValueEnvelope))",
            ),
        ),
        "PortableContentObjectRef": (
            _typescript_refinement(
                "content-object.identity",
                "content object id does not match its SHA-256",
                "value.object_id !== 'content-object://sha256/' + value.sha256",
            ),
        ),
        "GraphSpec": (
            CrossFieldRefinement(
                "causal-graph.wire-ids",
                "Wire IDs must be unique within a graph",
                lambda value: len(ids := [wire.id for wire in value.wires if wire.id is not None])
                != len(set(ids)),
                "hasDuplicate((value.wires ?? []).flatMap((wire) => wire.id == null ? [] : [wire.id]))",
            ),
            _typescript_refinement(
                "graph.subgraph-family",
                "GraphSpec subgraphs must use a supported graph schema identity",
                "value.subgraphs != null && Object.values(value.subgraphs).some((subgraph) => subgraph.schema_id !== 'feedbax.spec.graph' && subgraph.schema_id !== 'feedbax.spec.acausal_graph')",
            ),
        ),
        "ComponentSpec": (
            _typescript_refinement(
                "component.typed-param-envelopes",
                "typed component parameter envelopes must satisfy their declared schema",
                "Object.values(value.params ?? {}).some(invalidTypedParamEnvelope)",
            ),
        ),
        "DynamicPortPolicy": (
            _typescript_refinement(
                "dynamic-port.named-layout",
                "Named dynamic ports require name parameters and cannot declare a count/generated layout",
                "value.count_mode === 'names' && (value.count_param != null || value.direction != null || value.generated_name_template != null || !(value.input_name_params?.length || value.output_name_params?.length) || hasDuplicate(value.input_name_params ?? []) || hasDuplicate(value.output_name_params ?? []) || value.input_name_params?.some((name) => !name) || value.output_name_params?.some((name) => !name))",
            ),
            _typescript_refinement(
                "dynamic-port.count-layout",
                "Count-based dynamic ports require count, direction and template only",
                "value.count_mode !== 'names' && (value.count_param == null || value.direction == null || value.generated_name_template == null || !!value.input_name_params?.length || !!value.output_name_params?.length)",
            ),
            _typescript_refinement(
                "dynamic-port.generated-template",
                "generated_name_template must contain only the {index} replacement field",
                "value.count_mode !== 'names' && (value.generated_name_template == null || !validGeneratedPortTemplate(value.generated_name_template))",
            ),
            _typescript_refinement(
                "dynamic-port.fixed-names",
                "fixed dynamic port names must be unique and non-empty",
                "hasDuplicate(value.fixed_input_ports ?? []) || hasDuplicate(value.fixed_output_ports ?? []) || value.fixed_input_ports?.some((name) => name.length === 0) || value.fixed_output_ports?.some((name) => name.length === 0)",
            ),
            _typescript_refinement(
                "dynamic-port.auto-resize",
                "auto resize requires integer input arity and a valid minimum",
                "value.auto_resize_minimum != null && (value.direction !== 'input' || value.count_mode !== 'integer' || value.auto_resize_minimum < (value.minimum_count ?? 1))",
            ),
            _typescript_refinement(
                "dynamic-port.concatenation",
                "concatenation requires dynamic inputs and a fixed output port",
                "value.concatenate_to_output != null && (value.direction !== 'input' || !value.fixed_output_ports?.includes(value.concatenate_to_output))",
            ),
        ),
        "RepresentationStateAnchorSelectorBinding": (
            _typescript_refinement(
                "representation.anchor-subpath",
                "representation anchor_subpath requires an object selector namespace",
                "value.anchor_subpath != null && !['mechanics_object', 'biomechanics_object', 'task_object'].includes(value.selector.namespace)",
            ),
        ),
        "RepresentationPlanarChainSpec": (
            _typescript_refinement(
                "representation.planar-chain",
                "planar-chain frame ids and reference pose must be coherent",
                "hasDuplicate(value.frame_ids) || value.frame_ids[0] !== 'world' || (value.reference_pose != null && value.reference_pose.values.length !== value.frame_ids.length - 1)",
            ),
        ),
        "RepresentationMusclePathGeometrySpec": (
            _typescript_refinement(
                "representation.unique-muscle-paths",
                "muscle path ids must be unique",
                "hasDuplicate(value.paths.map((path) => path.id))",
            ),
        ),
        "RepresentationFrameProvider": (
            _typescript_refinement(
                "representation.frame-provider",
                "frame provider kind requires its matching reference",
                "(value.kind === 'fixed' && !value.frame) || (value.kind === 'from_input_port' && !value.input_port) || (value.kind === 'from_representation_element' && !value.element_id) || (value.kind === 'registered_renderer' && !value.renderer_id)",
            ),
        ),
        "RepresentationStyleSpec": (
            _typescript_refinement(
                "representation.style-source",
                "representation style channels require value or binding",
                "value.value == null && value.binding == null",
            ),
        ),
        "RepresentationElementSpec": (
            _typescript_refinement(
                "representation.element-capability",
                "representation element capabilities must match their archetype",
                "(value.archetype === 'registered_renderer' && !value.renderer_id) || (value.planar_chain != null && value.archetype !== 'planar_chain')",
            ),
        ),
        "RepresentationSpec": (
            _typescript_refinement(
                "representation.identity-graph",
                "representation ids and anchor references must be valid",
                "hasDuplicate(value.anchors.map((anchor) => anchor.id)) || hasDuplicate(value.elements.map((element) => element.id)) || (value.reachability != null && !value.anchors.some((anchor) => anchor.id === value.reachability?.origin_anchor)) || value.elements.some((element) => (element.anchors ?? []).some((anchor) => !value.anchors.some((candidate) => candidate.id === anchor)))",
            ),
        ),
        "DomainMeta": (
            _typescript_refinement(
                "domain-meta.identifiers",
                "domain ids must use the feedbax.domain namespace with non-empty parts",
                "!validDomainId(value.id) || value.nestable_domains.some((domainId) => !validDomainId(domainId))",
            ),
        ),
        "DomainCompileReport": (
            _typescript_refinement(
                "domain-report.status",
                "domain report status must match diagnostic severities",
                "(value.status === 'ok' && value.diagnostics.some((diagnostic) => diagnostic.severity === 'error' || diagnostic.severity === 'warning')) || (value.status === 'ok_with_warnings' && value.diagnostics.some((diagnostic) => diagnostic.severity === 'error')) || (value.status === 'error' && !value.diagnostics.some((diagnostic) => diagnostic.severity === 'error'))",
            ),
        ),
        "StudioTrajectorySampleAxis": (
            _typescript_refinement(
                "workspace-replay.axis-length",
                "time axis values length must equal length",
                "value.values != null && value.values.length !== value.length",
            ),
        ),
        "StudioTrajectoryTrack": (
            _typescript_refinement(
                "workspace-replay.track-dim",
                "track samples must match dim",
                "value.samples.some((sample) => sample.length !== value.dim)",
            ),
        ),
        "BatchScheduleOriginSpec": (
            _typescript_refinement(
                "batch-schedule.origin",
                "batch is required only for an absolute schedule origin",
                "(value.kind === 'absolute' && value.batch == null) || (value.kind !== 'absolute' && value.batch != null)",
            ),
        ),
        "ModelEditRequest": (
            _typescript_refinement(
                "model-edit.variant-step",
                "A Model edit made in a variant is made for a step",
                "value.variant != null && value.step == null",
            ),
            _typescript_refinement(
                "model-edit.entry-step",
                "A Model edit under a Set entry is made for a step in the default variant",
                "value.entry != null && (value.step == null || value.variant != null"
                " || (value.rows ?? []).length > 0 || (value.files ?? []).length > 0)",
            ),
        ),
        "Step": (
            _typescript_refinement(
                "step.no-model-difference",
                "A step holds no model_attachments; a Model change is a document based on the Model",
                "('inline' in value.base && value.base.inline != null && 'model_attachments' in value.base.inline)"
                " || (value.deltas ?? []).some((delta) => (delta.patches ?? []).some((patch) =>"
                " patch.path === 'model_attachments' || patch.path.startsWith('model_attachments.')))",
            ),
        ),
        "SelectionSpec": (
            _typescript_refinement(
                "selection.identity",
                "unsupported SelectionSpec schema identity",
                "value.schema_id !== 'feedbax.spec.selection' || value.schema_version !== 'feedbax.spec.selection.v2'",
            ),
            _typescript_refinement(
                "selection.mode",
                "selection fields must match selection mode",
                "(value.mode === 'explicit' && (value.query != null || value.frozen_refs.length > 0 || value.frozen_at != null)) || (value.mode === 'query' && (value.query == null || value.ids.length > 0 || value.frozen_refs.length > 0 || value.frozen_at != null)) || (value.mode === 'frozen' && (value.query == null || value.frozen_refs.length === 0 || value.ids.length > 0))",
            ),
        ),
    }
)


REGISTERED_CONSTRAINT_VALIDATORS: dict[str, frozenset[str]] = {
    "SceneRest": frozenset({"_validate_element_coverage"}),
    "ScenePlanned": frozenset({"_validate_element_coverage"}),
    "SceneUnposed": frozenset({"_validate_element_coverage"}),
    "SceneRecorded": frozenset({"_validate_element_coverage"}),
    "StudioTrainMetricHistory": frozenset({"_intervals"}),
    "StudioSetFieldEntry": frozenset({"_entry_label"}),
    "PlaceCard": frozenset({"_places"}),
    "SessionTargetProfile": frozenset({"_remote_id"}),
    "SessionTarget": frozenset({"_remote_id"}),
    "AddModelAttachment": frozenset({"_attachment", "_wire_hold"}),
    "ChangeModelAttachment": frozenset({"_attachment"}),
    "RemoveModelAttachment": frozenset({"_attachment"}),
    "ModelPorts": frozenset({"_unique_ports"}),
    "StoredModelPorts": frozenset({"_unique_ports"}),
    "GraphInterior": frozenset({"_unique_elements"}),
    "PhysicalInterior": frozenset({"_unique_elements"}),
    "StoredGraphInterior": frozenset({"_unique_elements"}),
    "StoredPhysicalInterior": frozenset({"_unique_elements"}),
    "CompositeComponent": frozenset({"_physical_interface"}),
    "StoredCompositeComponent": frozenset({"_physical_interface"}),
    "ModelDocument": frozenset({"_physical_interface"}),
    "StoredModelDocument": frozenset({"_physical_interface"}),
    "SparseCooArrayValueSpec": frozenset({"validate_entries"}),
    "ConstantArrayValueSpec": frozenset({"validate_value"}),
    "AcausalConnectionSpec": frozenset({"validate_and_canonicalize"}),
    "TaskTrialSampleRequest": frozenset({"_one_task"}),
    "TrialDocuments": frozenset({"_one_task"}),
    "PortableContentObjectRef": frozenset({"_validate_identity"}),
    "AcausalGraphSpec": frozenset(
        {"validate_subgraph_family", "reject_component_param_array_values"}
    ),
    "AdditiveGraphChannelTargetSpec": frozenset({"validate_target"}),
    "GraphSpec": frozenset({"validate_subgraph_schema_family", "_unique_wire_ids"}),
    "StudioValueEnumerableSpec": frozenset({"validate_form_payload"}),
    "StudioValueVariationSpec": frozenset({"validate_scope_payload"}),
    "StudioValueSpec": frozenset({"validate_value_variation"}),
    "WorkspaceDocument": frozenset({"validate_semantic_anchors"}),
    "DynamicPortPolicy": frozenset({"validate_port_namespace"}),
    "RepresentationStateAnchorSelectorBinding": frozenset({"validate_anchor_subpath_namespace"}),
    "RepresentationPlanarChainSpec": frozenset({"validate_frame_ids"}),
    "RepresentationMusclePathGeometrySpec": frozenset({"validate_unique_ids"}),
    "RepresentationFrameProvider": frozenset({"validate_provider"}),
    "RepresentationStyleSpec": frozenset({"validate_style_source"}),
    "RepresentationElementSpec": frozenset({"validate_registered_renderer"}),
    "RepresentationSpec": frozenset({"canonicalize_and_validate"}),
    "DomainMeta": frozenset({"_validate_id", "_validate_nestable_domains"}),
    "DomainCompileReport": frozenset({"validate_status_matches_diagnostics"}),
    "StudioTrajectorySampleAxis": frozenset({"validate_values_length"}),
    "StudioTrajectoryTrack": frozenset({"validate_samples_shape"}),
    "BatchScheduleOriginSpec": frozenset({"_validate_origin"}),
    "SelectionSpec": frozenset({"_validate_selection_spec"}),
    "ModelEditRequest": frozenset({"_variant_has_step"}),
    "AddSetEntry": frozenset({"_one_set"}),
    "SetEntryTask": frozenset({"_one_set"}),
    "ModelProjectionRequest": frozenset({"_entry_scope"}),
    "ModelConnectionReviewRequest": frozenset({"_entry_scope"}),
    "ModelAttachmentDefaultsRequest": frozenset({"_entry_scope"}),
    "Step": frozenset({"_no_model_difference"}),
}


__all__ = [
    "CROSS_FIELD_REFINEMENTS",
    "CrossFieldRefinement",
    "REGISTERED_CONSTRAINT_VALIDATORS",
    "validate_cross_field_refinements",
]

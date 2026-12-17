"""Project authored Model occurrences into world-space Scene geometry."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import cache
from itertools import pairwise
from operator import attrgetter

import jax
import jax.numpy as jnp
import numpy as np
from pydantic import JsonValue

from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.application.stored_regions import StoredRegionRegistries
from feedbax.builtins.mechanics.linear_state_space import LinearStateSpacePlant
from feedbax.compiler.acausal_compiler import compile_acausal_authoring_report
from feedbax.compiler.linear_state_geometry import LinearStatePoint, linear_state_point, linear_state_points
from feedbax.compiler.model_anchors import geometry_address, portable_model_anchors
from feedbax.compiler.model_document import inspect_model_signals, lower_planar_scene_interior, named_physical_elements
from feedbax.component_registry import ComponentRegistry
from feedbax.contracts.domain import DomainDiagnostic
from feedbax.contracts.model_address import ComponentElement, ModelAddress
from feedbax.contracts.model_document import (
    CompositeComponent, GraphInterior, LeafComponent, ModelDocument, PhysicalInterior,
)
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument
from feedbax.contracts.project import Project
from feedbax.contracts.project_resolution import ProjectDiagnostic, compose_document
from feedbax.contracts.semantic_values import model_state_address
from feedbax.contracts.studio_place import task_start
from feedbax.contracts.studio_scene import (
    SceneAnchorGeometry,
    SceneLinkGeometry,
    SceneMechanismGeometry,
    SceneMuscleGeometry,
    ScenePlanarGeometry,
    ScenePoint,
    ScenePointGeometry,
    SceneGeometryCannotBeBuilt, SceneGeometryElement, SceneGeometryMessage, SceneModelProblemCause,
    ScenePose, SceneRecordedElement, SceneStateNotRetained,
    SceneCause, ScenePlanned, ScenePlannedRequest, SceneRecorded, SceneRecordedRequest, SceneRest, SceneRestRequest,
    SceneUnposed,
    StudioSceneDrawn, StudioSceneGeometryFrame,
)
from feedbax.mechanics.authored_model import compile_planar_model
from feedbax.mechanics.compiled_model import CompiledPhysicalModel
from feedbax.mechanics.mechanics import Mechanics
from feedbax.runtime.graph import GraphNode, init_state_from_component


type MechanismPose = Callable[[ScenePose | None], tuple[SceneMechanismGeometry, list[SceneAnchorGeometry]]]


class _MissingState(ValueError):
    def __init__(self, address: ModelAddress):
        self.address = address


def _read_model(project: Project, document_id: str, registries: ApplicationRegistryBundle) -> ModelDocument:
    document = compose_document(project.documents.get, document_id, regions=StoredRegionRegistries(registries))
    if isinstance(document, ProjectDiagnostic) or document.schema_id != STORED_MODEL_DOCUMENT_SCHEMA_ID:
        raise ValueError(f"{document_id!r} must name an authored Model document.")
    return StoredModelDocument.model_validate(document.payload).lower(registries.components)


def _compile_planar(
    model: ModelDocument,
    path: tuple[str, ...],
    interior: PhysicalInterior,
    registry: ComponentRegistry,
) -> tuple[CompiledPhysicalModel | None, str | None]:
    try:
        graph = lower_planar_scene_interior(model, path, registry)
        report = compile_acausal_authoring_report(
            graph, node_path=list(path), component_registry=registry,
            element_names=dict(named_physical_elements(interior)),
        )
        if issue := next((item for item in report.diagnostics if item.severity == "error"), None):
            return None, issue.problem_detail()
        return compile_planar_model(graph), None
    except ValueError as error:
        return None, str(error)
    except ModuleNotFoundError as error:
        if error.name != "mujoco":
            raise
        return None, "Planar Scene geometry requires the Feedbax MuJoCo extra."


def _component_address(path: tuple[str, ...]) -> ModelAddress:
    return ModelAddress(
        composites=path[:-1], element=ComponentElement(kind="component", id=path[-1]),
    )


def _state_key(path: tuple[str, ...], symbol: str) -> str:
    return ModelAddress.at_state(path[:-1], path[-1], symbol).to_text()


def _point(value: Iterable[float]) -> ScenePoint:
    x, y = value
    return float(x), float(y)


def _pose_value(value: JsonValue, target: jax.Array) -> jax.Array:
    pose = np.asarray(value)
    if pose.dtype.kind not in "iuf" or not np.isfinite(pose).all():
        raise ValueError("Scene pose requires a finite numeric value.")
    return jnp.broadcast_to(jnp.asarray(pose, dtype=target.dtype), target.shape)


def _prepare_linear_state_geometry(
    component: LeafComponent, point: LinearStatePoint, registry: ComponentRegistry,
) -> MechanismPose:
    resolved = registry.resolve_component_spec(component.type, component.fields, revision=component.revision)
    owner_type = resolved.meta.owner_class
    assert owner_type is not None and issubclass(owner_type, LinearStateSpacePlant)
    owner = owner_type(**resolved.params)
    rest = owner.state_view(init_state_from_component(owner)).vector[point.span]
    if rest.shape != (2,):
        raise ValueError("The effector position slice lies outside the state vector.")
    anchor = geometry_address(point.owner, ("point",))
    pose_key = point.address.to_text()

    def pose(values: ScenePose | None):
        if values is None:
            position = _point(rest)
        elif pose_key in values:
            position = _point(_pose_value(values[pose_key], rest))
        else:
            raise _MissingState(ModelAddress.at_state(point.owner[:-1], point.owner[-1], "vector"))
        return ScenePointGeometry(
            kind="point", point=anchor, position=position,
        ), [SceneAnchorGeometry(address=anchor, signal=None, position=position)]

    return pose


def _prepare_portable_geometry(
    component: LeafComponent,
    path: tuple[str, ...],
    registry: ComponentRegistry,
) -> MechanismPose | None:
    declaration = registry.get(component.type)
    owner_class = declaration.owner_class if declaration is not None else None
    if owner_class is None or not issubclass(owner_class, GraphNode):
        return None
    facts = owner_class.model_facts
    if facts is None or not facts.states:
        return None

    if point := linear_state_point(component, path, registry, {}):
        return _prepare_linear_state_geometry(component, point, registry)

    representation = declaration.representation
    if representation is None:
        return None

    resolved = registry.resolve_component_spec(
        component.type, component.fields, revision=component.revision,
    )
    anchors = portable_model_anchors(path, resolved)
    position = next((anchor.state for anchor in anchors if anchor.state is not None), None)
    configurations = [state for state in facts.states if state.configuration]
    planar = any(element.archetype == "planar_chain" for element in representation.elements)
    if not planar and (position is None or configurations):
        return None

    owner = resolved.meta.owner_class(**resolved.params)
    rest = owner.state_view(init_state_from_component(owner))
    if not planar and position is not None:
        point_anchors = [
            (
                anchor, attrgetter(".".join(anchor.state.fields))(rest),
                (anchor.signal.to_text(), *(
                    _state_key(path, companion.symbol) for companion in facts.states
                    if anchor.state.fields in companion.aliases
                )),
            )
            for anchor in anchors if anchor.state is not None and anchor.signal is not None
        ]

        def pose_point(values: ScenePose | None):
            posed = []
            for anchor, reference, keys in point_anchors:
                value = reference
                if values is not None:
                    key = next((key for key in keys if key in values), None)
                    if key is None:
                        if not posed:
                            raise _MissingState(ModelAddress.at_state(path[:-1], path[-1], anchor.state.symbol))
                        continue
                    value = _pose_value(values[key], reference)
                posed.append(SceneAnchorGeometry(address=anchor.address, signal=anchor.signal, position=_point(value)))
            primary = posed[0]
            return ScenePointGeometry(
                kind="point", point=primary.address, position=primary.position,
            ), posed

        return pose_point

    if not isinstance(owner, Mechanics) or not configurations:
        raise ValueError("Planar chain geometry requires a mechanics owner with declared configuration.")
    layout = [
        (ModelAddress.at_state(path[:-1], path[-1], leaf.symbol), leaf.fields, attrgetter(".".join(leaf.fields))(rest))
        for leaf in configurations
    ]
    skeleton_owner = owner.plant.skeleton
    rest_skeleton = rest.plant.skeleton
    rest_endpoints = skeleton_owner.forward_kinematics(rest_skeleton).pos
    links = tuple(
        (
            geometry_address(path, ("body", index)), f"{component.name} link {index + 1}",
            geometry_address(path, ("joint", index)), f"{component.name} joint {index + 1}",
        )
        for index in range(len(rest_endpoints))
    )

    def pose_chain(values: ScenePose | None):
        endpoints = rest_endpoints
        if values is not None:
            state = init_state_from_component(owner)
            for key, fields, reference in layout:
                address_key = key.to_text()
                if address_key not in values:
                    raise _MissingState(key)
                state = owner.replace_state_value(state, fields, _pose_value(values[address_key], reference))
            endpoints = skeleton_owner.forward_kinematics(owner.state_view(state).plant.skeleton).pos
        posed = [(0.0, 0.0), *map(_point, endpoints)]
        return ScenePlanarGeometry(
            kind="planar", muscles=[],
            links=[
                SceneLinkGeometry(
                    body=body, body_name=body_name, joint=joint, joint_name=joint_name,
                    start=start, end=end, pivot=start,
                )
                for (body, body_name, joint, joint_name), (start, end) in zip(
                    links, pairwise(posed), strict=True,
                )
            ],
        ), [
            SceneAnchorGeometry(address=anchor.address, signal=anchor.signal, position=point)
            for anchor, point in zip(anchors, posed, strict=True)
        ]

    return pose_chain


def _prepare_native_geometry(
    compiled: CompiledPhysicalModel,
    path: tuple[str, ...],
    component: CompositeComponent,
) -> tuple[MechanismPose, list[DomainDiagnostic]]:
    import mujoco

    children = component.interior.components
    configuration = ModelAddress.at_state(path[:-1], path[-1], "skeleton/qpos")
    configuration_key = configuration.to_text()
    native = compiled.model
    data = mujoco.MjData(native)
    body_names = {index: name for name, index in compiled.body_ids.items()}
    links = []
    for layout, length in zip(compiled.joints, compiled.planar_segment_lengths, strict=True):
        joint = compiled.joint_ids[layout.name]
        body = int(native.jnt_bodyid[joint])
        name = body_names[body]
        links.append((
            body, _component_address((*path, name)), children[name].name, length,
            joint, _component_address((*path, layout.name)), children[layout.name].name,
        ))

    diagnostics = []
    muscles = []
    for binding in compiled.paths:
        start, count = native.tendon_adr[binding.tendon_id], native.tendon_num[binding.tendon_id]
        if any(kind != mujoco.mjtWrap.mjWRAP_SITE for kind in native.wrap_type[start : start + count]):
            diagnostics.append(DomainDiagnostic(
                code="scene.unsupported_wrap", severity="warning", node_ids=[binding.name],
                message=f"Scene cannot display surface wrapping for muscle {binding.name!r}.",
            ))
        else:
            muscles.append((
                _component_address((*path, binding.name)), children[binding.name].name,
                [compiled.site_ids[site] for site in binding.sites],
            ))

    def pose_native(values: ScenePose | None):
        qpos = native.qpos0
        if values is not None:
            if configuration_key not in values:
                raise _MissingState(configuration)
            supplied = np.asarray(values[configuration_key])
            if (supplied.shape != qpos.shape or supplied.dtype.kind not in "iuf"
                or not np.isfinite(supplied).all()):
                raise ValueError(f"Scene planar configuration requires {native.nq} finite joint coordinates.")
            qpos = supplied
        data.qpos[:] = qpos
        mujoco.mj_kinematics(native, data)
        posed_links = []
        for body, body_address, body_name, length, joint, joint_address, joint_name in links:
            start = data.xpos[body, :2]
            end = start + data.xmat[body].reshape(3, 3)[:2, 0] * length
            posed_links.append(SceneLinkGeometry(
                body=body_address, body_name=body_name, joint=joint_address, joint_name=joint_name,
                start=_point(start), end=_point(end), pivot=_point(data.xanchor[joint, :2]),
            ))
        return ScenePlanarGeometry(
            kind="planar", links=posed_links,
            muscles=[
                SceneMuscleGeometry(
                    address=muscle_address, name=name,
                    points=[_point(data.site_xpos[site, :2]) for site in sites],
                )
                for muscle_address, name, sites in muscles
            ],
        ), [SceneAnchorGeometry(address=link.joint, signal=None, position=link.pivot) for link in posed_links]

    return pose_native, diagnostics


def planned_scene_pose(documents, graph_override, request: ScenePlannedRequest, bundle) -> ScenePose:
    """Compute the picked trial's complete geometric pose from the rollout reset."""
    from feedbax.execution.trial_execution import sample_evaluation_trials, sample_trial, trial_model_key
    from feedbax.execution.trial_resolution import resolve_trial_execution
    from feedbax.runtime._graph_key_schedule import model_initialization_key, sampled_training_trial_key
    from feedbax.runtime.raw_state import bind_raw_state
    from feedbax.tasks.document import PendingTrial, TaskParameters

    nominal = request.selection == "nominal"
    seed = 0 if nominal else request.seed
    model = documents.model
    resolved = resolve_trial_execution(
        model, documents.task_source, bundle.components, bundle.expression_functions,
        python_tasks=bundle.python_tasks, graph_override=graph_override, input_bindings=documents.input_bindings,
        nominal=nominal,
    )
    if isinstance(resolved, tuple):
        raise ValueError(resolved[0].reason)
    prepared = resolved.realize(initialization_key=model_initialization_key(seed))
    if isinstance(prepared, tuple):
        raise ValueError(prepared[0].reason)
    task = prepared.execution.task
    key = jax.random.PRNGKey(seed)
    parameters = TaskParameters()
    if request.selection == "evaluate":
        trials, keys = sample_evaluation_trials(task, parameters, key=key, trial_ids=(request.trial,))
        trial, trial_key = jax.tree.map(lambda values: values[0], trials), keys[0]
    else:
        if nominal:
            if request.trial != "nominal":
                raise ValueError(f"Unknown nominal trial {request.trial!r}.")
            index = 0
        else:
            prefix, separator, text = request.trial.partition(":")
            if prefix != "trial" or not separator or not text.isascii() or not text.isdecimal():
                raise ValueError(f"Unknown sampled trial {request.trial!r}.")
            index = int(text)
        trial_key = sampled_training_trial_key(key, index)
        trial = sample_trial(task, parameters, key, trial_key)
    inits = task.inits(trial.prepared) if isinstance(trial, PendingTrial) else trial.inits
    graph = prepared.executable.graph
    state = prepared.execution.reset.reset_state(graph, inits, key=trial_model_key(trial_key))

    points = tuple(linear_state_points(model, bundle.components, {}))
    fields = {field.key for field in prepared.retained_state.fields if field.position or field.configuration}
    layout = bind_raw_state(
        graph, prepared.executable.resolved.graph, kept=(fields | {point.vector for point in points}).__contains__,
    )
    values = layout.capture(state, None)
    return {
        **{model_state_address(name).to_text(): np.asarray(values[name]).tolist() for name in fields},
        **{point.address.to_text(): np.asarray(values[point.vector])[point.span].tolist() for point in points},
    }


def prepare_scene_geometry(
    project: Project,
    document_id: str,
    request: SceneRestRequest | ScenePlannedRequest | SceneRecordedRequest,
    registries: ApplicationRegistryBundle,
    *, planned: ScenePose | str | None = None,
    retained: frozenset[str] | None = None,
) -> StudioSceneDrawn:
    """Project the same addressed elements into every frame of the Scene.

    For a planned request, `planned` is the reset pose or the reason it cannot be built.
    """
    registry = registries.components
    model = _read_model(project, document_id, registries)
    if isinstance(request, SceneRecordedRequest):
        assert retained is not None
        supplied = {name for pose in request.poses for name in pose} | (request.initial_pose or {}).keys()
        if unknown := sorted(supplied - retained):
            name = unknown[0]
            try:
                address = ModelAddress.from_text(name)
            except ValueError:
                raise ValueError(f"{name!r} is not a recorded Model state address.") from None
            raise ValueError(f"{task_start(model, address).name} was not retained by this Evaluate.")
    mechanisms: list[tuple[SceneGeometryElement, MechanismPose | None]] = []

    @cache
    def model_problems():
        return inspect_model_signals(model, registry).problems

    def cause(detail: str, within: ModelAddress | None = None) -> SceneCause:
        scope = ()
        if within is not None:
            assert isinstance(within.element, ComponentElement)
            scope = (*within.composites, within.element.id)
        reference = next((
            problem.address for problem in model_problems()
            if problem.reason == detail and (problem.address == within or problem.address.composites[:len(scope)] == scope)
        ), None)
        return (SceneModelProblemCause(kind="model_problem", address=reference) if reference is not None
                else SceneGeometryMessage(kind="message", message=detail))

    def cannot_build(element: SceneGeometryElement, detail: str) -> SceneGeometryCannotBeBuilt:
        return SceneGeometryCannotBeBuilt(kind="geometry_cannot_be_built", cause=cause(detail, element.address))

    def visit(interior: GraphInterior, scope: tuple[str, ...]) -> None:
        for name, component in interior.components.items():
            path = (*scope, name)
            element = SceneGeometryElement(address=_component_address(path), name=component.name)
            pose = None
            problem = None
            try:
                if isinstance(component, LeafComponent):
                    pose = _prepare_portable_geometry(component, path, registry)
                elif isinstance(component.interior, GraphInterior):
                    visit(component.interior, path)
                    continue
                elif component.interior.physical_domain == "planar_multibody":
                    compiled, problem = _compile_planar(model, path, component.interior, registry)
                    if compiled is not None:
                        pose, _ = _prepare_native_geometry(compiled, path, component)
            except ValueError as error:
                problem = str(error)
            if problem is not None:
                element = element.model_copy(update={"diagnostic": cannot_build(element, problem)})
            if pose is not None or element.diagnostic is not None:
                mechanisms.append((element, pose))

    visit(model.interior, ())

    def put(frame: StudioSceneGeometryFrame, element: SceneGeometryElement, posed) -> None:
        geometry, anchors = posed
        frame.geometry[element.address.to_text()] = geometry
        frame.anchors.extend(anchors)

    recorded = request if isinstance(request, SceneRecordedRequest) else None
    values = recorded.poses if recorded is not None else (None if isinstance(planned, str) else planned,)
    frames = [StudioSceneGeometryFrame(geometry={}, anchors=[]) for _ in values]
    initial = StudioSceneGeometryFrame(geometry={}, anchors=[]) if recorded and recorded.initial_pose is not None else None
    elements: list[SceneGeometryElement] = []
    for element, pose in mechanisms:
        diagnostic = element.diagnostic
        if pose is not None and diagnostic is None:
            try:
                samples = [pose(sample) for sample in values]
            except _MissingState as error:
                label = task_start(model, error.address).name
                if recorded is not None:
                    diagnostic = SceneStateNotRetained(
                        kind="state_not_retained", message=f"{label} was not retained for this trial.",
                    )
                else:
                    diagnostic = cannot_build(element, f"The planned trial has no value for {label}.")
            except ValueError as error:
                diagnostic = cannot_build(element, str(error))
            else:
                for frame, sample in zip(frames, samples, strict=True):
                    put(frame, element, sample)
                if initial is not None:
                    try:
                        put(initial, element, pose(recorded.initial_pose))
                    except _MissingState:
                        pass
        if recorded is not None:
            elements.append(SceneRecordedElement(address=element.address, name=element.name, diagnostic=diagnostic))
        else:
            elements.append(element.model_copy(update={"diagnostic": diagnostic}))

    if isinstance(request, SceneRecordedRequest):
        return SceneRecorded(kind="recorded", elements=elements, frames=frames, initial=initial)
    if isinstance(request, ScenePlannedRequest):
        assert planned is not None
        if isinstance(planned, str):
            return SceneUnposed(kind="unposed", elements=elements, frame=frames[0], cause=cause(planned))
        return ScenePlanned(kind="planned", elements=elements, frame=frames[0])
    return SceneRest(kind="rest", elements=elements, frame=frames[0])

"""Verify dataset naming and laziness on authored sweep members."""

from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest

from feedbax.builtins.operations import aligned_velocity
from feedbax.builtins.summary_operations import SummaryParameters, summarize
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE, FieldDescriptor
from feedbax.contracts.dataset_readers import DatasetInputNames, omitted_field_errors
from feedbax.contracts.effective_success import Product
from feedbax.contracts.member_stack import (
    COMPARED_MEMBERS, PRESENTATION_MEMBERS, MemberFields, labelled_members, shared_member_fields,
    stack_layout,
)
from feedbax.contracts.project_sweep import Sweep, SweepCoordinate, SweepInputMember, expand_sweep
from feedbax.contracts.request_identity import decode_request, encode_request
from feedbax.contracts.request_refs import InputMember, ProductRef
from feedbax.contracts.request_specs import AnalysisRequestSpec, RenderRequestSpec
from feedbax.contracts.table_document import TableDocument
from feedbax.dataset import Dataset, Variable
from feedbax.dataset_sweep import dataset_entries, stack_dataset_members
from feedbax.host import memory
from feedbax.host.delivery import Delivery, Pinned, delivering
from feedbax.host.light_jobs import LightDelivery, LightOperation
from feedbax.host.light_worker import main
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import publish_dataset
from feedbax.persistence.effective_success import SuccessView, store_request
from tests.support.builtin_operations import PARAMETERS, _states
from tests.support.map_dims import _card, _plan
from tests.support.swept_analyze_readers import _definition


def _bound_members():
    sweep = Sweep.model_validate(
        {
            "axes": {
                "seed": {"path": "seed", "values": [1, 2**64 - 1]},
                "arm": {"values": {"second": {"label": "B"}, "first": {"label": "A"}}},
            }
        }
    )
    reads = []
    inputs = []
    for offset, row in enumerate(expand_sweep(sweep)):
        resident = Dataset.from_arrays(
            {
                "plant.position": Variable(
                    np.arange(6).reshape(2, 3) + 10 * offset, ("trial", "state_sample")
                )
            },
            coords={"trial": Variable(np.array(["left", "right"]), ("trial",))},
        )

        def load(name, index, source=resident, key=row.id):
            reads.append((key, name, index))
            return source.data(name, index)

        inputs.append(
            (
                SweepInputMember(key=row.id, coordinates=row.coordinates, label=row.label),
                Dataset.bind(
                    resident.descriptor, tensor_shapes={"plant.position": (2, 3)}, load_tensor=load
                ),
            )
        )
    return inputs, reads


def test_complete_sweep_keeps_axis_ids_values_and_selects_only_the_needed_member():
    inputs, reads = _bound_members()
    dataset = stack_dataset_members(inputs)

    assert reads == []
    assert dataset.descriptor.variables["plant.position"].dims == (
        "seed",
        "arm",
        "trial",
        "state_sample",
    )
    assert dataset.data("seed.value").dtype == np.uint64
    assert dataset.data("seed.value").tolist() == [1, 2**64 - 1]
    assert dataset.data("seed").tolist() == [
        inputs[0][0].coordinates["seed"].value_id,
        inputs[2][0].coordinates["seed"].value_id,
    ]
    assert dataset.data("arm").tolist() == ["second", "first"]
    assert dataset.data("arm.label").tolist() == ["B", "A"]
    assert dataset.data("member", (1, 0)).item() == inputs[2][0].key
    assert dataset.descriptor.coords["trial"].dims == ("trial",)
    assert dataset.data("trial").tolist() == ["left", "right"]

    np.testing.assert_array_equal(dataset.data("plant.position", (1, 0, 1)), [23, 24, 25])
    assert reads == [(inputs[2][0].key, "plant.position", (1,))]
    reads.clear()
    np.testing.assert_array_equal(
        dataset.select("plant.position", labels={"seed.value": 2**64 - 1, "arm": "second"}),
        [[20, 21, 22], [23, 24, 25]],
    )
    assert reads == [(inputs[2][0].key, "plant.position", ())]


def test_sparse_members_preserve_authored_order_and_structured_coordinate_values():
    inputs, _ = _bound_members()
    source = inputs[0][1]
    data = stack_dataset_members(
        [
            (
                SweepInputMember("row-b", {"condition": SweepCoordinate("b", "B", {"mass": 2})}),
                source,
            ),
            (
                SweepInputMember("row-a", {"condition": SweepCoordinate("a", None, {"mass": 1})}),
                source,
            ),
            (SweepInputMember("control"), source),
        ]
    )
    assert data.descriptor.variables["plant.position"].dims == ("member", "trial", "state_sample")
    assert data.data("member").tolist() == ["row-b", "row-a", "control"]
    assert data.data("condition").tolist() == ["b", "a", None]
    assert data.data("condition.label").tolist() == ["B", None, None]
    assert data.data("condition.value").tolist() == [{"mass": 2}, {"mass": 1}, None]


def test_stack_reads_shared_values_and_drops_missing_and_differently_shaped_fields():
    first = Dataset.from_arrays({
        "shared": Variable(np.array([2, 1]), ("trial",)),
        "only-first": Variable(np.array([1, 2, 3]), ("private",)),
        "different-width": Variable(np.array([3, 4]), ("component",)),
    })
    second = Dataset.from_arrays({
        "shared": Variable(np.array([8, 5]), ("trial",)),
        "different-width": Variable(np.array([4, 5, 6]), ("component",)),
    })

    stacked = stack_dataset_members([(SweepInputMember("first"), first), (SweepInputMember("second"), second)])

    assert stacked.descriptor.variables.keys() == {"shared"}
    assert stacked.descriptor.dimensions == {"member": 2, "trial": 2}
    np.testing.assert_array_equal(stacked.data("shared"), [[2, 1], [8, 5]])


@pytest.mark.parametrize(("attribute", "values", "kept"), [
    ("label", ("Force", "Load"), True),
    ("label", ("Force", None), True),
    ("inline_values", ((1.0, 2.0), (3.0, 4.0)), True),
    ("stack_kind", ("axis", None), True),
    ("units", ("N", "kN"), False),
    ("quantity", ("force", "load"), False),
    ("space", ("point", "free"), False),
    ("frame", ("world", "joint"), False),
    ("dtype", ("int", "float"), False),
])
def test_stack_compares_only_the_scientific_description(attribute, values, kept):
    """A name that differs must not hide a field, and a unit that differs must not merge one."""
    fields = [FieldDescriptor(dims=("trial",), dtype="float", units="N").model_copy(update={attribute: value})
              for value in values]
    for ordered in (fields, fields[::-1]):
        shared = shared_member_fields([MemberFields({}, {"load": field}) for field in ordered])
        assert ("load" in shared.coordinates, "load" in shared.omitted) == (kept, not kept)
        if kept:
            assert getattr(shared.coordinates["load"], attribute) is None
            continue
        reader = TableDocument(dataset="states", rows=["trial"], columns=[{"value": "load"}])
        names = DatasetInputNames(members={"a": "First run", "b": "Second run"}, fields={"load": "Load"})
        (problem,) = omitted_field_errors(reader, "states", {"trial"}, shared.omitted, ["a", "b"], names)
        assert problem.path == "columns.0.value"
        assert all(name in str(problem) for name in ("Load", "First run", "Second run"))


def test_every_descriptor_member_is_compared_or_presentation():
    """An unclassified member would be taken from the first row without comparing the others."""
    classified = (*COMPARED_MEMBERS, *PRESENTATION_MEMBERS)
    assert len(classified) == len(set(classified))
    assert FieldDescriptor.model_fields.keys() == set(classified)


def test_sweep_name_collision_and_conflicting_id_are_refused():
    inputs, _ = _bound_members()
    source = inputs[0][1]
    with pytest.raises(ValueError, match="collide.*trial"):
        stack_dataset_members(
            [(SweepInputMember("row", {"trial": SweepCoordinate("authored")}), source)]
        )
    with pytest.raises(ValueError, match="conflicting values"):
        stack_dataset_members(
            [
                (SweepInputMember("one", {"s": SweepCoordinate("same", value=1)}), source),
                (SweepInputMember("two", {"s": SweepCoordinate("same", value=True)}), source),
            ]
        )


def test_same_condition_models_stack_on_labels_and_share_equal_coordinates():
    reads = []

    def rollout(model, condition, offset):
        resident = Dataset.from_arrays(
            {"v": Variable((np.arange(6) + offset).reshape((1, 1, 2, 3)), (
                "checkpoint", "condition", "trial", "state_time",
            ), label=f"{model} velocity")},
            coords={
                "condition": Variable(np.asarray([condition]), ("condition",)),
                "trial": Variable(np.asarray(["right", "left"]), ("trial",), label=f"{model} trial"),
                "state_time": Variable(np.asarray([0., 0.1, 0.2]), ("state_time",)),
            },
            attrs={"state_lifetime": "trial", "source_graph_sha256": model},
        )

        def load(name, index):
            if name == "v":
                reads.append((model, condition))
            return resident.data(name, index)

        return Dataset.bind(
            resident.descriptor, tensor_shapes={"v": (1, 1, 2, 3), "state_time": (3,)},
            load_tensor=load,
        )

    def member(model, mass):
        return SweepInputMember(f"{model}-{mass}", {
            "source": SweepCoordinate("1"),
            "model": SweepCoordinate(model),
            "mass": SweepCoordinate(mass, value={"heavy": 2.0, "nominal": 1.0}[mass]),
        })

    inputs = [
        (member(model, mass), rollout(model, mass, 10 * index))
        for index, (model, mass) in enumerate(
            (model, mass) for model in ("2", "3") for mass in ("heavy", "nominal")
        )
    ]
    data = stack_dataset_members(inputs)
    assert reads == []
    assert data.descriptor.variables["v"].dims == ("model", "mass", "checkpoint", "condition", "trial", "state_time")
    assert data.descriptor.variables["v"].label is None
    assert data.data("model").tolist() == [2, 3]
    assert data.descriptor.coords["model"].dtype == "int"
    assert data.data("mass.value").tolist() == [2.0, 1.0]
    assert data.data("source").item() == 1
    assert data.descriptor.coords["trial"].dims == ("trial",)
    assert data.descriptor.coords["trial"].label is None
    assert data.descriptor.coords["condition"].dims == ("mass", "condition")
    assert data.data("condition").tolist() == [["heavy"], ["nominal"]]
    assert data.descriptor.attrs == {"state_lifetime": "trial"}
    assert data.descriptor.coords["source_graph_sha256"].dims == ("model",)
    assert data.data("source_graph_sha256").tolist() == ["2", "3"]
    np.testing.assert_array_equal(data.data("v", (1, 0, 0, 0, 1)), [23, 24, 25])
    assert reads == [("3", "heavy")]

    single = stack_dataset_members(inputs[:1])
    assert single.descriptor.variables["v"].dims == ("checkpoint", "condition", "trial", "state_time")
    assert single.descriptor.variables["v"].label == "2 velocity"
    assert single.descriptor.coords["trial"].label == "2 trial"
    assert single.data("model").item() == 2
    with pytest.raises(ValueError, match="collide.*condition"):
        stack_dataset_members([(SweepInputMember("one", {"condition": SweepCoordinate("x")}), inputs[0][1])])


def _table_of_two_sizes(tmp_path, monkeypatch, *, gone: str | None = None) -> dict:
    """Run a light job that tabulates a short and a long response, with the Store's bytes of the ``gone`` one
    deleted; the job's error."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    members, origins = [], {}
    for key, size in (("short", 2), ("long", 3)):
        saved = publish_dataset(store, Dataset.from_arrays(
            {"response": Variable(np.zeros(size), ("sample",))}, schema_id="fixture.response.v1",
        ))
        producer = store_request(store, encode_request(AnalysisRequestSpec(analysis_type=f"fixture.{key}"), {}))
        published = SuccessView(store).publish(producer, attempt=f"source-{key}", products={"data": (Product(
            name="data", content=saved.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
            descriptor={"descriptor_sha256": saved.descriptor_sha256},
        ),)})
        if key == gone:
            store.object_path(saved.object_ref).unlink()
        origins[producer.id] = published.ref.model_dump(mode="json")
        members.append(InputMember(key=key, reference=ProductRef(request_id=producer.id, role="data")))
    table = TableDocument.model_validate({"dataset": "data", "rows": ["member"], "columns": [{"value": "response"}]})
    delivery = LightDelivery(
        project_id="fixture", manifest_root=store.root,
        operations=(LightOperation(
            request=store_request(store, encode_request(RenderRequestSpec(document=table), {"data": tuple(members)})),
            input_names={"data": DatasetInputNames(
                members={"short": "Short test row", "long": "Long test row"}, fields={"response": "Test response"},
            )},
            produces={"table": True},
        ),),
    )
    payload, bindings, log = (tmp_path / name for name in ("delivery.json", "bindings.json", "events.jsonl"))
    payload.write_text(delivery.model_dump_json())
    bindings.write_text(json.dumps({"kind": "light", "model": None, "origins": origins}))
    log.touch()
    host_delivery = Delivery(
        "test-attempt", payload, log, tmp_path / "stop", tmp_path, tmp_path / "log",
        tmp_path / "frame.json", bound_inputs=Pinned(bindings, sha256(bindings.read_bytes()).hexdigest()),
    )

    monkeypatch.setattr(memory, "claim", lambda need, least, **_: memory.Grant(need))
    with delivering(host_delivery):
        assert main([]) == 1
    (error,) = [
        event["data"]["error"] for event in map(json.loads, log.read_text().splitlines()) if event["kind"] == "result"
    ]
    return error


def test_worker_names_a_field_omitted_because_its_size_differs(tmp_path, monkeypatch):
    """Plan may not know a size, so only the worker can tell a reader which rows differ."""
    error = _table_of_two_sizes(tmp_path, monkeypatch)
    assert error["code"] == "omitted_dataset_field"
    assert all(label in error["detail"] for label in ("Test response", "Short test row", "Long test row"))


def test_a_light_job_whose_input_bytes_are_gone_ends_unreadable_naming_the_output(tmp_path, monkeypatch):
    """Caught: a light job reading an input whose bytes left the Store ends with an exception's text."""
    error = _table_of_two_sizes(tmp_path, monkeypatch, gone="long")
    assert (error["code"], error["output"]) == ("output_unreadable", "data/data")
    assert error["producer"].startswith("analyze:")


def test_an_entry_carries_a_label_its_member_also_carries_once_and_refuses_another_value():
    def member(key, arm):
        return SweepInputMember(key, {"arm": SweepCoordinate(arm), "class": SweepCoordinate("low")})

    stacked = stack_dataset_members([
        (member(arm, arm), Dataset.from_arrays({"v": Variable(np.zeros(2), ("trial",))})) for arm in ("a", "b")
    ])
    entries = dataset_entries(SweepInputMember("outer", {"class": SweepCoordinate("low")}), stacked)
    assert [(entry.key, entry.coordinates["class"].value_id) for entry, _ in entries] == [
        ("outer/a", "low"), ("outer/b", "low"),
    ]
    with pytest.raises(ValueError, match="'class'"):
        dataset_entries(SweepInputMember("outer", {"class": SweepCoordinate("high")}), stacked)


def test_each_entry_of_a_stack_reads_its_own_members_arrays():
    members = [
        (SweepInputMember(arm, {"arm": SweepCoordinate(arm)}), Dataset.from_arrays({"v": Variable(base + np.arange(3.0), ("trial",))}))
        for arm, base in (("a", 0.0), ("b", 100.0))
    ]
    entries = dataset_entries(SweepInputMember("outer", {}), stack_dataset_members(members))
    for (_, entry), (_, source) in zip(entries, members, strict=True):
        np.testing.assert_array_equal(entry.data("v"), source.data("v"))


def _cells(scalars=None, dims=("trial",)):
    return Dataset.from_arrays(
        {"v": Variable(np.arange(2.0), dims)},
        coords={name: Variable(np.array(value), ()) for name, value in (scalars or {}).items()},
    )


def _arm(key, level, kind="low"):
    return SweepInputMember(key, {
        "arm": SweepCoordinate(key, key.upper()), "level": SweepCoordinate(f"level-{level}", value=level),
        "class": SweepCoordinate(kind, "Low"),
    })


@pytest.mark.parametrize("members", [
    [_arm("a", 0), _arm("b", 0.5)], [_arm("a", 0.5), _arm("b", 0.5)], [_arm("a", 0.5)],
], ids=["varying", "constant", "alone"])
@pytest.mark.parametrize("stated", [
    ("arm", "arm.label", "class", "class.label", "level", "level.value"), ("level.value",),
], ids=["all", "value"])
def test_a_scalar_coordinate_that_states_its_members_label_again_changes_nothing(members, stated):
    def values(member):
        at = member.coordinates
        return {
            "arm": at["arm"].value_id, "arm.label": at["arm"].label, "class": at["class"].value_id,
            "class.label": at["class"].label, "level": at["level"].value_id, "level.value": at["level"].value,
        }

    plain = stack_dataset_members([(member, _cells()) for member in members])
    carried = stack_dataset_members([
        (member, _cells({name: value for name, value in values(member).items() if name in stated})) for member in members
    ])
    assert carried.descriptor.to_json() == plain.descriptor.to_json()
    for name in ("v", *plain.descriptor.coords):
        np.testing.assert_array_equal(carried.data(name), plain.data(name))


def test_a_label_only_some_datasets_state_again_is_read_from_the_labels():
    table = TableDocument(dataset="data", rows=["member"], columns=[{"value": "class"}])
    stacked = stack_dataset_members(
        [(_arm("a", 0), _cells({"class": "low"})), (_arm("b", 0), _cells())], read=(table, "data", DatasetInputNames()),
    )
    assert stacked.data("class").item() == "low"


def test_a_scalar_coordinate_that_differs_from_its_members_label_is_refused():
    with pytest.raises(ValueError, match="'b'.*'class'.*'low'.*'high'"):
        stack_dataset_members([
            (_arm("a", 0), _cells({"class": "low"})), (_arm("b", 0), _cells({"class": "high"})),
        ])


def test_a_label_named_as_a_dimension_is_refused_naming_what_the_datasets_hold():
    with pytest.raises(ValueError, match="collide.*'level' is a dimension"):
        stack_dataset_members([(_arm(key, 0), _cells(dims=("level",))) for key in ("a", "b")])


def test_plan_and_worker_agree_on_rows_whose_outputs_keep_their_row_label():
    """A row that pools its members over the dimension their keys lie on keeps the label they share as a scalar."""
    definition = _definition(sweep=False)
    documents, steps = definition["documents"], definition["steps"]
    operations = documents["resp-analysis"]["payload"]["operations"]
    reader = documents["velocity-analysis"]["payload"]["operations"]["summarize"]
    operations["pool"] = deepcopy(reader) | {"inputs": {"dataset": {"element": "align", "product": "velocity"}}}
    operations["pool"]["params"]["over"] = ["trial", "member"]
    reader |= {"operation": "feedbax.select", "params": {"dimension": "condition", "selection": {"kind": "position"}}}
    steps["resp"]["sweep"] = {"axes": {"mass": {"label": "Mass", "values": {
        key: {"value": value, "patches": {"inputs.states": {"value": {"step": "conditions", "where": {"rule": f"mass={key}"}}}}}
        for key, value in (("nominal", 1.0), ("heavy", 2.0))
    }}}}
    steps["analyze"]["inputs"]["states"] = {"step": "resp", "element": "pool", "product": "summary"}
    plan = _plan(definition)

    def inputs(element):
        (members,) = decode_request(plan.requests[element.request_id], plan.documents.__getitem__).inputs.values()
        return labelled_members(members)

    pooled = {}
    for row in (row for row in plan.rows if row.key.step == "resp"):
        (align,), (pool,) = row.requests("align"), row.requests("pool")
        velocity = aligned_velocity(stack_dataset_members([(member, _states()[0]) for member in inputs(align)]), PARAMETERS)
        assert velocity.descriptor.coords["mass"].dims == ()
        pooled[row.key.row] = summarize(velocity, SummaryParameters.model_validate(operations["pool"]["params"]))
        assert "member" not in pooled[row.key.row].descriptor.coords and pool.datasets["summary"].coordinates["mass"].dims == ()

    (read,) = _card(plan).requests("summarize")
    (port,) = read.datasets.values()
    entries = [entry for member in inputs(read) for entry in dataset_entries(member, pooled[member.key])]
    stacked = stack_dataset_members(entries)
    assert stacked.descriptor.coords.keys() == port.coordinates.keys()
    assert stacked.descriptor.variables.keys() == port.variables.keys()
    for name, label in stack_layout(inputs(read)).fields().items():
        field = port.coordinates[name]
        assert stacked.descriptor.coords[name].dims == field.dims == label.dims, name
        if field.inline_values is not None:
            assert np.asarray(stacked.data(name)).ravel().tolist() == list(field.inline_values), name
    assert stacked.data("mass").tolist() == ["nominal", "heavy"]

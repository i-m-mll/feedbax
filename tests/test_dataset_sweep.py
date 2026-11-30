"""Verify dataset naming and laziness on authored sweep members."""

import numpy as np
import pytest

from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.dataset_readers import DatasetInputNames, omitted_field_errors
from feedbax.contracts.member_stack import COMPARED_MEMBERS, PRESENTATION_MEMBERS, MemberFields, shared_member_fields
from feedbax.contracts.project_sweep import Sweep, SweepCoordinate, SweepInputMember, expand_sweep
from feedbax.contracts.table_document import TableDocument
from feedbax.dataset import Dataset, Variable
from feedbax.dataset_sweep import stack_dataset_members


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
            expected = " / ".join(field.label for field in ordered) if attribute == "label" else None
            assert getattr(shared.coordinates["load"], attribute) == expected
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
            "source": SweepCoordinate("conditions"),
            "model": SweepCoordinate(model),
            "mass": SweepCoordinate(mass, value={"heavy": 2.0, "nominal": 1.0}[mass]),
        })

    inputs = [
        (member(model, mass), rollout(model, mass, 10 * index))
        for index, (model, mass) in enumerate(
            (model, mass) for model in ("fast", "slow") for mass in ("heavy", "nominal")
        )
    ]
    data = stack_dataset_members(inputs)
    assert reads == []
    assert data.descriptor.variables["v"].dims == ("model", "mass", "checkpoint", "condition", "trial", "state_time")
    assert data.descriptor.variables["v"].label == "fast velocity / slow velocity"
    assert data.data("model").tolist() == ["fast", "slow"]
    assert data.data("mass.value").tolist() == [2.0, 1.0]
    assert data.data("source").item() == "conditions"
    assert data.descriptor.coords["trial"].dims == ("trial",)
    assert data.descriptor.coords["trial"].label == "fast trial / slow trial"
    assert data.descriptor.coords["condition"].dims == ("mass", "condition")
    assert data.data("condition").tolist() == [["heavy"], ["nominal"]]
    assert data.descriptor.attrs == {"state_lifetime": "trial"}
    assert data.descriptor.coords["source_graph_sha256"].dims == ("model",)
    assert data.data("source_graph_sha256").tolist() == ["fast", "slow"]
    np.testing.assert_array_equal(data.data("v", (1, 0, 0, 0, 1)), [23, 24, 25])
    assert reads == [("slow", "heavy")]

    single = stack_dataset_members(inputs[:1])
    assert single.descriptor.variables["v"].dims == ("checkpoint", "condition", "trial", "state_time")
    assert single.descriptor.variables["v"].label == "fast velocity"
    assert single.descriptor.coords["trial"].label == "fast trial"
    assert single.data("model").item() == "fast"
    with pytest.raises(ValueError, match="collide.*condition"):
        stack_dataset_members([(SweepInputMember("one", {"condition": SweepCoordinate("x")}), inputs[0][1])])

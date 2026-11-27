"""Trial Set placements affect the producer's trials and never travel in its weights."""

import equinox as eqx
import jax.numpy as jnp

from feedbax.application.composition import application_python_tasks
from feedbax.component_registry import ComponentRegistry
from feedbax.compiler.set_fields import lower_trial_sets
from feedbax.contracts.project import RootDocument
from feedbax.contracts.project_sweep import TrialSetField
from feedbax.contracts.set_document import SET_DOCUMENT_SCHEMA_ID
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.host.model_checkpoint import ModelRestoreTarget, SemanticModelSlot, SemanticModelWriter
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.runtime._graph_key_schedule import model_initialization_key
from tests.test_document_train_pair import authored_documents, document_project


def curl_placement():
    authored = authored_documents()
    functions, _, task, objective = authored
    components = ComponentRegistry()
    raw = document_project(authored)
    model = StoredModelDocument.model_validate(raw["documents"]["reach-model"]["payload"]).lower(components)
    bank = RootDocument(label="Forces", schema=SET_DOCUMENT_SCHEMA_ID, payload={"entries": {
        "curl": {"label": "Curl", "differences": {
            "/interior/components/curl": {"value": {
                "kind": "leaf", "label": "Curl", "type": "feedbax.CurlField", "fields": {"active": True},
            }},
            "/interior/wires/curl-feedback": {"value": {
                "source": {"owner": "component", "component": "plant", "port": "effector"},
                "target": {"owner": "component", "component": "curl", "port": "effector"},
            }},
            "/interior/wires/plant-wire/attachments": {"value": {"push": {
                "kind": "intervention", "operation": "add", "operands": {"value": {
                    "kind": "wire", "source": {"owner": "component", "component": "curl", "port": "force"},
                }},
            }}},
        }},
    }})
    placement = TrialSetField.model_validate({"axis": {"set": "bank"}, "sampling": {"kind": "weighted"}})
    placed_model, placed_task, _ = lower_trial_sets(
        model, task, {"bank": placement}, {"bank": bank}.get, components, functions=functions,
    )

    def prepare(model, task):
        paired = compile_trial_execution(
            model, task, components, functions, python_tasks=application_python_tasks(),
            objective=objective, input_bindings={"task-input": "target_pos"},
            initialization_key=model_initialization_key(3),
        )
        assert isinstance(paired, PreparedTrialExecution), paired
        return paired.executable

    return components, prepare(model, task), prepare(placed_model, placed_task)


def test_curl_placement_publishes_the_ordinary_product_and_can_resume_exactly(tmp_path):
    components, product, placed = curl_placement()
    store = ImmutableArtifactBlobProvider(tmp_path)

    def publish(writer, template, root):
        graph = template.graph

        def kernel(model):
            return model.get_node(("wrapper", "controller", "cell")).cell.weight_ih

        result = eqx.tree_at(kernel, graph, jnp.full_like(kernel(graph), 0.125))
        checkpoint = writer.publish_to(
            store, (result,), templates=(graph,), replica_ids=("0",), root_id=root, root_kind="logical-ref",
        )
        return checkpoint, result

    ordinary_writer = SemanticModelWriter.for_graph(product.resolved.graph, store, components)
    placing_writer = SemanticModelWriter.for_graph(placed.resolved.graph, store, components)
    assert ordinary_writer is not None and placing_writer is not None
    placing_writer = placing_writer.with_product_template(product.resolved.graph, product.graph, components=components)
    ordinary, _ = publish(ordinary_writer, product, "ordinary")
    projected, trained = publish(placing_writer, placed, "placed")
    assert projected == ordinary
    slot = SemanticModelSlot.open_store(store, projected.tree, projected.encoding, components=components)
    resumed = slot.restore(product.graph, target=ModelRestoreTarget(placed.resolved.graph, placed.graph, {}))
    assert eqx.tree_equal(resumed, trained)

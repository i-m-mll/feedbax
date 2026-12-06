"""Label and order the metrics a Train method reports, as Studio charts them."""

from feedbax.builtins.training import supervised_gradient
from feedbax.contracts.expression_values import LiteralValue
from feedbax.contracts.objective_document import ObjectiveDocument, ObjectiveTerm
from feedbax.plugins.declarations import callable_declaration
from feedbax.training.methods import RegisteredTrainingMethod, undeclared_metrics


def _supervised() -> RegisteredTrainingMethod:
    declaration = callable_declaration(supervised_gradient)
    return RegisteredTrainingMethod(
        key="supervised", source=None, settings_model=declaration.settings_model, label=declaration.label,
        renamed_from=(), init=declaration.init, update=supervised_gradient, metrics=declaration.metrics,
    )


def _term(id: str, **fields) -> ObjectiveTerm:
    return ObjectiveTerm(id=id, measure=LiteralValue(value=1), **fields)


def test_term_metrics_follow_the_objective_with_one_entry_per_family():
    objective = ObjectiveDocument(id="objective", terms=(
        _term("zeta", name="Position"),
        _term("effort-0", name="Effort", family="effort"),
        _term("effort-1", name="Effort", family="effort"),
        _term("alpha", name="Hold"),
        _term("off", name="Unused", enabled=False),
    ))
    labels = _supervised().metric_labels(objective)

    assert [path for path, _ in labels] == [
        ("train_loss",),
        ("loss_terms", "zeta"), ("loss_terms", "effort"), ("loss_terms", "alpha"),
        ("grad_norm",),
        ("loss_term_coverage", "zeta"), ("loss_term_coverage", "effort"), ("loss_term_coverage", "alpha"),
    ]
    assert undeclared_metrics([path for path, _ in labels], [("train_loss",), ("loss_terms", "off"), ("extra",)]) == (
        ("loss_terms", "off"), ("extra",),
    )
    assert _supervised().metric_names == {"train_loss", "grad_norm"}

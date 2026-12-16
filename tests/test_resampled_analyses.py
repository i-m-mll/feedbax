"""Three of rlrmp3's resampled analyses composed from general operations, each run through `run_job` as one job: the
levels part of `spread.axis_split`, `costs.relative_change` and `responses.held_out_accuracy`. Their arithmetic is
copied below from rlrmp3, which is not imported."""

import hashlib
import time
import warnings
from collections.abc import Mapping

import numpy as np
import pytest

from feedbax.analysis.operation_inputs import dataset_port
from feedbax.builtins import resampling_operations
from feedbax.comparison import bounds_limit
from feedbax.builtins.resampling_operations import FITTING_COUNTS, HELD_OUT_COUNTS, RESAMPLE_COUNTS
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.effective_success import BoundMember
from feedbax.contracts.request_identity import DecodedRequest
from feedbax.contracts.request_refs import ALONE_KEY, InputMember, ProductRef
from feedbax.contracts.request_specs import AnalysisRequestSpec
from feedbax.dataset import Dataset, Variable
from feedbax.host import light_worker, memory
from feedbax.host.light_worker import JobStep, Made, run_job
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import dataset_member, open_stored_dataset, publish_dataset

DRAWS, SEED, CONFIDENCE = 2000, 0, 0.95


# ---------------------------------------------------------------- rlrmp3's arithmetic, copied


def _percentiles(samples: np.ndarray, quantiles: list[float]) -> np.ndarray:
    flat = samples.reshape(len(samples), -1)
    out = np.percentile(flat, quantiles, axis=0)
    if (missing := np.isnan(flat).any(0)).any():
        out[:, missing] = np.nanpercentile(flat[:, missing], quantiles, axis=0)
    return out.reshape(len(quantiles), *samples.shape[1:])


def _signed_root(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.sqrt(np.abs(values))


def _pair_variances(groups: list[np.ndarray]) -> np.ndarray:
    count = len(groups[0]) - 2
    pooled = 0
    for group in groups:
        rest = group.sum(0) - group[:, None] - group[None, :]
        squares = (group ** 2).sum(0) - group[:, None] ** 2 - group[None, :] ** 2
        pooled = pooled + (squares - rest ** 2 / count) / (count - 1)
    return pooled / len(groups)


def _cross_products(vectors: np.ndarray, weights: np.ndarray):
    gram = np.einsum("kic,ljc,ijc->kilj", vectors, vectors, weights, optimize=True)
    gram = gram * (1 - np.eye(vectors.shape[1]))[:, None, :]

    def products(counts: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            pairs = counts.sum(1) ** 2 - (counts ** 2).sum(1)
            found = np.einsum("bi,...kilj,bj->b...kl", counts, gram, counts, optimize=True)
            return found / pairs.reshape(-1, *(1,) * (found.ndim - 1))

    return products


def _network_statistics(products: np.ndarray, at: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    d, v, n, level = at["d"], at["v"], at["n"], at["level"][0]
    vv = products[:, v, v]
    with np.errstate(divide="ignore", invalid="ignore"):
        statistics = {}
        for prefix, (aa, av, scale) in {
            "": (products[:, d, d], products[:, d, v], vv),
            "training_": (products[:, n, n][:, :, None], products[:, n][:, :, v], vv[:, None]),
        }.items():
            along = av / scale
            statistics[f"{prefix}along"] = along
            statistics[f"{prefix}across"] = _signed_root(aa / scale - along ** 2)
            statistics[f"{prefix}along_share"] = av ** 2 / (aa * scale)
        positive = np.where(vv > 0, vv, np.nan)
        statistics["cosine"] = products[:, v][:, :, v] / np.sqrt(positive[:, :, None] * positive[:, None, :])
        own = products[:, level, level]
        statistics["reference_cosine"] = products[:, level][:, v] / np.sqrt(
            positive * np.where(own > 0, own, np.nan)[:, None])
        statistics["length_v"] = _signed_root(vv)
        statistics["length_d"] = _signed_root(products[:, d, d])
        statistics["length_n"] = _signed_root(products[:, n, n])
    return statistics


def _axis_split(reference: np.ndarray, networks: np.ndarray, later: np.ndarray, counts: np.ndarray) -> dict:
    """`axis_split` without a family, given its resample counts (resample, replicate) rather than its seed; every
    coordinate is kept."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        variances = _pair_variances([reference[:, 0], reference[:, 1], *later,
                                     *(networks[m, :, k] for m in range(len(networks)) for k in (0, 1))])
    diagonal = np.eye(len(reference), dtype=bool)
    weights = 1 / np.where(diagonal[..., None], 1.0, variances)
    parts = {"d": networks[:, :, 0] - reference[:, 0], "v": networks[:, :, 1] - networks[:, :, 0],
             "n": later - reference[:, 0], "level": (reference[:, 1] - reference[:, 0])[None]}
    at, start = {}, 0
    for name, part in parts.items():
        at[name] = np.arange(start, start + len(part))
        start += len(part)
    vectors = np.concatenate(list(parts.values()))
    products = _cross_products(vectors, weights)
    first = _network_statistics(products(np.ones((1, len(reference)))), at)
    samples = _network_statistics(products(counts), at)
    tail = 50 * (1 - CONFIDENCE)
    result = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for name, value in first.items():
            lower, upper = _percentiles(samples[name], [tail, 100 - tail])
            result[name] = {"value": value[0], "lower": lower, "upper": upper}
    return result


def _relative_change(base: np.ndarray, other: np.ndarray, counts: np.ndarray) -> dict:
    """`relative_change`, given its resample counts rather than its seed."""
    def statistic(b, o):
        return 100 * (o - b) / b

    weights = counts / base.shape[0]
    value = statistic(base.mean(0), other.mean(0))
    samples = statistic(weights @ base, weights @ other)
    tail = 50 * (1 - CONFIDENCE)
    lower, upper = _percentiles(samples, [tail, 100 - tail])
    return {"value": value, "lower": lower, "upper": upper}


def _held_out_accuracy(features: np.ndarray, sign: np.ndarray, folds: int, ridge: float) -> float:
    fold = np.empty(sign.shape, dtype=int)
    for value in (-1, 1):
        members = np.flatnonzero(sign == value)
        fold[members] = np.arange(members.size) % folds
    correct = 0
    for held in range(folds):
        train, test = fold != held, fold == held
        mean = features[train].mean(0)
        x = features[train] - mean
        scale = np.trace(x.T @ x) / x.shape[1]
        weights = np.linalg.solve(x.T @ x + ridge * max(scale, 1e-12) * np.eye(x.shape[1]),
                                  x.T @ (sign[train] - sign[train].mean()))
        prediction = (features[test] - mean) @ weights + sign[train].mean()
        correct += np.sum(np.sign(prediction) == sign[test]) + 0.5 * np.sum(prediction == 0)
    return correct / sign.size


def _rlrmp3_counts(replicates: int, draws: int, seed: int) -> np.ndarray:
    """`spread.resampled_replicates` as counts (resample, replicate)."""
    drawn = np.random.default_rng(seed).integers(0, replicates, (draws, replicates))
    counts = np.zeros((draws, replicates), dtype=np.int64)
    np.add.at(counts, (np.arange(draws)[:, None], drawn), 1)
    return counts


# ---------------------------------------------------------------- data


R, M, C, K, MEASURES = 10, 3, 400, 2, 2
"""Replicates, networks, coordinates, other checkpoints of the reference, and measures, a dimension `axis_split` is
applied to each member of."""


def _replicates() -> Variable:
    return Variable(np.asarray([f"r{index}" for index in range(R)]), ("replicate",), dtype="text")


def _cells(seed: int = 1) -> tuple[Dataset, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(MEASURES, M, C))
    reference = rng.normal(size=(MEASURES, R, 2, C)) * 0.5
    reference[:, :, 1] += 0.3 * direction[:, None, 0]
    networks = rng.normal(size=(MEASURES, M, R, 2, C)) * 0.5 + rng.normal(size=(MEASURES, M, 1, 1, C)) * 0.4
    networks[:, :, :, 1] += direction[:, :, None]
    later = reference[:, None, :, 0] + rng.normal(size=(MEASURES, K, R, C)) * 0.3
    arrays = {"reference": reference, "networks": networks, "later": later}
    return Dataset.from_arrays({
        "reference": Variable(reference, ("measure", "replicate", "level", "coordinate"), dtype="float"),
        "networks": Variable(networks, ("measure", "network", "replicate", "level", "coordinate"), dtype="float"),
        "later": Variable(later, ("measure", "training", "replicate", "coordinate"), dtype="float"),
    }, coords={
        "replicate": _replicates(),
        "network": Variable(np.asarray(["a", "b", "c"]), ("network",), dtype="text"),
    }, schema_id="tests.cells"), arrays


def _costs() -> tuple[Dataset, dict[str, np.ndarray]]:
    rng = np.random.default_rng(2)
    arrays = {"base": rng.normal(5, 1, size=(R, 7)), "other": rng.normal(6, 1, size=(R, 7))}
    return Dataset.from_arrays(
        {name: Variable(array, ("replicate", "cell"), dtype="float") for name, array in arrays.items()},
        coords={"replicate": _replicates()}, schema_id="tests.costs",
    ), arrays


TRIALS, UNITS, STEPS, FOLDS, RIDGE = 60, 12, 4, 5, 0.1


def _trials() -> tuple[Dataset, dict[str, np.ndarray]]:
    rng = np.random.default_rng(3)
    sign = np.where(rng.random(TRIALS) < 0.5, -1.0, 1.0)
    hidden = rng.normal(size=(STEPS, TRIALS, UNITS)) + 0.4 * sign[:, None] * rng.normal(size=(STEPS, 1, UNITS))
    return Dataset.from_arrays({
        "hidden": Variable(hidden, ("step", "trial", "unit"), dtype="float"),
        "target": Variable(sign, ("trial",), dtype="float"),
    }, coords={
        "trial": Variable(np.arange(TRIALS), ("trial",), dtype="int"),
        "sign": Variable(sign.astype(np.int64), ("trial",), dtype="int"),
    }, schema_id="tests.trials"), {
        "hidden": hidden, "sign": sign,
    }


def _draws(counts: np.ndarray) -> Dataset:
    """rlrmp3's counts as the counts coordinate a Resample's draw is taken from, after the data as observed."""
    observed = np.vstack([np.ones((1, counts.shape[1]), dtype=np.int64), counts])
    return Dataset.from_arrays({}, coords={
        "replicate": _replicates(),
        RESAMPLE_COUNTS: Variable(observed, ("resample", "replicate"), dtype="int", counts="replicate"),
    }, schema_id="tests.draws")


# ---------------------------------------------------------------- the compositions


type Source = str | tuple[str, str]
"""An edge dataset by name, or the output of a node: (node, output)."""
type Graph = dict[str, tuple[str, dict, dict[str, Source]]]
"""Each node's operation, settings and inputs by role."""


def _resample(draw: bool, seed: int, draws: int) -> tuple[str, dict, dict[str, Source]]:
    """Resample the vectors over the replicates: by its own draw, or taking rlrmp3's counts through ``draw``."""
    if draw:
        return "feedbax.resample", {"over": "replicate"}, {"dataset": ("vectors", "values"), "draw": "draws"}
    return "feedbax.resample", {"over": "replicate", "count": draws, "seed": seed}, {"dataset": ("vectors", "values")}


def _positive(name: str) -> str:
    return f"where({name} > 0, {name}, nan)"


def _root(name: str) -> str:
    return f"sign({name}) * sqrt(abs({name}))"


def axis_split_graph(*, draw: bool = False, seed: int = SEED, draws: int = DRAWS) -> Graph:
    """The levels part of `axis_split`. The scale is each coordinate's replicate variance without the pair, pooled
    over every group (both levels of the reference and of each network, and each other checkpoint), read from the
    data as observed; the vectors are resampled, and their cross-validated products divided by it."""
    groups = 2 + 2 * M + K
    dd, dv, vv, wv, ww = "product[0][0]", "product[0][1]", "product[1][1]", "product[2][1]", "product[2][2]"
    nn, nv, tv = "product[0][0]", "product[0][1]", "product[1][1]"
    return {
        "vectors": ("feedbax.compute", {"shape": ["level"], "values": {
            "d": "networks[0] - reference[0]", "v": "networks[1] - networks[0]",
            "n": "later - reference[0]", "w": "reference[1] - reference[0]",
        }}, {"dataset": "cells"}),
        "variance": ("feedbax.variance_without_pair", {"over": "replicate", "pair": "pair", "ddof": 1},
                     {"dataset": "cells"}),
        "groups": ("feedbax.summarize", {"variable": "variance", "over": ["level", "network", "training"], "ddof": 0},
                   {"dataset": ("variance", "variance")}),
        "scale": ("feedbax.compute", {"shape": ["variable"], "values": {
            "scale": f"(2 * mean[0] + {2 * M} * mean[1] + {K} * mean[2]) / {groups}",
        }}, {"dataset": ("groups", "summary")}),
        "resampled": _resample(draw, seed, draws),
        "product": ("feedbax.cross_validated_product", {
            "unit": "replicate", "over": "coordinate", "variables": ["d", "v", "w"], "pair": "pair",
        }, {"dataset": ("resampled", "resampled"), "scale": ("scale", "values")}),
        "training_product": ("feedbax.cross_validated_product", {
            "unit": "replicate", "over": "coordinate", "variables": ["n", "v"], "pair": "pair",
        }, {"dataset": ("resampled", "resampled"), "scale": ("scale", "values")}),
        "level_product": ("feedbax.cross_validated_product", {
            "unit": "replicate", "over": "coordinate", "variables": ["v"], "between": ["network"], "pair": "pair",
        }, {"dataset": ("resampled", "resampled"), "scale": ("scale", "values")}),
        "statistics": ("feedbax.compute", {"shape": ["variable", "variable_b"], "values": {
            "along": f"{dv} / {vv}",
            "across": _root(f"({dd} / {vv} - ({dv} / {vv}) ** 2)"),
            "along_share": f"{dv} ** 2 / ({dd} * {vv})",
            "length_v": _root(vv),
            "length_d": _root(dd),
            "reference_cosine": f"{wv} / sqrt({_positive(vv)} * {_positive(ww)})",
        }}, {"dataset": ("product", "product")}),
        "training_statistics": ("feedbax.compute", {"shape": ["variable", "variable_b"], "values": {
            "training_along": f"{nv} / {tv}",
            "training_across": _root(f"({nn} / {tv} - ({nv} / {tv}) ** 2)"),
            "training_along_share": f"{nv} ** 2 / ({nn} * {tv})",
            "length_n": _root(nn),
        }}, {"dataset": ("training_product", "product")}),
        "diagonal": ("feedbax.compute", {"values": {"diagonal": "where(network == network_b, product, 0)"}},
                     {"dataset": ("level_product", "product")}),
        "rows": ("feedbax.summarize", {"variable": "diagonal", "over": ["network_b"], "ddof": 0},
                 {"dataset": ("diagonal", "values")}),
        "columns": ("feedbax.summarize", {"variable": "diagonal", "over": ["network"], "ddof": 0},
                    {"dataset": ("diagonal", "values")}),
        "cosine": ("feedbax.compute", {
            "values": {"cosine": f"product / sqrt({_positive(f'{M} * row')} * {_positive(f'{M} * column')})"},
            "names": {"row": {"input": "rows", "variable": "mean"}, "column": {"input": "columns", "variable": "mean"}},
        }, {"dataset": ("level_product", "product"), "rows": ("rows", "summary"), "columns": ("columns", "summary")}),
        "statistics_interval": ("feedbax.interval", {}, {"dataset": ("statistics", "values")}),
        "training_interval": ("feedbax.interval", {}, {"dataset": ("training_statistics", "values")}),
        "cosine_interval": ("feedbax.interval", {}, {"dataset": ("cosine", "values")}),
    }


def relative_change_graph(*, draw: bool = False, seed: int = SEED, draws: int = DRAWS) -> Graph:
    """`relative_change`: one Resample over both arrays, a joint draw; the means; the change; its interval."""
    resampled = _resample(draw, seed, draws)
    return {
        "resampled": (resampled[0], resampled[1], resampled[2] | {"dataset": "costs"}),
        "means": ("feedbax.summarize", {"over": ["replicate"], "ddof": 0}, {"dataset": ("resampled", "resampled")}),
        "change": ("feedbax.compute", {"shape": ["variable"], "values": {
            "change": "100 * (mean[1] - mean[0]) / mean[0]",
        }}, {"dataset": ("means", "summary")}),
        "change_interval": ("feedbax.interval", {}, {"dataset": ("change", "values")}),
    }


def held_out_accuracy_graph() -> Graph:
    """`held_out_accuracy` at each step: folds dealt within each sign; a ridge map fitted on each fold's fitting part
    by its counts; each trial predicted by each fold's map, and its correctness averaged over the held-out part."""
    return {
        "split": ("feedbax.split", {"over": "trial", "folds": FOLDS, "strata": "sign"}, {"dataset": "trials"}),
        "fit": ("feedbax.fit", {
            "y": "target", "x": "hidden", "over": "trial", "method": "ridge", "features": "unit", "penalty": RIDGE,
        }, {"dataset": ("split", "fitting")}),
        "predicted": ("feedbax.compute", {"shape": ["unit"], "values": {
            "prediction": "dot(hidden, coefficients) + intercept",
            "correct": "where(held > 0, where(sign(prediction) == target, 1, 0) + where(prediction == 0, 0.5, 0), nan)",
        }, "names": {
            "coefficients": {"input": "fit", "variable": "coefficients"},
            "intercept": {"input": "fit", "variable": "intercept"},
            "held": {"input": "held", "variable": HELD_OUT_COUNTS},
        }}, {"dataset": "trials", "fit": ("fit", "fit"), "held": ("split", "held_out")}),
        "accuracy": ("feedbax.summarize", {"variable": "correct", "over": ["fold", "trial"], "ddof": 0},
                     {"dataset": ("predicted", "values")}),
    }


# ---------------------------------------------------------------- one job


def _request(name: str) -> str:
    return f"analyze:{hashlib.sha256(name.encode()).hexdigest()}"


def _edge(name: str) -> ProductRef:
    return ProductRef(request_id=f"evaluate:{hashlib.sha256(name.encode()).hexdigest()}", role="dataset")


def _publish(store: ImmutableArtifactBlobProvider, dataset: Dataset) -> BoundMember:
    stored = publish_dataset(store, dataset)
    return BoundMember(
        key=ALONE_KEY, content=stored.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
        descriptor={"descriptor_sha256": stored.descriptor_sha256},
    )


def _steps(store: ImmutableArtifactBlobProvider, graph: Graph, edges: Mapping[str, Dataset], kept: set[str]) -> list[JobStep]:
    published = {name: _publish(store, dataset) for name, dataset in edges.items()}
    operations = light_worker.operation_application().operations
    steps = []
    for name, (key, settings, inputs) in graph.items():
        operation = operations.resolve(key)
        params = operation.value.parameter_model.model_validate(settings).model_dump(mode="json")
        refs = {
            role: _edge(source) if isinstance(source, str) else ProductRef(request_id=_request(source[0]), role=source[1])
            for role, source in inputs.items()
        }
        decoded = DecodedRequest("analyze", AnalysisRequestSpec(analysis_type=key, params=params), {
            role: (InputMember(reference=ref),) for role, ref in refs.items()
        }, _request(name))
        bound = {role: (published[source],) for role, source in inputs.items() if isinstance(source, str)}
        produces = {output: True if name in kept else None for output in operation.value.definition.outputs}
        steps.append(JobStep(decoded, operation, bound, produces))
    return steps


def _no_scratch():
    raise AssertionError("Every output this job hands out is kept.")


_ORDER = ("variable", "measure", "step", "training", "network", "network_b", "fold", "trial")
"""The order of dimensions in rlrmp3's results; a result read from a job is put in it."""


def _run(
    tmp_path, graph: Graph, edges: Mapping[str, Dataset], kept: set[str], attempt: str = "whole",
) -> dict[str, dict[str, np.ndarray]]:
    """Run ``graph`` as one job, and read each output it hands out; none has the draws."""
    store = ImmutableArtifactBlobProvider(tmp_path / attempt)
    outcomes = run_job(store, _steps(store, graph, edges, kept), attempt, scratch=_no_scratch)
    results = {}
    for name in graph:
        outcome = outcomes.get(_request(name))
        if name not in kept:
            assert outcome is None or (isinstance(outcome, Made) and not any(outcome.products.values())), name
            continue
        assert isinstance(outcome, Made), (name, outcome)
        results[name] = {}
        for (product,) in outcome.products.values():
            member = BoundMember(key=ALONE_KEY, content=product.content, descriptor=product.descriptor)
            with open_stored_dataset(store, dataset_member(member)) as dataset:
                descriptor = dataset.descriptor
                assert "resample" not in descriptor.dimensions, name
                for key in (*descriptor.variables, *descriptor.coords):
                    dims = (descriptor.variables.get(key) or descriptor.coords[key]).dims
                    order = sorted(range(len(dims)), key=lambda axis: _ORDER.index(dims[axis]) if dims[axis] in _ORDER else len(_ORDER))
                    results[name][key] = np.asarray(dataset.data(key)).transpose(order)
    return results


_AXIS_KEPT = {"statistics_interval", "training_interval", "cosine_interval"}
_STATISTICS = ("along", "across", "along_share", "length_v", "length_d", "reference_cosine")
_TRAINING = ("training_along", "training_across", "training_along_share", "length_n")


def _axis_results(results: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, np.ndarray]]:
    """Each statistic's value and bounds, (measure, ...) in rlrmp3's order of its other dimensions."""
    found = {}
    for name, names in (("statistics_interval", _STATISTICS), ("training_interval", _TRAINING)):
        interval = results[name]
        for index, statistic in enumerate(interval["variable"]):
            assert statistic == names[index]
            found[statistic] = {part: interval[part][index] for part in ("value", "lower", "upper")}
    found["cosine"] = {part: results["cosine_interval"][part] for part in ("value", "lower", "upper")}
    found["length_n"] = {part: array[..., 0] for part, array in found["length_n"].items()}
    return found


def _axis_expected(arrays: Mapping[str, np.ndarray], counts: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    per_measure = [
        _axis_split(arrays["reference"][m], arrays["networks"][m], arrays["later"][m], counts) for m in range(MEASURES)
    ]
    return {
        name: {part: np.stack([each[name][part] for each in per_measure]) for part in ("value", "lower", "upper")}
        for name in per_measure[0]
    }


def _compared(found: Mapping[str, Mapping[str, np.ndarray]], expected: Mapping[str, Mapping[str, np.ndarray]]) -> None:
    assert found.keys() == expected.keys()
    for name, parts in expected.items():
        for part, array in parts.items():
            np.testing.assert_allclose(found[name][part], array, rtol=0, atol=1e-12, err_msg=f"{name} {part}")


def _within_draws(found: Mapping[str, np.ndarray], expected: Mapping[str, np.ndarray], draws: int) -> None:
    """The observed value equal, and each bound within `bounds_limit` of the intervals' mean width. A cell whose
    width is rounding error, such as a vector's cosine with itself, agrees at the tolerance of an equal value."""
    np.testing.assert_allclose(found["value"], expected["value"], rtol=0, atol=1e-12)
    width = ((found["upper"] - found["lower"]) + (expected["upper"] - expected["lower"])) / 2
    zero = width <= 1e-12 * np.nanmax(np.abs(expected["value"]))
    measured = np.isfinite(width) & ~zero
    for part in ("lower", "upper"):
        np.testing.assert_array_equal(np.isnan(found[part]), np.isnan(expected[part]))
        np.testing.assert_allclose(found[part][zero], expected[part][zero], rtol=0, atol=1e-12)
        difference = np.abs(found[part] - expected[part])[measured]
        assert np.all(difference <= bounds_limit(draws) * width[measured]), part


# ---------------------------------------------------------------- 1 and 2: the arithmetic


def test_axis_split_given_rlrmp3s_counts_equals_its_arithmetic(tmp_path):
    """Caught: a scale pooled other than over every group, taken from resampled data, or applied to the wrong pair; a
    replicate's product with itself counted; a statistic read from the wrong products; or bounds over other draws."""
    cells, arrays = _cells()
    counts = _rlrmp3_counts(R, DRAWS, SEED)
    results = _run(tmp_path, axis_split_graph(draw=True), {"cells": cells, "draws": _draws(counts)}, _AXIS_KEPT)
    _compared(_axis_results(results), _axis_expected(arrays, counts))


def test_relative_change_given_rlrmp3s_counts_equals_its_arithmetic(tmp_path):
    """Caught: the two arrays drawn apart, a ratio of draws rather than of means, or the observed value among the
    draws."""
    costs, arrays = _costs()
    counts = _rlrmp3_counts(R, DRAWS, SEED)
    results = _run(tmp_path, relative_change_graph(draw=True), {"costs": costs, "draws": _draws(counts)}, {"change_interval"})
    found = {part: results["change_interval"][part] for part in ("value", "lower", "upper")}
    _compared({"change": found}, {"change": _relative_change(arrays["base"], arrays["other"], counts)})


def test_held_out_accuracy_equals_its_arithmetic_holding_out_each_trial_once_by_counts(tmp_path, monkeypatch):
    """Caught: folds dealt across signs, a fold's held-out trials in its fit, a trial held out twice or never, or a
    fit that gathers trials rather than weighing them."""
    trials, arrays = _trials()

    def gathered(*_, **__):
        raise AssertionError("A trial was copied.")

    monkeypatch.setattr(light_worker, "_drawn", gathered)
    results = _run(tmp_path, held_out_accuracy_graph(), {"trials": trials}, {"split", "accuracy"})
    expected = [_held_out_accuracy(arrays["hidden"][step], arrays["sign"], FOLDS, RIDGE) for step in range(STEPS)]
    np.testing.assert_allclose(results["accuracy"]["mean"], expected, rtol=0, atol=1e-12)
    held, fitting = results["split"][HELD_OUT_COUNTS], results["split"][FITTING_COUNTS]
    assert set(np.unique(held)) == set(np.unique(fitting)) == {0, 1}
    np.testing.assert_array_equal(held.sum(axis=0), 1)
    np.testing.assert_array_equal(held + fitting, 1)


@pytest.mark.parametrize("seed", [1, 2])
def test_with_resamples_own_draw_the_values_are_equal_and_the_bounds_agree_within_the_draws(tmp_path, seed):
    """Caught: an observed value that depends on the draw, or bounds farther from rlrmp3's than Monte Carlo error."""
    cells, arrays = _cells()
    results = _run(tmp_path / "axis", axis_split_graph(seed=seed), {"cells": cells}, _AXIS_KEPT)
    found, expected = _axis_results(results), _axis_expected(arrays, _rlrmp3_counts(R, DRAWS, SEED))
    for name in expected:
        _within_draws(found[name], expected[name], DRAWS)
    costs, arrays = _costs()
    results = _run(tmp_path / "costs", relative_change_graph(seed=seed), {"costs": costs}, {"change_interval"})
    _within_draws(results["change_interval"], _relative_change(arrays["base"], arrays["other"], _rlrmp3_counts(R, DRAWS, SEED)), DRAWS)


# ---------------------------------------------------------------- 4 and 5: one job, and what is not resampled


@pytest.mark.parametrize("analysis", ["axis_split", "relative_change", "held_out_accuracy"])
def test_each_composition_cut_into_blocks_below_its_peak_equals_it_whole(tmp_path, monkeypatch, analysis):
    """Caught: a job cut along the draws, the resampled replicates or the folds' trials; a block whose result
    differs; or an operation the job cannot cut along."""
    graph, edges, kept = {
        "axis_split": lambda: (axis_split_graph(), {"cells": _cells()[0]}, _AXIS_KEPT),
        "relative_change": lambda: (relative_change_graph(), {"costs": _costs()[0]}, {"change_interval"}),
        "held_out_accuracy": lambda: (held_out_accuracy_graph(), {"trials": _trials()[0]}, {"accuracy"}),
    }[analysis]()
    whole = _run(tmp_path, graph, edges, kept)
    cut_along = []
    take = light_worker._take

    def taking(dataset, dimension, span):
        cut_along.append(dimension)
        return take(dataset, dimension, span)

    claims = []

    def claim(need, least, **_):
        claims.append((need, least))
        return memory.Grant(least)

    monkeypatch.setattr(light_worker, "_take", taking)
    monkeypatch.setattr(memory, "claim", claim)
    cut = _run(tmp_path, graph, edges, kept, attempt="cut")
    (need, least), = claims
    assert need > least
    assert cut_along and set(cut_along) <= {"measure", "cell", "step"}
    for name, arrays in whole.items():
        for key, array in arrays.items():
            np.testing.assert_array_equal(cut[name][key], array, err_msg=f"{name} {key}")


def _port(key: str, settings: dict, inputs: Mapping) -> object:
    operation = light_worker.operation_application().operations.resolve(key).value
    return operation.resolve_output(dict(inputs), operation.parameter_model.model_validate(settings))


def test_axis_splits_scale_wired_after_the_resample_is_refused_at_plan():
    """Caught: a scale computed per draw of gathered replicates, so that the units of every draw differ and its pairs
    are draws rather than the replicates named."""
    cells, _ = _cells()
    graph = axis_split_graph()
    source = dataset_port(cells, selected=tuple(cells.descriptor.variables))
    key, settings, _ = graph["vectors"]
    vectors = _port(key, settings, {"dataset": source})
    key, settings, _ = graph["resampled"]
    resampled = _port(key, settings, {"dataset": vectors})
    key, settings, _ = graph["variance"]
    assert not isinstance(_port(key, settings, {"dataset": source}), tuple)
    refused = _port(key, settings, {"dataset": resampled})
    assert isinstance(refused, tuple) and refused[0].loc == ("inputs", "dataset")


# ---------------------------------------------------------------- 3: time


@pytest.mark.timed("the composition and rlrmp3's arithmetic each really compute 20,000 resamples")
def test_time_at_twenty_thousand_resamples(tmp_path, monkeypatch):
    """Caught: a composition that gathers replicates per draw, forms the pair products per draw, or computes
    statistics nothing reads, any of which costs many times rlrmp3's function. Measured floor, warm, on a loaded
    machine: the whole job 0.11 s, a tenth of it in percentiles, against 0.16 s for the arithmetic."""
    draws = 20_000
    cells, arrays = _cells()
    single = Dataset.from_arrays(
        {name: Variable(np.asarray(cells.data(name))[:1], cells.descriptor.variables[name].dims, dtype="float")
         for name in cells.descriptor.variables},
        coords={name: Variable(np.asarray(cells.data(name)), cells.descriptor.coords[name].dims, dtype="text")
                for name in cells.descriptor.coords}, schema_id="tests.cells",
    )
    counts = _rlrmp3_counts(R, draws, SEED)
    start = time.perf_counter()
    _axis_split(arrays["reference"][0], arrays["networks"][0], arrays["later"][0], counts)
    function = time.perf_counter() - start
    spent = [0.0]
    bounds = resampling_operations._bounds

    def timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            return bounds(*args, **kwargs)
        finally:
            spent[0] += time.perf_counter() - start

    _run(tmp_path / "warm", axis_split_graph(draws=200), {"cells": single}, _AXIS_KEPT)
    monkeypatch.setattr(resampling_operations, "_bounds", timed)
    start = time.perf_counter()
    _run(tmp_path, axis_split_graph(draws=draws), {"cells": single}, _AXIS_KEPT)
    composed = time.perf_counter() - start
    print(f"\naxis_split levels part, {draws} resamples, {R} replicates x {C} coordinates: composition {composed:.3f} s "
          f"({spent[0] / composed:.0%} in percentiles), rlrmp3's arithmetic {function:.3f} s")
    assert composed < 2 * function

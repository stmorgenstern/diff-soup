"""Linked experiments: a lane driven by another lane's solved series, with the derivative carried.

The source experiment produces an output (``inf.Output``) and two driven
experiments read it into a fixed signal of their model (``inf.Link``). The
lowered study solves the source first, then the driven experiments on its output;
the Gauss-Newton gradient carries the source's shared rate into the driven lanes
by the chain rule. Each claim holds for the study whose driven model declares the
source's rate as an inert placeholder and for the study of ``reads="declared"``
whose driven model does not declare it: there the link adds the rate to the
driven lanes' narrow points.

A link into a driven experiment's initial state starts it from the source's state
at one time: each history, from its fitted start, is solved once, and its
continuation starts where it ends, its derivative in that start carried through
the link.
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

import diff_soup as ds
from diff_soup.optimization import inference as inf
from tests.support.links import (
    LINK_TIMES,
    START,
    STARTS,
    STARTS_POINT,
    TRUE_POINT,
    continuation_experiment,
    driven_alone,
    driven_experiment,
    history_experiment,
    linked_recipes,
    linked_starts,
    linked_study,
    source_experiment,
    starts_study,
)

#: The point every derivative check is made at, away from the truth.
POINT = np.asarray([0.7, 0.5, 1.1, 1.0])


@pytest.fixture(scope="module")
def recipes():
    return linked_recipes("public_links")


def _lowered(variant: str):
    """The linked study of exact data: driven models with the placeholder, or without it."""
    placeholder = variant == "placeholder"
    recipes = linked_recipes(f"public_links_{variant}", placeholder=placeholder)
    study = ds.lower(linked_study(recipes, reads="all" if placeholder else "declared"))
    study.prepare(modes=("value", "blocks", "gradient", "frozen"))
    return study


@pytest.fixture(scope="module", params=("placeholder", "declared"))
def lowered(request):
    """The linked study of each variant, lowered once."""
    return _lowered(request.param)


def _five_point(values: np.ndarray, step: float) -> np.ndarray:
    """The five-point central difference from the costs at x + h, x - h, x + 2h, x - 2h per column."""
    n = values.shape[0] // 4
    plus, minus, plus2, minus2 = (values[k * n : (k + 1) * n] for k in range(4))
    return (8.0 * (plus - minus) - (plus2 - minus2)) / (12.0 * step)


def test_the_gauss_newton_gradient_of_a_linked_study_matches_central_differences(lowered):
    """The blocks gradient J^T r, with the source's rate carried into the driven lanes through
    the link, matches the five-point central difference of the value cost in every column."""
    _, gradient, _, failed = lowered.gauss_newton_fn(POINT)
    step = 4e-3
    eye = np.eye(POINT.size)
    shifts = np.concatenate([POINT + step * eye, POINT - step * eye])
    shifts = np.concatenate([shifts, POINT + 2 * step * eye, POINT - 2 * step * eye])
    reference = _five_point(lowered.value_and_gradient(shifts).values, step)
    assert failed == 0
    # measured 1.3e-7 relative (column b of c2), CPU 2026-11-20, pytest
    # tests/public_api/test_links.py
    np.testing.assert_allclose(np.asarray(gradient), reference, rtol=1e-6, atol=1e-6)


def test_a_driven_lane_reads_the_source_rate_its_model_does_not_declare():
    """Under reads="declared" the link adds the source's rate to the narrow point of the driven
    lanes, whose model does not declare it: their width is that of the placeholder study's, and
    the cost, the gradient and the Gauss-Newton matrix equal the placeholder study's."""
    declared, placeholder = _lowered("declared"), _lowered("placeholder")
    widths = [{b.lanes: b.width for b in study.plan().buckets} for study in (declared, placeholder)]
    blocks = [study.gauss_newton_fn(POINT)[:3] for study in (declared, placeholder)]
    assert widths[0] == widths[1] == {("source",): 2, ("c1", "c2"): 2}
    for got, expected in zip(*blocks):
        # measured 1.3e-15 relative (the matrix), CPU 2026-11-20, pytest
        # tests/public_api/test_links.py
        np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=1e-12, atol=1e-9)


def test_the_gradient_mode_equals_the_blocks_gradient(lowered):
    """value_and_gradient (the gradient mode) carries the link as the blocks mode does."""
    _, blocks, _, _ = lowered.gauss_newton_fn(POINT)
    gradient = lowered.value_and_gradient(POINT).gradients[0]
    np.testing.assert_array_equal(np.asarray(gradient), np.asarray(blocks))


def test_a_driven_lane_equals_a_separate_solve_on_the_source_output(recipes, lowered):
    """The driven lane's cost and b-gradient at a point equal those of the driven experiment
    alone, its signal built with the source's output at that point. They agree to the solver's
    tolerance: the linked lane also carries the source's rate as a tangent, which the step
    control of its forward-mode solve sees."""
    results = lowered.value_and_gradient(POINT).results
    values = np.asarray(results.outputs["source"][0][0])
    position = results.lane_ids.index("c1")
    model = driven_alone(recipes, values)
    alone = driven_experiment(recipes, "c1", model=model, links=(), parameters=None)
    study = ds.lower(inf.Study((alone,), parameters=ds.ParameterSet(shared=(recipes.a, recipes.b))))
    study.prepare(modes=("gradient",))
    other = study.value_and_gradient(POINT[[0, 2]]).results
    assert values.shape == LINK_TIMES.shape
    linked = (results.cost[0, position], results.gradient[0, position, 1])
    # measured 1.3e-10 relative (the solver's rtol is 1e-10), CPU 2026-11-20, pytest
    # tests/public_api/test_links.py
    np.testing.assert_allclose(linked, (other.cost[0, 0], other.gradient[0, 0, 1]), rtol=1e-8)


@pytest.mark.parametrize("nested_at", [None, "cell"], ids=["joint", "nested"])
def test_trust_region_fits_recover_the_source_and_driven_rates(lowered, nested_at):
    """From a wrong start, the joint and the nested TrustRegion fits of exact data recover the
    source's rate and each cell's rate; the source cell's inert rate stays where it started.
    The nested fit's polish steps on the frozen Jacobians of the cells' lanes, its source solved
    again at every request of a cell's lanes."""
    fit = inf.optsolve(
        lowered.with_start(START),
        inf.TrustRegion(max_steps=40, nested_at=nested_at),
        diagnostics=False,
    )
    # measured 2.7e-9 relative (nested, b of c1), CPU 2026-11-20, pytest
    # tests/public_api/test_links.py
    np.testing.assert_allclose(np.asarray(fit.params), TRUE_POINT, rtol=1e-6)


def test_a_failed_source_fails_the_lanes_it_drives(recipes):
    """A source whose output is not finite at a point fails there, and so does every lane it
    drives, with the source's kind; at another point every lane solves."""
    study = ds.lower(linked_study(recipes, observe=lambda state: jnp.log(jnp.mean(state) - 0.3)))
    study.prepare(modes=("gradient",))
    solved = study.value_and_gradient(np.asarray([0.3, 0.5, 1.1, 1.0]))
    failed = study.value_and_gradient(POINT)
    assert not solved.failures
    assert {(entry["lane"], entry["kind"]) for entry in failed.failures} == {
        ("source", "not_finite"),
        ("c1", "not_finite"),
        ("c2", "not_finite"),
    }


def _with(recipes, change):
    """The study with one experiment changed by ``change(experiments)``."""
    experiments = list(linked_study(recipes).experiments)
    change(experiments)
    hierarchy = inf.Hierarchy(levels=("cell",), shared=(recipes.a,), per={"cell": (recipes.b,)})
    return inf.Study(tuple(experiments), parameters=hierarchy)


def _relink(index, **link):
    def change(experiments):
        given = {"source": "source", "output": "y", "into": "y"} | link
        experiments[index] = dataclasses.replace(experiments[index], links=(inf.Link(**given),))

    return change


def _source_output(times):
    def change(experiments):
        output = inf.Output("y", times=times, observe=lambda state: jnp.mean(state))
        experiments[0] = dataclasses.replace(experiments[0], outputs=(output,))

    return change


def _chained(experiments):
    output = inf.Output("w", times=LINK_TIMES, observe=lambda state: jnp.mean(state))
    experiments[1] = dataclasses.replace(experiments[1], outputs=(output,))
    experiments[2] = dataclasses.replace(
        experiments[2], links=(inf.Link(source="c1", output="w", into="y"),)
    )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (_relink(1, source="nowhere"), "which is not in the study"),
        (_relink(1, output="v"), r"declares the outputs \['y'\]"),
        (_relink(1, source="c1"), "to its own output"),
        (_source_output(LINK_TIMES[:5]), "has 5 times"),
        (_chained, "links have one level"),
    ],
    ids=["unknown-source", "unknown-output", "own-output", "values-length", "two-levels"],
)
def test_a_study_refuses_links_that_do_not_fit_its_experiments(recipes, change, match):
    """Study refuses a link to an unknown experiment or output, to its own output, into a signal
    whose values do not have one entry per output time, and a driven experiment that is a
    source itself."""
    with pytest.raises(ValueError, match=match):
        _with(recipes, change)


@pytest.mark.parametrize(
    ("link", "match"),
    [
        (inf.Link(source="source", output="y", into="nope"), "names no function of the model"),
        (inf.Link(source="source", output="y", into="b"), "names no function of the model"),
    ],
    ids=["unknown-function", "a-parameter"],
)
def test_an_experiment_refuses_a_link_into_anything_but_a_fixed_signal(recipes, link, match):
    """Experiment refuses a link whose into= names no function of its model."""
    with pytest.raises(ValueError, match=match):
        driven_experiment(recipes, "c1", links=(link,))


def test_an_experiment_refuses_a_link_into_a_learnable_function(recipes):
    """A learnable signal cannot be filled by a link."""
    spec = ds.problem("public_links_learnable")
    spec.domain("line", ds.domains.cartesian_grid_1d(1, 0.0, 1.0, method="fvm"))
    spec.param("a", value=0.5, learnable=True)
    spec.param("b", value=0.5, learnable=True)
    signal = inf.approx.PiecewiseLinear(jnp.asarray(LINK_TIMES), jnp.zeros(LINK_TIMES.shape))
    spec.function("y", signal, learnable=True)
    spec.field("z", mass="differential", scale=1.0, init=lambda x: jnp.zeros_like(x))

    @spec.equation(writes="z", reads=("z",))
    def relax(q):
        return -q.p.b * q.z + q.fn.y(q.t)

    with pytest.raises(ValueError, match="names a learnable function"):
        driven_experiment(recipes, "c1", model=spec.build())


def test_an_experiment_refuses_outputs_and_links_on_windows(recipes):
    """Outputs and links are read from one solve over t_span; a Multishoot is refused."""
    windows = inf.Multishoot(inf.Windows.uniform(2))
    with pytest.raises(ValueError, match="splits the span into windows"):
        source_experiment(recipes, trajectory=windows)


def test_a_linked_study_is_fitted_on_its_lanes_only(recipes, lowered):
    """An InferenceProblem of a linked study, and a fit of the lowered study by an optimizer of
    the joint residual, are refused: the joint residual solves each experiment alone."""
    with pytest.raises(ValueError, match="lower the study with ds.lower"):
        inf.InferenceProblem(linked_study(recipes))
    with pytest.raises(ValueError, match="Fit it on its lanes"):
        inf.optsolve(lowered, inf.LevenbergMarquardt(max_steps=2), diagnostics=False)


def test_a_source_moved_by_a_parameter_its_driven_lanes_do_not_read_is_refused(recipes):
    """With the source's rate one per cell, its output moves with a coordinate no driven lane
    reads, so the link cannot carry its derivative: the blocks request refuses it."""
    hierarchy = inf.Hierarchy(levels=("cell",), shared=(recipes.b,), per={"cell": (recipes.a,)})
    study = ds.lower(inf.Study(linked_study(recipes).experiments, parameters=hierarchy))
    with pytest.raises(ValueError, match="does not read"):
        study.gauss_newton_fn(POINT)


#: The point the derivative checks of linked starts are made at, away from the truth.
STARTS_AT = np.asarray([0.6, 1.1, 1.2, 0.9])


@pytest.fixture(scope="module")
def starts():
    return linked_starts("public_starts")


@pytest.fixture(scope="module")
def started(starts):
    """The study of the histories and their continuations, lowered once."""
    study = ds.lower(starts_study(starts))
    study.prepare(modes=("value", "blocks", "gradient"))
    return study


def test_a_linked_start_continues_its_history_where_it_ends(starts, started):
    """Each history's output is its state at its end, and its continuation starts from it: at
    the true point every lane fits its exact data, and at another point the continuation's
    cost and gradient in its own rate equal those of the continuation alone, started from
    that state."""
    exact = started.value_and_gradient(STARTS_POINT).results
    results = started.value_and_gradient(STARTS_AT).results
    end = np.asarray(results.outputs["h1"][0][0])
    position = results.lane_ids.index("h1 continued")
    alone = continuation_experiment(starts, "h1", links=(), parameters=None, initial_state=end)
    shared = ds.ParameterSet(shared=(starts.a, starts.b, starts.c))
    study = ds.lower(inf.Study((alone,), parameters=shared))
    study.prepare(modes=("gradient",))
    other = study.value_and_gradient(STARTS_AT[[0, 1, 2]]).results
    # measured 3.8e-10 relative (the solver's rtol is 1e-10), CPU workstation 2026-12-09,
    # pytest tests/public_api/test_links.py
    np.testing.assert_allclose(end, [STARTS_AT[2] * np.exp(-STARTS_AT[0])], rtol=1e-8)
    # measured 4.2e-15, CPU workstation 2026-12-09, pytest tests/public_api/test_links.py
    np.testing.assert_allclose(exact.cost, 0.0, atol=1e-12)
    linked = (results.cost[0, position], results.gradient[0, position, 1])
    # measured 9.2e-11 relative (the cost), CPU workstation 2026-12-09, pytest
    # tests/public_api/test_links.py
    np.testing.assert_allclose(linked, (other.cost[0, 0], other.gradient[0, 0, 1]), rtol=1e-8)


def test_the_gradient_of_linked_starts_matches_central_differences(started):
    """The blocks gradient carries a history's rate and its fitted start into its continuation
    through the link: it matches the five-point central difference of the value cost in every
    column, and the gradient mode equals it."""
    _, gradient, _, failed = started.gauss_newton_fn(STARTS_AT)
    step = 1e-3
    eye = np.eye(STARTS_AT.size)
    shifts = np.concatenate([STARTS_AT + step * eye, STARTS_AT - step * eye])
    shifts = np.concatenate([shifts, STARTS_AT + 2 * step * eye, STARTS_AT - 2 * step * eye])
    reference = _five_point(started.value_and_gradient(shifts).values, step)
    reverse = started.value_and_gradient(STARTS_AT).gradients[0]
    assert failed == 0
    # measured 2.3e-8 relative (the start of h1), CPU workstation 2026-12-09, pytest
    # tests/public_api/test_links.py
    np.testing.assert_allclose(np.asarray(gradient), reference, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(reverse), np.asarray(gradient))


@pytest.mark.parametrize("nested_at", [None, "history"], ids=["joint", "nested"])
def test_trust_region_fits_recover_the_rates_and_the_starts_of_linked_histories(
    started, nested_at
):
    """From a wrong start, the joint and the nested TrustRegion fits of exact data recover the
    two rates and the start of each history, which its continuation sees only through the
    link."""
    fit = inf.optsolve(
        started.with_start(np.asarray([0.5, 0.9, 1.0, 1.0])),
        inf.TrustRegion(max_steps=40, nested_at=nested_at),
        diagnostics=False,
    )
    # measured 1.5e-9 relative (joint and nested), CPU workstation 2026-12-09, pytest
    # tests/public_api/test_links.py
    np.testing.assert_allclose(np.asarray(fit.params), STARTS_POINT, rtol=1e-6)


def _start_output(**output):
    def change(experiments):
        given = {"times": np.asarray([1.0])} | output
        experiments[0] = dataclasses.replace(experiments[0], outputs=(inf.Output("end", **given),))

    return change


def _wider(starts):
    def change(experiments):
        spec = ds.problem("public_starts_wider")
        spec.domain("line", ds.domains.cartesian_grid_1d(2, 0.0, 1.0, method="fvm"))
        for name in ("a", "b", "c"):
            spec.param(name, value=0.5, learnable=True)
        spec.field("u", mass="differential", scale=1.0, init=lambda x: jnp.ones_like(x))

        @spec.equation(writes="u", reads=("u",))
        def decay(q):
            return -q.p.b * q.u

        experiments[1] = continuation_experiment(
            starts, "h1", model=spec.build(), initial_state=spec.assemble_state({})
        )

    return change


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (_start_output(times=np.asarray([0.5, 1.0])), "has 2 times"),
        (_start_output(observe=lambda state: 2.0 * state), "observe=None"),
        ("wider", "has the size 1, and its own has the size 2"),
    ],
    ids=["two-times", "a-readout", "state-size"],
)
def test_a_study_refuses_a_linked_start_that_is_not_the_source_state(starts, change, match):
    """Study refuses a link into the initial state from an output of more than one time, from
    an output that reads a quantity of the state, and between models whose saved states differ
    in size."""
    change = _wider(starts) if change == "wider" else change
    experiments = list(starts_study(starts).experiments)
    change(experiments)
    with pytest.raises(ValueError, match=match):
        inf.Study(tuple(experiments), parameters=starts_study(starts).parameters)


def test_an_experiment_refuses_a_linked_start_it_also_computes(starts):
    """A start computed from the parameters is refused with a link into the initial state."""
    computed = history_experiment(starts, "h1").initial_state
    with pytest.raises(ValueError, match="sets it too"):
        continuation_experiment(starts, "h1", initial_state=computed)


def test_a_start_its_continuation_does_not_read_is_refused(starts):
    """With each history's start one per experiment, the history's end moves with a coordinate
    its continuation does not read: the blocks request refuses it and names the level that
    works."""
    study = ds.lower(starts_study(starts, level="experiment"))
    with pytest.raises(ValueError, match="whose member holds the source"):
        study.gauss_newton_fn(np.asarray([0.6, 1.1, 1.2, 1.3, 0.9, 1.0]))

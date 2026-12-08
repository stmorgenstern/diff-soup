"""Studies whose experiments read the handles they declare: ``inf.Study(reads="declared")``.

The study of ``tests.support.inference.reads_study`` holds three experiments; the third
one's model does not declare ``source``. Its twin declares ``source`` in that model and
never reads it, an inert placeholder, under ``reads="all"``. The two have the same fitted
vector, priors and data, so the lanes' blocks, the fits and the Laplace standard
deviations agree, while the third lane of the first is differentiated against ``rate``
alone.

An experiment's observations read entries of its state as well: a lane saves, at each
sample time, only the entries its observations read (traced by ``engine._reads``) and
evaluates them from those entries. Its blocks equal those of a twin whose observations
read every entry, in less compiled memory.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import diff_soup as ds
from diff_soup.optimization import inference as inf
from diff_soup.optimization.inference.engine._reads import on_reads, state_reads
from diff_soup.optimization.inference.engine._request import Request
from tests.support.inference import (
    TIMES,
    decay_experiment,
    decay_recipe,
    decay_values,
    mean_measurement,
    reads_study,
    small_fit,
    solver,
)

#: measured 5.6e-16 relative on the lanes' blocks, 6.8e-13 on the fitted values, 6.5e-13 on
#: the cost, 3.9e-12 on the Laplace sd (shared placement), CPU workstation 2026-11-20,
#: pytest tests/contracts/test_study_reads.py
AGREEMENT = 1e-10


@pytest.fixture(scope="module", params=("shared", "level"))
def pair(request):
    """``(declared, placeholder)``: the study of partial reads and its twin, lowered for a MAP fit."""
    declared = ds.lower(reads_study("declared", request.param), objective=inf.MAP())
    placeholder = ds.lower(reads_study("all", request.param), objective=inf.MAP())
    return declared, placeholder


def _close(actual, expected):
    """``actual`` equals ``expected`` to ``AGREEMENT`` relative to the largest entry."""
    expected = np.asarray(expected)
    scale = float(np.max(np.abs(expected))) or 1.0
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=AGREEMENT * scale)


def _widths(lowered) -> dict:
    return {lane: bucket.width for bucket in lowered.plan().buckets for lane in bucket.lanes}


def test_each_lane_is_differentiated_against_the_handles_its_model_declares(pair):
    """The third lane's narrow point holds ``rate`` alone; the placeholder's holds both."""
    declared, placeholder = pair
    assert _widths(declared) == {"e1": 2, "e2": 2, "e3": 1}
    assert _widths(placeholder) == {"e1": 2, "e2": 2, "e3": 2}
    np.testing.assert_array_equal(declared.x0, placeholder.x0)


def test_the_lanes_blocks_equal_those_of_the_placeholder_study(pair):
    """Every lane's cost, ``J^T r`` and ``J^T J`` in its full point equal its twin's."""
    point = np.asarray(pair[0].x0) + np.linspace(0.01, 0.02, np.size(pair[0].x0))
    results = []
    for lowered in pair:
        lowered.prepare(modes=("blocks",))
        results.append(lowered.evaluate(Request(mode="blocks", points=point)))
    declared, placeholder = results
    assert declared.lane_ids == placeholder.lane_ids
    for field in ("cost", "gradient", "normal"):
        _close(getattr(declared, field), getattr(placeholder, field))


@pytest.mark.parametrize("nested_at", [None, "cell"], ids=("joint", "nested"))
def test_the_fit_and_its_laplace_sd_equal_those_of_the_placeholder_study(pair, nested_at):
    """The trust region, joint or nested at ``cell``, reaches the twin's optimum, cost and sd."""
    options = {} if nested_at is None else {"nested_at": nested_at}
    fits = [small_fit(lowered, inf.TrustRegion(**options)) for lowered in pair]
    declared, placeholder = fits
    _close(declared.params, placeholder.params)
    _close(declared.cost, placeholder.cost)
    sds = [inf.laplace(lowered, fit).marginal_sd() for lowered, fit in zip(pair, fits)]
    _close(sds[0], sds[1])


class _StopAtSecondStep(inf.Callback):
    def __init__(self):
        self.steps = 0

    def on_step(self, info):
        self.steps += 1
        if self.steps == 2:
            raise inf.StopFit()


def test_a_fit_resumed_from_its_checkpoint_equals_the_uninterrupted_fit(pair, tmp_path):
    """A fit of partial reads stopped after two steps resumes from its checkpoint to the same end."""
    declared = pair[0]
    straight = small_fit(declared, inf.TrustRegion())
    stop = (_StopAtSecondStep(),)
    stopped = small_fit(declared, inf.TrustRegion(), callbacks=stop, checkpoint=tmp_path)
    assert stopped.status is inf.TerminationStatus.STOPPED
    resumed = small_fit(declared, inf.TrustRegion(), checkpoint=tmp_path)
    assert resumed.n_steps == straight.n_steps
    np.testing.assert_array_equal(resumed.params, straight.params)


def _study(models, placement, reads="declared"):
    """Three experiments of ``models`` (one per experiment), ``source`` placed as named."""
    cells = ("c1", "c2", "c2")
    experiments = tuple(
        decay_experiment(model, f"e{index + 1}", parameters={"cell": cell})
        for index, (model, cell) in enumerate(zip(models, cells))
    )
    handles = decay_recipe("reads_used", source=True)
    rate, source = handles.rate, handles.source
    if placement == "parameter set":
        return inf.Study(
            experiments,
            parameters=ds.ParameterSet(shared=(rate, source)),
            independent=True,
            reads=reads,
            clusters=None,
        )
    shared = (rate,) if placement in ("cell", "experiment", "nowhere") else (rate, source)
    per = {placement: (source,)} if placement in ("cell", "experiment") else {}
    hierarchy = inf.Hierarchy(levels=("cell",), shared=shared, per=per)
    return inf.Study(experiments, parameters=hierarchy, reads=reads)


@pytest.mark.parametrize(
    ("models", "placement", "reads", "match"),
    [
        ("bbb", "shared", "declared", "'source' is placed in shared= and no experiment"),
        ("ubb", "cell", "declared", "no experiment of its member 'c2' declares it"),
        ("uub", "experiment", "declared", "experiment 'e3' does not declare it"),
        ("uub", "parameter set", "declared", "places the handles in an inf.Hierarchy"),
        ("uub", "nowhere", "declared", "'source' of experiment 'e1' is learnable"),
        ("uub", "shared", "all", r"'source' is absent from experiment 'e3'; declared names: \["),
        ("uuu", "shared", "some", "reads= is 'all' or 'declared'; got 'some'"),
    ],
    ids=("unread", "member", "experiment-level", "parameter-set", "unplaced", "all", "value"),
)
def test_a_study_refuses_a_handle_no_experiment_reads(models, placement, reads, match):
    """Under "declared" every placed block needs a reader and every learnable declaration a
    place; under "all" an absent handle keeps its message."""
    recipes = {
        "u": decay_recipe("reads_used", source=True),
        "b": decay_recipe("reads_bare", source=False),
    }
    with pytest.raises(ValueError, match=match):
        _study(tuple(recipes[key] for key in models), placement, reads)


_STATES = jax.ShapeDtypeStruct((5, 12), jnp.float64)


def _three_entries(states):
    return states[..., 3] + jnp.sum(states[..., 7:9], axis=-1)


def _two_indexed(states):
    return states[:, jnp.asarray([5, 2])] * 2.0


@jax.jit
def _called(states):
    return jnp.exp(states[..., 10])


@pytest.mark.parametrize(
    ("observe", "expected"),
    [
        (_three_entries, [3, 7, 8]),
        (_two_indexed, [2, 5]),
        (lambda states: _called(states) + states[..., 0], [0, 10]),
        (lambda states: jax.vmap(lambda state: state[4] - state[1])(states), [1, 4]),
        (lambda states: jnp.zeros(states.shape[:-1]), []),
        (lambda states: jnp.mean(states, axis=-1), None),
        (lambda states: states @ jnp.ones((12,)), None),
        (lambda states: jax.lax.cond(True, lambda s: s[..., 2], lambda s: s[..., 5], states), None),
        (lambda states: jnp.take(states[jnp.argmax(states[:, 0])], jnp.asarray([7])), None),
        (lambda states: jax.pure_callback(np.sum, jax.ShapeDtypeStruct((), states.dtype), states[:, 1]), [1]),
    ],
    ids=("slices", "gather", "jit", "vmap", "none", "mean", "product", "cond", "traced", "callback"),
)
def test_the_state_entries_an_observation_reads_are_found_from_its_trace(observe, expected):
    """Slices, gathers, calls and vmaps carry entries; any other use, a branch, an index
    computed from the state or a host callback, reads every entry of the value it takes."""
    found = state_reads(observe, _STATES)
    assert (found is None) if expected is None else (found.tolist() == expected)


@pytest.mark.parametrize("observe", [_three_entries, _two_indexed], ids=("slices", "gather"))
def test_an_observation_on_its_saved_entries_equals_it_on_the_states_with_its_tangent(observe):
    """``on_reads`` on the saved entries gives the observation and its jvp on the states."""
    rng = np.random.default_rng(0)
    states, tangent = (jnp.asarray(rng.normal(size=(5, 12))) for _ in range(2))
    reads = np.asarray([0, 2, 3, 5, 7, 8])
    value, slope = jax.jvp(observe, (states,), (tangent,))
    saved = jax.jvp(
        lambda states: on_reads(observe, states[..., reads], reads, 12), (states,), (tangent,)
    )
    np.testing.assert_array_equal(saved[0], value)
    np.testing.assert_array_equal(saved[1], slope)


@pytest.mark.parametrize(
    "observe",
    [
        lambda states: (states[..., 2].astype(jnp.float32) * 3.0).astype(jnp.float64),
        lambda states: jax.lax.reduce_precision(states[..., 2], 8, 23) * 3.0,
        lambda states: states[..., 2].astype(jnp.float32),
        lambda states: states[..., 2].astype(jnp.float64) * 3.0 + states[..., 4],
    ],
    ids=("float32_and_back", "reduce_precision", "float32_returned", "same_dtype"),
)
def test_an_observation_that_changes_precision_keeps_its_dtype_and_bits_on_its_saved_entries(
    observe,
):
    """A conversion to another precision, and a rounding, act on the saved entries as on the states."""
    states = jnp.asarray(np.random.default_rng(0).uniform(1.0, 2.0, (5, 7)))
    reads = state_reads(observe, states)
    assert reads.tolist() == ([2, 4] if reads.size == 2 else [2])
    expected = observe(states)
    found = on_reads(observe, states[..., reads], reads, 7)
    assert found.dtype == expected.dtype
    np.testing.assert_array_equal(found, expected)


#: Forty cells, one of them observed: a twin reads the same cell as a product with a unit
#: vector, which reads every entry, so its lane saves the whole state.
_CELLS, _OBSERVED_CELL = 40, 2


_UNIT = jnp.zeros((_CELLS,)).at[_OBSERVED_CELL].set(1.0)


def _entry_study(observe):
    decay = decay_recipe("entries_decay", nodes=_CELLS, source=True)
    times = np.linspace(0.05, 1.0, 24)
    experiment = inf.Experiment(
        model=decay.model,
        solver=solver(1e-8, 1e-10),
        t_span=(0.0, 1.0),
        initial_state=decay.initial_state,
        measurements=(mean_measurement(decay_values(times), times, observe=observe),),
        id="entries",
    )
    return inf.Study(
        (experiment,), parameters=ds.ParameterSet(shared=(decay.rate, decay.source))
    )


@pytest.fixture(scope="module")
def entry_pair():
    """Per study (saving one entry, saving the state): its blocks and its prepare report."""
    return _blocks(lambda state: state[_OBSERVED_CELL]), _blocks(lambda state: state @ _UNIT)


def _blocks(observe):
    """The blocks of the study observing ``observe`` near its start, and its prepare report."""
    lowered = ds.lower(_entry_study(observe), objective=inf.MLE())
    report = lowered.prepare(modes=("blocks",))
    point = np.asarray(lowered.x0) + np.linspace(0.01, 0.02, np.size(lowered.x0))
    return lowered.evaluate(Request(mode="blocks", points=point)), report


def test_a_lane_saving_the_entries_it_reads_has_the_blocks_of_one_saving_its_state(entry_pair):
    """Cost, ``J^T r`` and ``J^T J`` of the lane saving one cell equal its twin's."""
    (narrow, _), (whole, _) = entry_pair
    # measured 0.0 on the cost, J^T r and J^T J, CPU workstation 2026-12-08,
    # pytest tests/contracts/test_study_reads.py
    for field in ("cost", "gradient", "normal"):
        _close(getattr(narrow, field), getattr(whole, field))


def test_a_lane_saving_the_entries_it_reads_compiles_to_less_device_memory(entry_pair):
    """The blocks program saving one cell of forty needs less device memory than its twin's."""
    (_, narrow), (_, whole) = entry_pair
    (narrow_record,), (whole_record,) = narrow.records, whole.records
    # measured 110,032 B against 161,488 B, CPU workstation 2026-12-08,
    # pytest tests/contracts/test_study_reads.py
    assert narrow_record.device_bytes < whole_record.device_bytes


@pytest.mark.parametrize(
    ("observe", "twin"),
    [
        (
            lambda state: jax.lax.cond(state[0] > -1.0, lambda s: s[2], lambda s: s[3], state),
            lambda state: state @ _UNIT,
        ),
        (lambda state: jnp.zeros(()), lambda state: 0.0 * (state @ _UNIT)),
    ],
    ids=("cond", "none"),
)
def test_a_lane_whose_reads_are_not_followed_or_empty_has_the_blocks_of_its_twin(observe, twin):
    """An observation through a branch saves the whole state; one that reads no entry saves one
    entry. Either lane's cost, ``J^T r`` and ``J^T J`` equal those of its twin saving the state."""
    (found, _), (expected, _) = _blocks(observe), _blocks(twin)
    # measured 0.0 on the cost, J^T r and J^T J, CPU workstation 2026-12-08,
    # pytest tests/contracts/test_study_reads.py
    for field in ("cost", "gradient", "normal"):
        _close(getattr(found, field), getattr(expected, field))


def _compiled_only_identity():
    """An identity whose only implementation is its lowering: it runs inside a compiled program,
    and raises where it is evaluated on its own, as the walk evaluates an operation of constants."""
    from jax.extend.core import Primitive
    from jax.interpreters import mlir

    primitive = Primitive("compiled_only_identity")
    primitive.def_abstract_eval(lambda x: x)

    def eager(x):
        raise NotImplementedError("compiled_only_identity runs inside a compiled program only")

    primitive.def_impl(eager)
    mlir.register_lowering(primitive, lambda ctx, x: [x])
    return primitive


_COMPILED_ONLY = _compiled_only_identity()


@pytest.mark.parametrize(
    "observe",
    [
        lambda state: state[_OBSERVED_CELL] * _COMPILED_ONLY.bind(jnp.ones(())),
        lambda state: state[_OBSERVED_CELL]
        + jnp.take(state, jnp.asarray([_CELLS + 3]), mode="fill", fill_value=0.0)[0],
    ],
    ids=("walk_fails", "out_of_bounds"),
)
def test_a_lane_whose_observation_the_walk_cannot_follow_has_the_blocks_of_its_twin(observe):
    """An observation the walk fails on (an operation of constants it cannot evaluate) or that
    gathers past the state's end finds no entries, so its lane saves the whole state: its cost,
    ``J^T r`` and ``J^T J`` equal those of its twin, which reads the state through a product."""
    assert state_reads(observe, jax.ShapeDtypeStruct((_CELLS,), jnp.float64)) is None
    (found, _), (expected, _) = _blocks(observe), _blocks(lambda state: state @ _UNIT)
    # measured 0.0 on the cost, J^T r and J^T J, CPU workstation 2026-12-08,
    # pytest tests/contracts/test_study_reads.py
    for field in ("cost", "gradient", "normal"):
        _close(getattr(found, field), getattr(expected, field))

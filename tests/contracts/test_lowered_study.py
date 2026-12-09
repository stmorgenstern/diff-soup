"""Lowered studies: TrustRegion on ds.lower(study), its verdicts, resume, bootstrap and sampling.

Every fit of a lowered study evaluates through evaluation state of its own (the
step memory that orders its calls, the inputs kept on the device, its ledger),
so two fits of one study make the same attempts. One compiled program gives an
attempt's solve at zero damping, the decrease the model predicts for that full
step and the multiplier search of the trust-region step; it agrees with the
chain of host-driven solves.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import diff_soup as ds
from diff_soup.optimization import inference as inf
from diff_soup.optimization.inference.engine._kernel import _solve
from diff_soup.optimization.inference.hierarchical import _level_elimination as elimination
from diff_soup.optimization.inference.hierarchical._lane_route import _LaneRoute
from diff_soup.optimization.inference.hierarchical._level_system import _offsets, _regularizer_plan
from diff_soup.optimization.inference.hierarchical._trust_step import (
    _full_step_decrease,
    _scale_candidate,
    _subproblem,
    _trial_point,
)
from tests.support.inference import CELLS, decay_recipe, decay_study, small_fit
from tests.support.programs import equations


@pytest.fixture(scope="module")
def lowered():
    """A three-owner MAP decay study, lowered and prepared once."""
    decay = decay_recipe(
        "lowered_study_decay",
        source=True,
        rate_prior=inf.NormalPrior(mean=0.5, scale=0.5),
        source_prior=inf.NormalPrior(mean=0.0, scale=0.2),
    )
    study = ds.lower(decay_study(decay), objective=inf.MAP())
    return decay, study, study.prepare()


@pytest.fixture(scope="module")
def joint_fit(lowered):
    _, study, _ = lowered
    return small_fit(study, inf.TrustRegion(max_steps=30))


def test_trust_region_defaults_are_the_documented_table():
    """TrustRegion() holds the documented defaults of every setting the table names."""
    solver = inf.TrustRegion()
    settings = {name: getattr(solver, name) for name in _DEFAULTS}
    assert settings == _DEFAULTS


_DEFAULTS = {
    "hessian": "gauss-newton",
    "nested_at": None,
    "radius_init": 1.0,
    "radius_max": 1000.0,
    "eta": 1e-4,
    "grad_tol": None,
    "step_tol": None,
    "cost_tol": None,
    "stationarity_tol": None,
    "max_consecutive_invalid_trials": 5,
    "gradient_floor": "auto",
    "max_steps": 30,
    "max_evaluations": None,
}


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("max_consecutive_invalid_trials", 0),
        ("hessian", "bogus"),
        ("stationarity_tol", -1.0),
        ("radius_init", 0.0),
        ("gradient_floor", -1.0),
        ("inner_fraction", 1.0),
    ],
)
def test_trust_region_refuses_an_out_of_range_setting_by_name(setting, value):
    """An out-of-range constructor setting is a ConfigurationError naming the setting."""
    with pytest.raises(ds.ConfigurationError, match=setting):
        inf.TrustRegion(**{setting: value})


def test_prepare_compiles_every_bucket_once_and_reports_it(lowered):
    """prepare() returns a PrepareReport of the value and blocks programs; a repeat reuses them."""
    _, study, report = lowered
    assert type(report).__name__ == "PrepareReport"
    assert sorted(record.mode for record in report.records) == ["blocks", "value"]
    assert all(record.cache != "reused" for record in report.records)
    assert {record.cache for record in study.prepare().records} == {"reused"}


def test_joint_and_nested_fits_reach_the_same_optimum(lowered, joint_fit):
    """The joint trust region and the one nested at the owner level end at one point."""
    _, study, _ = lowered
    nested = small_fit(study, inf.TrustRegion(max_steps=30, nested_at="cell"))
    assert joint_fit.converged and nested.converged
    # measured 3.0e-8 absolute difference, CPU workstation 2026-11-09,
    # pytest tests/contracts/test_lowered_study.py
    np.testing.assert_allclose(nested.params, joint_fit.params, atol=1e-5)


def test_the_nested_mode_without_polish_makes_the_joint_attempts():
    """With no polish iterations the nested mode's attempts are the joint mode's: at every attempt
    the same acceptance, cost, point and radius, and the fits end with the same stop and status."""
    study = ds.lower(_two_owners("zero_polish_decay"), objective=inf.MAP())
    fits = []
    for solver in (
        inf.TrustRegion(max_steps=8),
        inf.TrustRegion(max_steps=8, nested_at="cell", inner=inf.TrustRegion(max_steps=0)),
    ):
        records = _Records()
        fits.append((small_fit(study, solver, callbacks=(records,)), records.steps))
    (joint, joint_steps), (nested, nested_steps) = fits
    assert (nested.status, nested.trust_region.stop) == (joint.status, joint.trust_region.stop)
    assert [info.accepted for info, _ in nested_steps] == [info.accepted for info, _ in joint_steps]
    rows = [
        [(info.cost, info.radius, *info.params) for info, _ in steps]
        for steps in (joint_steps, nested_steps)
    ]
    # measured 0.0 relative difference over every attempt and field, CPU workstation 2026-11-09,
    # pytest tests/contracts/test_lowered_study.py -k without_polish
    np.testing.assert_allclose(rows[1], rows[0], rtol=1e-10, atol=0.0)


def test_inequality_rows_end_the_joint_fit_at_the_interior_point_solution():
    """InequalityRows on a member's own value, active with a bound: the joint trust region ends at
    the interior point's solution of the same objective, where its own gradient meets the KKT
    conditions."""
    import jax.numpy as jnp

    from diff_soup.domains import cartesian_grid_1d
    from tests.support.inference import NOISE, TIMES, decay_values, solver

    # The lanes observe the exact mean, read from the parameters, so the fit's cost is the
    # closed form below. The rate's lower bound and cell-b's row hold at the solution.
    spec = ds.problem("inequality_rows_decay")
    spec.domain("line", cartesian_grid_1d(1, 0.0, 1.0, method="fvm"))
    rate = spec.param("rate", value=0.9, learnable=True, bounds=(0.65, 1.2))
    source = spec.param("source", value=0.0, learnable=True, bounds=(-0.25, 0.25))
    spec.field("u", mass="differential", scale=1.0, init=lambda x: jnp.ones_like(x))
    spec.equation(writes="u", reads=("u",))(lambda q: -q.p.rate * q.u + q.p.source)
    mean = lambda r, s, t: s / r + (1.0 - s / r) * jnp.exp(-r * t)  # noqa: E731
    spec.observe.scalar(name="exact", fn=lambda q: mean(q.p.rate, q.p.source, q.t))
    model = spec.build()
    data = [decay_values(TIMES, 0.6, s) + (i + 1) * NOISE for i, (_, s) in enumerate(CELLS[:2])]
    experiments = tuple(
        inf.Experiment(
            model=model,
            solver=solver(),
            t_span=(0.0, 1.0),
            initial_state=spec.assemble_state({}),
            measurements=(
                inf.Measurement(
                    "exact",
                    times=jnp.asarray(TIMES),
                    values=data[i],
                    observe="exact",
                    likelihood=inf.Gaussian(scale=0.02),
                ),
            ),
            id=owner,
        )
        for i, (owner, _) in enumerate(CELLS[:2])
    )
    study = inf.Study(
        experiments,
        parameters=ds.ParameterSet(shared=(rate,), varying={"cell": (source,)}),
        clusters={"cell": ("cell-a", "cell-b")},
        independent=True,
    )
    lowered = ds.lower(study).with_start(np.array([0.9, 0.0, -0.1]))
    limits = {"cell-a": jnp.asarray(1.0), "cell-b": jnp.asarray(-0.02)}
    rows = inf.InequalityRows(lambda own, w, d: own[0] + 0.01 * w[0] - d, level="cell", data=limits)
    optimizer = inf.TrustRegion(max_steps=40, cost_tol=1e-14, step_tol=1e-14, inequalities=(rows,))
    x = np.asarray(small_fit(lowered, optimizer).params)

    def residual(z, args=None):
        return jnp.concatenate(
            [(data[i] - mean(z[0], z[1 + i], jnp.asarray(TIMES))) / 0.02 for i in range(2)]
        )

    c = lambda z, args=None: z[1:] + 0.01 * z[0] - jnp.asarray([1.0, -0.02])  # noqa: E731
    reference = ds.optimization.LeastSquaresProblem.from_residual(
        jnp.asarray([0.9, 0.0, -0.1]),
        residual,
        bounds=(jnp.asarray([0.65, -0.25, -0.25]), jnp.asarray([1.2, 0.25, 0.25])),
    ).with_constraints(ds.optimization.Constraints(inequality=c, n_inequality=2))
    # measured: the reference meets tol=1e-12 with status 0, workstation CPU 2026-11-09,
    # pytest tests/contracts/test_lowered_study.py -k inequality
    expected, _ = ds.optimization.InteriorPoint(tol=1e-12).run(reference, reference.x0, None)
    # measured 4.2e-13 relative, workstation CPU 2026-11-09,
    # pytest tests/contracts/test_lowered_study.py -k inequality
    np.testing.assert_allclose(x, np.asarray(expected), rtol=1e-8)
    # The gradient against the active bound's and row's normals: g = nu e_rate - mu C_b.
    lowered.prepare(modes=("gradient",))
    g = np.asarray(lowered.value_and_gradient(x).gradients).reshape(-1)
    normals = np.array([[1.0, 0.0, 0.0], [-0.01, 0.0, -1.0]]).T
    weights, *_ = np.linalg.lstsq(normals, g, rcond=None)
    # measured 4.1e-15 relative KKT residual, weights 138.5 and 179.1, as above
    assert np.linalg.norm(g - normals @ weights) <= 1e-8 * np.linalg.norm(g)
    assert np.all(weights > 0.0)


# The linear toy's matrix: its cost is 0.5 (z - m)^T H (z - m) in z = (rate, source_a, source_b).
_TOY_H = np.array([[2.0, -0.9, -0.9], [-0.9, 1.0, 0.0], [-0.9, 0.0, 1.0]])


def _linear_toy(name, m, coupling=0.9, rate_bounds=None, boxes=None):
    """Two owners (or one per entry of ``m`` after the first) whose lanes observe rate * a(t) +
    source * b(t) exactly, a and b orthonormal under the likelihood up to the coupling -0.9 (or
    -coupling), so the cost is the closed form above (with the coupling in place of 0.9).
    ``boxes`` maps a member to its box of the source (``Study(bounds=...)``)."""
    import jax.numpy as jnp

    from diff_soup.domains import cartesian_grid_1d
    from tests.support.inference import TIMES, solver

    scale, rest = 0.02, np.sqrt((1.0 - coupling) * (1.0 + coupling))
    owners = ("cell-a", "cell-b", "cell-c")[: len(m) - 1]

    def a(t):
        return scale / jnp.sqrt(5.0) * jnp.ones_like(t)

    def b(t):
        return scale * (-coupling / jnp.sqrt(5.0) + rest * (4.0 * t - 2.0) / jnp.sqrt(10.0))

    spec = ds.problem(name)
    spec.domain("line", cartesian_grid_1d(1, 0.0, 1.0, method="fvm"))
    rate = spec.param("rate", value=0.9, learnable=True, bounds=rate_bounds)
    source = spec.param("source", value=0.0, learnable=True)
    spec.field("u", mass="differential", scale=1.0, init=lambda x: jnp.ones_like(x))
    spec.equation(writes="u", reads=("u",))(lambda q: -0.5 * q.u)
    spec.observe.scalar(name="exact", fn=lambda q: q.p.rate * a(q.t) + q.p.source * b(q.t))
    model, times = spec.build(), jnp.asarray(TIMES)
    experiments = tuple(
        inf.Experiment(
            model=model,
            solver=solver(),
            t_span=(0.0, 1.0),
            initial_state=spec.assemble_state({}),
            measurements=(
                inf.Measurement(
                    "exact",
                    times=times,
                    values=m[0] * a(times) + m[1 + i] * b(times),
                    observe="exact",
                    likelihood=inf.Gaussian(scale=scale),
                ),
            ),
            id=owner,
        )
        for i, owner in enumerate(owners)
    )
    parameters = ds.ParameterSet(shared=(rate,), varying={"cell": (source,)})
    clusters = {"cell": owners}
    study = inf.Study(
        experiments, parameters=parameters, clusters=clusters, independent=True,
        bounds=None if boxes is None else {source: boxes},
    )
    return ds.lower(study)


@pytest.mark.parametrize("nested_at", [None, "cell"])
def test_inequality_rows_end_the_fit_at_the_closed_form_constrained_minimum(nested_at):
    """One row per owner on its own value, source <= 1: from a start whose full step crosses both
    rows, the joint and the nested fit end at the constrained minimum, where cell-a's row holds
    with a positive multiplier and cell-b's row, held by the first step, is released."""
    import jax.numpy as jnp

    m = np.array([3.0, 2.0, 1.1])
    limits = {"cell-a": jnp.asarray(1.0), "cell-b": jnp.asarray(1.0)}
    rows = inf.InequalityRows(lambda own, w, d: own[:1] - d, level="cell", data=limits)
    optimizer = inf.TrustRegion(
        max_steps=40, radius_init=100.0, inequalities=(rows,), nested_at=nested_at
    )
    start = np.array([2.0, 0.5, 0.5])
    fit = small_fit(_linear_toy("rows_minimum_toy", m).with_start(start), optimizer)
    # The minimum with source_a = 1 held: the rate and source_b rows of H (z - m) vanish.
    free = [0, 2]
    reduced = _TOY_H[np.ix_(free, free)]
    rest = m[free] - np.linalg.solve(reduced, _TOY_H[free, 1] * (1.0 - m[1]))
    expected = np.array([rest[0], 1.0, rest[1]])
    # measured 4.4e-16 worst difference, joint and nested (0.58 and 0.26 before the active-set
    # method), workstation CPU 2026-11-09,
    # pytest tests/contracts/test_lowered_study.py -k closed_form
    np.testing.assert_allclose(fit.params, expected, rtol=0.0, atol=1e-10)


def test_a_start_off_the_equality_rows_moves_onto_them_and_ends_at_the_constrained_minimum():
    """With the row rate = 1 and the start at the unconstrained minimum, off the row by 2, the fit
    does not return the start: it ends at the minimum on the row."""
    from diff_soup.optimization.inference.statistics import LinearConstraint

    m = np.array([3.0, 1.1, 0.0])
    row = LinearConstraint({"rate": 1.0}, rhs=1.0)
    optimizer = inf.TrustRegion(max_steps=40, radius_init=100.0, constraints=(row,))
    fit = small_fit(_linear_toy("equality_start_toy", m).with_start(m), optimizer)
    # The minimum with rate = 1: each source moves by -H[source, rate] (1 - m_rate) / H[s, s].
    expected = np.array([1.0, m[1] + 0.9 * (1.0 - m[0]), m[2] + 0.9 * (1.0 - m[0])])
    # measured 4.4e-16 worst difference (2.0 when the start was returned), workstation CPU
    # 2026-11-09, pytest tests/contracts/test_lowered_study.py -k equality_rows
    np.testing.assert_allclose(fit.params, expected, rtol=0.0, atol=1e-10)


class _StopAtSecondAttempt(inf.Callback):
    def __init__(self):
        self.attempts = 0

    def on_step(self, info):
        self.attempts += 1
        if self.attempts == 2:
            raise inf.StopFit()


@pytest.fixture(scope="module")
def stopped(lowered, tmp_path_factory):
    _, study, _ = lowered
    directory = tmp_path_factory.mktemp("lowered_checkpoint")
    fit = small_fit(
        study,
        inf.TrustRegion(max_steps=30),
        callbacks=(_StopAtSecondAttempt(),),
        checkpoint=directory,
    )
    return directory, fit


def test_stop_fit_ends_a_checkpointed_fit_after_writing_its_attempts(stopped):
    """A StopFit raised by a callback ends the fit STOPPED with its attempt file written."""
    directory, fit = stopped
    assert fit.status is inf.TerminationStatus.STOPPED and fit.n_steps == 2
    assert [path.name for path in sorted(directory.glob("attempt-*.npz"))] == ["attempt-000001.npz"]


def test_a_fit_resumed_from_its_checkpoint_equals_the_uninterrupted_fit(
    lowered, joint_fit, stopped
):
    """optsolve(checkpoint=dir) resumes the stopped fit and ends where the straight fit ends."""
    _, study, _ = lowered
    directory, _ = stopped
    resumed = small_fit(study, inf.TrustRegion(max_steps=30), checkpoint=directory)
    assert resumed.status == joint_fit.status and resumed.n_steps == joint_fit.n_steps
    # measured 0.0 relative difference, CPU VM 2026-10-22,
    # pytest tests/contracts/test_lowered_study.py
    np.testing.assert_allclose(resumed.params, joint_fit.params, rtol=1e-12)


def test_a_fit_without_other_stops_ends_at_its_derivatives_accuracy(lowered):
    """With derivatives accurate to 1e-3 and the other stops off, the fit ends at that floor."""
    _, study, _ = lowered
    stops_off = {"stationarity_tol": 0.0, "cost_tol": 0.0, "step_tol": 0.0}
    fit = small_fit(study, inf.TrustRegion(max_steps=30, gradient_floor=1e-3, **stops_off))
    assert fit.status is inf.TerminationStatus.DERIVATIVE_ACCURACY and fit.converged
    assert fit.trust_region.stop == "derivative_accuracy" and fit.trust_region.gradient_floor > 0.0


def test_trust_region_max_steps_zero_returns_the_start_point_and_a_negative_budget_is_refused(
    lowered, joint_fit
):
    """max_steps=0 makes no step: the start point, its cost and MAX_STEPS; max_steps=-1 is a
    ConfigurationError."""
    _, study, _ = lowered
    fit = small_fit(study, inf.TrustRegion(max_steps=0))
    assert fit.status is inf.TerminationStatus.MAX_STEPS and fit.n_steps == 0
    np.testing.assert_array_equal(fit.params, joint_fit.initial_params)
    assert fit.cost == joint_fit.cost_history[0]
    with pytest.raises(ds.ConfigurationError, match="max_steps must be an integer >= 0"):
        small_fit(study, inf.TrustRegion(max_steps=-1))


def test_a_step_test_ending_a_fit_its_model_still_improves_reports_stalled(lowered):
    """A step test that ends the loop while the model predicts a decrease is STALLED."""
    _, study, _ = lowered
    fit = small_fit(
        study,
        inf.TrustRegion(
            max_steps=30, radius_init=1e-6, step_tol=1e-3, stationarity_tol=0.0, gradient_floor=None
        ),
    )
    assert fit.status is inf.TerminationStatus.STALLED and not fit.converged
    assert fit.trust_region.stall_reason == "radius_collapsed" and fit.message.startswith("stalled")


def test_the_one_step_bootstrap_sandwich_sums_the_members_influence(lowered, joint_fit):
    """bootstrap(steps=0) keeps every one-step estimate; its sandwich is sum of u_m u_m^T."""
    decay, study, _ = lowered
    boot = inf.bootstrap(study, joint_fit, replicates=3, key=jax.random.key(3), steps=0)
    shared = boot.one_step.influence[:, :1]
    assert boot.n_kept == 3 and boot.outcomes is None
    np.testing.assert_array_equal(boot.values(decay.rate), boot.one_step.estimates[:, 0])
    # measured 0.0 difference on a 4.5e-4 entry, CPU VM 2026-10-22,
    # pytest tests/contracts/test_lowered_study.py
    np.testing.assert_allclose(boot.one_step.sandwich, shared.T @ shared, rtol=1e-12)


def test_bootstrap_refuses_a_solver_with_inequality_rows(lowered, joint_fit):
    """The replicates step without inequality rows, so a solver= that carries them is refused."""
    _, study, _ = lowered
    rows = inf.InequalityRows(lambda own, w, d: own[:1] - 0.02, level="cell")
    solver = inf.TrustRegion(inequalities=(rows,))
    with pytest.raises(ds.ConfigurationError, match="inequalities"):
        inf.bootstrap(study, joint_fit, replicates=2, key=jax.random.key(3), steps=1, solver=solver)


def test_sample_draws_the_posterior_of_a_lowered_study(lowered, joint_fit):
    """inf.sample on a lowered study's MAP fit returns Draws of every handle."""
    decay, study, _ = lowered
    draws = inf.sample(study, joint_fit, kernel="rmh", key=jax.random.key(4), chains=1, draws=3)
    assert isinstance(draws, inf.Draws) and draws[decay.rate].shape == (1, 3)
    assert set(draws[decay.source]) == {"cell-a", "cell-b", "cell-c"}


@pytest.fixture(scope="module")
def again(lowered, joint_fit):
    """The joint fit repeated after the module's other fits of the study."""
    _, study, _ = lowered
    return small_fit(study, inf.TrustRegion(max_steps=30))


def test_two_fits_of_one_study_make_the_same_attempts(joint_fit, again):
    """A later fit of the study, after the module's other fits, repeats the first fit's
    attempts and ends at its point and cost to the last bit."""
    counts = ("attempts", "accepted", "blocks", "value")
    # measured 5 attempts, 5 accepted, 6 blocks and 6 value requests (5 trials and the start),
    # CPU workstation 2026-12-08, pytest tests/contracts/test_lowered_study.py
    assert (
        {name: int(again.work[name]) for name in counts}
        == {name: int(joint_fit.work[name]) for name in counts}
        == {"attempts": 5, "accepted": 5, "blocks": 6, "value": 6}
    )
    np.testing.assert_array_equal(again.params, joint_fit.params)
    assert again.cost == joint_fit.cost


def test_each_fit_ledger_holds_its_own_evaluations_only(again):
    """A fit's saved ledger names every lane and counts one evaluation per request of that fit,
    none of the study's earlier fits."""
    requests = int(again.work["blocks"]) + int(again.work["value"])
    lanes = tuple(str(lane) for lane in again.state["ledger.lane_ids"])
    assert lanes == tuple(owner for owner, _ in CELLS)
    np.testing.assert_array_equal(again.state["ledger.evaluations"], requests)


def test_a_run_of_one_process_fits_the_study_and_closes_it(lowered, joint_fit):
    """ds.distributed.run on one process yields the study lowered in one process, its fit equals
    the fit of ds.lower(study), and after the block the study is closed, which in one process
    shuts nothing down: closing again does nothing and the study still evaluates."""
    decay, _, _ = lowered
    with ds.distributed.run(decay_study(decay), objective=inf.MAP()) as study:
        assert isinstance(study, inf.LoweredStudy) and study.processes == 1
        fit = small_fit(study, inf.TrustRegion(max_steps=30))
    np.testing.assert_array_equal(fit.params, joint_fit.params)
    assert fit.cost == joint_fit.cost
    assert study.close() is None
    assert study.loss_fn(fit.params) == fit.cost


@pytest.fixture(scope="module")
def attempt(lowered):
    """The start point's system, its subproblem and a radius a tenth of the full step's."""
    _, study, _ = lowered
    route = _LaneRoute(inf.TrustRegion(), study)
    point = np.asarray(study.x0, dtype=np.float64)
    system = route.system(route.evaluate("blocks", point), point)
    gradient, diagonal = route.vectors(system)
    scale = _scale_candidate(system, inf.TrustRegion().x_scale, diagonal)
    coordinates = _subproblem(point, gradient, scale, route.bounds)
    zero = elimination.solve_scaled(system, coordinates.scale, 0.0, coordinates.addition)
    radius = 0.1 * float(np.linalg.norm(zero[0]))
    return route, system, gradient, coordinates, zero, radius, point


def test_the_attempt_program_gives_the_chain_of_solves(attempt):
    """attempt_solve gives the zero-damping solve, the full step's predicted decrease and the
    radius-cut step, decrease and multiplier of the host chain of solves."""
    _, system, gradient, coordinates, zero, radius, _ = attempt
    scale, addition = coordinates.scale, coordinates.addition
    decrease = _full_step_decrease(system, gradient, scale, zero, addition)
    step, predicted, multiplier, _ = elimination.level_secular_step(
        system, scale, radius, first=zero, addition=addition
    )
    fused = elimination.attempt_solve(system, scale, radius, addition)
    assert not fused.failed and multiplier > 0.0  # the radius cut the step: the search ran
    chain = (zero[0], zero[1], decrease, step, predicted, multiplier)
    ours = (fused.z, fused.q_squared, fused.decrease, fused.step, fused.predicted)
    for value, expected in zip((*ours, fused.multiplier), chain, strict=True):
        # measured 0.0 on every entry here, at most 2.4e-16 relative on the step over every
        # attempt of four fits, CPU VM 2026-10-22, pytest tests/contracts/test_lowered_study.py
        np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-14)
    assert fused.answers(scale, radius, addition) and not fused.answers(scale, 2 * radius, addition)


def test_a_step_the_search_cannot_bracket_is_refused_where_the_step_is_taken(attempt):
    """At radius 0 the attempt program reports a failed search and keeps its zero-damping
    solve; taking the step raises the host chain's error."""
    route, system, gradient, coordinates, zero, _, point = attempt
    fused = elimination.attempt_solve(system, coordinates.scale, 0.0, coordinates.addition)
    assert fused.failed
    np.testing.assert_array_equal(fused.z, zero[0])
    with pytest.raises(ValueError, match="could not bracket"):
        _trial_point(
            system,
            point,
            gradient,
            coordinates,
            0.0,
            first=fused,
            fixed=np.zeros((0,), dtype=np.int64),
            bounds=route.bounds,
            equality=False,
        )


def test_the_trial_cost_reuses_the_regularizer_at_the_point(attempt):
    """The trial cost is the weighted lane costs plus the priors' penalty, and the system at that
    point takes the regularizer blocks the trial cost made."""
    route, *_, start = attempt
    point = start + 0.01

    def weighted(results):
        return float(np.sum(route.omega * np.asarray(results.cost, dtype=np.float64)[0]))

    results = route.evaluate("value", point)
    penalty = route.penalty(point)
    assert penalty > 0.0
    # measured 0.0 relative, CPU VM 2026-10-22, pytest tests/contracts/test_lowered_study.py
    np.testing.assert_allclose(
        route.trial_cost(results, point), weighted(results) + penalty, rtol=1e-12
    )
    kept = route.regularizer_at(point)
    blocks = route.evaluate("blocks", point)
    system = route.system(blocks, point)
    assert route.regularizer_at(point) is kept
    # measured 0.0 relative, CPU VM 2026-10-22, pytest tests/contracts/test_lowered_study.py
    np.testing.assert_allclose(float(system.cost), weighted(blocks) + kept[1], rtol=1e-12)


class _Records(inf.Callback):
    def __init__(self):
        self.steps = []

    def on_step(self, info):
        self.steps.append((info, dict(info.state)))


def _two_owners(name):
    """Two owners sharing ``rate``, each with its own ``source``, under priors on both."""
    from tests.support.inference import NOISE, decay_experiment

    decay = decay_recipe(
        name,
        source=True,
        rate_prior=inf.NormalPrior(mean=0.5, scale=0.5),
        source_prior=inf.NormalPrior(mean=0.0, scale=0.2),
    )
    cells = CELLS[:2]
    return inf.Study(
        tuple(
            decay_experiment(decay, owner, source=source, noise=(index + 1) * NOISE)
            for index, (owner, source) in enumerate(cells)
        ),
        parameters=ds.ParameterSet(shared=(decay.rate,), varying={"cell": (decay.source,)}),
        clusters={"cell": tuple(owner for owner, _ in cells)},
        independent=True,
    )


def test_nested_attempt_records_split_the_cost_by_owner():
    """A nested fit's record of every attempt holds each owner's cost at the current point and at
    the trial, and the shared remainder; at every attempt they sum to the fit's cost there."""
    records = _Records()
    fit = small_fit(
        ds.lower(_two_owners("owner_cost_decay"), objective=inf.MAP()),
        inf.TrustRegion(max_steps=8, nested_at="cell"),
        callbacks=(records,),
    )
    assert records.steps
    current = float(fit.cost_history[0])
    for info, state in records.steps:
        owners = np.asarray(state["record.owner_costs"], dtype=np.float64)
        assert owners.shape == (2,)
        total = float(owners.sum() + state["record.owner_shared_cost"])
        # measured 1.8e-16 relative difference, workstation RTX 4070 Ti 2026-10-25,
        # pytest tests/contracts/test_lowered_study.py -k owner
        np.testing.assert_allclose(total, current, rtol=1e-10)
        assert np.asarray(state["record.owner_predicted"]).shape == (2,)
        trial = np.asarray(state["record.owner_trial_costs"], dtype=np.float64)
        if info.accepted:
            trial_total = float(trial.sum() + state["record.owner_trial_shared_cost"])
            # measured 1.8e-16 relative difference, as above
            np.testing.assert_allclose(trial_total, float(info.cost), rtol=1e-10)
        current = float(info.cost)


@pytest.fixture(scope="module")
def frozen():
    """The two-owner study prepared with the frozen mode, a route, and blocks at the start."""
    study = ds.lower(_two_owners("frozen_decay"), objective=inf.MAP())
    study.prepare(modes=("value", "frozen"))
    route = _LaneRoute(inf.TrustRegion(), study)
    point = np.asarray(study.x0, dtype=np.float64)
    return route, point, route.evaluate("blocks", point)


def _kept_times_rows(route, lane, kept_at, point):
    """``(J^T r, |r|^2 / 2)`` of one lane, unbatched: ``J`` its rows' Jacobian at ``kept_at`` in
    narrow coordinates, by forward mode, and ``r`` its rows at ``point``."""
    lanes = route.problem._lanes
    bucket, position = lanes.where[lane]
    entry = lanes.buckets[bucket]
    leaves = jax.device_put([leaf[position] for leaf in entry.leaves])
    inputs = jax.tree_util.tree_unflatten(entry.tree, leaves)
    columns = entry.gather[position]

    def rows(narrow):
        return _solve(entry.program, narrow, inputs)[0]

    jacobian = jax.jacfwd(rows)(jax.device_put(np.asarray(kept_at)[columns]))
    new = rows(jax.device_put(np.asarray(point)[columns]))
    return np.asarray(jacobian.T @ new), float(0.5 * new @ new)


def test_the_frozen_mode_at_the_blocks_point_gives_the_blocks_gradient_and_system(frozen):
    """At the point of the last blocks request a frozen request of every lane, or of one, gives
    the blocks gradient and cost, and the frozen system there is the blocks system."""
    route, point, blocks = frozen
    every = route.evaluate("frozen", point)
    one = route.evaluate("frozen", point, lanes=route.ids[1:])
    # measured 0.0 on every entry, workstation CPU 2026-11-09,
    # pytest tests/contracts/test_lowered_study.py -k frozen
    np.testing.assert_allclose(every.gradient, blocks.gradient, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(every.cost, blocks.cost, rtol=1e-12, atol=0.0)
    # measured 0.0, as above
    np.testing.assert_allclose(one.gradient[0, 0], blocks.gradient[0, 1], rtol=1e-12, atol=0.0)
    system = route.system(blocks, point)
    again = route.frozen_system(system, every, point)
    for ours, expected in zip(route.vectors(again), route.vectors(system)):
        # measured 0.0, as above
        np.testing.assert_allclose(ours, expected, rtol=1e-12, atol=0.0)
    # measured 0.0 relative, as above
    np.testing.assert_allclose(float(again.cost), float(system.cost), rtol=1e-12)


def test_the_frozen_mode_at_a_moved_point_steps_on_the_kept_jacobian(frozen):
    """At a moved point a frozen request of every lane, and of each lane alone, gives each lane's
    cost there and J^T r with J its Jacobian at the blocks point and r its rows there."""
    route, point, _ = frozen
    moved = point + np.asarray([0.03, -0.02, 0.01])
    every = route.evaluate("frozen", moved)
    for column, lane in enumerate(route.ids):
        gradient, cost = _kept_times_rows(route, lane, point, moved)
        alone = route.evaluate("frozen", moved, lanes=(lane,))
        # measured at most 1.5e-14 relative on the gradient and 2.9e-14 on the cost (batched
        # lanes against one unbatched solve), workstation CPU 2026-11-09, -k frozen
        np.testing.assert_allclose(every.gradient[0, column], gradient, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(alone.gradient[0, 0], gradient, rtol=1e-12, atol=0.0)
        # measured as above
        np.testing.assert_allclose(every.cost[0, column], cost, rtol=1e-12)


def test_a_frozen_system_of_some_lanes_replaces_the_gradient_of_their_members_only(frozen):
    """A frozen system from a request of one owner's lanes takes that owner's gradient from a
    request of every lane and keeps every other gradient of the blocks system; its cost is NaN."""
    route, point, blocks = frozen
    moved = point + np.asarray([0.0, -0.02, 0.01])
    system = route.system(blocks, point)
    every = route.frozen_system(system, route.evaluate("frozen", moved), moved)
    some = route.frozen_system(system, route.evaluate("frozen", moved, lanes=route.ids[1:]), moved)
    # measured 0.0, workstation CPU 2026-11-09, -k frozen
    np.testing.assert_allclose(some.gradient[1][1], every.gradient[1][1], rtol=1e-12, atol=0.0)
    np.testing.assert_array_equal(some.gradient[1][0], system.gradient[1][0])
    np.testing.assert_array_equal(some.root_gradient, system.root_gradient)
    assert np.isnan(float(some.cost)) and np.isfinite(float(every.cost))


def test_blocks_keep_no_jacobian_unless_the_frozen_mode_is_prepared(frozen):
    """Without the frozen mode prepared a blocks request keeps nothing and a frozen request is
    refused; with it, a lane that has no blocks result yet is refused by name."""
    # A study of its own: a nested fit with a polish prepares the frozen mode on its study.
    study = ds.lower(_two_owners("unkept_decay"), objective=inf.MAP())
    study.prepare()
    route = _LaneRoute(inf.TrustRegion(), study)
    point = np.asarray(study.x0, dtype=np.float64)
    route.evaluate("blocks", point)
    assert route.problem._lanes.kept == {}
    with pytest.raises(ValueError, match="prepare"):
        route.evaluate("frozen", point)
    fresh = _LaneRoute(inf.TrustRegion(), frozen[0].problem)
    with pytest.raises(ValueError, match="no kept Jacobian"):
        fresh.evaluate("frozen", frozen[1])


def test_a_member_whose_step_cannot_be_bracketed_is_held_when_asked(attempt):
    """A member whose subtree has a non-finite gradient has no finite step inside its radius: the
    members' step raises, or, with hold=True, gives that member a zero step and a nan multiplier
    and every other member the step it takes without the hold."""
    import equinox as eqx
    import jax.numpy as jnp

    _, system, _, coordinates, _, radius, _ = attempt
    gradient = jnp.asarray(system.gradient[1]).at[1].set(jnp.nan)
    poisoned = eqx.tree_at(
        lambda s: s.gradient, system, (None, gradient) + tuple(system.gradient[2:])
    )
    count = system.counts[0]
    radii, active = np.full((count,), radius), np.ones((count,), dtype=bool)
    scale = coordinates.scale
    with pytest.raises(ValueError, match="could not bracket"):
        elimination.inner_secular_step(poisoned, scale, radii, 1, active)
    step, _, multipliers, _ = elimination.inner_secular_step(
        poisoned, scale, radii, 1, active, hold=True
    )
    clean, _, clean_multipliers, _ = elimination.inner_secular_step(system, scale, radii, 1, active)
    owners = elimination.node_of_columns(system, 1)
    assert np.isnan(multipliers[1]) and np.all(step[owners == 1] == 0.0)
    others = (owners >= 0) & (owners != 1)
    np.testing.assert_array_equal(step[others], np.asarray(clean)[others])
    np.testing.assert_array_equal(multipliers[[0, 2]], clean_multipliers[[0, 2]])


def test_a_member_with_non_finite_sensitivities_at_a_finite_cost_retreats_in_the_polish():
    """A member whose lanes solve at a finite cost but give non-finite Gauss-Newton blocks at its
    polished point has its lanes recorded as failed: it retreats along its polish step and goes
    back to where its lanes solved, at a finite cost; at an accepted step such blocks end the fit
    with an error naming the member."""
    from tests.support.inference import (
        NOISE,
        TIMES,
        decay_experiment,
        decay_values,
        mean_measurement,
        solver,
    )

    decay = decay_recipe(
        "nonfinite_blocks_decay",
        source=True,
        rate_prior=inf.NormalPrior(mean=0.5, scale=0.5),
        source_prior=inf.NormalPrior(mean=0.0, scale=0.2),
    )
    start = jax.numpy.asarray(decay_values(TIMES, rate=0.45, source=0.0))

    def poisoned_mean(state):
        # the mean, plus sqrt(m - m) = 0 whose derivative is infinite, once the prediction leaves
        # the start trajectory: a finite cost with non-finite sensitivities off the start point
        value = jax.numpy.mean(state)
        frozen = jax.lax.stop_gradient(value)
        moved = jax.numpy.min(jax.numpy.abs(frozen - start)) > 1e-4
        return value + jax.numpy.where(moved, jax.numpy.sqrt(value - frozen), 0.0)

    experiments = []
    for index, (owner, source) in enumerate(CELLS):
        experiment = decay_experiment(decay, owner, source=source, noise=(index + 1) * NOISE)
        if owner == "cell-b":
            values = experiment.measurements[0].values
            experiment = inf.Experiment(
                model=decay.model,
                solver=solver(1e-6, 1e-8, "dense"),
                t_span=(0.0, float(TIMES[-1])),
                initial_state=decay.initial_state,
                measurements=(mean_measurement(values, TIMES, observe=poisoned_mean),),
                id=owner,
            )
        experiments.append(experiment)
    study = inf.Study(
        tuple(experiments),
        parameters=ds.ParameterSet(shared=(decay.rate,), varying={"cell": (decay.source,)}),
        clusters={"cell": tuple(owner for owner, _ in CELLS)},
        independent=True,
    )
    lowered = ds.lower(study, objective=inf.MAP())
    fit = small_fit(
        lowered, inf.TrustRegion(max_steps=0, nested_at="cell", inner_start_iterations=2)
    )
    assert np.isfinite(fit.cost) and int(fit.work["inner_retreats"][1]) > 0
    assert {str(kind) for kind in fit.work["failure_kind"]} == {"nonfinite_blocks_at_finite_cost"}
    assert all(fit.work["failure_inner"])
    with pytest.raises(ValueError, match="cell-b"):
        small_fit(lowered, inf.TrustRegion(max_steps=6, nested_at="cell"))


def _banded_toy(name, band, hump=None):
    """The linear two-owner toy of ``_linear_toy`` (m = (3, 2, 1.1)) on one model per owner:
    cell-a's lanes have infinite sensitivities at a finite cost while its source lies in ``band``,
    and with ``hump`` a narrow rise of its cost there; cell-b's lanes are the plain toy's."""
    import jax.numpy as jnp

    from diff_soup.domains import cartesian_grid_1d
    from tests.support.inference import TIMES, solver

    scale, m, times = 0.02, np.array([3.0, 2.0, 1.1]), jnp.asarray(TIMES)

    def a(t):
        return scale / jnp.sqrt(5.0) * jnp.ones_like(t)

    def b(t):
        return scale * (-0.9 / jnp.sqrt(5.0) + jnp.sqrt(0.19) * (4.0 * t - 2.0) / jnp.sqrt(10.0))

    def observed(q, banded):
        value = q.p.rate * a(q.t) + q.p.source * b(q.t)
        if not banded:
            return value
        if hump is not None:
            value = value + 3.0 * scale * jnp.exp(-(((q.p.source - hump) / 0.05) ** 2))
        inside = (q.p.source > band[0]) & (q.p.source < band[1])
        # sqrt(0) adds nothing to the value and an infinite derivative inside the band
        return value + jnp.where(inside, jnp.sqrt(value - jax.lax.stop_gradient(value)), 0.0)

    experiments, handles = [], []
    for i, owner in enumerate(("cell-a", "cell-b")):
        spec = ds.problem(f"{name}_{owner}")
        spec.domain("line", cartesian_grid_1d(1, 0.0, 1.0, method="fvm"))
        handles.append(
            (
                spec.param("rate", value=0.9, learnable=True),
                spec.param("source", value=0.0, learnable=True),
            )
        )
        spec.field("u", mass="differential", scale=1.0, init=lambda x: jnp.ones_like(x))
        spec.equation(writes="u", reads=("u",))(lambda q: -0.5 * q.u)
        spec.observe.scalar(name="exact", fn=lambda q, banded=i == 0: observed(q, banded))
        values = m[0] * a(times) + m[1 + i] * b(times)
        measurement = inf.Measurement(
            "exact", times=times, values=values, observe="exact", likelihood=inf.Gaussian(scale)
        )
        experiments.append(
            inf.Experiment(
                model=spec.build(),
                solver=solver(),
                t_span=(0.0, 1.0),
                initial_state=spec.assemble_state({}),
                measurements=(measurement,),
                id=owner,
            )
        )
    rate, source = handles[0]
    parameters = ds.ParameterSet(shared=(rate,), varying={"cell": (source,)})
    study = inf.Study(
        tuple(experiments),
        parameters=parameters,
        clusters={"cell": ("cell-a", "cell-b")},
        independent=True,
    )
    # cell-b starts at its minimum for the start rate 2: only cell-a moves in the start polish
    return ds.lower(study).with_start(np.array([2.0, 0.5, 0.2]))


def test_a_member_whose_retreat_raises_its_cost_goes_back_to_where_its_polish_started():
    """cell-a's start polish reaches its minimum 1.1 for the start rate, inside the band, and
    retreats halfway, to the hump at 0.8, where its cost is above its start's: it goes back to its
    start 0.5 rather than keep the retreated point."""
    lowered = _banded_toy("retreat_hump_toy", band=(1.0, 1.2), hump=0.8)
    solver = inf.TrustRegion(
        max_steps=0, nested_at="cell", inner_start_iterations=1, radius_init=100.0
    )
    fit = small_fit(lowered, solver)
    assert int(fit.work["inner_retreats"][0]) == 1
    assert float(fit.params[1]) == 0.5


def test_a_member_that_goes_back_to_its_start_takes_its_next_step_on_the_jacobian_there():
    """cell-a's start polish and each of its retreats land inside the band, so it goes back to its
    start; it is evaluated again there, and at every later attempt every member's stationarity
    number is finite, as its Jacobian of the abandoned point would not make it."""
    records = _Records()
    lowered = _banded_toy("retreat_band_toy", band=(0.55, 1.2))
    solver = inf.TrustRegion(
        max_steps=3, nested_at="cell", inner_start_iterations=1, radius_init=100.0
    )
    fit = small_fit(lowered, solver, callbacks=(records,))
    assert int(fit.work["inner_retreats"][0]) == 3
    numbers = np.array([info.member_stationarity for info, _ in records.steps], dtype=float)
    assert numbers.size and np.all(np.isfinite(numbers))


def test_trust_region_takes_a_bare_constraint_or_gauge_as_a_sequence_of_one():
    """constraints= and gauges= take one LinearConstraint or Gauge as a sequence of one."""
    from diff_soup.optimization.inference.statistics import LinearConstraint

    row, gauge = LinearConstraint({"rate": 1.0}, rhs=1.0), inf.Gauge.pin("rate", 1.0)
    solver = inf.TrustRegion(constraints=row, gauges=gauge)
    assert (solver.constraints, solver.gauges) == ((row,), (gauge,))


def test_bootstrap_with_its_default_solver_refuses_a_fit_made_under_inequality_rows(lowered):
    """The replicates of the default solver step without inequality rows, so a bootstrap of a fit
    made under them with solver=None is refused, naming inequalities=."""
    _, study, _ = lowered
    rows = inf.InequalityRows(lambda own, w, d: own[:1] - 0.02, level="cell")
    fit = small_fit(study, inf.TrustRegion(max_steps=30, inequalities=(rows,)))
    with pytest.raises(ds.ConfigurationError, match="inequalities"):
        inf.bootstrap(study, fit, replicates=2, key=jax.random.key(3), steps=1)


@pytest.mark.parametrize(
    ("stop", "sigma", "weights", "status"),
    [
        ("attempts", 1e-6, [0.0, 1.0, 2.0], "converged"),
        ("attempts", 0.5, [0.0, 1.0, 2.0], "failed"),
        ("attempts", 0.5, [1.0, 1.0, 1.0], "converged"),
        ("evaluation_noise", 1e-6, [0.0, 1.0, 2.0], "converged"),
    ],
)
def test_a_replicate_without_a_step_is_kept_where_it_needs_none(stop, sigma, weights, status):
    """A bootstrap replicate that ends without an accepted step from a converged fit is kept as
    converged when its point passes the converged test or its weights are the original sample's
    (the fit is then its own answer); otherwise it fails with no_step."""
    from types import SimpleNamespace

    from diff_soup.optimization.inference.hierarchical._replicates import _Member, _Settings

    member = SimpleNamespace(
        accepted=0,
        noise_changes=[],
        lock=0,
        grad_threshold=None,
        on_rows=lambda: True,
        route=SimpleNamespace(constraint_matrix=np.zeros((0, 1))),
        weights=np.asarray(weights),
        start_converged=True,
    )
    settings = _Settings(
        view=None,
        bounds=None,
        fixed=np.zeros((0,), dtype=np.int64),
        x_scale=None,
        grad_tolerance=None,
        step_tol=0.0,
        cost_tol=1e-4,
        cost_atol=0.0,
        stationarity_tol=None,
        eta=1e-4,
        radius_init=1.0,
        radius_max=1e3,
        max_invalid=5,
        relaxed=False,
        noise_limit=None,
        steps=1,
        max_attempts=4,
    )
    member.passes_converged_test = lambda *a, **k: _Member.passes_converged_test(member, *a, **k)
    member.needs_no_step = lambda *a, **k: _Member.needs_no_step(member, *a, **k)
    _Member.end(member, settings, stop, sigma=sigma)
    assert member.status == status
    assert member.reason == (None if status == "converged" else "no_step")


def test_a_solve_under_members_rows_equal_on_own_values_is_the_dense_kkt_solve(frozen):
    """A damped solve under a member's two rows equal on its own values (its block of rows is
    singular; the rows differ on the shared value) gives the step, inverse-norm and multipliers of
    the dense constrained system."""
    import dataclasses

    route, point, blocks = frozen
    system = route.system(blocks, point)
    rows = elimination.MemberRows(
        coefficients=jax.numpy.asarray([[[1.0, 1.0]], [[0.0, 1.0]]]),
        above=(jax.numpy.asarray([[[0.5, -0.3]], [[1.0, 0.2]]]),),
        target=jax.numpy.asarray([[0.01, -0.02], [0.03, 0.0]]),
        active=jax.numpy.asarray([[True, True], [False, False]]),
    )
    held = dataclasses.replace(system, member_rows=(None, rows) + (None,) * (system.depth - 1))
    damping = 0.3
    step, q_squared = elimination.solve_damped(held, damping)
    multipliers = elimination.row_multipliers(held, np.ones(3), damping)
    matrix, gradient = elimination.level_dense(system)
    matrix = matrix + damping * np.eye(3)
    # Joint columns: the shared rate, then each owner's source; member 0's two rows.
    rows_dense = np.asarray([[0.5, 1.0, 0.0], [-0.3, 1.0, 0.0]])
    kkt = np.block([[matrix, rows_dense.T], [rows_dense, np.zeros((2, 2))]])
    solution = np.linalg.solve(kkt, np.concatenate([-gradient, [0.01, -0.02]]))
    expected = np.concatenate([solution[:3], step @ np.linalg.solve(matrix, step) * np.ones(1)])
    ours = np.concatenate([np.asarray(step), [float(q_squared)]])
    # measured 4.9e-14 relative on the step and q^2 and 4.8e-15 on the multipliers (the lifted
    # block refined to eps^0.75), workstation CPU 2026-11-09,
    # pytest tests/contracts/test_lowered_study.py -k members_rows
    np.testing.assert_allclose(ours, expected, rtol=1e-9, atol=0.0)
    # measured as above
    np.testing.assert_allclose(multipliers[:2], solution[3:], rtol=1e-9, atol=0.0)


def test_a_frozen_request_of_one_owner_runs_its_calls_only_on_lanes_cut_by_member():
    """On lanes cut by member (a nested fit's, on a CPU) a frozen request of one owner runs one
    call of its one lane, and gives the gradient a request of every lane gives on that lane; on a
    GPU the lanes stay whole and the request runs the bucket's call."""
    from diff_soup.optimization.inference.engine._batched import cut_by_member

    study = ds.lower(_two_owners("cut_decay"), objective=inf.MAP())
    route = _LaneRoute(inf.TrustRegion(), study)
    cut = cut_by_member(route.problem._lanes, {lane: n for n, lane in enumerate(route.ids)})
    route.problem.prepare(modes=("value", "frozen"))
    point = np.asarray(study.x0, dtype=np.float64)
    route.evaluate("blocks", point)
    moved = point + np.asarray([0.02, -0.03, 0.01])
    every = route.evaluate("frozen", moved)
    one = route.evaluate("frozen", moved, lanes=route.ids[1:])
    assert tuple(one.batches[0]) == ((1, 1, 1) if cut else (1, 2, 1))
    # measured 0.0, workstation CPU 2026-11-09, pytest tests/contracts/test_lowered_study.py -k cut_by_member
    np.testing.assert_allclose(one.gradient[0, 0], every.gradient[0, 1], rtol=1e-12, atol=0.0)


def _regularizer_program_size(width):
    """The operations of the level system's regularizer program for one dense block of ``width``."""
    counts, widths = (2,), (2, width)
    offsets = _offsets(counts, widths)
    columns = tuple(range(offsets[1], offsets[1] + width))
    matrix = jnp.eye(width) + 0.5

    class Regularizer:
        def residual(self, x):
            return matrix @ x[np.asarray(columns)]

        def block_rows(self, x):
            return [(columns, self.residual(x), matrix)]

    x = jnp.ones((offsets[-1],))
    layout = (counts, widths, offsets, (None, (None,)), np.float64)
    plan = _regularizer_plan(Regularizer(), np.asarray(x), *layout, None, None, None, None)
    return len(equations(jax.make_jaxpr(plan.program)(x)))


def test_a_regularizer_block_of_any_width_lowers_to_the_same_number_of_operations():
    """A prior block over a member's 64 values traces as many operations as one over 8."""
    assert _regularizer_program_size(64) == _regularizer_program_size(8)


@pytest.mark.parametrize("nested_at", [None, "cell"])
def test_accepted_steps_report_the_predicted_decrease_their_gain_ratio_divides(
    lowered, tmp_path, nested_at
):
    """`StepInfo.predicted` is positive on accepted steps, `rho` is the cost decrease over it
    and the log line prints it."""
    _, study, _ = lowered
    steps = []

    class Record(inf.Callback):
        def on_step(self, info):
            steps.append(info)

    path = tmp_path / "fit.log"
    small_fit(
        study,
        inf.TrustRegion(max_steps=6, nested_at=nested_at),
        callbacks=(Record(), inf.LogCallback(str(path))),
    )
    accepted = [(before, info) for before, info in zip(steps, steps[1:]) if info.accepted]
    assert accepted
    for before, info in accepted:
        assert info.predicted > 0
        # measured 1e-12 relative difference at most, CPU workstation 2026-11-20,
        # pytest tests/contracts/test_lowered_study.py
        np.testing.assert_allclose(
            info.rho, (before.cost - info.cost) / info.predicted, rtol=1e-8
        )
    assert "pred=" in path.read_text()


@pytest.mark.parametrize("held", ["inequality", "equality"])
def test_a_box_side_crossed_under_a_held_row_is_held_while_the_other_values_take_their_step(held):
    """cell-a's row (source_a <= 1, or the equality row source_a = 1) is held at the start, where
    the rate's gradient is 0, and the step that takes cell-b's source to its minimum drags the
    rate 76 times past its lower bound: the first step holds both at their boundaries and takes
    cell-b's source to the minimum under them, instead of shortening the whole step to 1/76 at
    the rate's bound."""
    from diff_soup.optimization.inference.statistics import LinearConstraint

    m = np.array([2.0, 2.0, 1.1])
    if held == "inequality":
        limits = {"cell-a": jnp.asarray(1.0), "cell-b": jnp.asarray(5.0)}
        rows = inf.InequalityRows(lambda own, w, d: own[:1] - d, level="cell", data=limits)
        optimizer = inf.TrustRegion(max_steps=1, radius_init=100.0, inequalities=(rows,))
    else:
        row = LinearConstraint({"source@cell-a": 1.0}, rhs=1.0)
        optimizer = inf.TrustRegion(max_steps=1, radius_init=100.0, constraints=(row,))
    toy = _linear_toy(f"box_and_{held}_toy", m, rate_bounds=(1.99, None))
    records = _Records()
    small_fit(toy.with_start(np.array([2.0, 1.0, 2.1])), optimizer, callbacks=(records,))
    # The minimum with rate = 1.99 and source_a = 1 held: source_b's row of H (z - m) vanishes.
    expected = np.array([1.99, 1.0, m[2] + 0.9 * (1.99 - m[0])])
    # measured 2.2e-16 worst difference, both rows (source_b at 2.078, 1/76 of its way, when the
    # whole step was shortened), CPU workstation 2026-12-08, tests/contracts/test_lowered_study.py
    np.testing.assert_allclose(records.steps[0][0].params, expected, rtol=0.0, atol=1e-10)


@pytest.mark.parametrize("steps", [0, 1])
def test_a_replicate_step_under_an_equality_row_holds_the_box_side_it_crosses(steps):
    """The box-and-equality toy with a third owner, bootstrapped from near the start of the test
    above: each replicate's one-step estimate (steps=0) and its first accepted step (steps=1)
    hold the rate at its lower bound and cell-a's source on its row, and take the other sources to
    their minima under them, which no weight moves, instead of shortening the whole step to about
    1/65 at the rate's bound."""
    from diff_soup.optimization.inference.statistics import LinearConstraint

    m = np.array([2.0, 2.0, 1.1, 0.6])
    row = LinearConstraint({"source@cell-a": 1.0}, rhs=1.0)
    toy = _linear_toy(f"replicate_box_toy_{steps}", m, rate_bounds=(1.99, None))
    near = small_fit(
        toy.with_start(np.array([2.0, 1.0, 2.1, 1.6])),
        inf.TrustRegion(max_steps=1, radius_init=1e-6, constraints=(row,)),
    )
    boot = inf.bootstrap(
        toy, near, replicates=3, key=jax.random.key(5), steps=steps,
        solver=inf.TrustRegion(radius_init=100.0, constraints=(row,)), require_converged=False,
    )
    if steps:
        # The step reaches the minimum under the held rows, where the next attempt's test ends.
        assert list(boot.outcomes.status[:3]) == ["converged"] * 3
        points = np.asarray(boot.outcomes.points)[:3]
    else:
        points = np.asarray(boot.one_step.estimates)
    # Under rate = 1.99 and source_a = 1 held, each other owner's row of H (z - m) vanishes.
    expected = np.array([1.99, 1.0, m[2] + 0.9 * (1.99 - m[0]), m[3] + 0.9 * (1.99 - m[0])])
    # measured 4.4e-16 worst difference, both steps (2.07 for cell-b's source, about 1/65 of its
    # way, when the whole step was shortened), CPU workstation 2026-12-08, leftovers/work/probe1.py
    np.testing.assert_allclose(points, np.tile(expected, (3, 1)), rtol=0.0, atol=1e-10)


@pytest.mark.parametrize("nested_at", [None, "cell"])
def test_a_members_box_side_beside_an_inequality_row_ends_the_fit_at_the_constrained_minimum(
    nested_at,
):
    """cell-a's row (source_a <= 1) and cell-b's own box (source_b >= 1.5), both binding at the
    minimum: the joint fit and the nested fit, whose members' polish holds the box's side as a row
    of the cut level, end at the closed-form minimum with the row and the side held."""
    m = np.array([2.0, 2.0, 1.1])
    limits = {"cell-a": jnp.asarray(1.0), "cell-b": jnp.asarray(5.0)}
    rows = inf.InequalityRows(lambda own, w, d: own[:1] - d, level="cell", data=limits)
    optimizer = inf.TrustRegion(
        max_steps=40, radius_init=100.0, inequalities=(rows,), nested_at=nested_at
    )
    toy = _linear_toy(f"member_box_toy_{nested_at}", m, boxes={"cell-b": (1.5, None)})
    fit = small_fit(toy.with_start(np.array([2.0, 0.5, 2.0])), optimizer)
    # With both sources held the rate's row of H (z - m) vanishes: 2 dr = 0.9 (ds_a + ds_b).
    expected = np.array([m[0] + 0.45 * (1.0 - m[1] + 1.5 - m[2]), 1.0, 1.5])
    # measured 4.8e-9 worst difference joint (4 accepted steps, the box's scaling approaching the
    # side) and 2.2e-16 nested (2), CPU workstation 2026-12-08, leftovers/work/probe2.py
    np.testing.assert_allclose(fit.params, expected, rtol=0.0, atol=1e-8)


def test_rows_on_a_nearly_singular_model_let_the_fit_take_its_gauss_newton_steps():
    """Rows that never bind, on a model whose matrix is nearly singular (coupling 1 - 1e-9), from
    a start 1 along its soft direction: the solve under the rows counts as refined at the
    accuracy the matrix allows, and the fit steps to the minimum's cost, 0."""
    m = np.array([3.0, 2.0, 1.1])
    rows = inf.InequalityRows(lambda own, w, d: own[:1] - 10.0, level="cell")
    toy = _linear_toy("singular_rows_toy", m, coupling=1.0 - 1e-9)
    start = m + np.ones(3) / np.sqrt(3.0) + np.array([0.0, 0.01, -0.01])
    fit = small_fit(toy.with_start(start), inf.TrustRegion(max_steps=10, inequalities=(rows,)))
    # measured 1.0e-27 of the start's cost after 4 accepted steps (the first attempt raised "could
    # not bracket" when the residual was measured against |H s|), CPU workstation 2026-12-08
    assert fit.n_accepted > 0 and fit.cost <= 1e-12 * fit.cost_history[0]


def _pulled_toy(name, m):
    """The linear toy (m its minimum) on one model per owner, whose observation, under forward
    differentiation only, is pulled halfway to the owner's data: a request with derivatives
    finds a quarter of the cost a request without finds at the same point, the same minimum."""
    import jax.numpy as jnp

    from diff_soup.domains import cartesian_grid_1d
    from tests.support.inference import TIMES, solver

    scale, times = 0.02, jnp.asarray(TIMES)

    def basis(t):
        b = -0.9 / jnp.sqrt(5.0) + jnp.sqrt(0.19) * (4.0 * t - 2.0) / jnp.sqrt(10.0)
        return scale / jnp.sqrt(5.0) * jnp.ones_like(t), scale * b

    @jax.custom_jvp
    def pulled(value, data):
        return value

    @pulled.defjvp
    def _pulled_jvp(primals, tangents):
        return primals[0] + 0.5 * (primals[1] - primals[0]), tangents[0]

    experiments, handles = [], []
    for i, owner in enumerate(("cell-a", "cell-b")):
        spec = ds.problem(f"{name}_{owner}")
        spec.domain("line", cartesian_grid_1d(1, 0.0, 1.0, method="fvm"))
        rate = spec.param("rate", value=0.9, learnable=True)
        handles.append((rate, spec.param("source", value=0.0, learnable=True)))
        spec.field("u", mass="differential", scale=1.0, init=lambda x: jnp.ones_like(x))
        spec.equation(writes="u", reads=("u",))(lambda q: -0.5 * q.u)

        def observed(q, own=m[1 + i]):
            a, b = basis(q.t)
            return pulled(q.p.rate * a + q.p.source * b, m[0] * a + own * b)

        spec.observe.scalar(name="exact", fn=observed)
        a, b = basis(times)
        measurement = inf.Measurement(
            "exact", times=times, values=m[0] * a + m[1 + i] * b, observe="exact",
            likelihood=inf.Gaussian(scale),
        )
        experiments.append(
            inf.Experiment(
                model=spec.build(), solver=solver(), t_span=(0.0, 1.0),
                initial_state=spec.assemble_state({}), measurements=(measurement,), id=owner,
            )
        )
    parameters = ds.ParameterSet(shared=(handles[0][0],), varying={"cell": (handles[0][1],)})
    clusters = {"cell": ("cell-a", "cell-b")}
    return ds.lower(
        inf.Study(tuple(experiments), parameters=parameters, clusters=clusters, independent=True)
    )


def test_the_gain_ratio_compares_costs_of_requests_without_derivatives_only():
    """On a model whose request with derivatives finds a quarter of the cost a request without
    finds, each step is judged on two costs of requests without: the fit reaches the minimum,
    warns once of the disagreement and reports it at every attempt (judged against the other
    kind's cost at its point, every step would be rejected)."""
    m = np.array([3.0, 2.0, 1.1])
    records = _Records()
    with pytest.warns(RuntimeWarning, match="value request"):
        fit = small_fit(
            _pulled_toy("pulled_toy", m).with_start(np.array([2.0, 0.5, 0.5])),
            inf.TrustRegion(max_steps=40),
            callbacks=(records,),
        )
    disagreement = records.steps[0][0].pass_disagreement
    # measured -0.75 to 1.1e-16, then 2.4e-8 from m after 26 steps (none accepted, 1.5 from m,
    # against the blocks cost), CPU workstation 2026-12-08, tests/contracts/test_lowered_study.py
    assert fit.n_accepted > 0 and abs(disagreement + 0.75) <= 1e-12
    np.testing.assert_allclose(fit.params, m, rtol=0.0, atol=1e-6)


_HOLDS = ((1.0, 3), (0.0, 2), (-1.0, 3), (0.0, 2))


def _stiff_schedule_study(schedules=None):
    """A stiff relaxation on twelve cells under a schedule of current holds and rests, three
    shared parameters, solved by JIDA: its first step has a leading coefficient of 2e8.
    ``schedules`` maps experiment ids to their segments' ``(current, duration)``, one experiment
    per entry on one model; ``None`` is the one experiment ``stiff`` under ``_HOLDS``."""
    from diff_soup.domains import cartesian_grid_1d

    n = 12
    spec = ds.problem("repeat_stiff").domain("line", cartesian_grid_1d(n, 0.0, 1.0, method="fvm"))
    handles = tuple(spec.param(name, value=v, learnable=True) for name, v in _STIFF.items())
    for name in ("a", "b"):
        spec.field(name, mass="differential", scale=1.0, init=lambda x: 0.5 * jnp.ones_like(x))
    spec.global_var("I_cell", initial=0.0, mass="algebraic")
    spec.observe.scalar(name="current", fn=lambda q: q["I_cell"])
    spec.observe.scalar(name="voltage", fn=lambda q: jnp.mean(q.b**3))

    def diffusion(a):
        padded = jnp.concatenate([a[:1], a, a[-1:]])
        return (padded[2:] - 2 * a + padded[:-2]) * n**2

    spec.equation(writes="a", reads=("a", "b", "I_cell"))(
        lambda q: (
            q.p.D * diffusion(q.a)
            - q.p.k * (q.a - q.b**3)
            + q["I_cell"] * jnp.linspace(1.0, 0.0, n)
        )
    )
    spec.equation(writes="b", reads=("a", "b"))(lambda q: q.p.g * (q.a - q.b) - 0.05 * q.b)
    spec.control.operational(
        name="terminal", current="current", voltage="voltage", current_unknown="I_cell"
    )
    model = spec.build()
    times = np.linspace(0.5, 10.0, 20)
    experiments = tuple(
        inf.Experiment(
            model=model,
            solver=ds.JIDA(**_STIFF_SOLVER),
            t_span=(0.0, 10.0),
            initial_state=jnp.concatenate([jnp.full((2 * n,), 0.5), jnp.zeros((1,))]),
            measurements=(
                inf.Measurement(
                    "voltage",
                    times,
                    0.2 + 0.01 * np.sin(times),
                    observe="voltage",
                    likelihood=inf.Gaussian(sigma=0.01),
                ),
            ),
            schedule=ds.Schedule([ds.Segment(current=c, duration=d) for c, d in segments]),
            id=name,
        )
        for name, segments in (schedules or {"stiff": _HOLDS}).items()
    )
    return ds.lower(
        inf.Study(experiments, parameters=ds.ParameterSet(shared=handles), independent=True)
    )


_STIFF = {"D": 0.3, "k": 200.0, "g": 1.5}
#: The tolerances of the cell 28 fit's tight passes (requested, not asserted bounds).
_STIFF_SOLVER = {"rtol": 1e-6, "atol": 1e-8, "linear": "dense"}


def test_a_blocks_request_takes_the_steps_and_cost_of_a_value_request_and_both_repeat():
    """The forward slopes stay out of the step control, so at one point a blocks request takes
    the accepted steps of a value request and gives its cost to 1e-14 relative, and a request
    of either mode made again gives the same."""
    from diff_soup.optimization.inference import engine

    study = _stiff_schedule_study()
    study.prepare(modes=("value", "blocks"))
    point = np.asarray(study.x0, dtype=np.float64)
    runs = [study.evaluate(engine.Request(mode=m, points=point)) for m in ("blocks", "value") * 2]
    found = [(float(np.ravel(r.cost)[0]), int(np.ravel(r.work.accepts)[0])) for r in runs]
    # measured equal to the last bit (552 steps) where d881e7e gave blocks 540 steps and value
    # 541, 2.1e-17 relative apart, workstation CPU 2026-12-08, pytest -k blocks_request_takes
    assert [steps for _, steps in found] == [found[0][1]] * 4
    # The cost may differ in its last places: measured 4032.5748208479695 and 4032.574820847969
    # (one unit in the last place, 1.1e-16 relative, the same 551 steps) on the B200 in a run of
    # the whole file, equal alone (2026-12-08); 1e-14 allows about 90 such units.
    np.testing.assert_allclose([cost for cost, _ in found], found[0][0], rtol=1e-14, atol=0)


def test_records_with_constant_and_varying_targets_share_one_bucket_and_step_as_alone():
    """A record whose current ramps (a target of degree one) and one whose current is held
    (constant targets) run in one bucket: the held record's terms are padded with zeros, so in
    the batch it takes the accepted steps and gives the cost it gives alone."""
    from diff_soup.optimization.inference import engine

    ramp = ((1.0, 3), ((0.0, 0.2), 2), (-1.0, 3), (0.0, 2))
    both = _stiff_schedule_study({"ramp": ramp, "held": _HOLDS})
    assert [tuple(bucket.lanes) for bucket in both.plan().buckets] == [("ramp", "held")]
    found = {}
    for name, study in (("both", both), ("alone", _stiff_schedule_study({"held": _HOLDS}))):
        study.prepare(modes=("value",))
        r = study.evaluate(engine.Request(mode="value", points=np.asarray(study.x0)))
        lane = list(r.lane_ids).index("held")
        found[name] = (float(np.asarray(r.cost)[0, lane]), int(np.asarray(r.work.accepts)[0, lane]))
    assert found["both"][1] == found["alone"][1]
    # measured equal to the last bit (4032.5748208479613, 552 steps, in the batch and alone) where
    # the base put the two records in two buckets, workstation CPU 2026-12-09, pytest -k
    # share_one_bucket; 1e-12 leaves room for a batch of two summing in another order on a card.
    np.testing.assert_allclose(found["both"][0], found["alone"][0], rtol=1e-12, atol=0)


class _StopAtAttempt(inf.Callback):
    def __init__(self, attempt):
        self.attempt, self.attempts = attempt, 0

    def on_step(self, info):
        self.attempts += 1
        if self.attempts == self.attempt:
            raise inf.StopFit()


def test_a_resumed_fit_reports_the_disagreement_of_its_whole_run(tmp_path):
    """The pulled toy's fit, stopped at its 20th attempt (past the 10 attempts whose disagreement
    it counts) and resumed from its checkpoint, reports the uninterrupted fit's count and largest
    size of the disagreement between the two kinds of request, and the two runs warn of it once
    between them: the resumed run measures the evaluation noise against the run's first cost
    scale, not its own."""
    import warnings

    study = _pulled_toy("pulled_resume_toy", np.array([3.0, 2.0, 1.1]))
    study = study.with_start(np.array([2.0, 0.5, 0.5]))
    with pytest.warns(RuntimeWarning, match="value request"):
        whole = small_fit(study, inf.TrustRegion(max_steps=40))
    warned = []
    for callbacks in ((_StopAtAttempt(20),), ()):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            part = small_fit(
                study, inf.TrustRegion(max_steps=40), callbacks=callbacks, checkpoint=tmp_path
            )
        warned += [w for w in caught if "value request" in str(w.message)]
    names = ("pass_disagreement_points", "pass_disagreement_largest")
    # measured 10 points of 26 attempts, the resumed run 6 when its counts started again, CPU
    # workstation 2026-12-08, leftovers/work/probe3.py
    assert part.n_steps == whole.n_steps and whole.info[names[0]] == 10
    assert {name: part.info[name] for name in names} == {name: whole.info[name] for name in names}
    assert len(warned) == 1

"""Solve outputs and control: save grids and SaveAt, named outputs, terminal buffers, events
and affects, operational controls, schedules, and continuing a solve from its history."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import diff_soup as ds
from diff_soup.timestepping import Bisection, EventSet
from tests.support.problems import (
    ConstrainedDAE,
    DecayODE,
    observed_recipe,
    operational_cell,
    thirds_dae,
)

_THETA = jnp.asarray(0.4)
#: Solver and root-finder settings (requested tolerances, not asserted bounds).
_TIGHT = {"rtol": 1e-7, "atol": 1e-9}
_ROOT = {"rtol": 1e-10, "atol": 1e-12}
_FINE = {"rtol": 1e-8, "atol": 1e-10}
_RESISTANCE = {"rtol": 1e-10, "atol": 1e-12}
_VDP = {"rtol": 1e-6, "atol": 1e-8}
_FLOOR = {"rtol": 1e-8, "atol": 1e-12}
_PROJECTED = ds.DenseOutputPolicy(mode="projected")
# measured worst event-time error 1.1e-9 (projected DAE cutoff; 1.0e-13 for a time event),
# CPU VM 2026-10-22, pytest tests/public_api/test_solve_outputs.py
_ROOT_BOUND = 1e-8
# measured 2.7e-13 in the terminal state at the roots 0.4 and 0.6, CPU VM 2026-10-22,
# pytest tests/public_api/test_solve_outputs.py::test_a_terminating_event_keeps_a_canonical_capacity_prefix
_DAE_ROOT_BOUND = 1e-11
# measured 1.2e-9 relative against the closed form, CPU VM 2026-10-22,
# pytest tests/public_api/test_solve_outputs.py::test_an_affect_without_controls_keeps_epoch_zero_and_restarts_the_solver
_AFFECT_BOUND = 1e-6
# measured 0.0 on the held rows and 7.6e-9 in the switch time, CPU VM 2026-10-22,
# pytest tests/public_api/test_solve_outputs.py::test_an_operational_switch_changes_the_row_and_owns_its_samples_by_epoch
_SWITCH_BOUND = 1e-7
# measured first step of the continued solve 1.5e-2 against the configured 1e-6, CPU VM
# 2026-10-22, pytest tests/public_api/test_solve_outputs.py::test_a_solve_given_its_history_continues_the_integrator
_CONTINUED_STEP = 1e-3
# measured 1.004 times the one solve's accepted steps, CPU VM 2026-10-22,
# pytest tests/public_api/test_solve_outputs.py::test_a_solve_given_its_history_continues_the_integrator
_COUNT_BOUND = 1.05
# measured 2.5e-6 against the one solve in the max norm, CPU VM 2026-10-22,
# pytest tests/public_api/test_solve_outputs.py::test_a_solve_given_its_history_continues_the_integrator
_END_BOUND = 1e-4


_ODE, _DAE = DecayODE(), ConstrainedDAE()


def _jndf():
    return ds.JNDF.stock(linear="dense", **_TIGHT)


def _time_stop(time, state, args, *, control=None, **kwargs):
    return time - control["stop"]


def _algebraic_cutoff(time, state, args, *, control=None, **kwargs):
    # On the manifold q + lam = p = exp(-0.4 t): the condition reads the local algebraic
    # field and the algebraic global, and crosses ``level`` at t = ln(1 / level) / 0.4.
    return state[1] + state[2] - control["level"]


#: Events are static solve configuration: one object per declaration keeps one program.
_TIME_STOP = ds.Event(_time_stop, root_finder=Bisection(**_ROOT), direction="up")
_CUTOFF = ds.Event(
    _algebraic_cutoff, root_finder=Bisection(**_ROOT), direction="down", state_policy=_PROJECTED
)
_GRID = ds.SaveAt(ts=jnp.asarray([0.0, 0.25, 0.5, 0.75]))


def _buffer_solve(stop):
    """The DAE stopped by the projected cutoff whose root is at ``stop``."""
    return ds.pdesolve(
        _DAE.problem,
        _jndf(),
        (0.0, 1.0),
        _DAE.initial_state(),
        theta=_THETA,
        control_state0={"level": jnp.exp(-0.4 * jnp.asarray(stop))},
        event=_CUTOFF,
        saveat=_GRID,
        max_steps=400,
    )


@pytest.fixture(scope="module")
def buffers():
    """Fixed-buffer solves of one compiled program, keyed by the event's root time."""
    return {stop: _buffer_solve(stop) for stop in (0.4, 0.6, 2.0)}


def test_an_explicit_grid_with_endpoint_flags_is_one_canonical_request():
    """``ts`` names interior times and ``t0``/``t1`` add the endpoints, the saved initial row is
    the initial state, and times equal after conversion to the solve dtype share one row."""
    case = _ODE
    both = ds.pdesolve(
        case.problem,
        _jndf(),
        (0.0, 0.05),
        case.initial_state(),
        theta=_THETA,
        saveat=ds.SaveAt(ts=jnp.asarray([0.01, 0.025]), t0=True, t1=True),
    )
    assert isinstance(both, ds.Solution) and bool(both.ok)
    np.testing.assert_array_equal(both.ts, [0.0, 0.01, 0.025, 0.05])
    np.testing.assert_array_equal(both.ys[0], case.initial_state())
    single = DecayODE(ds.Precision(compute_dtype="float32"))
    first = np.float64(0.025)
    merged = ds.pdesolve(
        single.problem,
        ds.JNDF.stock(linear="dense"),
        (0.0, 0.05),
        single.initial_state(),
        theta=_THETA,
        saveat=ds.SaveAt(ts=jnp.asarray([first, np.nextafter(first, np.inf)])),
    )
    assert merged.ts.shape == (1,) and int(merged.valid_count) == 1


def test_save_requests_no_solve_can_serve_are_refused_before_integration():
    """Reserved output fields, ``fn``, a step plan with a grid, a step plan under the
    checkpoint adjoint and a non-positive stride are refused with a configuration error."""
    case = _ODE

    def solve(saveat, **keywords):
        return ds.pdesolve(
            case.problem,
            _jndf(),
            (0.0, 0.1),
            case.initial_state(),
            theta=_THETA,
            saveat=saveat,
            **keywords,
        )

    for field in ("solver_state", "controller_state", "made_jump"):
        with pytest.raises(ds.ConfigurationError, match=rf"SaveAt\.{field} is reserved"):
            solve(ds.SaveAt(t1=True, **{field: True}))
    for saveat, keywords, match in (
        (ds.SaveAt(t1=True, fn=lambda t, y, args: y[0]), {}, r"SaveAt\.fn .*outputs="),
        (ds.SaveAt(ts=jnp.asarray([0.02]), steps=True), {}, "cannot be combined"),
        (ds.SaveAt(steps=True), {"adjoint": ds.CheckpointAdjoint()}, "CheckpointAdjoint"),
        (ds.SaveAt(steps=0), {}, "positive integer"),
    ):
        with pytest.raises(ds.ConfigurationError, match=match):
            solve(saveat, **keywords)


def test_a_step_plan_records_the_exact_accepted_states():
    """``SaveAt(steps=True)`` saves every accepted step: the saved times and states are the
    interpolant's nodes bit for bit, the last is the terminal state, the tail is NaN."""
    case = _ODE
    every = ds.pdesolve(
        case.problem,
        _jndf(),
        (0.0, 0.12),
        case.initial_state(),
        theta=_THETA,
        saveat=ds.SaveAt(steps=True, dense=True),
        max_steps=40,
    )
    count = int(every.valid_count)
    assert count == int(every.stats.accepts) and int(every.stats.saveat_interpolations) == 0
    np.testing.assert_array_equal(every.ts[:count], every.interpolation.ts[1 : count + 1])
    np.testing.assert_array_equal(every.ys[:count], every.interpolation.ys[1 : count + 1, :2])
    np.testing.assert_array_equal(every.ys[count - 1], every.terminal.y)
    assert bool(jnp.all(jnp.isnan(every.ts[count:])))


def test_the_save_grid_is_evaluated_only_on_attempts_that_cover_a_save_time():
    """Five save times cost at most five covering attempts of five interpolant evaluations
    each, however many attempts the solve makes: an attempt that covers no save time,
    rejected or accepted, evaluates nothing."""
    solution = ds.pdesolve(
        _ODE.problem,
        _jndf(),
        (0.0, 0.5),
        _ODE.initial_state(),
        theta=_THETA,
        saveat=ds.SaveAt(ts=jnp.linspace(0.1, 0.5, 5)),
    )
    assert int(solution.stats.trial_steps) > 5
    assert 0 < int(solution.stats.saveat_interpolations) <= 5 * 5


# measured 1.8e-8 relative on every row, workstation 2026-11-05,
# pytest tests/public_api/test_solve_outputs.py::test_projected_rows_at_the_rounding_floor_pass_the_gate_of_the_solves_own_start
_FLOOR_BOUND = 1e-6


def test_projected_rows_at_the_rounding_floor_pass_the_gate_of_the_solves_own_start():
    """Projected rows of ``y' = -y``, ``0 = 3 z - y`` from ``y = 1.95e8`` at ``atol = 1e-12``,
    where the algebraic residual often cannot fall below 7.5e-9, are each projected under the
    gate the solve's own initialization passed: every row is finite and equals ``y0 e^{-t}``,
    ``z = y/3``."""
    start, times = 195046369.6325935, jnp.linspace(0.0, 0.5, 41)
    solution = ds.pdesolve(
        thirds_dae(),
        ds.JIDA(linear="dense", **_FLOOR),
        (0.0, 0.5),
        jnp.asarray([start, start / 3.0]),
        saveat=ds.SaveAt(ts=times, output=_PROJECTED),
        max_steps=2000,
    )
    y = start * np.exp(-np.asarray(times))
    np.testing.assert_allclose(solution.ys, np.stack([y, y / 3.0], axis=1), rtol=_FLOOR_BOUND)


@pytest.mark.parametrize(
    "stop,expected",
    ((0.4, (0.0, 0.25, 0.4)), (0.6, (0.0, 0.25, 0.5, 0.6)), (2.0, (0.0, 0.25, 0.5, 0.75))),
    ids=("root-inside-the-grid", "root-after-two-rows", "no-fire"),
)
def test_a_terminating_event_keeps_a_canonical_capacity_prefix(buffers, stop, expected):
    """A projected cutoff reading a local algebraic field and an algebraic global adds one
    reserve slot: outputs are a valid prefix ending at the exact root with the exact terminal
    state, the tail is NaN with metadata -1, and the trimmed view is that prefix."""
    solution, count = buffers[stop], len(expected)
    assert solution.ts.shape == (5,) and int(solution.valid_count) == count
    np.testing.assert_array_equal(solution.valid_mask, np.arange(5) < count)
    np.testing.assert_allclose(solution.ts[:count], expected, rtol=0.0, atol=_ROOT_BOUND)
    for floating in (solution.ts, solution.ys, solution.lambdas):
        assert bool(jnp.all(jnp.isnan(floating[count:])))
    for values in (solution.event_indices, solution.event_kinds, solution.event_directions):
        assert bool(jnp.all(values[count:] == -1))
    fired = stop < 1.0
    assert solution.result == (ds.RESULT.EVENT_STOP if fired else ds.RESULT.SUCCESS)
    last = (int(solution.event_kinds[count - 1]), int(solution.event_directions[count - 1]))
    assert last == ((2, -1) if fired else (-1, -1))
    if fired:
        terminal = jnp.concatenate((solution.terminal.y, solution.terminal.lam))
        np.testing.assert_allclose(terminal, _DAE.analytical(stop, 0.4), atol=_DAE_ROOT_BOUND)
    trimmed = solution.trimmed()
    assert trimmed.ts.shape == (count,) and bool(jnp.all(trimmed.valid_mask))
    np.testing.assert_array_equal(trimmed.event_kinds, solution.event_kinds[:count])


def test_trimming_a_batch_of_buffers_requires_and_selects_one_integral_lane(buffers):
    """A stacked batch of fixed buffers is trimmed only for an explicit integer lane."""
    batched = jax.tree_util.tree_map(
        lambda a, b: jnp.stack((a, b)) if isinstance(a, jax.Array) else a,
        buffers[0.4],
        buffers[0.6],
    )
    with pytest.raises(ValueError, match="requires an explicit lane"):
        batched.trimmed()
    with pytest.raises(ValueError, match="integer batch index"):
        batched.trimmed(lane=0.5)
    selected = batched.trimmed(lane=1).ts
    np.testing.assert_allclose(selected, [0.0, 0.25, 0.5, 0.6], rtol=0.0, atol=_ROOT_BOUND)


_DISCRETE = ds.Event(cond_fn=lambda time, state, args, **kwargs: time >= 0.035)
_TWICE = EventSet((_TIME_STOP, _TIME_STOP))
_SHORT_GRID = ds.SaveAt(ts=jnp.asarray([0.0, 0.02, 0.06]))


@pytest.mark.parametrize("case", ("discrete", "simultaneous"))
def test_the_terminal_row_records_the_event_kind_in_declaration_order(case):
    """A discrete event marks kind 1 and no direction; of two simultaneous continuous events
    the first declared fires, with kind 2, direction up and the event mask on it alone."""
    event, expected = (_DISCRETE, (1, 0)) if case == "discrete" else (_TWICE, (2, 1))
    solution = ds.pdesolve(
        _ODE.problem,
        _jndf(),
        (0.0, 0.1),
        _ODE.initial_state(),
        theta=_THETA,
        control_state0={"stop": jnp.asarray(0.04)},
        event=event,
        saveat=_SHORT_GRID,
        max_steps=400,
    )
    slot = int(solution.valid_count) - 1
    assert int(solution.event_indices[slot]) == 0
    assert (int(solution.event_kinds[slot]), int(solution.event_directions[slot])) == expected
    assert int(solution.result_codes[slot]) == int(solution.terminal.result_code)
    if case == "simultaneous":
        assert (bool(solution.event_mask[0]), bool(solution.event_mask[1])) == (True, False)


_LONG_GRID = ds.SaveAt(ts=jnp.asarray([0.0, 0.02, 0.04, 0.06, 0.08, 0.1]))


def test_mapped_lanes_keep_their_own_valid_prefixes():
    """Under jit and vmap each lane of a fixed grid ends at its own event, with the mask
    exactly the prefix of its own count and NaN after it."""

    def lane(stop):
        solution = ds.pdesolve(
            _ODE.problem,
            _jndf(),
            (0.0, 0.1),
            _ODE.initial_state(),
            theta=_THETA,
            control_state0={"stop": stop},
            event=_TIME_STOP,
            saveat=_LONG_GRID,
            max_steps=400,
        )
        return solution.ts, solution.ys, solution.valid_mask, solution.valid_count

    ts, ys, masks, counts = jax.jit(jax.vmap(lane))(jnp.asarray([0.0, 0.035, 0.075]))
    np.testing.assert_array_equal(counts, [1, 3, 5])
    np.testing.assert_array_equal(masks, np.arange(7) < np.asarray(counts)[:, None])
    np.testing.assert_allclose(ts[1, :3], [0.0, 0.02, 0.035], rtol=0.0, atol=_ROOT_BOUND)
    assert bool(jnp.all(jnp.isnan(ys[1, 3:])))


def _repeating_event():
    def condition(time, state, args, *, control=None, **kwargs):
        return time - control["next"]

    def advance(time, state, args, control):
        return state, {"next": control["next"] + 0.02}

    return ds.Event(condition, advance, Bisection(**_ROOT), "up")


def test_the_event_log_holds_its_capacity_and_flags_an_overflow():
    """Four firings into a log of capacity two keep two and flag the overflow; a capacity
    below one is refused."""
    ode = _ODE

    def solve(capacity):
        return ds.pdesolve(
            ode.problem,
            _jndf(),
            (0.0, 0.095),
            ode.initial_state(),
            theta=_THETA,
            control_state0={"next": jnp.asarray(0.02)},
            event=_repeating_event(),
            max_steps=400,
            max_events=capacity,
        )

    log = solve(2).event_log
    assert (int(log.count), bool(log.overflow), log.ts.shape) == (2, True, (2,))
    with pytest.raises(ds.ConfigurationError, match="max_events must be at least 1"):
        solve(0)


def test_an_affect_without_controls_keeps_epoch_zero_and_restarts_the_solver():
    """An affect that folds into the parameters fires once, keeps every epoch at zero, calls
    a fresh setup right after the event, and integrates the doubled rate exactly."""
    ode, event_time = _ODE, 0.025

    def condition(time, state, args, *, control=None, **kwargs):
        return jnp.where(control < 0.6, time - event_time, -1.0)

    solution = ds.pdesolve(
        ode.problem,
        ds.JNDF.stock(linear="dense", **_FINE),
        (0.0, 0.05),
        ode.initial_state(),
        theta=_THETA,
        event=ds.Event(condition, lambda t, y, args, c: (y, 2.0 * c), Bisection(**_ROOT), "up"),
        saveat=ds.SaveAt(ts=jnp.asarray([0.01, 0.04, 0.05])),
        max_steps=300,
        trace=True,
    )
    assert solution.control_state is None and int(solution.event_log.count) == 1
    np.testing.assert_array_equal(solution.control_epochs, 0)
    times = np.asarray(solution.trace.header.t)
    restart = np.flatnonzero((times > event_time) & (times < event_time + 1e-3))
    assert bool(np.asarray(solution.trace.call_setup)[restart[0]])
    np.testing.assert_allclose(
        solution.ys[-1, 0], np.exp(-0.4 * event_time - 0.8 * 0.025), rtol=_AFFECT_BOUND
    )


def test_an_operational_switch_changes_the_row_and_owns_its_samples_by_epoch():
    """A voltage crossing switches the table from current to voltage mode: the epoch advances
    once, samples before it hold the current and after it the voltage, and a dense output is
    refused across the switch."""
    problem = operational_cell().build()
    target = 0.25
    level = (2.0 - target) * np.exp(-0.2) - target

    def cutoff(time, state, args, *, control=None, **kwargs):
        return jnp.mean(state[:4]) - 2.0 * state[-1] - level

    def switch(time, state, args, control):
        return state, control.with_operating(mode=1, target=level, current_seed=state[-1])

    def solve(dense=False):
        return ds.pdesolve(
            problem,
            ds.JNDF.stock(linear="dense", **_FINE),
            (0.0, 0.5),
            jnp.concatenate([jnp.full((4,), 2.0), jnp.zeros((1,))]),
            saveat=ds.SaveAt(ts=jnp.asarray([0.1, 0.2, 0.3]), output=_PROJECTED, dense=dense),
            control_state0=ds.ControlState.operating(mode=0, target=target),
            event=ds.Event(cutoff, switch, Bisection(**_ROOT), "down", _PROJECTED),
            max_steps=400,
        )

    switched = solve()
    currents = switched.lambdas[:, 0]
    voltages = jnp.mean(switched.ys, axis=1) - 2.0 * currents
    assert bool(switched.ok) and (
        int(switched.control_state.mode),
        int(switched.control_state.epoch),
    ) == (1, 1)
    np.testing.assert_array_equal(switched.control_epochs, [0, 1, 1])
    np.testing.assert_allclose(
        [currents[0], *voltages[1:], switched.event_log.ts[0]],
        [target, level, level, 0.2],
        atol=_SWITCH_BOUND,
    )
    with pytest.raises(ds.ConfigurationError, match="single smooth interpolant"):
        solve(dense=True)


@pytest.mark.parametrize("current_seed", [None, 0.2])
def test_resistance_control_seeds_and_solves_the_known_load(current_seed):
    """V = u - 2 I and V = 3 I imply I = u/5 and u = 2 exp(-4t/5)."""
    problem = operational_cell(modes=("current", "voltage", "power", "resistance")).build()
    initial = jnp.concatenate([jnp.full((4,), 2.0), jnp.zeros((1,))])
    control = ds.ControlState.operating(mode=3, target=3.0, current_seed=current_seed)
    times = jnp.asarray([0.0, 0.1, 0.5])
    solution = ds.pdesolve(
        problem,
        ds.JIDA(linear="dense", **_RESISTANCE),
        (0.0, 0.5),
        initial,
        control_state0=control,
        saveat=ds.SaveAt(ts=times, output=_PROJECTED),
        max_steps=400,
    )
    assert bool(solution.ok)
    expected_u = 2.0 * np.exp(-0.8 * np.asarray(times))
    # measured relative error 1.263e-10 for both seeds, workstation 2026-11-06, pytest
    # tests/public_api/test_solve_outputs.py::test_resistance_control_seeds_and_solves_the_known_load
    np.testing.assert_allclose(solution.ys, np.repeat(expected_u[:, None], 4, axis=1), rtol=1e-8)
    np.testing.assert_allclose(solution.lambdas[:, 0], expected_u / 5.0, rtol=1e-8)


def test_schedules_and_segments_are_value_types_that_validate_their_entries():
    """Segments compare and hash by value and read a polynomial target; a schedule sums its
    durations and refuses an empty or a non-segment entry."""
    held = ds.Segment(current=1e-3, duration=3600.0)
    ramp = ds.Segment(voltage=(4.0, 1e-4), duration=1800.0)
    assert held == ds.Segment(current=1e-3, duration=3600.0) and hash(held) == hash(
        ds.Segment(current=1e-3, duration=3600.0)
    )
    assert (ramp.mode, ramp.target) == ("voltage", (4.0, 1e-4))
    schedule = ds.Schedule([held, ramp])
    assert (len(schedule), schedule.duration, schedule.degree) == (2, 5400.0, 1)
    with pytest.raises(ValueError, match="at least one segment"):
        ds.Schedule([])
    with pytest.raises(TypeError):
        ds.Schedule([held, "hold"])


def test_a_schedule_step_budget_bounds_each_segment_and_not_the_schedule():
    """``max_steps`` of solve_schedule is each segment's budget: two current holds whose
    attempts add up to one more than the budget both run to success, and a budget of one
    attempt stops the first hold with MAX_STEPS before the second runs."""
    problem = operational_cell().build()
    holds = ds.schedule_arrays(
        ds.Schedule([ds.Segment(current=0.5, duration=0.3), ds.Segment(current=1.5, duration=0.4)]),
        problem.operational_modes(),
    )

    def solve(**keywords):
        return ds.solve_schedule(
            problem,
            ds.JIDA(linear="dense", **_RESISTANCE),
            holds,
            jnp.concatenate([jnp.full((4,), 2.0), jnp.zeros((1,))]),
            t0=0.0,
            t_end=0.7,
            times=jnp.asarray([0.5, 0.7]),
            **keywords,
        )

    attempts = int(solve()[0].stats.trial_steps)
    within, _ = solve(max_steps=attempts - 1)
    capped, ends = solve(max_steps=1)
    assert (
        bool(within.ok)
        and capped.result == ds.RESULT.MAX_STEPS
        and np.asarray(ends.ran).tolist() == [True, False]
    )


_EXECUTIONS = []


def _counted_oscillator():
    """A unit oscillator driven by a current, one period per unit time, whose right-hand side
    counts its executions in ``_EXECUTIONS``: one per execution of a batch of lanes. Builds of
    the same structure share one problem, so every build counts in that one list."""
    spec = ds.problem("counted_oscillator").domain(
        "line", ds.cartesian_grid_1d(1, 0.0, 1.0, method="fvm")
    )
    spec.field("a", mass="differential", scale=1.0, init=lambda x: jnp.ones_like(x))
    spec.field("v", mass="differential", scale=1.0, init=lambda x: jnp.zeros_like(x))
    spec.global_var("I_cell", initial=0.0, mass="algebraic")
    spec.observe.scalar(name="position", fn=lambda q: jnp.mean(q.a))
    spec.observe.scalar(name="current", fn=lambda q: q["I_cell"])
    spec.equation(writes="a", reads=("v",))(lambda q: 2.0 * jnp.pi * q.v)

    @spec.equation(writes="v", reads=("a", "I_cell"))
    def pull(q):
        jax.debug.callback(lambda: _EXECUTIONS.append(None))
        return -2.0 * jnp.pi * q.a + q["I_cell"]

    spec.control.operational(
        name="terminal", current="current", voltage="position", current_unknown="I_cell"
    )
    return spec.build()


def test_schedules_in_one_vmap_go_through_their_segments_each_at_its_own_pace():
    """Under jax.vmap, a schedule of one hold over eight periods and one of four holds of two
    periods each take the steps they take alone, and the batch runs the right-hand side little
    more often than the second schedule does alone: a lane goes on to its next segment when its
    own segment ends instead of waiting for the other lane to end that segment."""
    problem = _counted_oscillator()
    modes = problem.operational_modes()
    long = ds.schedule_arrays(ds.Schedule([ds.Segment(current=0.1, duration=8.0)]), modes)
    short = ds.Schedule([ds.Segment(current=c, duration=2.0) for c in (0.1, -0.1, 0.1, -0.1)])
    lanes = (long.padded(4), ds.schedule_arrays(short, modes))

    def solve(schedule):
        # The pause the batched study passes for a call of more than one lane.
        return ds.solve_schedule(
            problem,
            ds.JIDA(linear="dense", **_FINE),
            schedule,
            jnp.asarray([1.0, 0.0, 0.0]),
            t0=0.0,
            t_end=8.0,
            times=jnp.linspace(1.0, 8.0, 8),
            pause_every=100,
        )[0]

    batched = jax.jit(jax.vmap(solve))

    def run(*schedules):
        stacked = jax.tree_util.tree_map(lambda *leaves: jnp.stack(leaves), *schedules)
        batched.lower(stacked).compile()
        _EXECUTIONS.clear()
        solution = batched(stacked)
        jax.effects_barrier()
        return solution, len(_EXECUTIONS)

    alone = [run(schedule) for schedule in lanes]
    both, executions = run(*lanes)
    for lane, (solution, _) in enumerate(alone):
        assert int(both.stats.trial_steps[lane]) == int(solution.stats.trial_steps[0])
        np.testing.assert_array_equal(both.ys[lane], solution.ys[0])
    # measured 2,098 executions together against 1,571 and 1,833 alone (14 % more than the
    # second), where 4f5f6bd gave 2,771 against 1,558 and 1,820 (52 % more), workstation CPU
    # 2026-12-09, pytest -k at_its_own_pace
    assert executions <= 1.25 * max(count for _, count in alone)


def test_a_lane_paused_every_few_attempts_builds_its_start_only_where_a_segment_starts():
    """A lane alone, as a batch of one under jax.vmap, through four holds paused every seven
    attempts (about fifty pauses in each hold) takes the attempts and gives the samples of the
    unpaused solve, and runs the right-hand side little more often: a solve that resumes does
    not build the consistent start it would discard."""
    problem = _counted_oscillator()
    holds = ds.schedule_arrays(
        ds.Schedule([ds.Segment(current=c, duration=2.0) for c in (0.1, -0.1, 0.1, -0.1)]),
        problem.operational_modes(),
    )
    lane = jax.tree_util.tree_map(lambda leaf: leaf[None], holds)

    def run(**pause):
        def solve(schedule):
            return ds.solve_schedule(
                problem,
                ds.JIDA(linear="dense", **_FINE),
                schedule,
                jnp.asarray([1.0, 0.0, 0.0]),
                t0=0.0,
                t_end=8.0,
                times=jnp.linspace(1.0, 8.0, 8),
                **pause,
            )[0]

        batched = jax.jit(jax.vmap(solve))
        batched.lower(lane).compile()
        _EXECUTIONS.clear()
        solution = batched(lane)
        jax.effects_barrier()
        return solution, len(_EXECUTIONS)

    (unpaused, once), (paused, often) = run(pause_every=None), run(pause_every=7)
    assert once > int(unpaused.stats.trial_steps[0])
    assert int(paused.stats.trial_steps[0]) == int(unpaused.stats.trial_steps[0])
    np.testing.assert_array_equal(paused.ys, unpaused.ys)
    # measured 2,033 executions paused against 1,820 unpaused (1,515 attempts), where the solve
    # that built and discarded its start at each pause ran 3,311, workstation CPU 2026-12-09,
    # pytest -k only_where_a_segment_starts
    assert often <= 1.25 * once


def test_reverse_mode_through_a_schedule_under_the_forward_only_adjoint_names_the_others():
    """jax.grad through a schedule of two holds, solved by the default forward-only adjoint,
    stops with the message that names the adjoints for reverse mode."""
    problem = operational_cell().build()
    holds = ds.schedule_arrays(
        ds.Schedule([ds.Segment(current=0.5, duration=0.3), ds.Segment(current=1.5, duration=0.4)]),
        problem.operational_modes(),
    )

    def summed(y0):
        solution, _ = ds.solve_schedule(
            problem,
            ds.JIDA(linear="dense", **_RESISTANCE),
            holds,
            y0,
            t0=0.0,
            t_end=0.7,
            times=jnp.asarray([0.5, 0.7]),
        )
        return jnp.sum(solution.ys[:, 0])

    with pytest.raises(ValueError, match="CheckpointAdjoint"):
        jax.grad(summed)(jnp.concatenate([jnp.full((4,), 2.0), jnp.zeros((1,))]))


def test_forward_mode_through_a_schedule_paused_inside_its_segments_is_the_unpaused_solve():
    """jax.jacfwd in the decay rate through a schedule of three holds of about sixty attempts
    each agrees with central differences. Paused every seven attempts, so that each hold pauses
    several times, the solve takes the attempts and gives the samples and the derivatives of the
    unpaused solve, to the bit; and under jax.vmap over two lanes of different schedules and
    rates, each lane gives what it gives alone, unpaused."""
    problem = operational_cell(decay=0.8).build()
    modes = problem.operational_modes()
    theta = ds.default_theta(problem)
    y0 = jnp.concatenate([jnp.full((4,), 2.0), jnp.zeros((1,))])
    holds = (((0.5, 0.3), (1.5, 0.4), (-0.5, 0.3)), ((1.0, 0.6), (0.2, 0.4)))
    schedules = tuple(
        ds.schedule_arrays(
            ds.Schedule([ds.Segment(current=c, duration=d) for c, d in segments]), modes
        ).padded(3)
        for segments in holds
    )
    rates = jnp.asarray([0.8, 0.6])

    def solve(rate, schedule, **pause):
        at_rate = jax.tree_util.tree_map(lambda leaf: jnp.where(leaf == 0.8, rate, leaf), theta)
        solution, _ = ds.solve_schedule(
            problem,
            ds.JIDA(linear="dense", **_RESISTANCE),
            schedule,
            y0,
            t0=0.0,
            t_end=1.0,
            times=jnp.asarray([0.2, 0.5, 0.7, 0.9, 1.0]),
            theta=at_rate,
            **pause,
        )
        return solution.ys[:, 0], (solution.ys[:, 0], solution.stats.trial_steps)

    def slopes(rate, schedule, **pause):
        """The derivatives in the rate, the samples and the attempts."""
        return jax.jacfwd(solve, has_aux=True)(rate, schedule, **pause)

    def assert_same(one, other):
        for got, expected in zip(jax.tree_util.tree_leaves(one), jax.tree_util.tree_leaves(other)):
            np.testing.assert_array_equal(got, expected)

    h = 1e-4
    central = (solve(rates[0] + h, schedules[0])[0] - solve(rates[0] - h, schedules[0])[0]) / (2 * h)
    # measured 1.5e-6 relative, workstation CPU 2026-12-09
    np.testing.assert_allclose(slopes(rates[0], schedules[0])[0], central, rtol=1e-5)
    alone = [slopes(rate, schedule, pause_every=None) for rate, schedule in zip(rates, schedules)]
    # measured 177 attempts: about eight pauses in each hold
    assert int(alone[0][1][1]) > 3 * 2 * 7
    assert_same(slopes(rates[0], schedules[0], pause_every=7), alone[0])
    stacked = jax.tree_util.tree_map(lambda *leaves: jnp.stack(leaves), *schedules)
    both = jax.vmap(lambda rate, schedule: slopes(rate, schedule, pause_every=7))(rates, stacked)
    for lane, own in enumerate(alone):
        assert_same(jax.tree_util.tree_map(lambda leaf: leaf[lane], both), own)


def test_a_lone_scheduled_solve_compiles_the_program_that_does_not_pause():
    """``solve_schedule`` pauses only when asked: its default program is the unpaused one."""
    problem = operational_cell().build()
    holds = ds.schedule_arrays(
        ds.Schedule([ds.Segment(current=c, duration=0.5) for c in (0.5, 1.5, -0.5)]),
        problem.operational_modes(),
    )
    y0 = jnp.concatenate([jnp.full((4,), 2.0), jnp.zeros((1,))])

    def text(**pause):
        def solve(schedule):
            return ds.solve_schedule(
                problem,
                ds.JIDA(linear="dense", **_FINE),
                schedule,
                y0,
                t0=0.0,
                t_end=1.5,
                times=jnp.asarray([0.5, 1.0, 1.5]),
                **pause,
            )[0].ys

        return jax.jit(solve).lower(holds).as_text()

    lone = text()
    assert lone == text(pause_every=None)
    assert lone != text(pause_every=100)


def _van_der_pol():
    return ds.MassProblem(
        rhs=lambda t, y, theta, control: jnp.stack(
            (y[1], theta * ((1.0 - y[0] ** 2) * y[1] - y[0]))
        ),
        mass=ds.MassOperator.identity(2),
        structure=ds.DAEStructure(differential_vars=np.ones((2,), dtype=bool)),
    )


def _vdp(solver, span, y0, **keywords):
    """Van der Pol with ``mu = 8``: stiff, and on its slow branch over ``(0, 4)``."""
    return ds.pdesolve(
        _van_der_pol(),
        solver,
        span,
        jnp.asarray(y0),
        theta=jnp.asarray(8.0),
        dt0=1e-6,
        max_steps=2000,
        **keywords,
    )


@pytest.fixture(scope="module")
def histories():
    solver = ds.JIDA.stock(linear="dense", **_VDP)
    whole = _vdp(solver, (0.0, 4.0), (2.0, 0.0))
    first = _vdp(solver, (0.0, 2.0), (2.0, 0.0), history=True)
    second = _vdp(solver, (2.0, 4.0), first.terminal.y, history=first.history)
    return whole, first, second


def test_a_solve_given_its_history_continues_the_integrator(histories):
    """Two solves joined by ``history=`` take about the steps of one, start the second from the
    step the first reached, and end where the one solve ends; another solver refuses the
    record."""
    whole, first, second = histories
    assert whole.history is None and bool(np.asarray(first.history.continues))
    assert bool(second.ok) and bool(np.asarray(second.history.continues))
    assert float(second.stats.first_step) > _CONTINUED_STEP
    assert int(first.stats.accepts) + int(second.stats.accepts) <= _COUNT_BOUND * int(
        whole.stats.accepts
    )
    np.testing.assert_allclose(second.terminal.y, whole.terminal.y, rtol=0.0, atol=_END_BOUND)
    with pytest.raises(TypeError, match="record of another solver"):
        _vdp(
            ds.JNDF.stock(linear="dense", **_VDP),
            (2.0, 2.1),
            first.terminal.y,
            history=first.history,
        )


_OBSERVED, _OBSERVED_Y0, _RATE = observed_recipe()
#: Eight states and one global on 24 save times; the named outputs are two scalars.
_SAVE_TIMES = jnp.linspace(0.05, 1.0, 24)
_NAMED = ("mean_u", "load_gap")
#: Two of the eight state entries, saved alone by SaveAt(entries=...).
_ENTRIES = (5, 1)
#: Root-finder settings (requested tolerances, not asserted bounds).
_EVENT_ROOT = {"atol": 1e-12}
_CHECKPOINTED = ds.JNDF.stock(
    linear="dense", adjoint=ds.CheckpointAdjoint(), **{"rtol": 1e-9, "atol": 1e-11}
)
# measured 0.0 for the named observations against observe() on the full save, CPU VM
# 2026-10-22, pytest tests/public_api/test_solve_outputs.py::test_named_outputs_equal_the_observed_full_save_in_less_compiled_memory
_NAMED_BOUND = 1e-11
# measured 3.7e-9 between the observed level at the terminal sample and the event level (the
# located root's tolerance), CPU VM 2026-10-22,
# pytest tests/public_api/test_solve_outputs.py::test_named_outputs_hold_the_terminal_sample_and_refuse_undeclared_names[terminal-event]
_LEVEL_BOUND = 1e-8


def _observed_solve(value, outputs, *, ts=_SAVE_TIMES, event=None):
    theta = ds.default_theta(_OBSERVED, {_RATE: value})
    return ds.pdesolve(
        _OBSERVED,
        _CHECKPOINTED,
        (0.0, 1.0),
        _OBSERVED_Y0,
        theta=theta,
        saveat=ds.SaveAt(ts=ts, outputs=outputs),
        event=event,
    )


def _observe(save, name):
    """observe() on every row of a full save."""
    return jax.vmap(lambda y, lam, t: _OBSERVED.observe(y, t, lam)[name])(
        save["ys"], save["lambdas"], save["ts"]
    )


def _stored(solution):
    """What a solve stores at its save times."""
    return {key: getattr(solution, key) for key in ("ts", "ys", "lambdas", "outputs")}


_OBSERVED_THETA = ds.default_theta(_OBSERVED, {_RATE: jnp.asarray(1.3)})


def _compile_observed(outputs, *, ordered=True):
    saveat = ds.SaveAt(ts=_SAVE_TIMES, outputs=outputs, ordered=ordered)
    return ds.compile(
        _OBSERVED, _CHECKPOINTED, (0.0, 1.0), _OBSERVED_Y0, theta=_OBSERVED_THETA, saveat=saveat
    )


@pytest.fixture(scope="module")
def saved():
    """The full save and the named save of one problem compiled by ``ds.compile``: the
    compiled solves, their stored outputs and their memory analyses, keyed by the request."""

    def compiled(outputs):
        program = _compile_observed(outputs)
        stored = _stored(program((0.0, 1.0), _OBSERVED_Y0, theta=_OBSERVED_THETA))
        return program, stored, program.memory_analysis()

    full = {outputs: compiled(outputs) for outputs in (None, _NAMED)}
    program = ds.compile(
        _OBSERVED,
        _CHECKPOINTED,
        (0.0, 1.0),
        _OBSERVED_Y0,
        theta=_OBSERVED_THETA,
        saveat=ds.SaveAt(ts=_SAVE_TIMES, ordered=True, entries=_ENTRIES),
    )
    stored = _stored(program((0.0, 1.0), _OBSERVED_Y0, theta=_OBSERVED_THETA))
    full[_ENTRIES] = (program, stored, program.memory_analysis())
    return full


def test_named_outputs_equal_the_observed_full_save_in_less_compiled_memory(saved):
    """Naming two observations stores them alone (no ``ys``, no ``lambdas``) and equal to
    observe() on the full save; the compiled outputs shrink by exactly the rows not stored and
    the whole compiled footprint is smaller. The solve ``ds.compile`` returns equals
    ``pdesolve`` and refuses a ``y0`` of another shape, and unordered save times are refused."""
    (_, full, full_memory), (program, named, named_memory) = saved[None], saved[_NAMED]
    # measured 0.0 between the compiled solve and pdesolve, CPU workstation 2026-10-28
    eager = _observed_solve(jnp.asarray(1.3), _NAMED)
    for name in _NAMED:
        np.testing.assert_array_equal(named["outputs"][name], eager.outputs[name])
    with pytest.raises(ValueError, match=r"y0 was compiled for shape \(8,\)"):
        program((0.0, 1.0), _OBSERVED_Y0[:4], theta=_OBSERVED_THETA)
    with pytest.raises(ValueError, match="ordered=True"):
        _compile_observed(_NAMED, ordered=False)
    assert (named["ys"], named["lambdas"], full["outputs"]) == (None, None, None)
    assert tuple(named["outputs"]) == _NAMED
    for name in _NAMED:
        np.testing.assert_allclose(named["outputs"][name], _observe(full, name), atol=_NAMED_BOUND)
    # 24 rows of eight states and one global against 24 rows of two scalars
    stored = full_memory.output_size_in_bytes - named_memory.output_size_in_bytes
    assert stored == 24 * (8 + 1 - 2) * 8

    def total(memory):
        return (
            memory.argument_size_in_bytes + memory.output_size_in_bytes + memory.temp_size_in_bytes
        )

    # measured 787,320 B (full save) against 785,720 B (named), CPU workstation 2026-10-28,
    # pytest tests/public_api/test_solve_outputs.py::test_named_outputs_equal_the_observed_full_save_in_less_compiled_memory
    assert total(named_memory) < total(full_memory)


def test_saved_entries_equal_those_columns_of_the_full_save_with_their_tangent(saved):
    """``SaveAt(entries=...)`` stores those columns of the state, in that order, equal to the full
    save and with the same jvp, in smaller compiled outputs; entries that name no distinct entries,
    or an entry past the state, are refused."""
    (_, full, full_memory), (_, part, part_memory) = saved[None], saved[_ENTRIES]
    np.testing.assert_array_equal(part["ys"], full["ys"][:, list(_ENTRIES)])
    assert part["ys"].shape == (24, 2)
    assert part_memory.output_size_in_bytes < full_memory.output_size_in_bytes

    def solve(value, entries=None):
        theta = ds.default_theta(_OBSERVED, {_RATE: value})
        saveat = ds.SaveAt(ts=_SAVE_TIMES, ordered=True, entries=entries)
        solution = ds.pdesolve(_OBSERVED, _jndf(), (0.0, 1.0), _OBSERVED_Y0, theta=theta, saveat=saveat)
        return solution.ys

    one = (jnp.asarray(1.3),), (jnp.asarray(1.0),)
    _, full_slope = jax.jvp(solve, *one)
    _, part_slope = jax.jvp(lambda value: solve(value, _ENTRIES), *one)
    np.testing.assert_array_equal(part_slope, full_slope[:, list(_ENTRIES)])
    for entries in ((), (1, 1), (-1,)):
        with pytest.raises(ds.ConfigurationError, match="distinct, non-negative"):
            ds.SaveAt(ts=_SAVE_TIMES, entries=entries)
    with pytest.raises(ds.ConfigurationError, match="state has 8 unknowns"):
        solve(jnp.asarray(1.3), (8,))


def _level(time, state, args, **kwargs):
    return jnp.mean(state[:4]) - 1.0


_SHORT_TIMES = jnp.asarray([0.1, 0.2, 0.3, 0.5, 0.8])
_LEVEL_STOP = ds.Event(cond_fn=_level, root_finder=Bisection(**_EVENT_ROOT), direction="down")


@pytest.mark.parametrize("case", ("terminal-event", "unknown-name", "bare-string"))
def test_named_outputs_hold_the_terminal_sample_and_refuse_undeclared_names(case):
    """A terminating event's sample is observed at the event and its stored state is the state
    in ``terminal``, a field is that state's slice and the rows after it are NaN; an
    undeclared name is refused listing the declared observations and fields, and a bare
    string is refused."""
    value = jnp.asarray(1.3)
    if case == "terminal-event":
        request = ("mean_u", "c_e", "state")
        named = _observed_solve(value, request, ts=_SHORT_TIMES, event=_LEVEL_STOP)
        last = int(named.valid_count) - 1
        state = named.outputs["state"]
        assert named.result == ds.RESULT.EVENT_STOP and named.lambdas is None
        assert float(named.ts[last]) == float(named.terminal.t)
        np.testing.assert_allclose(named.outputs["mean_u"][last], 1.0, atol=_LEVEL_BOUND)
        np.testing.assert_array_equal(state[last], named.terminal.y)
        np.testing.assert_array_equal(named.outputs["c_e"][: last + 1], state[: last + 1, 4:])
        assert bool(jnp.all(jnp.isnan(named.outputs["mean_u"][last + 1 :])))
    elif case == "unknown-name":
        declared = r"'voltage'.*\['mean_u', 'load_gap'\].*\['c_e', 'u'\]"
        with pytest.raises(ds.ConfigurationError, match=declared):
            _observed_solve(value, ("voltage",))
    else:
        with pytest.raises(ds.ConfigurationError, match="tuple of output names"):
            ds.SaveAt(outputs="mean_u")

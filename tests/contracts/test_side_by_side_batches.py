"""Side-by-side batches of scheduled records: records whose pieces differ in kind and number share
one bucket and one compiled program and take their own steps in it; a failed record is solved
again from smaller first steps without its batch; a paused solve reports the counts of the
solve that does not pause; and a solver's ``solve`` is entered once per part of a paused piece."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import diff_soup as ds
from diff_soup.optimization import inference as inf
from diff_soup.optimization.inference import engine
from tests.support.counts import Tally
from tests.support.problems import operational_cell

_TALLY = Tally()
_TAGS = (1.0, 2.0, 3.0)
_TIMES = np.linspace(0.5, 6.0, 12)
# Tolerances of the solves, not bounds of a check: measured, the four-piece schedule takes 144
# attempts at them (run sbs-all1, 2026-12-09), so a pause every 3 attempts splits every piece.
_TOLERANCES = dict(rtol=1e-6, atol=1e-8, linear="dense")
#: Pieces as (mode, target, duration): current steps, voltage holds, rests and power holds, in
#: different orders and numbers (4, 8 and 2 pieces, padded to 8).
_PIECES = {
    "A": [("current", 0.5, 1.0), ("voltage", 1.2, 2.0), ("current", 0.0, 1.0), ("current", -0.5, 2.0)],
    "B": [("voltage", 1.5, 1.0)] + [("current", 0.2, 0.5)] * 6 + [("current", 0.0, 2.0)],
    "C": [("power", 0.3, 3.0), ("current", 0.0, 3.0)],
    # P = I (mean(u) - 2 I) has no root above mean(u)^2 / 8 = 0.5: the hold cannot start.
    "failing": [("current", 0.0, 1.0), ("power", 5.0, 5.0)],
}


def _tagged_cell():
    """``operational_cell``'s four cells with a constant field ``tag`` per record, whose
    right-hand side counts, per record, each lane that evaluates it."""
    spec = ds.problem("tagged_cell").domain(
        "line", ds.cartesian_grid_1d(4, 0.0, 1.0, method="fvm")
    )
    decay = spec.param("decay", value=1.0, learnable=True)
    spec.field("u", mass="differential", scale=1.0, init=lambda x: jnp.full_like(x, 2.0))
    spec.field("tag", mass="differential", scale=1.0, init=lambda x: jnp.full_like(x, 7.0))
    spec.global_var("I_cell", initial=0.0, mass="algebraic")
    spec.observe.scalar(name="terminal_current", fn=lambda q: q["I_cell"])
    spec.observe.scalar(name="terminal_voltage", fn=lambda q: jnp.mean(q.u) - 2.0 * q["I_cell"])
    spec.observe.scalar(name="mean_u", fn=lambda q: jnp.mean(q.u))
    spec.equation(writes="u", reads=("u", "I_cell"))(lambda q: -q.p.decay * q.u + q["I_cell"])

    @spec.equation(writes="tag", reads=("tag",))
    def tag(q):
        zero = jnp.zeros_like(q.tag)
        for k in _TAGS:
            zero = _TALLY.count(f"record {int(k)}", zero, jnp.where(q.tag[0] == k, 1.0, 0.0))
        return zero

    spec.control.operational(
        name="terminal",
        current="terminal_current",
        voltage="terminal_voltage",
        current_unknown="I_cell",
    )
    return spec.build(), decay, np.asarray(spec.assemble_state({}))


_MODEL, _DECAY, _STATE = _tagged_cell()


def _study(names, **keywords):
    """A lowered study of the records ``names``, record ``k`` tagged ``k + 1``."""
    experiments = [
        inf.Experiment(
            model=_MODEL,
            solver=ds.JIDA(**_TOLERANCES),
            t_span=(0.0, 6.0),
            initial_state=jnp.asarray(np.where(_STATE == 7.0, _TAGS[k], _STATE)),
            measurements=(
                inf.Measurement(
                    "mean_u",
                    _TIMES,
                    np.ones_like(_TIMES),
                    observe="mean_u",
                    likelihood=inf.Gaussian(sigma=0.1),
                ),
            ),
            schedule=ds.Schedule(
                [ds.Segment(**{mode: v}, duration=d) for mode, v, d in _PIECES[name]]
            ),
            id=name,
        )
        for k, name in enumerate(names)
    ]
    study = inf.Study(experiments, parameters=ds.ParameterSet(shared=(_DECAY,)), independent=True)
    return ds.lower(study, **keywords)


def _value(study):
    """``(cost, accepted steps, kind)`` per lane id, and the counts per record."""
    _TALLY.take()
    r = study.evaluate(engine.Request(mode="value", points=np.asarray(study.x0)))
    found = {
        lane: (
            float(np.asarray(r.cost)[0, k]),
            int(np.asarray(r.work.accepts)[0, k]),
            int(np.asarray(r.status.kind)[0, k]),
        )
        for k, lane in enumerate(r.lane_ids)
    }
    return found, _TALLY.take(), r


def test_records_whose_pieces_differ_in_kind_and_number_share_one_program():
    """Three records whose pieces differ in kind at the same index (a current step against a
    voltage hold, a rest or a power hold) and in number (4, 8 and 2) are one bucket and one
    compiled program, and each takes in it the steps and gives the cost it gives alone."""
    names = ("A", "B", "C")
    study = _study(names)
    assert [tuple(bucket.lanes) for bucket in study.plan().buckets] == [names]
    assert [(r.bucket, r.mode) for r in study.prepare(modes=("value",)).records] == [(0, "value")]
    together = _value(study)[0]
    for name in names:
        alone = _study((name,))
        alone.prepare(modes=("value",))
        assert _value(alone)[0][name] == together[name]


@pytest.fixture(scope="module")
def retried():
    """Records A, B and the failing one, without retries and with three rungs."""
    found = {}
    for label, keywords in (
        ("once", {"retry_kinds": ()}),
        (
            "retried",
            {"retry_kinds": ("inconsistent_ic",), "retry_first_step_factors": (0.1, 1e-3, 1e-4)},
        ),
    ):
        study = _study(("A", "B", "failing"), **keywords)
        study.prepare(modes=("value",))
        found[label] = _value(study)
    return found


def test_a_failed_record_is_solved_again_without_its_batch(retried):
    """When one record of three fails with a kind the study retries, the rungs solve that record
    again and the two others not at all: their right-hand sides run as often as without
    retries. The failure here is a start that cannot be made consistent; the rungs pick units by
    kind alone, so a corrector failure or the step limit is retried the same way."""
    (lanes, once, _), (_, again, result) = retried["once"], retried["retried"]
    failed = engine.KINDS[lanes["failing"][2]]
    assert failed != "ok" and [r["lane"] for r in result.retries] == ["failing"]
    assert again["record 1"] == once["record 1"] and again["record 2"] == once["record 2"]
    assert again["record 3"] > once["record 3"]


def _schedule_solve(solver, schedule, pause):
    """A solve of ``operational_cell`` through ``schedule``, pausing every ``pause`` attempts."""
    return ds.solve_schedule(
        _CELL,
        solver,
        schedule,
        jnp.concatenate([jnp.full((4,), 2.0), jnp.zeros((1,))]),
        t0=0.0,
        t_end=6.0,
        times=jnp.linspace(0.5, 6.0, 12),
        pause_every=pause,
    )


_CELL = operational_cell().build()


def _two_schedules():
    """Two records' schedules of four and two pieces of different kinds, stacked."""
    modes = _CELL.operational_modes()
    first = ds.Schedule(
        [
            ds.Segment(current=0.5, duration=1.0),
            ds.Segment(voltage=1.2, duration=2.0),
            ds.Segment(current=0.0, duration=1.0),
            ds.Segment(power=0.3, duration=2.0),
        ]
    )
    second = ds.Schedule([ds.Segment(voltage=1.5, duration=3.0), ds.Segment(current=-0.3, duration=3.0)])
    arrays = (ds.schedule_arrays(first, modes), ds.schedule_arrays(second, modes, capacity=4))
    return jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), *arrays)


def test_a_paused_solve_reports_the_counts_of_the_solve_that_does_not_pause():
    """Two records in one ``jax.vmap``, paused every three attempts, report in
    ``Solution.stats`` and ``SegmentEnds`` the very numbers the solve that does not pause does."""
    solver = ds.JIDA(**_TOLERANCES)
    schedules = _two_schedules()
    whole, paused = (
        jax.jit(jax.vmap(lambda s, p=p: _schedule_solve(solver, s, p)[::-1]))(schedules)
        for p in (None, 3)
    )
    assert int(np.min(whole[1].stats.trial_steps)) > 3 * 4
    leaves = [jax.tree_util.tree_leaves(eqx.filter(tree, eqx.is_array)) for tree in (whole, paused)]
    for a, b in zip(*leaves):
        np.testing.assert_array_equal(a, b)


class _EnteredSolver(eqx.Module):
    """A solver whose ``solve`` counts, at run time, each time a program enters it."""

    inner: ds.JIDA
    tally: Tally = eqx.field(static=True)

    @property
    def max_steps(self):
        """The inner solver's step budget."""
        return self.inner.max_steps

    def solve(self, problem, t_span, y0, **keywords):
        """Count the entry, then solve with the inner solver."""
        return self.inner.solve(problem, t_span, self.tally.count("entries", y0), **keywords)


def test_a_wrapped_solver_is_entered_once_per_part_of_a_paused_piece():
    """A solver's ``solve`` runs once per piece without pauses, and once per part of a piece
    with them: each resumption enters it again, with the piece's span, start and first step."""
    schedule = jax.tree_util.tree_map(lambda leaf: leaf[0], _two_schedules())
    entries = {}
    for pause in (None, 3):
        tally = Tally()
        solver = _EnteredSolver(ds.JIDA(**_TOLERANCES), tally)
        stats = jax.jit(lambda s, p=pause: _schedule_solve(solver, s, p)[0].stats)(schedule)
        entries[pause] = (tally.take()["entries"], int(stats.trial_steps))
    assert entries[None][0] == 4
    assert entries[3][0] > entries[3][1] // 3

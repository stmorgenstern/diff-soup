"""Linear contract, host backends (KLU and SuperLU_MT), whose factors live in native slots of
a SolveContext: only what differs from the dense reference is proven here, their settings, and
that a solve by name keeps its backend."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import weakref
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import diff_soup as ds
from diff_soup.linear import (
    KLU,
    Dense,
    FactorContractError,
    SolveContext,
    SolveStatus,
    SparseTopology,
    SuperLU,
    after,
    analyze,
    empty_factor,
    factor,
    refactor,
    solve,
    solve_checked,
)
from tests.support.problems import SparseChainDAE, reaction_diffusion_recipe

BACKENDS = {"klu": KLU, "superlu": SuperLU}
MARKS = {"klu": pytest.mark.requires_klu, "superlu": pytest.mark.requires_superlu}
HOSTS = [pytest.param(name, id=name, marks=MARKS[name]) for name in BACKENDS]
SETTINGS = {
    "klu": {"ordering": "colamd", "btf": False},
    "superlu": {"ordering": "natural", "relax": 4},
}
N, BC_ROW = 6, 2
# measured at most 5.3e-15 componentwise relative against NumPy over every system below (1.0e-14
# on the 1000-row arrowhead), CPU VM 2026-10-22, pytest tests/contracts/test_linear_host.py; 0.0
# between the shared-storage tangent program and its own-storage twin (KLU), arm64 Mac 2026-10-23;
# at most 4.7e-16 for the configured backends and 0.0 between a host projection and the dense
# one, L40S node (CPU device) 2026-10-26, same file
EXACT = {"rtol": 1e-12, "atol": 1e-13}


def _pattern():
    """A 6x6 tridiagonal pattern plus duplicates and long-range entries, one Dirichlet row."""
    rows = [*range(N), *range(N - 1), *range(1, N), 3, 0, 2, 0, 4, 2]
    cols = [*range(N), *range(1, N), *range(N - 1), 3, 1, 2, 5, 1, 4]
    return SparseTopology(np.asarray(rows), np.asarray(cols), N, bc_indices=np.asarray([BC_ROW]))


def _values(topology, seed=0):
    values = np.random.default_rng(seed).uniform(-1.0, 1.0, topology.rows.size)
    return values + 5.0 * (topology.rows == topology.cols)


def _matrix(topology, values):
    a = np.zeros((N, N))
    np.add.at(a, (topology.rows, topology.cols), values)
    a[BC_ROW] = 0.0
    a[BC_ROW, BC_ROW] = 1.0
    return a


_B = np.linspace(-1.0, 2.0, N)


def _delta(backend, run):
    """The change of the backend's native counters over ``run()``."""
    before = backend.native_stats()
    jax.block_until_ready(run())
    after = backend.native_stats()
    return {key: after[key] - before[key] for key in after}


@pytest.mark.parametrize(
    "make,setting,refusal",
    [
        (KLU, {"ordering": "metis"}, "KLU option ordering"),
        (KLU, {"pivot_tolerance": 0.0}, "KLU option pivot_tolerance"),
        (SuperLU, {"ordering": "amd"}, "SuperLU option ordering"),
        (SuperLU, {"panel_size": -1}, "SuperLU option panel_size"),
    ],
)
def test_host_settings_are_content_hashed_and_refused_when_the_backend_is_built(
    make, setting, refusal
):
    """A host backend without settings equals and hashes as another, a setting makes it differ,
    and a setting analyze would refuse raises when the backend is built, naming the setting."""
    assert make() == make() and hash(make()) == hash(make())
    assert make(ordering="natural" if make is SuperLU else "colamd") != make()
    with pytest.raises(ds.ConfigurationError, match=refusal):
        make(**setting)


@pytest.mark.parametrize("name", HOSTS)
def test_host_settings_reach_the_native_analysis_and_an_explicit_option_overrides_one(name):
    """A backend without settings analyzes with no options and gets the memoised analysis of
    another; a backend's settings are the options its native analysis is built with, a key of
    an explicit ``options=`` overrides the setting, and the configured factor solves exactly."""
    make, settings, topology = BACKENDS[name], SETTINGS[name], _pattern()
    default = analyze(topology, backend=make())
    assert default.options == () and analyze(topology, backend=make()) is default
    configured = analyze(topology, backend=make(**settings))
    assert configured.options == tuple(sorted(settings.items()))
    assert configured.backend_analysis.ordering == settings["ordering"]
    ordering = {"ordering": default.backend_analysis.ordering}
    overridden = analyze(topology, backend=make(**settings), options=ordering)
    assert overridden.backend_analysis.ordering == ordering["ordering"]
    with SolveContext() as ctx:
        x = solve(factor(configured, _values(topology), ctx=ctx), _B)[0]
    np.testing.assert_allclose(
        x, np.linalg.solve(_matrix(topology, _values(topology)), _B), **EXACT
    )


@pytest.mark.parametrize("name", HOSTS)
def test_host_solves_match_numpy_and_the_dense_reference(name):
    """Both orientations and a block of right-hand sides match NumPy and the dense backend."""
    topology, values = _pattern(), _values(_pattern())
    a, block = _matrix(topology, values), np.stack([_B, 2.0 * _B + 1.0])
    dense = factor(analyze(topology, backend=Dense()), values)
    with SolveContext() as ctx:
        f = jax.jit(lambda v: factor(analyze(topology, backend=BACKENDS[name]()), v, ctx=ctx))(
            values
        )
        for transpose, matrix in ((False, a), (True, a.T)):
            x = solve(f, _B, transpose=transpose)[0]
            np.testing.assert_allclose(x, np.linalg.solve(matrix, _B), **EXACT)
            np.testing.assert_allclose(x, solve(dense, _B, transpose=transpose)[0], **EXACT)
        np.testing.assert_allclose(solve(f, block)[0], np.linalg.solve(a, block.T).T, **EXACT)


@pytest.mark.requires_klu
@pytest.mark.requires_superlu
def test_each_host_library_recovers_where_its_defaults_fail():
    """A KLU refactor whose kept pivot sequence meets a zero pivot factors afresh, counts the
    fallback and solves exactly; SuperLU_MT factors an arrowhead whose natural-order LU fills
    far beyond the library's default allowance of 50 nnz(A)."""
    analysis = analyze(SparseTopology.full(2), backend=KLU())
    with SolveContext() as ctx:
        # One execution: the factor call of a scan keeps its pivot sequence from step to step.
        run = jax.jit(
            lambda vs: jax.lax.scan(
                lambda _, v: (None, solve(factor(analysis, v, ctx=ctx), np.asarray([1.0, 2.0]))[0]),
                None,
                vs,
            )[1]
        )
        kept = np.asarray([[2.0, 1.0, 1.0, 2.0], [4.0, 2.0, 2.0, 4.0]])
        counts = _delta(KLU(), lambda: run(kept))
        assert (counts["refactorizations"], counts["refactor_fallbacks"]) == (1, 0)
        permuted = np.asarray([0.0, 1.0, 1.0, 0.0])
        xs = []
        counts = _delta(KLU(), lambda: xs.append(run(np.stack([kept[0], permuted]))) or xs[0])
        assert (counts["factorizations"], counts["refactor_fallbacks"]) == (2, 1)
        np.testing.assert_allclose(xs[0][1], [2.0, 1.0], **EXACT)
    n, idx = 1000, np.arange(1000)
    rows = np.concatenate([idx, np.zeros(n - 1, int), idx[1:]])
    cols = np.concatenate([idx, idx[1:], np.zeros(n - 1, int)])
    values = np.concatenate([np.full(n, 4.0 * n), np.ones(n - 1), np.ones(n - 1)])
    analysis = analyze(
        SparseTopology(rows, cols, n), backend=SuperLU(), options={"ordering": "natural"}
    )
    b = np.linspace(-1.0, 1.0, n)
    with SolveContext() as ctx:
        x, _, report = solve_checked(factor(analysis, values, ctx=ctx), b)
    a = np.zeros((n, n))
    np.add.at(a, (rows, cols), values)
    assert int(report.status) == SolveStatus.SUCCESS
    np.testing.assert_allclose(x, np.linalg.solve(a, b), **EXACT)


@pytest.mark.requires_klu
def test_a_klu_factorization_inherits_no_pivot_sequence_from_an_earlier_execution():
    """A program run again on other values solves as its first run on those values would: a
    factor call and the fill of a shared storage pivot afresh in a new execution, where
    klu_refactor on the sequence the earlier run left gives other last bits. The sequence is
    still kept through the handle of an in-place refactor, and within one execution."""
    analysis = analyze(SparseTopology.full(2), backend=KLU())
    rhs = np.asarray([1.0, 3.0])
    # Partial pivoting takes the diagonal of `easy` and must leave the diagonal of `hard`.
    easy, hard = np.asarray([1.0, 0.5, 0.5, 1.0]), np.asarray([1e-6, 1.0, 1.0, 1.0])

    def programs(ctx):
        def filled(v):
            return solve(refactor(empty_factor(analysis, ctx=ctx, storage="pivots"), v, True), rhs)

        return (
            jax.jit(lambda v: solve(factor(analysis, v, ctx=ctx), rhs)[0]),
            jax.jit(lambda v: filled(v)[0]),
        )

    with SolveContext() as ctx:
        first = [np.asarray(run(hard)) for run in programs(ctx)]
    with SolveContext() as ctx:
        for run, alone in zip(programs(ctx), first):
            run(easy)
            again = []
            counts = _delta(KLU(), lambda run=run: again.append(run(hard)) or again[0])
            # d881e7e: 2.000002000013268 against 2.000002000002 (5.6e-12 relative), the run
            # after `easy` on its pivot sequence; workstation CPU 2026-12-08, this test
            np.testing.assert_array_equal(np.asarray(again[0]), alone)
            assert (counts["factorizations"], counts["refactorizations"]) == (1, 0)
        held = refactor(factor(analysis, easy, ctx=ctx), 2.0 * easy, True)
        counts = _delta(KLU(), lambda: refactor(held, hard, True).handle)
        assert (counts["factorizations"], counts["refactorizations"]) == (0, 1)
        looped = jax.jit(
            lambda vs: jax.lax.scan(
                lambda _, v: (None, solve(factor(analysis, v, ctx=ctx), rhs)[0]), None, vs
            )[1]
        )
        counts = _delta(KLU(), lambda: looped(np.stack([easy, hard])))
        assert (counts["factorizations"], counts["refactorizations"]) == (1, 1)


@pytest.mark.requires_superlu
def test_a_superlu_factorization_inherits_no_pivot_sequence_from_an_earlier_execution():
    """As for KLU: a program run again on other values solves to the bits of its first run on
    those values, through a factor call and through the fill of a shared storage. SuperLU_MT
    refactors a slot that holds a factorization of the same analysis (refact = YES keeps the
    column ordering, the elimination tree and the storage of L and U) and chooses the row pivots
    of every factorization afresh, so the run after `easy` pivots as a first run would."""
    analysis = analyze(SparseTopology.full(2), backend=SuperLU())
    rhs = np.asarray([1.0, 3.0])
    # Partial pivoting takes the diagonal of `easy` and must leave the diagonal of `hard`.
    easy, hard = np.asarray([1.0, 0.5, 0.5, 1.0]), np.asarray([1e-6, 1.0, 1.0, 1.0])

    def programs(ctx):
        def filled(v):
            return solve(refactor(empty_factor(analysis, ctx=ctx, storage="pivots"), v, True), rhs)

        return (
            jax.jit(lambda v: solve(factor(analysis, v, ctx=ctx), rhs)[0]),
            jax.jit(lambda v: filled(v)[0]),
        )

    with SolveContext() as ctx:
        first = [np.asarray(run(hard)) for run in programs(ctx)]
    with SolveContext() as ctx:
        for run, alone in zip(programs(ctx), first):
            run(easy)
            again = []
            counts = _delta(SuperLU(), lambda run=run: again.append(run(hard)) or again[0])
            # 2.000002000002 both, d881e7e and 229cf5a alike, and 0.0 over five pairs of random
            # 8 x 8 matrices; workstation CPU 2026-12-08, leftovers/work/probe7.py, probe7b.py
            np.testing.assert_array_equal(np.asarray(again[0]), alone)
            assert (counts["factorizations"], counts["refactorizations"]) == (0, 1)


@pytest.mark.parametrize("name", HOSTS)
def test_the_order_word_makes_a_refactor_wait_for_the_solve_before_it(name):
    """In factor, solve, in-place refactor, solve, the refactor's order operand is the order
    word the first solve returned: the solve reads its own factor, nothing is rebuilt."""
    topology = _pattern()
    values, other = _values(topology), _values(topology, seed=6)
    analysis = analyze(topology, backend=BACKENDS[name]())
    with SolveContext() as ctx:

        def program(v, w):
            x1, f = solve(factor(analysis, v, ctx=ctx), _B)
            return x1, solve(refactor(f, w, True, adopt=True), _B)[0]

        eqns = jax.make_jaxpr(program)(values, other).jaxpr.eqns
        first_solve = next(e for e in eqns if e.primitive.name == "phased_solve")
        refactored = next(e for e in eqns if e.primitive.name == "phased_refactor")
        assert refactored.invars[-1] is first_solve.outvars[-1]
        xs = []
        assert (
            _delta(BACKENDS[name](), lambda: xs.extend(jax.jit(program)(values, other)))["rebuilds"]
            == 0
        )
        for x, v in zip(xs, (values, other)):
            np.testing.assert_allclose(x, np.linalg.solve(_matrix(topology, v), _B), **EXACT)


@pytest.mark.parametrize("name", HOSTS)
def test_lanes_keep_their_own_slots_and_eager_refactors_share_one(name):
    """A 3 x 3 vmap of one factor call site keeps nine slots, factors nine times and never
    rebuilds, also when run again; eager refactors of one factor write one slot, and a solve of
    an older factor whose slot was overwritten rebuilds it from its own values."""
    topology = _pattern()
    grid = np.stack(
        [np.stack([_values(topology, seed=40 + 3 * j + k) for k in range(3)]) for j in range(3)]
    )
    backend = BACKENDS[name]()
    analysis = analyze(topology, backend=backend)
    with SolveContext() as ctx:
        run = jax.jit(jax.vmap(jax.vmap(lambda v: solve(factor(analysis, v, ctx=ctx), _B)[0])))
        first = _delta(backend, lambda: run(grid))
        assert (
            first["live_slots"],
            first["factorizations"] + first["refactorizations"],
            first["rebuilds"],
        ) == (9, 9, 0)
        again = _delta(backend, lambda: run(2.0 * grid))
        assert (again["live_slots"], again["rebuilds"]) == (0, 0)
        xs = np.asarray(run(grid))
    expected = [[np.linalg.solve(_matrix(topology, v), _B) for v in row] for row in grid]
    np.testing.assert_allclose(xs, expected, **EXACT)
    values, second, third = (_values(topology, seed) for seed in (0, 31, 32))
    backend = BACKENDS[name]()
    with SolveContext() as ctx:
        f = factor(analyze(topology, backend=backend), values, ctx=ctx)
        g = refactor(f, second, True)
        h = refactor(g, third, True)
        assert int(h.handle[1]) == int(g.handle[1]) != int(f.handle[1])
        solutions = {}
        counts = _delta(
            backend,
            lambda: solutions.update(
                {id(v): solve(held, _B)[0] for held, v in ((g, second), (h, third), (f, values))}
            ),
        )
        assert counts["rebuilds"] == 2
        for v in (second, third, values):
            np.testing.assert_allclose(
                solutions[id(v)], np.linalg.solve(_matrix(topology, v), _B), **EXACT
            )


@pytest.mark.parametrize("name", HOSTS)
def test_a_tangent_through_twice_refactored_shared_storage_equals_one_through_its_own(name):
    """Under jit, jax.jvp of refactor, solve, refactor on one shared-storage factor, then a solve
    of the second factor on the first solve's tangent, equals the same program on a factor of
    its own storage, whichever of the older factor's tangent solve and the second refactor runs
    first: a tangent solve that factors the storage again leaves it untrusted for the solve
    after it."""
    topology = _pattern()
    first, second, dfirst, dsecond = (_values(topology, seed) for seed in (50, 51, 52, 53))
    analysis = analyze(topology, backend=BACKENDS[name]())
    with SolveContext() as ctx:

        def program(storage):
            def straight(v, w):
                g = empty_factor(analysis, ctx=ctx, storage=storage)
                x1, g = solve(refactor(g, v, True), _B)
                return x1, refactor(g, w, True)

            def run(v, w, dv, dw):
                (x1, held), (dx1, _) = jax.jvp(straight, (v, w), (dv, dw))
                return x1, dx1, solve(held, dx1)[0]

            return jax.jit(run)(first, second, dfirst, dsecond)

        shared, own = program("shared"), program(None)
    for got, expected in zip(shared, own):
        np.testing.assert_allclose(got, expected, **EXACT)


@pytest.mark.requires_superlu
def test_superlu_solves_a_real_factor_after_a_complex_refactor_of_its_storage_in_one_program():
    """A real and a complex factor name one shared storage; in one execution a complex refactor
    of the storage and then a real solve: the solve factors its own real values afresh rather
    than solving with the complex factor the storage now holds."""
    topology = _pattern()
    real = _values(topology, seed=60)
    complex_ = _values(topology, seed=61) * (1.0 - 0.5j)
    analysis = analyze(topology, backend=SuperLU())
    with SolveContext() as ctx:
        held_real = empty_factor(analysis, ctx=ctx, dtype=np.float64, storage="kinds")
        held_complex = empty_factor(analysis, ctx=ctx, dtype=np.complex128, storage="kinds")
        held_real = refactor(held_real, real, True)
        held_complex = refactor(held_complex, complex_, True)

        @jax.jit
        def complex_then_real(held_real, held_complex, values):
            held_complex = refactor(held_complex, values, True)
            return solve(after(held_real, held_complex), _B)[0]

        x = complex_then_real(held_real, held_complex, 1.5 * complex_)
    # measured 1.4e-16 componentwise relative to NumPy, workstation CPU 2026-11-09,
    # pytest tests/contracts/test_linear_host.py -k complex_refactor
    np.testing.assert_allclose(x, np.linalg.solve(_matrix(topology, real), _B), **EXACT)


@pytest.mark.parametrize("name", HOSTS)
def test_native_statistics_count_one_factorization_per_setup_and_release_their_slots(name):
    """A scan that solves with its carried factor and then refactors it in place factors its
    two sites once, refactors once per later step, rebuilds nothing, and the context's
    release frees every slot it took."""
    topology = _pattern()
    steps = np.stack([_values(topology, seed) for seed in range(6, 10)])
    backend = BACKENDS[name]()
    live = backend.native_stats()["live_slots"]
    with SolveContext() as ctx:

        def body(f, v):
            x, f = solve(f, _B)
            return refactor(f, v, True), x

        run = jax.jit(
            lambda v0, vs: jax.lax.scan(
                body, factor(analyze(topology, backend=backend), v0, ctx=ctx), vs
            )[1]
        )
        counts = _delta(backend, lambda: run(_values(topology), steps))
        names = ("factorizations", "refactorizations", "rebuilds")
        assert [counts[k] for k in names] == [2, len(steps) - 1, 0]
    assert backend.native_stats()["live_slots"] == live


@pytest.mark.parametrize("name", HOSTS)
def test_each_call_of_a_jitted_factor_keeps_one_slot_however_often_it_runs(name):
    """A jitted factor-and-solve that a program calls three times is lowered once, yet each call
    keeps a slot of its own and factors once per run, without a rebuild or a new slot (KLU
    pivots afresh in a new run, SuperLU_MT refactors, which chooses its pivots again); a call
    in the body of a scan keeps one slot over all its steps."""
    topology = _pattern()
    values = _values(topology, seed=70)
    backend = BACKENDS[name]()
    analysis = analyze(topology, backend=backend)
    with SolveContext() as ctx:
        inner = jax.jit(lambda v: solve(factor(analysis, v, ctx=ctx), _B)[0])
        thrice = jax.jit(lambda v: [inner(k * v) for k in (1.0, 2.0, 3.0)])
        first = _delta(backend, lambda: thrice(values))
        again = _delta(backend, lambda: thrice(values))
        xs = thrice(values)

        def body(total, k):
            return total + solve(factor(analysis, k * values, ctx=ctx), _B)[0], None

        loop = _delta(
            backend, jax.jit(lambda: jax.lax.scan(body, 0.0 * _B, jnp.arange(1.0, 5.0))[0])
        )
    work = [
        again["live_slots"],
        again["factorizations"] + again["refactorizations"],
        again["rebuilds"],
    ]
    assert (first["live_slots"], work, loop["live_slots"]) == (3, [0, 3, 0], 1)
    assert again["factorizations"] == (3 if name == "klu" else 0)
    for k, x in zip((1.0, 2.0, 3.0), xs):
        np.testing.assert_allclose(x, np.linalg.solve(_matrix(topology, k * values), _B), **EXACT)


@pytest.mark.parametrize("name", HOSTS)
def test_a_program_compiled_ahead_of_time_outlives_its_analysis_and_frees_it_with_itself(name):
    """A program that analyzes inside its trace, compiled ahead of time, still solves after its
    Analysis is collected; once the program is collected too, the backend holds no slot, site,
    analysis or call of either."""
    base = _pattern()
    # One more duplicate entry: a pattern of its own, whose Analysis no other test's program holds.
    topology = SparseTopology(
        np.append(base.rows, 0), np.append(base.cols, 0), N, bc_indices=base.bc_indices
    )
    values = _values(topology, seed=71)
    backend = BACKENDS[name]()
    gauges = ("live_slots", "live_sites", "live_analyses", "live_calls")
    traced = []

    def collect(first):
        # analyze keeps the 64 most recent analyses alive: 64 others, then JAX's caches
        # cleared, leave an Analysis that nothing else holds to the collector.
        for n in range(first, first + 64):
            index = np.arange(n, dtype=np.int32)
            analyze(SparseTopology(rows=index, cols=index, n_dofs=n), backend=backend)
        jax.clear_caches()
        gc.collect()

    def run(v, ctx):
        analysis = analyze(topology, backend=backend)
        traced.append(weakref.ref(analysis))
        return solve(factor(analysis, v, ctx=ctx), _B)[0]

    collect(100)
    start = [backend.native_stats()[key] for key in gauges]
    with SolveContext() as ctx:
        program = jax.jit(lambda v: run(v, ctx)).lower(values).compile()
        collect(200)
        collected = traced[0]() is None
        x = program(values)
        del program
        collect(300)
        left = [backend.native_stats()[key] for key in gauges]
    assert (collected, left) == (True, start)
    np.testing.assert_allclose(x, np.linalg.solve(_matrix(topology, values), _B), **EXACT)


@pytest.mark.parametrize("name", HOSTS)
def test_a_host_backend_refuses_a_program_compiled_for_a_gpu(name):
    """Lowering a host factorization for the cuda platform raises FactorContractError naming
    the cpu platform and the cuda target, without a GPU present."""
    analysis = analyze(_pattern(), backend=BACKENDS[name]())
    with SolveContext() as ctx:
        traced = jax.jit(lambda v: solve(factor(analysis, v, ctx=ctx), _B)[0]).trace(
            jnp.asarray(_values(_pattern()))
        )
        with pytest.raises(FactorContractError, match="cpu platform only.*cuda"):
            traced.lower(lowering_platforms=("cuda",))


# Forty SuperLU factors of a 24-unknown sparse system, each solved plain and transposed: the
# threads the extension used and a digest of every solution's bytes. The thread count is fixed
# per process (OMP_NUM_THREADS), so each count runs in its own process.
_THREADS_WORKER = """
import hashlib
import jax.numpy as jnp
import numpy as np
from diff_soup.linear import SolveContext, SparseTopology, SuperLU, analyze, factor, solve

rng = np.random.default_rng(0)
mask = rng.random((24, 24)) < 0.15
np.fill_diagonal(mask, True)
rows, cols = (axis.astype(np.int32) for axis in np.nonzero(mask))
values = rng.normal(size=rows.size) + 6.0 * (rows == cols)
b = jnp.asarray(rng.normal(size=(4, 24)))
analysis = analyze(SparseTopology(rows, cols, 24), backend=SuperLU())
digest = hashlib.sha256()
for k in range(40):
    with SolveContext() as ctx:
        f = factor(analysis, jnp.asarray(values * (1.0 + 1e-3 * k)), ctx=ctx)
        for transpose in (False, True):
            digest.update(np.asarray(solve(f, b, transpose=transpose)[0]).tobytes())
print("REPORT", SuperLU.threads(), digest.hexdigest())
"""


def _report(worker, **env):
    """The line ``worker`` prints after ``REPORT`` in a host-only subprocess under ``env``."""
    base = {key: value for key, value in os.environ.items() if "proxy" not in key.lower()}
    base.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    base.update(JAX_ENABLE_X64="1", **env)
    run = subprocess.run(
        [sys.executable, "-c", worker],
        cwd=Path(__file__).resolve().parents[2],
        env=base,
        capture_output=True,
        text=True,
        timeout=110,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    line = next(item for item in run.stdout.splitlines() if item.startswith("REPORT "))
    return line.removeprefix("REPORT ")


def _superlu_rounds(threads):
    """``(threads used, digest)`` of the SuperLU worker run with ``OMP_NUM_THREADS=threads``."""
    used, digest = _report(_THREADS_WORKER, OMP_NUM_THREADS=str(threads)).split()
    return int(used), digest


@pytest.mark.requires_superlu
def test_superlu_solves_on_five_threads_equal_one_threads_bit_for_bit():
    """SuperLU's factors and solves on up to five threads, at least two, are the bits of one
    thread's: the factorization neither races nor reorders its updates by schedule. The row
    needs a host that gives the process two CPUs, as every host the suite runs on does."""
    (_, single), (used, several) = _superlu_rounds(1), _superlu_rounds(5)
    assert used >= 2 and several == single


#: Run on two forced host CPU devices: one jitted KLU factor and solve, run under each device as
#: the default device; the slots each run takes and the two solutions.
_SITES_WORKER = r"""
import json

import jax
import jax.numpy as jnp
import numpy as np

from diff_soup.linear import KLU, SolveContext, SparseTopology, analyze, factor, solve

index = np.arange(12)
pattern = SparseTopology(
    rows=np.concatenate([index, index[1:], index[:-1]]),
    cols=np.concatenate([index, index[:-1], index[1:]]),
    n_dofs=12,
)
values = jnp.asarray(np.concatenate([np.full(12, 4.0), np.full(22, -1.0)]))
backend, slots, solutions = KLU(), [], []
with SolveContext() as ctx:
    analysis = analyze(pattern, backend=backend)
    program = jax.jit(lambda v: solve(factor(analysis, v, ctx=ctx), jnp.linspace(-1.0, 2.0, 12))[0])
    for device in jax.devices():
        with jax.default_device(device):
            before = backend.native_stats()["live_slots"]
            solutions.append(np.asarray(program(values)).tolist())
            slots.append(backend.native_stats()["live_slots"] - before)
print("REPORT " + json.dumps({"slots": slots, "same": solutions[0] == solutions[1]}))
"""


@pytest.mark.requires_klu
def test_one_program_under_two_default_devices_factors_at_one_site_per_device():
    """A jitted KLU factor and solve run under ``jax.default_device`` set to each of two host
    devices takes a factor slot in each run, one site per device rather than one shared, and
    both runs return the same solution."""
    assert json.loads(
        _report(_SITES_WORKER, XLA_FLAGS="--xla_force_host_platform_device_count=2")
    ) == {
        "slots": [1, 1],
        "same": True,
    }


@pytest.mark.requires_cuda
@pytest.mark.requires_klu
def test_an_auto_solve_under_a_cpu_default_device_runs_klu_on_that_device():
    """In a process whose default backend is a GPU, a jitted ``linear="auto"`` JIDA solve of a
    25-unknown DAE that initializes consistently, run under ``jax.default_device`` set to a CPU
    device, runs KLU on that device and stores bitwise what the same solve with ``linear="klu"``
    stores."""
    chain, cpu = SparseChainDAE(n=12), jax.devices("cpu")[0]

    def solve(linear):
        solver = ds.JIDA.stock(linear=linear, **{"rtol": 1e-8, "atol": 1e-10})

        def run(rate):
            solution = ds.pdesolve(
                chain.problem,
                solver,
                (0.0, 0.5),
                chain.initial_state(),
                theta=rate,
                saveat=ds.SaveAt(t1=True),
                consistent_ic=True,
            )
            return solution.ys, solution.lambdas, solution.stats

        with jax.default_device(cpu):
            return jax.jit(run)(jnp.asarray(0.7))

    auto, klu = solve("auto"), solve("klu")
    assert (auto[2].linear_backend, auto[0].devices()) == ("klu", {cpu})
    for got, expected in zip(auto[:2], klu[:2]):
        np.testing.assert_array_equal(got, expected)


_DIFFUSION = reaction_diffusion_recipe(n=12)
_LANE_SCALES = jnp.asarray([0.5, 1.0, 1.5])
# measured 0.0 between the KLU lanes and the dense batch, CPU VM 2026-10-22, and between the
# SuperLU lanes and it, L40S node (CPU device) 2026-10-26,
# pytest tests/contracts/test_linear_host.py::test_a_batched_solve_above_ten_unknowns_keeps_the_host_backend_it_names
_LANE_BOUND = 1e-12


def _batched_end_states(linear):
    """A vmapped JIDA solve of a twelve-unknown diffusion over three initial scales: the end
    states and the realized linear backend."""
    problem, y0 = _DIFFUSION.build(), _DIFFUSION.assemble_state({})
    solver = ds.JIDA.stock(linear=linear, **{"rtol": 1e-8, "atol": 1e-10})

    def lane(scale):
        solution = ds.pdesolve(problem, solver, (0.0, 0.5), scale * y0, saveat=ds.SaveAt(t1=True))
        return solution.ys[-1], solution.stats

    ends, stats = jax.vmap(lane)(_LANE_SCALES)
    return ends, stats.linear_backend


@pytest.mark.parametrize(
    "linear,realized",
    [
        pytest.param("klu", "klu", marks=pytest.mark.requires_klu),
        pytest.param("auto", "klu", marks=pytest.mark.requires_klu),
        pytest.param("superlu", "superlu", marks=pytest.mark.requires_superlu),
    ],
)
def test_a_batched_solve_above_ten_unknowns_keeps_the_host_backend_it_names(linear, realized):
    """Under vmap a solve that names KLU or SuperLU, or asks for ``auto`` above ten unknowns on
    CPU (KLU), keeps that backend (its batches run lane by lane) and every lane equals the dense
    batch."""
    ends, backend = _batched_end_states(linear)
    assert backend == realized
    np.testing.assert_allclose(ends, _batched_end_states("dense")[0], rtol=_LANE_BOUND)


_CUBIC = ds.MassProblem(
    rhs=lambda t, y, theta, control: jnp.stack([-theta * y[0], y[1] ** 3 + y[1] - theta * y[0]]),
    mass=ds.MassOperator.sparse(
        [0],
        [0],
        lambda t, y, theta, control: jnp.ones((1,), y.dtype),
        n=2,
        dependencies=ds.Dependencies(time=False, state=False, parameters=False, control=False),
    ),
    structure=ds.DAEStructure(differential_vars=np.array([True, False])),
)


@pytest.mark.parametrize("name", HOSTS)
def test_the_algebraic_projection_takes_a_host_backend_by_name(name):
    """``AlgebraicProjectionOptions(linear_solver=name)`` projects on that host backend to the
    root of ``z^3 + z = theta y0`` the dense projection finds."""

    def root(linear_solver):
        tolerances = {"rtol": 1e-13, "atol": 1e-14}
        options = ds.AlgebraicProjectionOptions(linear_solver=linear_solver, **tolerances)
        state = jnp.asarray([1.3, 0.0])
        projected = ds.project_algebraic(
            _CUBIC, t=0.0, state=state, seed=state, theta=jnp.asarray(0.8), options=options
        )
        return projected.state

    np.testing.assert_allclose(root(name), root("dense"), **EXACT)

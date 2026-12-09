"""Work counts: per attempted step, how often a JIDA solve with a fresh matrix every step
assembles and factors its iteration matrix, plain and with forward derivatives under each
choice of the derivative solve, for one record alone and for a batch of records whose steps
differ; no factored matrix has a zero on its diagonal, and on cuDSS no lane of a batch is
factored again alone; and a step holds no more conditionals and loops, each a read of the host
on a card, than today."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

import diff_soup as ds
from tests.support.counts import (
    CountedDense,
    Tally,
    bordered_chain,
    fresh_matrix_jida,
    step_reads,
)

#: Solver settings (requested tolerances, not asserted bounds): loose enough that both records
#: reject steps (1 of 23 attempts at rate 5, 3 of 45 at rate 20).
_TOL = {"rtol": 1e-3, "atol": 1e-5}
_RATES = (5.0, 20.0)
#: The derivative solve: ``None`` factors the matrix at each step's root, a count reuses the
#: step's own factor with that many corrections.
_PROFILES = {"plain": None, "exact": None, "reuse, no correction": 0, "reuse, one correction": 1}


def _program(profile, linear):
    """The solve's end state and ``(attempts, accepted)``, or with ``jax.jacfwd`` in the rate."""
    refinement = _PROFILES[profile]
    tally = Tally()
    precision = (
        None if refinement is None else ds.Precision(forward_sensitivity_refinement=refinement)
    )
    problem, y0 = bordered_chain(tally, precision=precision)
    solver = fresh_matrix_jida(CountedDense(tally) if linear == "counted" else linear, **_TOL)

    def end(rate):
        solution = ds.pdesolve(
            problem, solver, (0.0, 0.5), y0, theta=rate, saveat=ds.SaveAt(t1=True),
            max_steps=400, consistent_ic=True,
        )
        stats = solution.stats
        return jnp.concatenate([solution.ys[-1], solution.lambdas[-1]]), (
            stats.trial_steps, stats.accepts,
        )

    return tally, end if profile == "plain" else jax.jacfwd(end, has_aux=True)


@pytest.fixture(scope="module")
def counts():
    """Per profile: each record alone as ``(attempts, accepted, counts)``, then the batch's
    ``(attempts per lane, counts)``."""
    found = {}
    for profile in _PROFILES:
        tally, program = _program(profile, "counted")
        alone = []
        for rate in _RATES:
            _, (attempts, accepted) = jax.jit(program)(jnp.asarray(rate))
            alone.append((int(attempts), int(accepted), tally.take()))
        _, (attempts, _) = jax.jit(jax.vmap(program))(jnp.asarray(_RATES))
        found[profile] = alone, ([int(a) for a in attempts], tally.take())
    return found


def _expected(profile, attempts):
    """Today's counts for one record of ``attempts`` attempts (rejected ones included). The
    consistent start assembles the state Jacobian once more, and its derivative once again."""
    plain = {"factorizations": attempts, "state_jacobian": attempts + 1, "zero_diagonals": 0}
    root = {
        "exact": (attempts, attempts),
        "reuse, no correction": (0, 0),
        "reuse, one correction": (0, attempts),
    }
    if profile == "plain":
        return plain | {"refactors_asked": attempts}
    factored, assembled = root[profile]
    return plain | {
        "factorizations": attempts + factored,
        "iteration_matrix": assembled,
        "refactors_asked": attempts,
        "state_jacobian": attempts + 2,
    }


@pytest.mark.parametrize("profile", list(_PROFILES))
def test_one_record_assembles_and_factors_once_per_attempt_and_its_derivatives_as_chosen(
    counts, profile
):
    """A plain pass assembles and factors one matrix per attempt. With exact derivatives every
    attempt also assembles and factors the matrix at its root; reusing the step's factor
    factors nothing more, and assembles the matrix at the root only for a correction."""
    for attempts, accepted, found in counts[profile][0]:
        assert attempts > accepted
        assert found == _expected(profile, attempts)


@pytest.mark.parametrize("profile", list(_PROFILES))
def test_a_batch_of_records_costs_each_at_most_what_the_longest_costs_alone(counts, profile):
    """Two records with different step sequences in one ``jax.vmap`` take the steps they take
    alone, and each lane assembles and factors at most as often as the longer record alone:
    a conditional that runs both of its branches for every lane would exceed it. Today the
    record that ends first keeps factoring until the other ends."""
    alone, (attempts, batch) = counts[profile]
    assert attempts == [record[0] for record in alone]
    for name, count in batch.items():
        assert count <= len(alone) * max(record[2][name] for record in alone), name


def test_no_factored_matrix_has_a_zero_on_its_diagonal(counts):
    """Every matrix the backend factors, alone and batched, plain and with derivatives, has a
    nonzero diagonal although the global's closing row has none: the border is eliminated last
    by its Schur complement, so a batched factorization without pivoting meets no zero pivot."""
    for alone, (_, batch) in counts.values():
        for found in [record[2] for record in alone] + [batch]:
            assert found["factorizations"] > 0 and found["zero_diagonals"] == 0


@pytest.mark.requires_cudss
@pytest.mark.parametrize("profile", ["plain", "exact", "reuse, no correction"])
def test_a_batch_on_cudss_factors_no_lane_again_alone(profile):
    """On cuDSS, the batch of two records, plain and with derivatives, is factored in batches
    and no lane is factored and solved again on its own."""
    from diff_soup.linear import CuDSS

    _, program = _program(profile, "cudss")
    batched, rates = jax.jit(jax.vmap(program)), jnp.asarray(_RATES)
    jax.block_until_ready(batched(rates))
    before = CuDSS.contract_stats()
    jax.block_until_ready(batched(rates))
    after = CuDSS.contract_stats()
    delta = {key: after[key] - before[key] for key in after if not key.startswith("live_")}
    assert delta["batched_factorizations"] > 0
    assert (delta["lane_rescues"], delta["lane_rescue_solves"]) == (0, 0)


# measured 30 (29 conditionals and the loop's check) plain and 36 with exact derivatives for a
# record alone, one more each for a batch of two (the same on 59b0d80, with KLU and with 8
# cells; 4 alone and batched on the per-step branch 493ee00), workstation CPU 2026-12-09,
# upgrade1209/counts/work/reads_debug.py and explore4.py
_READS = {
    ("plain", "alone"): 30,
    ("plain", "batch"): 31,
    ("exact", "alone"): 36,
    ("exact", "batch"): 37,
}


@pytest.mark.parametrize(("profile", "shape"), list(_READS))
def test_a_step_holds_no_more_reads_of_the_host_than_today(profile, shape):
    """The step loop's body, the branches a card takes, holds at most today's conditionals and
    loop checks, each a read of the host on a card (a loop of known length counts its body per
    iteration, one of unknown length its check and body once)."""
    _, program = _program(profile, "dense")
    if shape == "batch":
        program, rates = jax.vmap(program), jnp.asarray(_RATES)
    else:
        rates = jnp.asarray(_RATES[0])
    conditionals, loops = step_reads(jax.make_jaxpr(program)(rates), platform="cuda")
    assert loops >= 1 and conditionals + loops <= _READS[profile, shape]

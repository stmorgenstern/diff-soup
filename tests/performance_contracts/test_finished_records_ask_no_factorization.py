"""A record that has finished asks for no factorization while the rest of its batch steps on.

Under ``vmap`` the step loop runs every record until the last one finishes, and the corrector's
conditionals hand a finished record unspecified values: when every record still stepping
assembles its matrix fresh, the branch that would recompose a finished record's matrix is
skipped, and that record receives an all-zero matrix. The fault was that the corrector's
factor request was not masked by the loop's ``live`` flag, so a finished record whose last
setup gate was open asked the backend to factor those zeros, in the setup and, where the
precision ladder factors outside it, in the first sweep; and a finished record whose frozen sweep
had failed asked for the retry's factorization. On cuDSS each zero request failed the batch's
status check and cost a rescue, a new analysis and a singular verdict. A
recording dense backend shows here that no factorization is asked with an all-zero matrix, and
that the record that ends early asks for exactly the factorizations it asks for alone.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import diff_soup as ds
from diff_soup.linear import Dense, SparseTopology
from tests.support.counts import Tally

#: Requested tolerances (not asserted bounds) of the small switched chain below.
_TOL = {"rtol": 1e-3, "atol": 1e-5}


def _switched_chain(n: int = 4, precision=None):
    """A bordered chain whose decay rate jumps a hundredfold near ``t = 0.2``.

    ``u_i' = -k(t) u_i`` with ``k = theta (1 + 100 sigmoid((t - 0.2) / 0.02))``;
    ``0 = u_i^2 - v_i + a (v_{i-1} + v_{i+1}) + b lam``; ``0 = mean(v) - 1/4``. Across the
    jump the corrector fails and sets up fresh, which skips the recompose branch of a batch.
    """
    a, b, size = 0.25, 0.05, 2 * n + 1
    i = np.arange(n)
    rows = [i, n + i, n + i[1:], n + i[:-1], n + i, n + i, np.full(n, 2 * n)]
    cols = [i, n + i, n + i[1:] - 1, n + i[:-1] + 1, i, np.full(n, 2 * n), n + i]
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    order = np.lexsort((cols, rows))
    dy = SparseTopology(rows=rows[order], cols=cols[order], n_dofs=size)
    dydot = SparseTopology(rows=i, cols=i, n_dofs=size)

    def residual(t, y, ydot, theta, control):
        u, v, lam = y[:n], y[n : 2 * n], y[2 * n]
        rate = theta * (1.0 + 100.0 * jax.nn.sigmoid((t - 0.2) / 0.02))
        near = jnp.zeros_like(v).at[1:].add(v[:-1]).at[:-1].add(v[1:])
        closing = (jnp.mean(v) - 0.25)[None]
        rhs = jnp.concatenate([-rate * u, u * u - v + a * near + b * lam, closing])
        return jnp.concatenate([ydot[:n], jnp.zeros((n + 1,), ydot.dtype)]) - rhs

    def matrix(t, y, ydot, theta, control, cj):
        dense = jax.jacfwd(lambda z: residual(t, z, ydot + cj * (z - y), theta, control))(y)
        return dense[dy.rows, dy.cols]

    problem = ds.ImplicitProblem(
        residual=residual,
        structure=ds.DAEStructure(
            differential_vars=np.arange(size) < n,
            partitions=(("state", 0, 2 * n), ("global", 2 * n, size)),
        ),
        linearization=ds.ResidualLinearization(
            sparsity=ds.ResidualSparsity(dy=dy, dydot=dydot),
            dy_values=lambda t, y, ydot, theta, control: matrix(t, y, ydot, theta, control, 0.0),
            combined_values=matrix,
        ),
        precision=precision,
    )
    return problem, jnp.concatenate([jnp.linspace(0.5, 1.0, n), jnp.zeros((n + 1,))])


class _RecordingDense(Dense):
    """The dense backend, counting per refactor call the records that ask for a factorization
    of an all-zero matrix (``"zero_asks"``) and whether the first record asks
    (``"first_record_asks"``)."""

    tally: Tally = eqx.field(static=True)

    def refactor_fun(self, values, held_values, predicate, *handle, **keywords):
        """Refactor as the dense backend does, counting the requests."""
        kept, lu, piv, status, order = Dense.refactor_fun(
            self, values, held_values, predicate, *handle, **keywords
        )
        asks = jnp.asarray(predicate, jnp.bool_)
        zero = jnp.all(values == 0, axis=-1)
        first = (jnp.arange(asks.shape[0]) == 0) if asks.ndim else jnp.asarray(True)
        lu = self.tally.count("zero_asks", lu, (asks & zero).astype(jnp.float64))
        lu = self.tally.count("first_record_asks", lu, (asks & first).astype(jnp.float64))
        return kept, lu, piv, status, order


#: Pairs of (rate, end) records, the first ending early. In the first, before the fix, the
#: finished record asked for a factorization of an all-zero matrix in the setup (three times on
#: 8c851c3), and on the adaptive ladder in the first sweep (three times on 5cb12cd); in the second
#: it asked for factorizations of real values in the retry of a failed sweep (9 asks batched
#: against 8 alone on 5cb12cd, in both precision modes). Measured 9 Dec 2026.
_PAIRS = {"setup": [(5.0, 0.08), (8.0, 0.5)], "retry": [(12.0, 0.08), (8.0, 0.5)]}


def _asks(records, precision=None):
    tally = Tally()
    solver = ds.JIDA(linear=_RecordingDense(tally=tally), **_TOL)
    problem, y0 = _switched_chain(precision=precision)

    def end(rate, t1):
        return ds.pdesolve(
            problem, solver, (0.0, t1), y0, theta=rate, saveat=ds.SaveAt(t1=True),
            max_steps=400, consistent_ic=True,
        ).ys[-1]

    rates, ends = (jnp.asarray(x) for x in zip(*records))
    if len(records) > 1:
        jax.block_until_ready(jax.jit(jax.vmap(end))(rates, ends))
    else:
        jax.block_until_ready(jax.jit(end)(rates[0], ends[0]))
    return tally.take()


@pytest.mark.parametrize("pair", sorted(_PAIRS))
@pytest.mark.parametrize("mode", ["fp64", "adaptive"])
def test_finished_record_asks_no_factorization(mode, pair):
    """No zero matrix is factored, and the early record asks in the batch what it asks alone, on
    one precision and on the adaptive ladder (whose first sweep factors outside the setup's branch)."""
    precision = ds.Precision(solve_mode=mode)
    batched = _asks(_PAIRS[pair], precision)
    alone = _asks(_PAIRS[pair][:1], precision)
    assert batched["zero_asks"] == 0
    assert batched["first_record_asks"] == alone["first_record_asks"]

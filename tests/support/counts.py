"""Counts of the work a solve does, taken while its program runs (public imports only).

A count is a pure callback whose zero result is added to the values it counts. The compiler
keeps or removes the callback exactly as it keeps or removes those values, so it runs where
the values are used and nowhere else. A callback with an effect (``jax.debug.callback``,
``io_callback``) would stay in the program where the values are dead, and would count work the
program does not do. Under ``jax.vmap`` one call of the callback receives every lane, and it
counts one per lane: a conditional that runs both branches for every lane counts both.

Problems are cached by content, so two problems built alike share one cached view and its
callbacks. Each `Tally` therefore holds a serial number of its own that the problem and the
backend it makes capture, so nothing cached for another tally serves it, and `Tally.take`
refuses a tally whose counting sites no program traced.
"""

from __future__ import annotations

import collections
import dataclasses
import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import diff_soup as ds
from diff_soup.linear import Dense, SparseTopology

_SERIALS = itertools.count()
_COUNTS: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
_TRACED: dict[int, set] = collections.defaultdict(set)


class Tally:
    """Counts by name of the work done by the programs that use this tally's problem and backend."""

    def __init__(self):
        self.serial = next(_SERIALS)

    def count(self, name, values, weight=1.0):
        """``values`` unchanged, counting ``weight`` under ``name`` each time they are computed.

        Axes that ``jax.vmap`` adds are lanes, and so are the leading axes of an explicitly
        batched ``values`` that ``weight`` carries (its shape is then those axes). The count is
        the sum of ``weight`` over the lanes. The callback also reads an entry of ``values``, so
        the compiler can neither hoist it out of a loop nor run it where ``values`` is not
        computed.
        """
        _TRACED[self.serial].add(name)
        serial = self.serial
        weight = jax.lax.stop_gradient(jnp.asarray(weight, jnp.float64))
        probe = jnp.real(values).reshape(weight.shape + (-1,))[..., 0]
        probe = jax.lax.stop_gradient(probe.astype(jnp.float64))

        def tick(weight, probe):
            lanes = np.broadcast_to(weight, np.broadcast_shapes(weight.shape, probe.shape))
            _COUNTS[serial][name] += int(np.sum(lanes))
            return np.zeros(lanes.shape, np.float64)

        zero = jax.pure_callback(
            tick,
            jax.ShapeDtypeStruct(weight.shape, jnp.float64),
            weight,
            probe,
            vmap_method="expand_dims",
        )
        zero = jax.lax.stop_gradient(zero).astype(jnp.real(values).dtype)
        return values + zero.reshape(zero.shape + (1,) * (values.ndim - zero.ndim))

    def take(self) -> dict[str, int]:
        """The counts since the last take, by name, once every call has run.

        Every name a traced program counts is present, at zero when its site never ran.

        Raises:
            AssertionError: If no program traced this tally's counting sites.
        """
        jax.effects_barrier()
        if not _TRACED[self.serial]:
            raise AssertionError(f"no program traced the counting sites of tally {self.serial}")
        counts = _COUNTS.pop(self.serial, collections.Counter())
        return {name: counts[name] for name in sorted(_TRACED[self.serial])}


class CountedDense(Dense):
    """The dense backend, counting per lane the matrices it factors (``"factorizations"``), the
    refactor requests that ask for a factorization (``"refactors_asked"``), and the matrices it
    factors with an exact zero on the diagonal (``"zero_diagonals"``), which a factorization
    without pivoting, as a batched one on a card, cannot pass."""

    tally: Tally = eqx.field(static=True)

    def factor_fun(self, values, token, context_id, **keywords):
        """Factor as the dense backend does and count."""
        lu, piv, status, order = Dense.factor_fun(self, values, token, context_id, **keywords)
        topology, lanes = keywords["analysis"].topology, lu.shape[:-2]
        on = np.asarray(topology.rows) == np.asarray(topology.cols)
        diagonal = jnp.zeros(lanes + (topology.n_dofs,), values.dtype)
        diagonal = diagonal.at[..., np.asarray(topology.rows)[on]].add(values[..., on])
        lu = self.tally.count("factorizations", lu, jnp.ones(lanes))
        lu = self.tally.count("zero_diagonals", lu, jnp.any(diagonal == 0, axis=-1))
        return lu, piv, status, order

    def refactor_fun(self, values, held_values, predicate, *handle, **keywords):
        """Refactor as the dense backend does and count the lanes that ask."""
        kept, lu, piv, status, order = Dense.refactor_fun(
            self, values, held_values, predicate, *handle, **keywords
        )
        lu = self.tally.count("refactors_asked", lu, jnp.asarray(predicate, jnp.float64))
        return kept, lu, piv, status, order


def bordered_chain(tally: Tally, n: int = 4, precision=None):
    """``SparseChainDAE``'s equations as an implicit residual with declared Jacobian values.

    ``u_i' = -k u_i``; ``0 = u_i^2 - v_i + a (v_{i-1} + v_{i+1}) + b lam``; ``0 = mean(v) - 1/4``:
    ``lam`` is a global unknown bordering the matrix, closed by a row with a zero diagonal, as
    cell models with a terminal current are. The state Jacobian's values count under
    ``"state_jacobian"`` (the corrector's matrix is assembled from them) and the whole iteration
    matrix's under ``"iteration_matrix"`` (the matrix a step's derivative rule assembles at the
    root). Returns the problem and its start, exact ``u`` and zero ``v`` and ``lam``.
    """
    a, b, size = 0.25, 0.05, 2 * n + 1
    i = np.arange(n)
    rows = [i, n + i, n + i[1:], n + i[:-1], n + i, n + i, np.full(n, 2 * n)]
    cols = [i, n + i, n + i[1:] - 1, n + i[:-1] + 1, i, np.full(n, 2 * n), n + i]
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    order = np.lexsort((cols, rows))  # row-major, the order of the union support
    dy = SparseTopology(rows=rows[order], cols=cols[order], n_dofs=size)
    dydot = SparseTopology(rows=i, cols=i, n_dofs=size)
    union = dy  # dydot's entries are among dy's

    def residual(t, y, ydot, theta, control):
        u, v, lam = y[:n], y[n : 2 * n], y[2 * n]
        near = jnp.zeros_like(v).at[1:].add(v[:-1]).at[:-1].add(v[1:])
        closing = (jnp.mean(v) - 0.25)[None]
        rhs = jnp.concatenate([-theta * u, u * u - v + a * near + b * lam, closing])
        return jnp.concatenate([ydot[:n], jnp.zeros((n + 1,), ydot.dtype)]) - rhs

    def matrix(t, y, ydot, theta, control, cj):
        dense = jax.jacfwd(lambda z: residual(t, z, ydot + cj * (z - y), theta, control))(y)
        return dense[union.rows, union.cols]

    def dy_values(t, y, ydot, theta, control):
        values = matrix(t, y, ydot, theta, control, 0.0)
        return tally.count("state_jacobian", values)

    def combined_values(t, y, ydot, theta, control, cj):
        values = matrix(t, y, ydot, theta, control, cj)
        return tally.count("iteration_matrix", values)

    problem = ds.ImplicitProblem(
        residual=residual,
        structure=ds.DAEStructure(
            differential_vars=np.arange(size) < n,
            partitions=(("state", 0, 2 * n), ("global", 2 * n, size)),
        ),
        linearization=ds.ResidualLinearization(
            sparsity=ds.ResidualSparsity(dy=dy, dydot=dydot),
            dy_values=dy_values,
            combined_values=combined_values,
        ),
        precision=precision,
    )
    start = jnp.concatenate([jnp.linspace(0.5, 1.0, n), jnp.zeros((n + 1,))])
    return problem, start


def fresh_matrix_jida(linear, **tolerances):
    """``JIDA`` under its stock step control with a matrix assembled and factored every step."""
    stock = ds.JIDA.stock(linear="dense", **tolerances)
    profile = dataclasses.replace(stock.profile, jacobian_policy="fresh_each_step")
    return ds.JIDA(linear=linear, profile=profile, **tolerances)


def _inner(eqn):
    """The jaxprs nested in ``eqn``'s parameters, by parameter name."""
    found = []
    for key, param in eqn.params.items():
        for item in param if isinstance(param, (tuple, list)) else (param,):
            inner = getattr(item, "jaxpr", item)
            if hasattr(inner, "eqns"):
                found.append((key, inner))
    return found


def _size(jaxpr):
    """Equations in ``jaxpr`` and every jaxpr nested in it."""
    return sum(1 + sum(_size(inner) for _, inner in _inner(e)) for e in jaxpr.eqns)


def _reads(jaxpr, platform):
    """``(conditionals, loops)`` that one run through ``jaxpr`` passes.

    A conditional counts one and its costliest branch, a loop of known length its body once per
    iteration, a loop of unknown length one check and its body once, and a choice between
    platforms (made when the program is lowered) only the branch for ``platform``.
    """
    conditionals = loops = 0
    for eqn in jaxpr.eqns:
        name, inner = eqn.primitive.name, _inner(eqn)
        if name == "cond" and eqn.params.get("branches_platforms") is not None:
            groups = eqn.params["branches_platforms"]
            named = [k for k, group in enumerate(groups) if group and platform in group]
            pick = named[0] if named else groups.index(None)
            found = _reads(eqn.params["branches"][pick].jaxpr, platform)
        elif name in ("cond", "diffsoup_lane_cond"):
            branch = max((_reads(branch, platform) for _, branch in inner), key=sum)
            found = (branch[0] + 1, branch[1])
        elif name == "while":
            parts = [_reads(part, platform) for _, part in inner]
            found = (sum(p[0] for p in parts), sum(p[1] for p in parts) + 1)
        elif name == "scan":
            body = _reads(eqn.params["jaxpr"].jaxpr, platform)
            found = (eqn.params["length"] * body[0], eqn.params["length"] * body[1])
        else:
            parts = [_reads(part, platform) for _, part in inner]
            found = (sum(p[0] for p in parts), sum(p[1] for p in parts))
        conditionals, loops = conditionals + found[0], loops + found[1]
    return conditionals, loops


def _loops(jaxpr):
    """Every ``while`` equation in ``jaxpr`` and the jaxprs nested in it."""
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "while":
            yield eqn
        for _, inner in _inner(eqn):
            yield from _loops(inner)


def _factors(jaxpr):
    """Whether ``jaxpr`` or a jaxpr nested in it factors or refactors a matrix."""
    return any(
        eqn.primitive.name in ("phased_factor", "phased_refactor")
        or any(_factors(inner) for _, inner in _inner(eqn))
        for eqn in jaxpr.eqns
    )


def step_reads(closed_jaxpr, platform="cuda"):
    """``(conditionals, loops)`` in one attempt of the step loop of a solve's ``closed_jaxpr``.

    On a card the host reads each conditional's predicate and each loop's check, and waits for
    the card to reach it. The step loop is the largest loop that factors a matrix. One attempt
    is its check and one run through its body (see `_reads`); this counts the program's sites,
    not how often a solve passes them.
    """
    steps = [eqn for eqn in _loops(closed_jaxpr.jaxpr) if _factors(eqn.params["body_jaxpr"].jaxpr)]
    step = max(steps, key=lambda eqn: _size(eqn.params["body_jaxpr"].jaxpr))
    parts = [_reads(part, platform) for _, part in _inner(step)]
    return sum(p[0] for p in parts), sum(p[1] for p in parts) + 1

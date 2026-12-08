"""The entries of a saved state an observation reads, and the observation on those entries alone.

A lane saves its state at every sample time and its observations read those
samples. A voltage or a current reads a handful of the state's entries, so a
lane that saves the whole state at every sample time, and under ``blocks`` its
derivative in every narrow coordinate, holds (samples) x (unknowns) x (narrow
width + 1) numbers where a few columns would do.

[state_reads][diff_soup.optimization.inference.engine._reads.state_reads]
traces an observation once and follows its samples through every operation
that only moves entries (slices, gathers, reshapes, transposes, broadcasts,
concatenations, copies, conversions to the same dtype): each entry is tagged with its flat position,
the tags are moved by the same operation, and any other operation that takes
a tagged value reads every entry that value carries. Calls (``jit``,
``custom_jvp`` and the like) are entered. Operands of a moving operation that
are not tagged must be constants of the trace, or the operation counts as
reading everything it takes. The result is exact for the operations it
follows and conservative for every other: an entry it leaves out is not read.

[on_reads][diff_soup.optimization.inference.engine._reads.on_reads] evaluates
the same trace on the saved entries alone. Each tagged value is formed, where
an operation that is not followed takes it, by one gather from the saved
entries at its tags; the operations followed act on tags only. The value of
the observation is therefore the value it has on the full samples, operation
for operation, and so is its derivative.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core as jcore

__all__ = ["state_reads", "on_reads"]

#: Operations that only move entries: their output entries are input entries.
_MOVING = frozenset(
    {
        "slice",
        "gather",
        "dynamic_slice",
        "squeeze",
        "expand_dims",
        "broadcast_in_dim",
        "reshape",
        "transpose",
        "concatenate",
        "rev",
    }
)
#: Operations that keep every entry in place and its value: copies, and a conversion to the
#: dtype it already has (a change of weak type only). A conversion to another dtype, or a
#: rounding (``reduce_precision``), changes values: it reads its operand like any other.
_IN_PLACE = frozenset({"convert_element_type", "copy", "copy_p"})
#: Calls entered: their bodies run as written. A call with a rule of its own (``custom_jvp``,
#: ``custom_vjp``) is not entered, so its rule still gives its derivative.
_CALLS = frozenset({"pjit", "jit", "closed_call", "core_call"})


def _body(eqn: Any) -> Optional[tuple]:
    """``(jaxpr, consts)`` of a plain call's body whose inputs are the call's, or ``None``."""
    if eqn.primitive.name not in _CALLS:
        return None
    for key in ("jaxpr", "call_jaxpr"):
        body = eqn.params.get(key)
        if body is None:
            continue
        jaxpr = getattr(body, "jaxpr", body)
        if not hasattr(jaxpr, "eqns") or len(jaxpr.invars) != len(eqn.invars):
            return None
        return jaxpr, tuple(getattr(body, "consts", ()))
    return None


class _Walk:
    """One pass over a trace: tags through the moving operations, values elsewhere.

    ``materialize(tags)`` gives the value of a tagged operand an operation
    that is not followed takes; ``None`` collects the tags read and computes
    no values at all. Both passes make every choice on the same facts (which
    values are tagged, which are constants of the trace), so the entries the
    second pass reads are the entries the first one collected.
    """

    def __init__(self, materialize: Optional[Callable]):
        self.materialize = materialize
        self.read: list = []
        self.whole = False

    def _use(self, tags: Any) -> Any:
        tags = np.asarray(tags)
        if np.any(tags < 0):
            # A tag of an entry that is no entry: an out-of-bounds gather filled it.
            self.whole = True
        self.read.append(np.unique(tags))
        return None if self.materialize is None else self.materialize(tags)

    def run(self, jaxpr: Any, consts: tuple, tags: dict, values: dict, constant: set) -> list:
        """Walk ``jaxpr``; per output ``(tags, value, constant)``.

        ``constant`` holds the variables whose values are constants of the
        trace (they depend on no input); only those may be folded, or index
        a moving operation.
        """
        tags, values, constant = dict(tags), dict(values), set(constant)
        for var, const in zip(jaxpr.constvars, consts):
            values[var] = const
            if not isinstance(const, jax.core.Tracer):
                constant.add(var)

        def tag(v):
            return None if isinstance(v, jcore.Literal) else tags.get(v)

        def value(v):
            return v.val if isinstance(v, jcore.Literal) else values.get(v)

        def fixed(v):
            return isinstance(v, jcore.Literal) or v in constant

        for eqn in jaxpr.eqns:
            tagged = [tag(v) is not None for v in eqn.invars]
            if any(tagged):
                body = _body(eqn)
                if body is not None:
                    inner, inner_consts = body
                    pairs = list(zip(inner.invars, eqn.invars))
                    outs = self.run(
                        inner,
                        inner_consts,
                        {iv: tag(v) for iv, v in pairs if tag(v) is not None},
                        {iv: value(v) for iv, v in pairs if tag(v) is None},
                        {iv for iv, v in pairs if tag(v) is None and fixed(v)},
                    )
                    for var, (out_tags, out_value, out_fixed) in zip(eqn.outvars, outs):
                        if out_tags is not None:
                            tags[var] = out_tags
                        else:
                            values[var] = out_value
                            if out_fixed:
                                constant.add(var)
                    continue
                if (
                    eqn.primitive.name in _IN_PLACE
                    and len(eqn.invars) == 1
                    and eqn.invars[0].aval.dtype == eqn.outvars[0].aval.dtype
                ):
                    tags[eqn.outvars[0]] = tag(eqn.invars[0])
                    continue
                if eqn.primitive.name in _MOVING and tagged[0]:
                    rest = eqn.invars[1:]
                    movable = (
                        all(tagged) if eqn.primitive.name == "concatenate" else
                        not any(tagged[1:]) and all(fixed(v) for v in rest)
                    )
                    if movable:
                        moved = self._move(eqn, [tag(v) if t else value(v) for v, t in zip(eqn.invars, tagged)])
                        if moved is not None:
                            tags[eqn.outvars[0]] = moved
                            continue
                operands = [self._use(tag(v)) if t else value(v) for v, t in zip(eqn.invars, tagged)]
                folded = False
            else:
                operands = [value(v) for v in eqn.invars]
                folded = all(fixed(v) for v in eqn.invars)
                if self.materialize is None and not folded:
                    # Nothing tagged and nothing to fold: collecting needs no value here.
                    continue
            if self.materialize is None and not folded:
                continue
            # As jax.core.eval_jaxpr binds.
            params = eqn.primitive.get_bind_params(eqn.params)
            if folded:
                with jax.ensure_compile_time_eval():
                    out = eqn.primitive.bind(*operands, **params)
            else:
                out = eqn.primitive.bind(*operands, **params)
            outs = list(out) if eqn.primitive.multiple_results else [out]
            for var, out in zip(eqn.outvars, outs):
                values[var] = out
                if folded:
                    constant.add(var)
        return [(tag(v), None if tag(v) is not None else value(v), fixed(v)) for v in jaxpr.outvars]

    @staticmethod
    def _move(eqn: Any, operands: list) -> Optional[Any]:
        """The tags of a moving operation's output, or ``None`` if it cannot be replayed."""
        params = dict(eqn.params)
        if eqn.primitive.name == "gather":
            # An index out of bounds reads no entry; its tag says so.
            params["fill_value"] = -1
        try:
            with jax.ensure_compile_time_eval():
                out = eqn.primitive.bind(*[jnp.asarray(o) for o in operands], **params)
        except Exception:  # noqa: BLE001 - a replay that fails reads everything instead
            return None
        return np.asarray(out)


def _trace(observe: Callable, like: Any, *args: Any) -> tuple:
    """The closed trace of ``observe(like, *args)`` and the structure of what it returns."""
    return jax.make_jaxpr(lambda states, *rest: observe(states, *rest), return_shape=True)(
        like, *args
    )


def state_reads(observe: Callable, like: Any, *args: Any) -> Optional[np.ndarray]:
    """The entries of the last axis of ``like`` that ``observe(like, *args)`` may read.

    Args:
        observe: The observation, a function of a state array first.
        like: An array, or a shape and dtype, of the states ``observe`` takes,
            the entries of a state along its last axis.
        *args: The other arguments of ``observe``; their values are not read.

    Returns:
        The sorted entries read, or ``None`` when the observation may read
        every entry, or when the walk over its trace fails.
    """
    closed, _ = _trace(observe, like, *args)
    jaxpr = closed.jaxpr
    shape = tuple(int(d) for d in np.shape(like))
    n = shape[-1] if shape else 1
    walk = _Walk(None)
    flat = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
    try:
        outs = walk.run(jaxpr, tuple(closed.consts), {jaxpr.invars[0]: flat}, {}, set())
    except Exception:  # noqa: BLE001 - a trace the walk cannot follow reads every entry
        return None
    for out_tags, _value, _fixed in outs:
        if out_tags is not None:
            walk._use(out_tags)
    if walk.whole:
        return None
    read = np.unique(np.concatenate(walk.read) % n) if walk.read else np.zeros((0,), np.int64)
    return None if read.size == n else read


def on_reads(observe: Callable, saved: Any, reads: np.ndarray, n: int, *args: Any) -> Any:
    """``observe(states, *args)`` from the entries ``reads`` of every state alone.

    Args:
        observe: The observation, as for
            [state_reads][diff_soup.optimization.inference.engine._reads.state_reads].
        saved: The entries ``reads`` of the states, shape ``(*frames, len(reads))``.
        reads: The sorted entries saved, a superset of what ``observe`` reads.
        n: The number of entries of a full state.
        *args: The other arguments of ``observe``.

    Returns:
        What ``observe`` returns on the full states.
    """
    reads = np.asarray(reads, dtype=np.int64)
    frames = tuple(int(d) for d in np.shape(saved)[:-1])
    k = int(reads.size)
    shape = frames + (int(n),)
    position = np.full((int(n),), -1, np.int64)
    position[reads] = np.arange(k)
    flat_saved = jnp.reshape(saved, (-1,))
    like = jax.ShapeDtypeStruct(shape, saved.dtype)
    closed, returned = _trace(observe, like, *args)
    jaxpr = closed.jaxpr

    def materialize(tags: np.ndarray) -> Any:
        frame, entry = np.divmod(tags, int(n))
        where = position[entry]
        if np.any(where < 0):
            raise ValueError(
                "an observation read a state entry that was not saved; the saved entries "
                "must cover every entry state_reads finds."
            )
        return flat_saved[frame * k + where]

    walk = _Walk(materialize)
    flat = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
    inputs = dict(zip(jaxpr.invars[1:], jax.tree_util.tree_leaves(args)))
    outs = walk.run(jaxpr, tuple(closed.consts), {jaxpr.invars[0]: flat}, inputs, set())
    leaves = [materialize(t) if t is not None else v for t, v, _fixed in outs]
    return jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(returned), leaves)

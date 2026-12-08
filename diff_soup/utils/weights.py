"""The error-weight law and the weighted-RMS norm.

Every engine and the Euler-Newton consistent initialization weight errors
with the tolerance-ratio law ``ewt = 1/(rtol*|y| + atol)`` and compare
normalized error norms to 1; the engines refresh the weights on accepted steps. ``wrms_norm`` consumes the weight
vector; an optional differential/algebraic mask suppresses algebraic rows in
error norms (never in Newton norms).
"""

from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jnp

from diff_soup.utils._safe_math import safe_sqrt


def error_weight(y: jax.Array, rtol, atol) -> jax.Array:
    """Tolerance-ratio error-weight vector ``1/(rtol*|y| + atol)`` (JBDF / JIDA).

    The weights are error-control data (they feed norms whose accept/step
    decisions are gradient-dead), so the state they are built from is cut out
    of differentiation here at the source: at tight tolerances the weight's
    state-Jacobian scales like ``rtol * ewt**2`` (enormous), and any cotangent
    reaching it through a norm would be amplified past overflow.
    """
    y = jax.lax.stop_gradient(y)
    tiny = jnp.finfo(y.dtype).tiny
    denom = jnp.maximum(
        jnp.asarray(rtol, dtype=y.dtype) * jnp.abs(y) + jnp.asarray(atol, dtype=y.dtype),
        tiny,
    )
    return 1.0 / denom


def wrms_norm(x: jax.Array, w: jax.Array, mask: Optional[jax.Array] = None) -> jax.Array:
    """Weighted RMS norm ``sqrt(mean((x*w)^2))``.

    ``w`` is a weight vector produced by
    [error_weight][diff_soup.utils.weights.error_weight]. ``mask`` (the id vector: 1 differential, 0 algebraic)
    removes masked rows from the sum while the divisor stays the full vector
    length -- the standard masked weighted-RMS convention -- so algebraic rows can be
    suppressed from error norms. The root uses ``safe_sqrt`` so the gradient at
    an exact-zero input is finite.
    """
    prod = x * w
    sq = prod * prod
    if mask is None:
        return safe_sqrt(jnp.mean(sq))
    m = mask.astype(prod.dtype)
    # Masked-norm convention: masked rows leave the sum but the
    # divisor stays the FULL vector length.
    return safe_sqrt(jnp.sum(sq * m) / x.shape[0])


def wrms_norm_with_tangents(
    x: jax.Array, w: jax.Array, mask: Optional[jax.Array] = None
) -> jax.Array:
    """Weighted RMS norm of ``x``, raised to the largest norm of its forward tangents.

    Outside differentiation it is [wrms_norm][diff_soup.utils.weights.wrms_norm]. Under
    `jax.jvp` the value becomes ``max(wrms_norm(x), wrms_norm(dx))`` with the same
    weights and mask, and under `jax.jacfwd` (a `jax.vmap` of `jax.jvp`) the maximum
    runs over every column, so all columns share one value. A `jax.vmap` that also
    batches ``x`` or ``w`` (several solves side by side) keeps one value per solve.
    The value is step-control data: its tangent is zero. Reverse mode is not supported.

    The tangents are weighted like ``x``, so they should be scaled like the state,
    for example as derivatives per unit of relative parameter change.
    """
    if mask is None:
        return _norm_with_tangents(x, w)
    return _masked_norm_with_tangents(x, w, mask)


def _tangent_norm_rule(norm):
    """A `custom_vmap` norm of tangents: the largest over a batch of columns."""

    @jax.custom_batching.custom_vmap
    def tangent_norm(x, dx, *rest):
        del x
        return norm(dx, *rest)

    @tangent_norm.def_vmap
    def _batched(axis_size, in_batched, x, dx, *rest):
        x_batched, dx_batched, *rest_batched = in_batched
        if not dx_batched:
            return tangent_norm(x, dx, *rest), False
        if x_batched or any(rest_batched):
            # Solves side by side: one norm per solve.
            lanes = [
                a if b else jnp.broadcast_to(a, (axis_size,) + a.shape)
                for a, b in zip((x, dx, *rest), in_batched)
            ]
            return jax.lax.map(lambda ops: tangent_norm(*ops), tuple(lanes)), True
        # Columns of one solve: one norm for all of them.
        return jnp.max(jax.vmap(lambda d: norm(d, *rest))(dx)), False

    return tangent_norm


_tangent_norm = _tangent_norm_rule(lambda dx, w: wrms_norm(dx, w))
_masked_tangent_norm = _tangent_norm_rule(lambda dx, w, mask: wrms_norm(dx, w, mask=mask))


@jax.custom_jvp
def _norm_with_tangents(x, w):
    return wrms_norm(x, w)


@_norm_with_tangents.defjvp
def _norm_with_tangents_jvp(primals, tangents):
    x, w = primals
    value = wrms_norm(x, w)
    value = jnp.maximum(value, _tangent_norm(x, tangents[0], w))
    return value, jnp.zeros_like(value)


@jax.custom_jvp
def _masked_norm_with_tangents(x, w, mask):
    return wrms_norm(x, w, mask=mask)


@_masked_norm_with_tangents.defjvp
def _masked_norm_with_tangents_jvp(primals, tangents):
    x, w, mask = primals
    value = wrms_norm(x, w, mask=mask)
    value = jnp.maximum(value, _masked_tangent_norm(x, tangents[0], w, mask))
    return value, jnp.zeros_like(value)

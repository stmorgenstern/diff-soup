"""A source experiment and the experiments it drives through a link (public imports only).

The source solves ``u' = -a u`` from ``u(0) = 1`` and produces its mean ``y`` at
``LINK_TIMES``. Each driven experiment solves ``z' = -b z + y(t)`` from ``z(0) = 0``,
``y`` the piecewise-linear signal of the source's output. Both recipes declare
``a`` and ``b``; each reads one of them. The study shares ``a`` and gives every
member of the level ``cell`` its own ``b``; the source sits in a cell of its own,
where ``b`` is inert. Without the placeholder the driven recipe does not declare
``a``, and the study reads the handles each model declares (``reads="declared"``).

Below them, linked starts: each history solves ``u' = -a u`` from ``u(0) = c``,
``c`` its fitted start (a computed initial state), and its continuation solves
``u' = -b u`` from the history's state at its end, given by a link into its
initial state. The rates are shared; ``c`` is one value per member of the level
``history``, which holds a history and its continuation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

import diff_soup as ds
from diff_soup.domains import cartesian_grid_1d
from diff_soup.optimization import inference as inf
from diff_soup.optimization.inference.approx import PiecewiseLinear

#: The times of the source's output, the knots of every driven signal.
LINK_TIMES = np.linspace(0.0, 2.0, 21)
#: The measurement times of every experiment.
TIMES = np.linspace(0.25, 2.0, 8)
#: The true rates: ``a`` of the source, ``b`` of each driven cell.
TRUE = {"a": 0.8, "c1": 1.3, "c2": 0.9}
#: The cells of the driven experiments.
CELLS = ("c1", "c2")


@dataclass(frozen=True)
class Linked:
    """The two built recipes and the handles ``a`` and ``b`` (the source's)."""

    source_spec: Any
    source: Any
    driven_spec: Any
    driven: Any
    a: Any
    b: Any


def _recipe(name: str, driven: bool, values: Any = None, placeholder: bool = True) -> tuple:
    spec = ds.problem(name)
    spec.domain("line", cartesian_grid_1d(1, 0.0, 1.0, method="fvm"))
    a = spec.param("a", value=0.5, learnable=True, bounds=(0.05, 3.0)) if placeholder else None
    b = spec.param("b", value=0.5, learnable=True, bounds=(0.05, 3.0))
    if driven:
        given = np.zeros(LINK_TIMES.shape) if values is None else values
        signal = PiecewiseLinear(jnp.asarray(LINK_TIMES), jnp.asarray(given))
        spec.function("y", signal, learnable=False)
        spec.field("z", mass="differential", scale=1.0, init=lambda x: jnp.zeros_like(x))

        @spec.equation(writes="z", reads=("z",))
        def relax(q):
            return -q.p.b * q.z + q.fn.y(q.t)

    else:
        spec.field("u", mass="differential", scale=1.0, init=lambda x: jnp.ones_like(x))

        @spec.equation(writes="u", reads=("u",))
        def decay(q):
            return -q.p.a * q.u

    return spec, spec.build(), a, b


def linked_recipes(name: str = "linked", *, placeholder: bool = True) -> Linked:
    """The source and driven recipes, built; without ``placeholder`` the driven one lacks ``a``."""
    source_spec, source, a, b = _recipe(f"{name}_source", False)
    driven_spec, driven, _, _ = _recipe(f"{name}_driven", True, placeholder=placeholder)
    return Linked(source_spec, source, driven_spec, driven, a, b)


def driven_alone(recipes: Linked, values: Any, name: str = "linked_alone") -> Any:
    """The driven recipe built with the signal's values given, without a link."""
    return _recipe(name, True, values)[1]


def source_mean(a: float, times: Any = TIMES) -> np.ndarray:
    """The source's exact mean ``exp(-a t)``."""
    return np.exp(-a * np.asarray(times, dtype=np.float64))


def driven_mean(a: float, b: float, times: Any = TIMES) -> np.ndarray:
    """The driven experiment's exact mean on the piecewise-linear signal of ``exp(-a t)``.

    On each piece the signal is ``alpha + beta s`` and ``z(s) = c0 + c1 s + (z0 - c0) e^{-b s}``
    with ``c1 = beta / b`` and ``c0 = (alpha - c1) / b``.
    """
    knots = LINK_TIMES
    values = source_mean(a, knots)
    out = []
    for t in np.asarray(times, dtype=np.float64):
        z = 0.0
        for left, right, start, end in zip(knots[:-1], knots[1:], values[:-1], values[1:]):
            if left >= t:
                break
            beta = (end - start) / (right - left)
            span = min(right, t) - left
            c1 = beta / b
            c0 = (start - c1) / b
            z = c0 + c1 * span + (z - c0) * np.exp(-b * span)
        out.append(z)
    return np.asarray(out)


def solver(rtol: float = 1e-10, atol: float = 1e-12) -> Any:
    """The tight JNDF solver every experiment of the linked study uses."""
    return ds.JNDF.stock(linear="dense", rtol=rtol, atol=atol)


def _measured(name: str, values: Any, times: Any = TIMES) -> tuple:
    return (
        inf.Measurement(
            name,
            times=jnp.asarray(times),
            values=jnp.asarray(values),
            observe=lambda state: jnp.mean(state),
            likelihood=inf.Gaussian(sigma=0.01),
        ),
    )


def source_experiment(recipes: Linked, *, observe: Any = None, **experiment: Any) -> Any:
    """The source experiment, its output ``y`` its mean (or ``observe``) at ``LINK_TIMES``."""
    output = inf.Output(
        "y",
        times=LINK_TIMES,
        observe=(lambda state: jnp.mean(state)) if observe is None else observe,
    )
    experiment.setdefault("outputs", (output,))
    experiment.setdefault("parameters", {"cell": "source"})
    return inf.Experiment(
        model=recipes.source,
        solver=solver(),
        t_span=(0.0, 2.0),
        initial_state=recipes.source_spec.assemble_state({}),
        measurements=_measured("x", source_mean(TRUE["a"])),
        id="source",
        **experiment,
    )


def driven_experiment(recipes: Linked, cell: str, *, model: Any = None, **experiment: Any) -> Any:
    """The driven experiment of ``cell``, linked to the source's output unless told otherwise."""
    experiment.setdefault("links", (inf.Link(source="source", output="y", into="y"),))
    experiment.setdefault("parameters", {"cell": cell})
    return inf.Experiment(
        model=recipes.driven if model is None else model,
        solver=solver(),
        t_span=(0.0, 2.0),
        initial_state=recipes.driven_spec.assemble_state({}),
        measurements=_measured("z", driven_mean(TRUE["a"], TRUE[cell])),
        id=cell,
        **experiment,
    )


def linked_study(recipes: Linked, reads: str = "all", **source: Any) -> Any:
    """The source and the two driven cells, ``a`` shared and ``b`` one per cell."""
    hierarchy = inf.Hierarchy(levels=("cell",), shared=(recipes.a,), per={"cell": (recipes.b,)})
    experiments = (source_experiment(recipes, **source),) + tuple(
        driven_experiment(recipes, cell) for cell in CELLS
    )
    return inf.Study(experiments, parameters=hierarchy, reads=reads)


#: The true point in the study's columns: ``a``, the source cell's inert ``b``, then each cell's.
TRUE_POINT = np.asarray([TRUE["a"], 0.5, TRUE["c1"], TRUE["c2"]])
#: A wrong start for the fits.
START = np.asarray([0.4, 0.5, 0.6, 0.6])


#: The measurement times of every history and continuation, each over ``(0, 1)``.
START_TIMES = np.linspace(0.125, 1.0, 8)
#: The true numbers of the linked starts: the two rates and the start of each history.
STARTS = {"a": 0.8, "b": 1.4, "h1": 1.5, "h2": 0.7}
#: The histories of the linked starts.
HISTORIES = ("h1", "h2")
#: The true point of the linked starts in the study's columns: ``a``, ``b``, then each start.
STARTS_POINT = np.asarray([STARTS["a"], STARTS["b"], STARTS["h1"], STARTS["h2"]])


@dataclass(frozen=True)
class Starts:
    """The history and continuation models, their handles (the history's) and their start."""

    history: Any
    continuation: Any
    a: Any
    b: Any
    c: Any
    state: Any
    start: Any


def _decay_recipe(name: str, rate: str) -> tuple:
    spec = ds.problem(name)
    spec.domain("line", cartesian_grid_1d(1, 0.0, 1.0, method="fvm"))
    a = spec.param("a", value=0.5, learnable=True, bounds=(0.05, 3.0))
    b = spec.param("b", value=0.5, learnable=True, bounds=(0.05, 3.0))
    c = spec.param("c", value=1.0, learnable=True, bounds=(0.1, 5.0))
    spec.field("u", mass="differential", scale=1.0, init=lambda x: jnp.ones_like(x))

    @spec.equation(writes="u", reads=("u",))
    def decay(q):
        return -getattr(q.p, rate) * q.u

    return spec, spec.build(), a, b, c


def linked_starts(name: str = "starts") -> Starts:
    """The history model (rate ``a``) and the continuation model (rate ``b``), built."""
    spec, history, a, b, c = _decay_recipe(f"{name}_history", "a")
    _, continuation, _, _, _ = _decay_recipe(f"{name}_continuation", "b")
    return Starts(
        history=history,
        continuation=continuation,
        a=a,
        b=b,
        c=c,
        state=spec.assemble_state({}),
        start=lambda theta, y0: jnp.full_like(y0, theta[c]),
    )


def history_experiment(starts: Starts, label: str, **experiment: Any) -> Any:
    """The history ``label``: from its start ``c``, its output ``end`` the state at its end."""
    values = STARTS[label] * np.exp(-STARTS["a"] * START_TIMES)
    experiment.setdefault("outputs", (inf.Output("end", times=np.asarray([1.0])),))
    experiment.setdefault("parameters", {"history": label})
    return inf.Experiment(
        model=starts.history,
        solver=solver(),
        t_span=(0.0, 1.0),
        initial_state=inf.ComputedInitialState(starts.state, initial=starts.start),
        measurements=_measured("u", values, START_TIMES),
        id=label,
        **experiment,
    )


def continuation_experiment(starts: Starts, label: str, **experiment: Any) -> Any:
    """The continuation of history ``label``, started from its state unless told otherwise."""
    end = STARTS[label] * np.exp(-STARTS["a"])
    values = end * np.exp(-STARTS["b"] * START_TIMES)
    experiment.setdefault("links", (inf.Link(source=label, output="end", into="initial_state"),))
    experiment.setdefault("parameters", {"history": label})
    experiment.setdefault("initial_state", starts.state)
    experiment.setdefault("model", starts.continuation)
    return inf.Experiment(
        solver=solver(),
        t_span=(0.0, 1.0),
        measurements=_measured("u", values, START_TIMES),
        id=f"{label} continued",
        **experiment,
    )


def starts_study(starts: Starts, level: str = "history") -> Any:
    """Every history and its continuation; ``c`` one value per member of ``level``."""
    hierarchy = inf.Hierarchy(
        levels=("history",) if level == "history" else (),
        shared=(starts.a, starts.b),
        per={level: (starts.c,)},
    )
    members = {} if level == "history" else {"parameters": None}
    experiments = []
    for label in HISTORIES:
        experiments += [
            history_experiment(starts, label, **members),
            continuation_experiment(starts, label, **members),
        ]
    return inf.Study(tuple(experiments), parameters=hierarchy)

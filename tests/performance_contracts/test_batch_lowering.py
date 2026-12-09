"""Batch lowering: windows and cohort lanes run as true batches and reuse their programs, in the
process and, through the persistent compilation cache, in the next one."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

import diff_soup as ds
from diff_soup.optimization import inference as inf
from tests.support.inference import (
    CELLS,
    TIMES,
    decay_experiment,
    decay_recipe,
    decay_study,
)
from tests.support.programs import equations


def _loops(closed):
    return [
        (equation.primitive.name, equation.params.get("length"))
        for equation in equations(closed)
        if equation.primitive.name in {"while", "scan", "map"}
    ]


def test_multishoot_windows_lower_to_one_batched_solve_without_a_window_scan():
    """Four Multishoot windows run in one solve loop; no scan steps over the windows."""
    decay = decay_recipe("batch_lowering_windows")
    problem = inf.InferenceProblem(
        decay_experiment(decay),
        parameters=decay.rate,
        trajectory=inf.Multishoot(inf.Windows.at(TIMES)),
    )
    loops = _loops(jax.make_jaxpr(problem.loss_fn)(jnp.asarray(problem.x0)))
    windows = len(TIMES) - 1
    assert [name for name, _ in loops].count("while") == 1
    assert ("scan", windows) not in loops


@pytest.fixture(scope="module")
def cohort():
    """A three-experiment homogeneous cohort lowered onto lanes, with its prepare report."""
    decay = decay_recipe(
        "batch_lowering_cohort",
        source=True,
        rate_prior=inf.NormalPrior(mean=0.5, scale=0.5),
        source_prior=inf.NormalPrior(mean=0.0, scale=0.2),
    )
    study = decay_study(decay)
    lowered = ds.lower(study, objective=inf.MAP())
    return decay, study, lowered, lowered.prepare()


def test_a_homogeneous_cohort_compiles_one_program_per_mode_and_scans_no_lanes(cohort):
    """Three like experiments share one bucket: one value and one blocks program, no lane scan."""
    _, _, lowered, report = cohort
    assert sorted((record.bucket, record.mode) for record in report.records) == [
        (0, "blocks"),
        (0, "value"),
    ]
    loops = _loops(jax.make_jaxpr(lowered.log_likelihood)(jnp.asarray(lowered.x0)))
    assert ("scan", len(CELLS)) not in loops


def test_a_reordered_or_reloaded_cohort_reuses_every_compiled_program(cohort):
    """balance_owners' reordering and new data of the same structure compile nothing new."""
    decay, study, _, _ = cohort
    reordered = ds.lower(inf.balance_owners(study, 2), objective=inf.MAP())
    reloaded = ds.lower(decay_study(decay, noisy=False), objective=inf.MAP())
    for lowered in (reordered, reloaded):
        assert {record.cache for record in lowered.prepare().records} == {"reused"}


def test_the_observe_mode_runs_the_value_program(cohort):
    """Predictions come from the value program: preparing observe compiles nothing new."""
    _, _, lowered, _ = cohort
    assert {record.cache for record in lowered.prepare(modes=("observe",)).records} == {"reused"}


#: One process: lower the decay cohort and prepare the modes named on the command line,
#: then print each program's persistent-cache word.
_PREPARE_WORKER = r"""
import json
import sys

import diff_soup as ds
from tests.support.inference import decay_recipe, decay_study

study = decay_study(decay_recipe("batch_lowering_restart", source=True))
report = ds.lower(study).prepare(modes=tuple(sys.argv[1].split(",")))
print("REPORT " + json.dumps({record.mode: record.cache for record in report.records}))
"""


def _report(worker: str, cache: Path, *args: str) -> dict:
    """Run ``worker`` in a new process on the persistent cache ``cache`` and return its report."""
    env = {key: value for key, value in os.environ.items() if "proxy" not in key.lower()}
    env.update(
        JAX_PLATFORMS="cpu",
        OMP_NUM_THREADS="1",
        JAX_ENABLE_X64="1",
        JAX_COMPILATION_CACHE_DIR=str(cache),
        JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
        JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="-1",
    )
    run = subprocess.run(
        [sys.executable, "-c", worker, *args],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
        timeout=110,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    line = next(item for item in run.stdout.splitlines() if item.startswith("REPORT "))
    return json.loads(line.removeprefix("REPORT "))


@pytest.fixture(scope="module")
def restarts(tmp_path_factory):
    """Three processes on one persistent cache: value first, then value again, then observe."""
    cache = tmp_path_factory.mktemp("jax-cache")
    return [_report(_PREPARE_WORKER, cache, modes) for modes in ("value", "value", "observe")]


def test_a_second_process_loads_the_programs_of_a_study_from_the_persistent_cache(restarts):
    """The same study prepared in a new process finds its program on disk."""
    first, second, _ = restarts
    assert (first, second) == ({"value": "miss"}, {"value": "hit"})


def test_a_new_process_finds_its_observe_program_under_the_value_program(restarts):
    """A process that only predicts loads the program a fit's value mode wrote."""
    assert restarts[2] == {"observe": "hit"}


#: One process: lower a decay study whose observation compiles a small program of its own while
#: it is traced, as a model that computes a constant at trace time does, and print the cache word.
_TRACE_COMPILES_WORKER = r"""
import json

import jax
import jax.numpy as jnp

import diff_soup as ds
from diff_soup.optimization import inference as inf
from tests.support.inference import decay_recipe, decay_values, mean_measurement, solver

def observe(state):
    with jax.ensure_compile_time_eval():
        one = jnp.sum(jnp.cos(jnp.zeros((3,)))) / 3.0
    return one * jnp.mean(state)

decay = decay_recipe("batch_lowering_trace_compiles")
measured = mean_measurement(decay_values(), observe=observe)
experiment = inf.Experiment(model=decay.model, solver=solver(), t_span=(0.0, 1.0),
                            initial_state=decay.initial_state, measurements=(measured,), id="decay")
report = ds.lower(inf.Study([experiment], parameters=ds.ParameterSet(shared=(decay.rate,)))).prepare(
    modes=("value",)
)
print("REPORT " + json.dumps({record.mode: record.cache for record in report.records}))
"""


def test_a_program_compiled_while_its_trace_finds_small_programs_on_disk_is_a_miss(tmp_path):
    """The cache word is the program's own: "miss" when it was compiled, "hit" when it was loaded."""
    words = [_report(_TRACE_COMPILES_WORKER, tmp_path) for _ in range(2)]
    assert words == [{"value": "miss"}, {"value": "hit"}]

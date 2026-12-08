"""Study aggregation and handle-to-optimizer schema compilation."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Hashable, Iterable, Mapping
from types import MappingProxyType
from typing import Any

import jax
import numpy as np

from diff_soup._layout import Layout
from diff_soup.optimization.inference.fitting._joint_structure import (
    _sharding_requested,
    plan_child_data_owners,
)
from diff_soup.optimization.inference.fitting.bounds import Bounds
from diff_soup.optimization.inference.fitting.inference_problem import InferenceProblem
from diff_soup.optimization.inference.fitting.joint import JointInferenceProblem
from diff_soup.optimization.inference.fitting.parameter_groups import ParameterGroups
from diff_soup.optimization.inference.statistics._fingerprint import study_content_fingerprint
from diff_soup.optimization.inference.statistics.hierarchy import EXPERIMENT, Hierarchy, _tree
from diff_soup.optimization.inference.statistics.measurement import Experiment, _check_links
from diff_soup.problem._registry import parameter_handles
from diff_soup.problem.parameters import (
    ParameterEntry,
    ParameterOccurrence,
    ParameterSchema,
    ParameterSet,
    parameter_decoder,
)


def _unique_in_order(values: Iterable[object]) -> tuple:
    """Return unique hashable values without sorting away semantic order."""
    result = []
    for value in values:
        if value not in result:
            result.append(value)
    return tuple(result)


def _is_unique_partition(labels: tuple) -> bool:
    """Whether every experiment has a distinct label in this cluster."""
    return len(_unique_in_order(labels)) == len(labels)


#: The values of ``Study(reads=...)``.
READS = ("all", "declared")


def _model_declarations(model: Any) -> dict:
    """The parameters a model declares, by name."""
    declarations = {
        candidate.name: candidate
        for values in parameter_handles(model).values()
        for candidate in values
    }
    declarations.update(
        {candidate.name: candidate for candidate in getattr(model, "_recipe_declarations", ())}
    )
    return declarations


def _validate_handle_model(handle: Any, model: Any, *, experiment_id: Hashable, declarations=None):
    """Resolve one compatible declared name on the experiment's own model."""
    if declarations is None:
        declarations = _model_declarations(model)
    candidate = declarations.get(handle.name)
    if candidate is None:
        raise ValueError(
            f"parameter handle {handle.name!r} is absent from experiment {experiment_id!r}; declared names: {sorted(declarations)}"
        )
    size, _ = parameter_decoder(handle)
    own_size, _ = parameter_decoder(candidate)
    if size != own_size or handle.learnable != candidate.learnable:
        raise ValueError(
            f"parameter handle {handle.name!r} has decoded size {size} and learnable={handle.learnable}, but experiment {experiment_id!r} declares size {own_size} and learnable={candidate.learnable}; both must agree"
        )
    return candidate


def _refuse_unread(hierarchy: Hierarchy, tree: Any, experiments: tuple, ids: tuple) -> None:
    """Refuse a placed handle with a block no experiment reads.

    Under ``reads="declared"`` an experiment reads a handle only if its model
    declares it. A shared handle needs one such experiment; a handle of a
    level needs one below every member of that level.

    Raises:
        ValueError: If no experiment declares a shared handle, or no experiment
            below a member declares a handle of the member's level.
    """
    declared = [set(experiment._declarations) for experiment in experiments]
    for handle in hierarchy.shared:
        if not any(handle.name in names for names in declared):
            raise ValueError(
                f"parameter handle {handle.name!r} is placed in shared= and no experiment "
                "declares it; declare it in an experiment's model or leave it out of the "
                "hierarchy."
            )
    for position, level in enumerate(tree.names):
        column = tree.nodes[:, position]
        for handle in hierarchy.per.get(level, ()):
            for node, member in enumerate(tree.members[position]):
                below = np.flatnonzero(column == node)
                if any(handle.name in declared[int(index)] for index in below):
                    continue
                where = (
                    f"experiment {ids[int(below[0])]!r} does not declare it"
                    if level == EXPERIMENT
                    else f"no experiment of its member {member!r} declares it"
                )
                raise ValueError(
                    f"parameter handle {handle.name!r} sits at the level {level!r}, and {where}; "
                    "every member of a level holds its own value of the handle, which some "
                    "experiment below it must read. Declare it in that model, or place it in "
                    "shared= or at a level above."
                )


#: The member key of a box that ``Study(bounds=...)`` gives every member of a handle's level.
_EVERY = object()


def _box(value: Any, *, where: str) -> tuple:
    """``value`` as a ``(lower, upper)`` box of floats, ``None`` on an open side.

    Raises:
        TypeError: If ``value`` is not a pair of numbers or ``None``.
        ValueError: If a side is not finite, or the lower side is not below the upper.
    """
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise TypeError(
            f"Study bounds= gives {where} {value!r}; a box is a (lower, upper) pair of numbers, "
            "with None for an open side."
        )
    sides = []
    for side in value:
        if side is None:
            sides.append(None)
            continue
        try:
            if isinstance(side, (bool, str)) or np.ndim(side) != 0:
                raise TypeError
            side = float(side)
        except (TypeError, ValueError):
            raise TypeError(
                f"Study bounds= gives {where} {value!r}; a box is a (lower, upper) pair of "
                "numbers, with None for an open side."
            ) from None
        if not np.isfinite(side):
            raise ValueError(
                f"Study bounds= gives {where} {value!r}; a side is a finite number, or None "
                "for an open side."
            )
        sides.append(side)
    lower, upper = sides
    if lower is not None and upper is not None and not lower < upper:
        raise ValueError(
            f"Study bounds= gives {where} the box ({lower}, {upper}), whose lower side is not "
            "below its upper side. To hold a value fixed, fix it in Experiment(inputs=...) or "
            "with the optimizer's fixed_indices=."
        )
    return lower, upper


def _member_boxes(bounds: Any, parameters: Any, clusters: Mapping) -> tuple:
    """The boxes ``Study(bounds=...)`` declares, checked against the study's members.

    Returns ``(declared, boxes)``: ``declared`` the declaration as a read-only
    mapping from handle to its box, or to a read-only mapping from member to
    box; ``boxes`` a mapping from ``(handle name, member)`` to the box, with
    ``_EVERY`` as the member of a box that every member of the level takes.

    Raises:
        TypeError: If ``bounds`` is not a mapping from handles, or a box is not
            a pair of numbers.
        ValueError: If a handle is not placed in ``parameters``, a shared handle
            is given boxes per member, a member is not one of its level's, or a
            box is malformed.
    """
    if bounds is None:
        return MappingProxyType({}), {}
    if not isinstance(bounds, Mapping):
        raise TypeError(
            "Study bounds= maps a fitted handle to its (lower, upper) box, or to a mapping "
            f"from member to box; got {type(bounds).__name__}."
        )
    placed = {handle.identity: handle for handle in parameters.handles}
    declared, boxes = {}, {}
    for handle, value in bounds.items():
        identity = getattr(handle, "identity", None)
        if identity not in placed:
            raise ValueError(
                f"Study bounds= names {getattr(handle, 'name', handle)!r}, which the study's "
                f"{type(parameters).__name__} does not place; its handles are "
                f"{[h.name for h in parameters.handles]}."
            )
        handle = placed[identity]
        name = handle.name
        level = parameters.cluster_for(handle)
        if not isinstance(value, Mapping):
            box = _box(value, where=repr(name))
            declared[handle] = box
            boxes[(name, _EVERY)] = box
            continue
        if level is None:
            raise ValueError(
                f"Study bounds= gives {name!r} a box per member, and {name!r} is shared: it has "
                "one value for the whole study. Give it one (lower, upper) pair."
            )
        members = _unique_in_order(clusters[level])
        own = {}
        for member, item in value.items():
            if member not in members:
                raise ValueError(
                    f"Study bounds= gives {name!r} a box for {member!r}, which is not a member "
                    f"of its level {level!r}; the members are {list(members)}."
                )
            box = _box(item, where=f"{name}@{member}")
            own[member] = box
            boxes[(name, member)] = box
        declared[handle] = MappingProxyType(own)
    return MappingProxyType(declared), boxes


def _box_record(boxes: Mapping) -> list:
    """The boxes of ``Study(bounds=...)`` in a canonical order, for the study's fingerprint."""
    rows = (
        [name, None if member is _EVERY else str(member), lower, upper]
        for (name, member), (lower, upper) in boxes.items()
    )
    return sorted(rows, key=lambda row: (row[0], row[1] is not None, str(row[1])))


def _inside(box: tuple, declared: tuple | None) -> bool:
    """Whether ``box`` lies inside the ``declared`` box (``None`` is unbounded)."""
    lower, upper = box
    outer_lower, outer_upper = declared or (None, None)
    if outer_lower is not None and (lower is None or lower < outer_lower):
        return False
    return not (outer_upper is not None and (upper is None or upper > outer_upper))


def _experiment_rows(experiment: Experiment) -> int:
    """The number of observed values an experiment contributes: its residual rows."""
    return sum(
        int(np.prod(measurement.values_shape(), dtype=np.int64))
        for measurement in experiment.measurements
    )


def balance_owners(
    experiments: Any, lanes: int, *, weight: Callable | None = None
) -> Study | tuple[Experiment, ...]:
    """Reorder a study's experiments so that equal consecutive blocks of owners carry balanced loads.

    The owners are the members of the study's outermost level or cluster, or else the
    experiments themselves. Each owner's experiments stay together, and the owners are assigned
    heaviest first, each to the lightest block with room.

    Args:
        experiments: A [`Study`][diff_soup.optimization.inference.Study] or a sequence of
            [`Experiment`][diff_soup.optimization.inference.Experiment].
        lanes: The number of consecutive blocks, filled in order with `ceil(n_owners / lanes)`
            owners each.
        weight: A function giving the load of one experiment, or `None` to count its measured
            values.

    Returns:
        The reordered study, or a tuple of the reordered experiments.
    """
    lanes = int(lanes)
    if lanes < 1:
        raise ValueError("balance_owners needs at least one lane.")
    weight = _experiment_rows if weight is None else weight
    if isinstance(experiments, Study):
        study = experiments
        items = study.experiments
        tiers = study._tied_clusters()
        labels = tuple(study.clusters[tiers[0]]) if tiers else tuple(range(len(items)))
    else:
        study = None
        items = tuple(experiments)
        if not all(isinstance(item, Experiment) for item in items):
            raise TypeError("balance_owners takes a Study or a sequence of Experiments.")
        labels = tuple(range(len(items)))
    owners = _unique_in_order(labels)
    members = {owner: [i for i, label in enumerate(labels) if label == owner] for owner in owners}
    loads = {owner: float(sum(weight(items[i]) for i in members[owner])) for owner in owners}
    # The placement rule fills the lanes in order with blocks of ``capacity``
    # owners, so lane k holds exactly ``quota[k]`` owners; the choice is which.
    capacity = -(-len(owners) // lanes)
    quota = [min(capacity, max(0, len(owners) - lane * capacity)) for lane in range(lanes)]
    lane_load = [0.0] * lanes
    lane_owners: list[list] = [[] for _ in range(lanes)]
    for owner in sorted(owners, key=lambda owner: (-loads[owner], owners.index(owner))):
        lane = min(
            (lane for lane in range(lanes) if len(lane_owners[lane]) < quota[lane]),
            key=lambda lane: (lane_load[lane], lane),
        )
        lane_owners[lane].append(owner)
        lane_load[lane] += loads[owner]
    order = [index for lane in lane_owners for owner in lane for index in members[owner]]
    reordered = tuple(items[index] for index in order)
    if study is None:
        return reordered
    if isinstance(study.parameters, Hierarchy):
        # The experiments carry their members; the clusters derive from them.
        return Study(
            reordered,
            parameters=study.parameters,
            independent=study.independent,
            reads=study.reads,
            bounds=study.bounds,
        )
    return Study(
        reordered,
        parameters=study.parameters,
        clusters={
            name: tuple(study.clusters[name][index] for index in order) for name in study.clusters
        },
        independent=study.independent,
        bounds=study.bounds,
    )


@dataclasses.dataclass(frozen=True, init=False)
class Study:
    """A group of experiments with the parameters they share or vary, lowered with `ds.lower` for a joint fit.

    With a [Hierarchy][diff_soup.optimization.inference.Hierarchy], each experiment names its members in its own `parameters=`. With a `ds.ParameterSet`, `clusters=` gives the owner of each experiment for each cluster.

    Args:
        experiments: One [Experiment][diff_soup.optimization.inference.Experiment] or a non-empty iterable of them, with distinct ids.
        parameters: A `ds.ParameterSet` or a [Hierarchy][diff_soup.optimization.inference.Hierarchy].
        clusters: A mapping from cluster name to one owner label per experiment, for a `ds.ParameterSet` only.
        independent: Whether the experiments are independent, which must be `True` for several experiments under a `ds.ParameterSet`.
        reads: Which experiments read a placed handle. `"all"`: every experiment, whose model must declare every handle. `"declared"`: the experiments whose model declares the handle's name, with a [Hierarchy][diff_soup.optimization.inference.Hierarchy] only. Each shared handle then needs one such experiment, and each handle of a level one below every member of that level. The bounds and priors of a handle come from those experiments alone, and each experiment's solve is differentiated against the coordinates it reads.
        bounds: Boxes that narrow the declared bounds of fitted handles: a mapping from a handle to one `(lower, upper)` pair, or to a mapping from member to its pair. A member is a label its experiments name in `parameters=`, an experiment id for a handle placed at `"experiment"`, or an owner of `clusters=`. A member that is not named keeps the declared bounds, and every box lies inside them.
    """

    experiments: tuple[Experiment, ...]
    parameters: ParameterSet | Hierarchy
    clusters: Mapping[str, tuple]
    independent: bool
    fingerprint: str
    reads: str
    bounds: Mapping

    def __init__(
        self,
        experiments: Experiment | Any,
        *,
        parameters: ParameterSet | Hierarchy,
        clusters: Mapping[str, Iterable[object]] | None = None,
        independent: bool | None = None,
        reads: str = "all",
        bounds: Mapping | None = None,
    ):
        """Validate statistical independence and cluster alignment once.

        Raises:
            TypeError: If ``parameters`` is neither a ``ParameterSet`` nor a
                ``Hierarchy``, or a declaration has the wrong type.
            ValueError: If the experiments, clusters, and parameters do not
                fit together: with a hierarchy, ``clusters=`` is given, an
                experiment names a level the hierarchy does not have or misses
                one, a member sits under two members of the level above, two
                members of a level print alike, or a learnable parameter is
                placed nowhere; with a ``ParameterSet``, an experiment names
                members in ``parameters=``. Also if ``reads`` is not one of
                ``"all"`` and ``"declared"``; with ``"all"``, if an
                experiment's model lacks a handle; with ``"declared"``, if
                ``parameters`` is a ``ParameterSet``, no experiment declares a
                shared handle, or no experiment below a member declares a
                handle of that member's level. Also if ``bounds`` names a
                handle the study does not place, gives a shared handle a box
                per member, names a member its level does not have, or gives
                a box that is empty or reaches outside the declared bounds.
        """
        if reads not in READS:
            raise ValueError(f"Study reads= is 'all' or 'declared'; got {reads!r}.")
        if reads == "declared" and not isinstance(parameters, Hierarchy):
            raise ValueError(
                "Study reads='declared' places the handles in an inf.Hierarchy, whose levels say "
                "which experiments share each value; declare the study with inf.Hierarchy."
            )
        if isinstance(experiments, Experiment):
            experiments = (experiments,)
        else:
            experiments = tuple(experiments)
        if not experiments or not all(isinstance(item, Experiment) for item in experiments):
            raise TypeError("Study requires one Experiment or a non-empty iterable of them.")
        if not isinstance(parameters, (ParameterSet, Hierarchy)):
            raise TypeError(
                "Study parameters must be a diff_soup.ParameterSet or a "
                f"diff_soup.optimization.inference.Hierarchy; got {type(parameters).__name__}."
            )
        hierarchy = parameters if isinstance(parameters, Hierarchy) else None
        if (
            hierarchy is not None
            and clusters is not None
            and (not isinstance(clusters, Mapping) or len(clusters) > 0)
        ):
            raise ValueError(
                "Study clusters= labels the owners of a ds.ParameterSet declaration, and this "
                "study is declared with inf.Hierarchy, whose members each experiment names in "
                "parameters=; leave clusters= out."
            )
        if independent is None:
            if len(experiments) > 1 and hierarchy is None:
                raise ValueError(
                    "InferenceProblem with several experiments requires independent experiments or clusters="
                )
            independent = True
        if not isinstance(independent, bool):
            raise TypeError("Study independent must be a boolean declaration.")
        if not independent:
            raise NotImplementedError(
                "InferenceProblem with several experiments requires independent experiments or clusters="
            )

        if clusters is None:
            clusters = {}
        if not isinstance(clusters, Mapping):
            raise TypeError("Study clusters must map names to one owner ID per experiment.")
        resolved_clusters: dict[str, tuple] = {}
        for name, labels in clusters.items():
            if not isinstance(name, str) or not name:
                raise TypeError(f"Study cluster names must be non-empty strings; got {name!r}.")
            labels = tuple(labels)
            if len(labels) != len(experiments):
                raise ValueError(
                    f"Study cluster {name!r} has {len(labels)} owners for "
                    f"{len(experiments)} experiments."
                )
            for label in labels:
                try:
                    hash(label)
                except TypeError as exc:
                    raise TypeError(
                        f"Study cluster owner IDs must be hashable; got {label!r}."
                    ) from exc
            resolved_clusters[name] = labels

        missing_clusters = sorted(set(parameters.varying) - set(resolved_clusters))
        if missing_clusters and hierarchy is None:
            raise ValueError(
                f"ParameterSet varying ownership names unknown Study cluster(s) {missing_clusters}."
            )

        experiment_ids = tuple(
            experiment.id if experiment.id is not None else f"experiment-{index}"
            for index, experiment in enumerate(experiments)
        )
        if len(set(experiment_ids)) != len(experiment_ids):
            raise ValueError(f"Study experiment IDs must be unique; got {experiment_ids}.")
        _check_links(experiments, experiment_ids)
        if hierarchy is None:
            for experiment, experiment_id in zip(experiments, experiment_ids):
                if experiment.parameters:
                    raise ValueError(
                        f"experiment {experiment_id!r} names members in parameters=, which a "
                        "study declared with ds.ParameterSet does not read; declare the study "
                        "with inf.Hierarchy, or leave parameters= out of the experiment."
                    )
        declaration = type(parameters).__name__
        for experiment, experiment_id in zip(experiments, experiment_ids):
            conflicts = set(experiment._fixed_inputs) & {
                handle.name for handle in parameters.handles
            }
            if conflicts:
                raise ValueError(
                    f"experiment {experiment_id!r} fixes inputs {sorted(conflicts)} that are also in the {declaration}; an input must be fixed or fitted, not both"
                )
            for handle in parameters.handles:
                if reads == "declared" and handle.name not in experiment._declarations:
                    continue
                _validate_handle_model(
                    handle,
                    experiment.model,
                    experiment_id=experiment_id,
                    declarations=experiment._declarations,
                )

        recorded_clusters = resolved_clusters
        if hierarchy is not None:
            tree = _tree(hierarchy, experiments)
            if reads == "declared":
                _refuse_unread(hierarchy, tree, experiments, experiment_ids)
            placed = {handle.name for handle in hierarchy.handles}
            for experiment, experiment_id in zip(experiments, experiment_ids):
                for name, declared in experiment._declarations.items():
                    if (
                        bool(getattr(declared, "learnable", False))
                        and name not in experiment._fixed_inputs
                        and name not in placed
                    ):
                        raise ValueError(
                            f"parameter {name!r} of experiment {experiment_id!r} is learnable "
                            "and the study's hierarchy places it nowhere; place it in shared= "
                            "or at one level of per=, fix it in inputs=, or declare it with "
                            "learnable=False."
                        )
            # The clusters of a hierarchy study are derived from the members
            # the experiments name; the fingerprint records them there.
            resolved_clusters = {
                level: tuple(tree.members[position][int(node)] for node in tree.nodes[:, position])
                for position, level in enumerate(hierarchy.levels)
            }
            resolved_clusters[EXPERIMENT] = experiment_ids
            recorded_clusters = {}

        declared_boxes, boxes = _member_boxes(bounds, parameters, resolved_clusters)
        digest = study_content_fingerprint(
            experiments=experiments,
            experiment_ids=experiment_ids,
            parameters=parameters,
            clusters=recorded_clusters,
            independent=bool(independent),
            reads=reads,
            bounds=_box_record(boxes),
        )
        object.__setattr__(self, "experiments", experiments)
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "clusters", MappingProxyType(resolved_clusters))
        object.__setattr__(self, "independent", bool(independent))
        object.__setattr__(self, "fingerprint", digest)
        object.__setattr__(self, "reads", reads)
        object.__setattr__(self, "bounds", declared_boxes)
        object.__setattr__(self, "_boxes", boxes)
        group_bounds, boxed = self._bounds_by_group()
        object.__setattr__(self, "_group_bounds", group_bounds)
        object.__setattr__(self, "_boxed_groups", boxed)

    @property
    def experiment_ids(self) -> tuple:
        """Stable IDs in declaration order."""
        return tuple(
            experiment.id if experiment.id is not None else f"experiment-{index}"
            for index, experiment in enumerate(self.experiments)
        )

    def _parameter_groups(self, model: Any) -> ParameterGroups:
        """Lower Recipe parameter handles into the existing named grouping machinery.

        Under ``reads="declared"`` only the handles ``model`` declares are grouped.
        """
        declarations = _model_declarations(model)

        def read(handle: Any) -> bool:
            return self.reads == "all" or handle.name in declarations

        shared = {
            handle.name: _validate_handle_model(
                handle, model, experiment_id="parameter groups", declarations=declarations
            )
            for handle in self.parameters.shared
            if read(handle)
        }
        local = {
            handle.name: _validate_handle_model(
                handle, model, experiment_id="parameter groups", declarations=declarations
            )
            for handles in self.parameters.varying.values()
            for handle in handles
            if read(handle)
        }
        return ParameterGroups(local=local, shared=shared)

    def _reads(self, index: int, handle: Any) -> bool:
        """Whether the experiment at ``index`` reads ``handle``."""
        return self.reads == "all" or handle.name in self.experiments[index]._declarations

    def _ownership_clusters(self) -> tuple[str, ...]:
        """Select the varying clusters represented by the intermediate owner tier.

        ``JointInferenceProblem`` has one explicit repeated-owner tier plus one local
        block per experiment.  A genuinely repeated partition (for example a
        physical cell with several pulses) therefore takes precedence, while
        unique pulse/run parameters remain child-local beneath it.  If no
        repeated partition is declared, the first varying cluster becomes the
        owner tier so owner-aware algorithms such as block LM and cluster
        bootstrap retain one owner per experiment. With a hierarchy, the owner
        tier is its outermost tied level.
        """
        if isinstance(self.parameters, Hierarchy):
            return self._tied_clusters()[:1]
        varying = tuple(self.parameters.varying)
        repeated = tuple(
            cluster
            for cluster in varying
            if not _is_unique_partition(tuple(self.clusters[cluster]))
        )
        return repeated if repeated else varying[:1]

    def _tied_clusters(self) -> tuple[str, ...]:
        """The clusters whose members hold their own blocks of the fitted vector, outermost first.

        With a hierarchy: its intermediate levels, or ``("experiment",)`` when
        it has none, so that every experiment is then an owner. With a
        ``ParameterSet``: the owner tier.
        """
        if isinstance(self.parameters, Hierarchy):
            return tuple(self.parameters.levels) or (EXPERIMENT,)
        return self._ownership_clusters()

    def _joint_bounds(self) -> Bounds | None:
        """The bounds of every parameter group, or ``None`` when no group is bounded."""
        return Bounds(spec=self._group_bounds) if self._group_bounds else None

    def _bounds_by_group(self) -> tuple[dict, dict]:
        """The box of every bounded parameter group, and the groups ``bounds=`` boxes.

        A group takes its box from ``Study(bounds=...)`` when that names its
        member (or every member of its level), else from its experiments'
        declarations, which must agree within a group. Returns ``(bounds,
        boxed)``: ``bounds`` maps a group name to its ``(lower, upper)``,
        ``boxed`` maps each group boxed by ``Study(bounds=...)`` to its label
        (``name`` or ``name@member``) and box.

        Raises:
            ValueError: If the declared bounds of a group disagree between its
                experiments, or a box reaches outside them.
        """
        result = {}
        boxed = {}
        seen = {}
        ownership_clusters = set(self._tied_clusters())
        single = len(self.experiments) == 1
        for index, experiment in enumerate(self.experiments):
            for handle in self.parameters.handles:
                if not self._reads(index, handle):
                    continue
                own = experiment._declarations[handle.name]
                bounds = getattr(own, "bounds", None)
                cluster = self.parameters.cluster_for(handle)
                member = None if cluster is None else self.clusters[cluster][index]
                if cluster is None or single:
                    group = handle.name
                else:
                    owner = member if cluster in ownership_clusters else index
                    group = f"{handle.name}@{owner}"
                if group in seen:
                    previous_id, previous_bounds = seen[group]
                    if (previous_bounds or (None, None)) != (bounds or (None, None)):
                        raise ValueError(
                            f"tied parameter group {group!r} has disagreeing bounds: experiment {previous_id!r} declares {previous_bounds}, experiment {self.experiment_ids[index]!r} declares {bounds}; bounds within a shared group or owner must agree"
                        )
                seen[group] = self.experiment_ids[index], bounds
                box = self._boxes.get((handle.name, member), self._boxes.get((handle.name, _EVERY)))
                if box is None:
                    if bounds is not None:
                        result[group] = bounds
                    continue
                label = handle.name if member is None else f"{handle.name}@{member}"
                if not _inside(box, bounds):
                    raise ValueError(
                        f"Study bounds= gives {label} the box {box}, which reaches outside the "
                        f"bounds {bounds or (None, None)} that experiment "
                        f"{self.experiment_ids[index]!r} declares for {handle.name!r}; a box "
                        "lies inside the declared bounds."
                    )
                result[group] = box
                boxed[group] = (label, box)
        return result, boxed

    def _refuse_outside_boxes(self, problem: Any, point: Any, *, where: str) -> None:
        """Refuse a start of ``problem`` that lies outside a box of ``Study(bounds=...)``.

        A start on a side is accepted; the solvers move it inside.

        Raises:
            ValueError: If a coordinate of a boxed group lies outside its box.
        """
        if not self._boxed_groups:
            return
        columns = dict(zip(problem.param_group_names, problem.param_group_cols))
        point = np.asarray(point)
        for group, (label, (lower, upper)) in self._boxed_groups.items():
            values = point[np.asarray(columns[group], dtype=int)]
            low = -np.inf if lower is None else lower
            high = np.inf if upper is None else upper
            outside = values[(values < low) | (values > high)]
            if outside.size:
                raise ValueError(
                    f"{where}: {label} starts at {float(outside[0])!r}, outside its box "
                    f"({lower}, {upper}) from Study(bounds=...). Start it inside the box, "
                    "for example with with_start."
                )

    def compile_inference_problem(
        self, *, layout: Layout | None = None, state_prior: Any = None
    ) -> InferenceProblem | JointInferenceProblem:
        """Lower this Study to one existing leaf or owner-aware joint problem.

        Args:
            state_prior: Optional Gaussian prior on the latent window states of
                every decision-variable multiple-shooting experiment (the
                objective's ``MAP(state_prior=...)``).
            layout: Optional device placement for the child batch. A
                :class:`~diff_soup.Layout` carrying a ``mesh`` with a
                ``data`` axis fans the experiments across the mesh, each device
                running the same compiled kernel on its own slice. Placement is
                an execution choice rather than part of the Study's statistical
                content, which is why it is declared here and stays out of the
                content fingerprint.

        Returns:
            The single child's :class:`~diff_soup.optimization.inference.InferenceProblem`, or a
            :class:`~diff_soup.optimization.inference.JointInferenceProblem` over all of them.

        Raises:
            ValueError: If a placement is given for a single-experiment Study,
                or a device mesh for a hierarchy study with more than one
                intermediate level or without a parameter at its owner level.
        """
        if layout is not None and len(self.experiments) == 1:
            raise ValueError(
                "Study layout fans the experiments of a Study across a device mesh, "
                "but a single-experiment Study lowers to one leaf problem with "
                "no child batch to place. Omit layout, or declare the experiments "
                "that are meant to share the mesh."
            )
        if len(self.experiments) == 1:
            # The declared bounds bound a single experiment's fit unless bounds= narrows them.
            return self.experiments[0].as_inference_problem(
                state_prior=state_prior,
                parameters=self._parameter_groups(self.experiments[0].model),
                bounds=self._joint_bounds() if self._boxes else None,
            )
        if isinstance(self.parameters, Hierarchy):
            return self._compile_hierarchy(layout, state_prior)

        # JointInferenceProblem already has three exact tiers: global shared,
        # repeated owner blocks, and one local block per child. A repeated
        # physical-cell partition takes the owner tier and unique pulse/run
        # labels lower beneath it. With no repeated partition, the first unique
        # varying cluster becomes the owner tier so owner-aware solvers still
        # see one explicit owner per experiment. Multiple repeated tiers remain
        # subject to JointInferenceProblem's identical-label partition constraint.
        ownership_clusters = set(self._ownership_clusters())
        ownership = {
            handle.name: {
                index: self.clusters[cluster][index] for index in range(len(self.experiments))
            }
            for cluster, handles in self.parameters.varying.items()
            if cluster in ownership_clusters
            for handle in handles
        }
        shared = tuple(handle.name for handle in self.parameters.shared)
        children, holders = self._lower_children(shared, ownership, layout, state_prior)
        return JointInferenceProblem(
            children,
            shared=shared,
            ownership=ownership,
            bounds=self._joint_bounds(),
            layout=layout,
            data_holders=holders,
        )

    def _compile_hierarchy(self, layout: Layout | None, state_prior: Any) -> JointInferenceProblem:
        """The joint problem of a hierarchy study: one block per member, level by level."""
        hierarchy = self.parameters
        tied = self._tied_clusters()
        if layout is not None and _sharding_requested(layout):
            if len(hierarchy.levels) > 1:
                raise ValueError(
                    "Study layout fans the experiments across a device mesh by the owners of "
                    f"one level, and this study's hierarchy has {len(hierarchy.levels)} "
                    f"intermediate levels ({', '.join(repr(n) for n in hierarchy.levels)}); "
                    "omit layout for this study."
                )
            if not hierarchy.per.get(tied[0]):
                raise ValueError(
                    "Study layout fans the experiments across a device mesh by the owners of "
                    "one level, and this study's hierarchy places no parameter at its level "
                    f"{tied[0]!r}; omit layout for this study."
                )
        n_experiments = len(self.experiments)
        levels = tuple(
            (
                tuple(self.clusters[name]),
                tuple(handle.name for handle in hierarchy.per.get(name, ())),
            )
            for name in tied
        )
        # The owner tier as the placement plan reads it: its groups and the
        # member of each experiment.
        ownership = {
            handle.name: {index: self.clusters[tied[0]][index] for index in range(n_experiments)}
            for handle in hierarchy.per.get(tied[0], ())
        }
        shared = tuple(handle.name for handle in hierarchy.shared)
        children, holders = self._lower_children(shared, ownership, layout, state_prior)
        return JointInferenceProblem(
            children,
            shared=shared,
            levels=levels,
            level_names=tied,
            bounds=self._joint_bounds(),
            layout=layout,
            data_holders=holders,
            reads=self.reads,
        )

    def build(
        self,
        *,
        objective: Any = None,
        layout: Layout | None = None,
        regularization: Any = None,
        trial_predicate: Any = None,
        trajectory: Any = None,
        chunk: int | None = None,
        device: Any = None,
        evaluation_noise: float | None = None,
        retry_kinds: Any = ("nonlinear_diverged", "step_collapse"),
        retry_first_step_factors: Any = (0.1, 1e-3),
        retry_tolerance_factors: Any = (),
        measured: Any = None,
    ) -> Any:
        """Lower this study for the batched evaluation of its experiments.

        ``ds.lower(study, ...)`` is this call. Nothing is compiled or solved
        beyond what the ``InferenceProblem`` constructor does; call
        ``prepare()`` on the result to compile its programs.

        Args:
            objective: ``MLE()`` or ``MAP(...)``; ``None`` fits by maximum
                likelihood, ``MLE()``.
            layout: Optional device placement of the experiment batch for the
                routes of ``InferenceProblem``; the lanes run on ``device``.
            regularization: Optional regularizer on the fitted vector.
            trial_predicate: Optional JAX-traceable ``x -> bool`` over the
                fitted vector.
            trajectory: Optional trajectory strategy replacing every
                experiment's own.
            chunk: The units one call of every compiled program evaluates,
                taken exactly as given; ``None`` takes, per bucket, the
                smallest power of two that holds its units, at most 1,024.
            device: The JAX device the lanes run on (their programs, inputs,
                tables and level systems); ``None`` takes the first device,
                ``jax.devices()[0]``.
            evaluation_noise: The largest relative noise with which the lanes
                evaluate the cost (the noise of the cost's evaluation, not the
                data's), a positive number, when the user knows it; ``None``
                takes the largest ``rtol`` of the experiments' solvers.
                ``TrustRegion``
                reports it beside the noise it measures from its own trials
                (``LoweredStudy.evaluation_noise``).
            retry_kinds: The failure kinds after which a lane is solved again,
                within the same evaluation, from a smaller first step: names
                of ``KINDS`` other than ``"ok"``, each once; ``()`` solves no
                lane again (``LoweredStudy.retry_kinds``).
            retry_first_step_factors: The rungs of that retry, positive
                factors in the order they are tried: rung ``r`` starts the
                failed lane's solve from ``retry_first_step_factors[r - 1]``
                times the first step its own solve took, through the same
                compiled program. The results say which rung produced each
                lane's result (``LoweredStudy.retry_first_step_factors``).
            retry_tolerance_factors: Must be ``()``: a tolerance is part of a
                compiled program, so the lanes retry from a smaller first step
                only.
            measured: In a run of several processes, balance the lanes over
                the processes by the seconds a previous run measured, from its
                checkpoint: the checkpoint directory of a fit or a bootstrap
                (or one of its ``attempt-`` or ``population-`` files), a
                [Ledger][diff_soup.optimization.inference.engine.Ledger], or a mapping of
                lane id to the seconds one evaluation of the lane took. A lane
                without a measurement is balanced by its modelled cost.
                ``None`` balances every lane by its modelled cost. Ignored in
                a run of one process, so the same script runs everywhere.

        Returns:
            The [LoweredStudy][diff_soup.optimization.inference.LoweredStudy].

        Raises:
            TypeError: If ``device`` is not a JAX device or ``None``, or
                ``measured`` is none of the forms above.
            ValueError: If ``evaluation_noise`` is not a positive finite number
                or ``None``.
            ConfigurationError: If ``retry_kinds`` names a kind that is not a
                failure kind or names one twice, a factor of
                ``retry_first_step_factors`` is not a positive finite number,
                or ``retry_tolerance_factors`` is not empty.
        """
        from diff_soup.optimization.inference import LoweredStudy
        from diff_soup.optimization.inference.statistics.estimation import MLE

        return LoweredStudy(
            self,
            objective=MLE() if objective is None else objective,
            layout=layout,
            regularization=regularization,
            trial_predicate=trial_predicate,
            trajectory=trajectory,
            chunk=chunk,
            device=device,
            evaluation_noise=evaluation_noise,
            retry_kinds=retry_kinds,
            retry_first_step_factors=retry_first_step_factors,
            retry_tolerance_factors=retry_tolerance_factors,
            measured=measured,
        )

    def _ds_lower(self, **options: Any) -> Any:
        """``ds.lower(study, **options)``: the same as [build][diff_soup.optimization.inference.Study.build]."""
        return self.build(**options)

    def _lower_children(
        self, shared: tuple, ownership: dict, layout: Layout | None, state_prior: Any = None
    ) -> tuple:
        """Lower every experiment, loading deferred data only where this process owns it.

        With one process, or no experiment mesh, each experiment loads its
        deferred measurement values once here. Under a multi-process mesh the
        experiments are lowered once, over placeholders of the declared or
        probed value shapes; the joint's placement rules decide which
        experiments each process evaluates, and those get their values loaded
        into the same lowering (only the residual closures are rebuilt); the
        others keep the placeholders, which no kernel on this process reads.

        Returns ``(children, holders)`` with one frozenset of holding process
        indices per experiment.
        """

        def lower(experiment, load_data, reuse=None):
            return experiment.as_inference_problem(
                parameters=self._parameter_groups(experiment.model),
                load_data=load_data,
                reuse=reuse,
                state_prior=state_prior,
            )

        everyone = frozenset(range(jax.process_count()))
        deferred = tuple(
            any(measurement.deferred for measurement in experiment.measurements)
            for experiment in self.experiments
        )
        if not any(deferred) or layout is None or jax.process_count() == 1:
            children = tuple(lower(experiment, True) for experiment in self.experiments)
            if jax.process_index() == 0:
                for child in children:
                    if hasattr(child, "persist_window_initialization"):
                        child.persist_window_initialization()
            return children, (everyone,) * len(children)
        for experiment, is_deferred in zip(self.experiments, deferred):
            if is_deferred:
                for measurement in experiment.measurements:
                    if measurement.deferred:
                        measurement._deferred.metadata()
        children = tuple(
            lower(experiment, not is_deferred)
            for experiment, is_deferred in zip(self.experiments, deferred)
        )
        plans = tuple(
            plan_child_data_owners(children, shared, ownership, layout, process_index=process)
            for process in sorted(everyone)
        )
        holders = tuple(
            frozenset(process for process in everyone if plans[process][index])
            for index in range(len(children))
        )
        mine = jax.process_index()
        children = tuple(
            lower(experiment, True, reuse=child) if is_deferred and mine in held else child
            for experiment, child, is_deferred, held in zip(
                self.experiments, children, deferred, holders
            )
        )
        # The process that holds an experiment's data owns it: it alone stores
        # the experiment's window initialization for later constructions.
        for child, held in zip(children, holders):
            if mine == min(held) and hasattr(child, "persist_window_initialization"):
                child.persist_window_initialization()
        return children, holders

    def _declarations_of(self, handle: Any, indices: Iterable[int]) -> tuple:
        """The declarations of ``handle`` in the builds of the experiments at ``indices`` that read it."""
        return tuple(
            self.experiments[index]._declarations[handle.name]
            for index in indices
            if self._reads(index, handle)
        )

    def parameter_schema(self, problem: Any) -> ParameterSchema:
        """Compile handle occurrences against an already-lowered flat layout.

        Each occurrence records the declarations of the experiments behind it,
        so a MAP takes every prior from the experiments' own builds.
        """
        group_columns = {
            name: tuple(int(column) for column in columns)
            for name, columns in zip(
                problem.param_group_names,
                problem.param_group_cols,
            )
        }
        entries = []
        for handle in self.parameters.shared:
            size, decode = parameter_decoder(handle)
            columns = group_columns.get(handle.name)
            if columns is None:
                raise ValueError(
                    f"compiled problem has no shared group for handle {handle.name!r}."
                )
            if len(columns) != size:
                raise ValueError(
                    f"handle {handle.name!r} exposes {size} values but optimizer group "
                    f"owns {len(columns)} columns."
                )
            everyone = self._declarations_of(handle, range(len(self.experiments)))
            entries.append(
                ParameterEntry(
                    handle=handle,
                    occurrences=(
                        ParameterOccurrence(owner=None, columns=columns, declarations=everyone),
                    ),
                    size=size,
                    decode=decode,
                )
            )

        for cluster, handles in self.parameters.varying.items():
            labels = tuple(self.clusters[cluster])
            owners = _unique_in_order(labels)
            child_local = cluster not in set(self._tied_clusters())
            for handle in handles:
                size, decode = parameter_decoder(handle)
                occurrences = []
                for owner in owners:
                    if len(self.experiments) == 1:
                        group_name = handle.name
                    elif child_local:
                        child_index = labels.index(owner)
                        group_name = f"{handle.name}@{child_index}"
                    else:
                        group_name = f"{handle.name}@{owner}"
                    columns = group_columns.get(group_name)
                    if columns is None:
                        raise ValueError(
                            f"compiled problem has no owner group {group_name!r} for "
                            f"handle {handle.name!r}."
                        )
                    if len(columns) != size:
                        raise ValueError(
                            f"owner group {group_name!r} has {len(columns)} columns; expected {size}."
                        )
                    members = [index for index, label in enumerate(labels) if label == owner]
                    occurrences.append(
                        ParameterOccurrence(
                            owner=owner,
                            columns=columns,
                            declarations=self._declarations_of(handle, members),
                        )
                    )
                entries.append(
                    ParameterEntry(
                        handle=handle,
                        occurrences=tuple(occurrences),
                        size=size,
                        decode=decode,
                    )
                )
        return ParameterSchema(entries, fingerprint=self.fingerprint)


__all__ = ["Study"]

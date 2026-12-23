# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

"""Tabular variable query helpers.

This module provides :func:`query` and :func:`print_query` for extracting
result variables from an Exodus database into structured NumPy arrays and
printing them as whitespace-delimited tables.

Variable selectors use the ``ENTITY/NAME`` format, where ``ENTITY`` is a
short entity code:

* ``g`` or ``global`` — global variables (one value per time step).
* ``n`` or ``node``   — nodal variables (one value per node per time step).
* ``e`` or ``element``— element variables (one value per element per time step).

When all selectors share the same entity type, :func:`query` returns a
:class:`QueryResult` whose ``data`` attribute is a structured NumPy array
with one column per selected variable (plus a ``TIME`` column for global
queries and, optionally, an ``index`` column for spatial queries).
"""

from dataclasses import dataclass
from typing import Any
from typing import cast

import numpy as np
import numpy.typing as npt

from exodusii.api.file import ExodusFile
from exodusii.api.lineout import Lineout
from exodusii.core.entities import Entity
from exodusii.core.entities import entity
from exodusii.core.errors import ExodusInvalidEntityError
from exodusii.core.selectors import VariableSelector
from exodusii.core.selectors import is_special_selector
from exodusii.core.selectors import parse_variable_selector
from exodusii.core.selectors import parse_variable_selectors
from exodusii.core.streams import OutputTarget
from exodusii.core.streams import output_stream
from exodusii.core.time import TimeSelector
from exodusii.core.time import resolve_time
from exodusii.mesh.geometry import connected_average


@dataclass(frozen=True, slots=True)
class QueryResult:
    """Structured result returned by :func:`query`.

    Wraps a structured NumPy array whose field names correspond to the
    queried variable names (and ``TIME`` for global queries, ``index`` when
    ``object_index=True``).

    Attributes
    ----------
    data : ndarray of void
        Structured NumPy array.  Each element is one row (one time step for
        global queries, or one mesh entity for spatial queries).  Field
        names match the requested variable names.

    Examples
    --------
    >>> result = query(exo, "g/ENERGY", time="last")
    >>> result.names
    ('TIME', 'ENERGY')
    >>> result.data["ENERGY"]
    array([1.23456789])
    """

    data: npt.NDArray[np.void]

    @property
    def names(self) -> tuple[str, ...]:
        """Return column names of the structured result array.

        Returns
        -------
        tuple of str
            Field names from ``data.dtype.names``, in column order.
            Returns an empty tuple when ``data`` has no named fields.
        """

        return tuple(self.data.dtype.names or ())

    @property
    def metadata(self) -> dict[str, Any]:
        """Return metadata stored in the structured array dtype.

        The metadata dictionary is populated by :func:`query` and typically
        contains:

        * ``"entity"`` — the entity-type string (e.g. ``"global"``,
          ``"node"``, ``"element"``).
        * ``"time"`` — the resolved time value for spatial queries
          (absent for full-history global queries, and for coordinates from
          a file without time steps).

        Returns
        -------
        dict
            Copy of ``data.dtype.metadata``.  Empty dict when no metadata
            is present.
        """

        return dict(self.data.dtype.metadata or {})


def query(
    exo: ExodusFile,
    *variables: str | VariableSelector,
    time: TimeSelector = None,
    lineout: Lineout | None = None,
    object_index: bool = False,
) -> QueryResult:
    """Query Exodus variables into a structured array.

    Reads one or more result variables from *exo* and returns them as a
    structured NumPy array.  All selectors must refer to the same entity
    type.

    Parameters
    ----------
    exo : ExodusFile
        Open Exodus database to query.
    *variables : str or VariableSelector
        One or more variable selectors.  Each selector may be:

        * A qualified string of the form ``"ENTITY/NAME"``, e.g.
          ``"g/TM_STEP"``, ``"n/TEMP"``, ``"e/ENERGY"``.
        * A bare variable name (entity is inferred from context).
        * A :class:`~exodusii.core.selectors.VariableSelector` instance.

        The special names ``"coordinates"`` and ``"displacements"`` are
        supported for nodal queries and expand to per-axis columns.
    time : int, float, str, or None, optional
        Time-step selector.  Accepted values:

        * ``None`` (default) — return the full time history (global
          queries) or the last time step (spatial queries).
        * ``"first"`` — first time step.
        * ``"last"`` — last time step.
        * ``int`` — zero-based time-step index.
        * ``float`` — time value; the nearest step is selected.
    lineout : Lineout or None, optional
        When provided, the result array is filtered and sorted by
        :meth:`Lineout.apply` before being returned.  Useful for
        extracting a 1-D profile along a coordinate axis.  For nodal and
        element queries the required ``coordinates`` columns (preceded by
        ``displacements`` for displaced lineouts) are added automatically.
    object_index : bool, optional
        If ``True``, prepend a 1-based integer ``index`` column to the
        result array.  Applies to nodal and element queries only.
        Default ``False``.

    Returns
    -------
    QueryResult
        Structured result containing one row per time step (global) or one
        row per mesh entity (nodal/element).

    Raises
    ------
    ValueError
        When no variable selectors are provided or all selectors are empty.
    ExodusInvalidEntityError
        When the entity type inferred from the selectors is not supported
        (currently only global, nodal, and element queries are implemented).

    Examples
    --------
    Query global variables across all time steps:

    >>> result = query(exo, "g/TM_STEP", "g/ENERGY")
    >>> result.names
    ('TIME', 'TM_STEP', 'ENERGY')

    Query a nodal variable at a specific time:

    >>> result = query(exo, "n/TEMP", time="last")
    >>> result.data["TEMP"].shape
    (1024,)

    Query element variables with row indices:

    >>> result = query(exo, "e/STRESS", time=0, object_index=True)
    >>> result.names
    ('index', 'STRESS')
    """

    selectors = parse_variable_selectors(variables, require_same_entity=True)
    if not selectors:
        raise ValueError("at least one variable selector is required")

    # Special spatial pseudo-variables (coordinates/displacements) are
    # entity-agnostic; the primary query entity is determined by the first
    # real variable selector.  When only special selectors are given, the
    # entity of the first explicitly qualified one is used (``"e/coordinates"``
    # yields element centers, as in exodusii < 2); bare names are nodal.
    real_selectors = [s for s in selectors if not is_special_selector(s)]
    if real_selectors:
        location = entity(real_selectors[0].entity)
    else:
        location = next((entity(s.entity) for s in selectors if _is_qualified(s)), Entity.NODE)

    if lineout is not None and location is not Entity.GLOBAL:
        selectors = _with_lineout_spatial_selectors(selectors, lineout)

    if location is Entity.GLOBAL:
        data = _query_global(exo, selectors, time=time)
    elif location is Entity.NODE:
        data = _query_node(exo, selectors, time=time, object_index=object_index)
    elif location is Entity.ELEMENT:
        data = _query_element(exo, selectors, time=time, object_index=object_index)
    else:
        raise ExodusInvalidEntityError(f"query for {location.value!r} is not implemented")

    if lineout is not None:
        data = cast(npt.NDArray[np.void], lineout.apply(data))

    return QueryResult(data=data)


def print_query(
    exo: ExodusFile,
    *variables: str | VariableSelector,
    time: TimeSelector = None,
    lineout: Lineout | None = None,
    object_index: bool = False,
    labels: bool = True,
    file: OutputTarget = None,
) -> None:
    """Print query results in a simple whitespace-delimited table.

    Calls :func:`query` with the given arguments and writes the result to a
    text stream as a fixed-width, whitespace-separated table with an
    optional header row.

    Parameters
    ----------
    exo : ExodusFile
        Open Exodus database to query.
    *variables : str or VariableSelector
        Variable selectors; forwarded to :func:`query`.
    time : int, float, str, or None, optional
        Time-step selector; forwarded to :func:`query`.
    lineout : Lineout or None, optional
        Lineout filter; forwarded to :func:`query`.
    object_index : bool, optional
        Prepend an ``index`` column; forwarded to :func:`query`.
        Default ``False``.
    labels : bool, optional
        If ``True`` (default), print a header row of right-aligned column
        names before the data rows.
    file : TextIO, str, path-like, or None, optional
        Output stream, or a path to write to.  Defaults to ``sys.stdout``.

    Notes
    -----
    Each numeric value is formatted with ``% 20.16e`` (sign-aligned, 16
    significant digits, scientific notation), matching exodusii < 2.
    Column headers are right-aligned in 23-character fields to accommodate
    the wider data columns.

    Examples
    --------
    >>> print_query(exo, "g/ENERGY", "g/TM_STEP")
                    TIME                 ENERGY               TM_STEP
     0.0000000000000000e+00  1.0000000000000000e+00  ...
    """

    result = query(exo, *variables, time=time, lineout=lineout, object_index=object_index)

    names = result.names
    with output_stream(file) as stream:
        if labels:
            stream.write(" " + " ".join(f"{name:>23s}" for name in names) + "\n")

        for row in result.data:
            # Sign-aligned (" 20.16e") like exodusii < 2.
            stream.write(" " + " ".join(f"{float(row[name]): 20.16e}" for name in names) + "\n")


def _query_global(
    exo: ExodusFile, selectors: tuple[VariableSelector, ...], *, time: TimeSelector
) -> npt.NDArray[np.void]:
    times = exo.times()
    names = ["TIME"]

    if time is None:
        # Full time history for every selected global variable.
        columns: list[npt.NDArray[np.float64]] = [times]
        for selector in selectors:
            columns.append(exo.values(selector.name, on=Entity.GLOBAL))
            names.append(_stored_name(exo, Entity.GLOBAL, selector.name))
        dense = np.column_stack(columns)
    else:
        # Single time step: read only that step from each variable instead
        # of pulling the entire history and slicing.
        selection = resolve_time(times, time)
        row: list[float] = [float(times[selection.index])]
        for selector in selectors:
            value = exo.values(selector.name, on=Entity.GLOBAL, time=time)
            row.append(float(np.asarray(value)))
            names.append(_stored_name(exo, Entity.GLOBAL, selector.name))
        dense = np.asarray([row], dtype=np.float64)

    return _structured(names, dense, metadata={"entity": Entity.GLOBAL.value})


def _spatial_time(
    exo: ExodusFile, selectors: tuple[VariableSelector, ...], time: TimeSelector
) -> int | None:
    """Return the selected time index, or ``None`` if there is none to select.

    Reference coordinates do not depend on time, so they can be queried in a
    file without time steps.
    """

    times = exo.times()
    needs_time = any(selector.name.lower() != "coordinates" for selector in selectors)
    if time is None and not len(times) and not needs_time:
        return None
    return resolve_time(times, time).index


def _spatial_metadata(exo: ExodusFile, on: Entity, selection: int | None) -> dict[str, Any]:
    metadata: dict[str, Any] = {"entity": on.value}
    if selection is not None:
        metadata["time"] = float(exo.times()[selection])
    return metadata


def _query_node(
    exo: ExodusFile,
    selectors: tuple[VariableSelector, ...],
    *,
    time: TimeSelector,
    object_index: bool,
) -> npt.NDArray[np.void]:
    selection = _spatial_time(exo, selectors, time)
    columns: list[npt.NDArray[np.float64]] = []
    names: list[str] = []

    if object_index:
        columns.append(np.arange(1, exo.node_count + 1, dtype=np.float64))
        names.append("index")

    for selector in selectors:
        if selector.name.lower() == "coordinates":
            coords = exo.coordinates()
            _append_components(columns, names, coords, ("COORDX", "COORDY", "COORDZ"))
        elif selector.name.lower() == "displacements":
            displacements = exo.displacements(time=selection)
            _append_components(columns, names, displacements, ("DISPLX", "DISPLY", "DISPLZ"))
        else:
            columns.append(
                np.asarray(
                    exo.values(selector.name, on=Entity.NODE, time=selection), dtype=np.float64
                )
            )
            names.append(_stored_name(exo, Entity.NODE, selector.name))

    dense = np.column_stack(columns) if columns else np.empty((exo.node_count, 0), dtype=np.float64)
    return _structured(names, dense, metadata=_spatial_metadata(exo, Entity.NODE, selection))


def _element_center_values(
    exo: ExodusFile, nodal_values: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Average nodal values onto element centers, ordered across all blocks.

    Mirrors the block ordering used for element variables so the resulting
    rows line up with element-variable columns.
    """

    parts = [
        connected_average(exo.element_connectivity(int(block_id), zero_based=True), nodal_values)
        for block_id in exo.element_block_ids()
    ]
    if not parts:
        return np.empty((0, nodal_values.shape[1]) if nodal_values.ndim == 2 else (0,))
    return np.concatenate(parts, axis=0)


def _query_element(
    exo: ExodusFile,
    selectors: tuple[VariableSelector, ...],
    *,
    time: TimeSelector,
    object_index: bool,
) -> npt.NDArray[np.void]:
    selection = _spatial_time(exo, selectors, time)
    element_count = exo.element_count
    columns: list[npt.NDArray[np.float64]] = []
    names: list[str] = []

    if object_index:
        columns.append(np.arange(1, element_count + 1, dtype=np.float64))
        names.append("index")

    for selector in selectors:
        if selector.name.lower() == "coordinates":
            # Coordinates at element centers (centroid of each element's nodes).
            centers = _element_center_values(exo, exo.coordinates())
            _append_components(columns, names, centers, ("COORDX", "COORDY", "COORDZ"))
        elif selector.name.lower() == "displacements":
            # Displacements averaged onto element centers.
            displ = _element_center_values(exo, exo.displacements(time=selection))
            _append_components(columns, names, displ, ("DISPLX", "DISPLY", "DISPLZ"))
        else:
            columns.append(
                np.asarray(
                    exo.values(selector.name, on=Entity.ELEMENT, time=selection), dtype=np.float64
                )
            )
            names.append(_stored_name(exo, Entity.ELEMENT, selector.name))

    dense = np.column_stack(columns) if columns else np.empty((element_count, 0), dtype=np.float64)
    return _structured(names, dense, metadata=_spatial_metadata(exo, Entity.ELEMENT, selection))


def _is_qualified(selector: VariableSelector) -> bool:
    """Return true if *selector* carries an explicit entity.

    Bare special names (``"coordinates"``) parse with a placeholder NODE
    entity; selectors given as ``"ENTITY/NAME"`` strings or constructed
    directly as :class:`VariableSelector` objects state their entity.
    """

    return selector.original is None or "/" in selector.original


def _stored_name(exo: ExodusFile, on: Entity, requested: str) -> str:
    """Return the variable name as stored in the file for ``requested``.

    Variable lookup is case-insensitive (exact match preferred), and
    exodusii < 2 labelled output columns with the stored spelling, so
    ``n/vvol`` yields a ``VVOL`` column.  Downstream callers key result
    dictionaries on those labels.
    """

    names = exo.variable_names(on)
    if requested in names:
        return requested
    lowered = requested.lower()
    for name in names:
        if name.lower() == lowered:
            return name
    return requested


def _with_lineout_spatial_selectors(
    selectors: tuple[VariableSelector, ...], lineout: Lineout
) -> tuple[VariableSelector, ...]:
    """Ensure the spatial columns a lineout needs lead the selector list.

    :meth:`Lineout.apply` locates the line by coordinate columns (and, for
    displaced lineouts, displacement columns immediately before them).
    exodusii < 2 inserted these automatically whenever a lineout was given
    for a non-global query, so callers only had to name the variables they
    wanted.  Explicitly requested ``coordinates``/``displacements`` are moved
    to the front rather than duplicated.
    """

    names = ["coordinates"]
    if lineout.needs_displacements:
        names.insert(0, "displacements")

    leading: list[VariableSelector] = []
    for name in names:
        explicit = [s for s in selectors if s.name.strip().lower() == name]
        leading.append(explicit[0] if explicit else parse_variable_selector(name))

    rest = [s for s in selectors if s.name.strip().lower() not in names]
    return (*leading, *rest)


def _append_components(
    columns: list[npt.NDArray[np.float64]],
    names: list[str],
    values: npt.NDArray[np.float64],
    component_names: tuple[str, str, str],
) -> None:
    for axis in range(values.shape[1]):
        columns.append(np.asarray(values[:, axis], dtype=np.float64))
        names.append(component_names[axis])


def _structured(
    names: list[str], dense: npt.ArrayLike, *, metadata: dict[str, Any] | None = None
) -> npt.NDArray[np.void]:
    array = np.asarray(dense, dtype=np.float64)
    dtype = np.dtype([(name, "f8") for name in names], metadata=metadata or {})

    if array.size == 0:
        result = np.empty((array.shape[0],), dtype=dtype)
        return cast(npt.NDArray[np.void], result)

    result = np.asarray(list(zip(*array.T, strict=False)), dtype=dtype)
    return cast(npt.NDArray[np.void], result)


__all__ = ["QueryResult", "print_query", "query"]

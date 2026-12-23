# Copyright NTESS. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: MIT

"""Modern read API for Exodus databases.

This module provides :class:`ExodusFile`, the primary interface for reading
Exodus II finite-element database files.  It wraps a pluggable NetCDF backend
and exposes typed accessors for mesh topology, result variables, sets, blocks,
attributes, and metadata.  The class supports the context-manager protocol so
files are closed automatically when used in a ``with`` statement.
"""

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from exodusii.core.entities import Entity
from exodusii.core.entities import entity
from exodusii.core.errors import ExodusInvalidEntityError
from exodusii.core.errors import ExodusLookupError
from exodusii.core.errors import ExodusVariableError
from exodusii.core.models import Block
from exodusii.core.models import InitParams
from exodusii.core.models import SetInfo
from exodusii.core.names import AttributeName
from exodusii.core.names import DimensionName
from exodusii.core.names import ExodusNames
from exodusii.core.names import VariableName
from exodusii.core.schema import VariableSpec
from exodusii.core.schema import block_spec
from exodusii.core.schema import set_spec
from exodusii.core.schema import variable_spec
from exodusii.core.schema import variable_value_name
from exodusii.core.strings import decode_text
from exodusii.core.strings import string_array
from exodusii.core.time import TimeSelector
from exodusii.core.time import resolve_time
from exodusii.io.backend import FileMode
from exodusii.io.backend import NetCDFBackend
from exodusii.io.netcdf4_backend import NetCDF4Backend
from exodusii.mesh.elements import side_node_count


class ExodusFile:
    """Modern Exodus database reader.

    Provides read (and limited write) access to an Exodus II finite-element
    database through a pluggable :class:`~exodusii.io.backend.NetCDFBackend`.
    Immutable metadata such as time values, variable-name tables, and block/set
    ID arrays are cached for the lifetime of the instance and invalidated on
    :meth:`close` or :meth:`sync`.

    Parameters
    ----------
    backend : NetCDFBackend
        NetCDF backend implementing
        :class:`exodusii.io.backend.NetCDFBackend`.

    Notes
    -----
    The preferred usage pattern is as a context manager, which guarantees the
    underlying file handle is closed even if an exception occurs::

        with ExodusFile.open("results.exo") as f:
            coords = f.coordinates()
            temps = f.values("temperature", on="node")

    For one-off interactive use :meth:`open` / :meth:`close` may also be called
    directly.

    Examples
    --------
    Open a file, read nodal coordinates, and close explicitly:

    >>> f = ExodusFile.open("results.exo")
    >>> coords = f.coordinates()
    >>> f.close()

    Use as a context manager (recommended):

    >>> with ExodusFile.open("results.exo") as f:
    ...     t = f.times()
    ...     temp = f.values("temperature", on="node", time=t[-1])
    """

    def __init__(self, backend: NetCDFBackend) -> None:
        self._backend = backend
        # Metadata cache (times, name tables, ids); emptied by backend writes.
        self._cache: dict[str, Any] = _WriteAwareCache(backend)

    @classmethod
    def open(cls, path: str | Path, mode: str = "r") -> "ExodusFile":
        """Open an Exodus database file and return an :class:`ExodusFile`.

        Parameters
        ----------
        path : str or Path
            Filesystem path to the ``.exo`` / ``.e`` / ``.g`` database file.
        mode : str, optional
            File open mode.  Use ``"r"`` (default) for read-only access or
            ``"r+"`` / ``"w"`` when write access is required.

        Returns
        -------
        ExodusFile
            A new :class:`ExodusFile` instance backed by a
            :class:`~exodusii.io.netcdf4_backend.NetCDF4Backend`.

        Examples
        --------
        >>> f = ExodusFile.open("results.exo")
        >>> f.node_count
        1024
        >>> f.close()
        """

        return cls(NetCDF4Backend(path, mode=mode))

    @property
    def backend(self) -> NetCDFBackend:
        """Underlying NetCDF backend."""

        return self._backend

    @property
    def path(self) -> Path:
        """Database path."""

        return self._backend.path

    @property
    def mode(self) -> FileMode:
        """Open mode."""

        return self._backend.mode

    def close(self) -> None:
        """Close the database and release the file handle.

        Notes
        -----
        The internal metadata cache is cleared before the backend is closed.
        When using the context-manager protocol the file is closed
        automatically; explicit calls to :meth:`close` are only needed for
        non-context-manager usage.

        Examples
        --------
        >>> f = ExodusFile.open("results.exo")
        >>> f.close()
        """

        self._cache.clear()
        self._backend.close()

    def sync(self) -> None:
        """Flush pending writes to disk.

        Notes
        -----
        Clears the internal metadata cache as a safety measure so that any
        data written through a companion writer is visible on the next read.
        Prefer using the context-manager protocol over explicit
        :meth:`sync` / :meth:`close` calls.

        Examples
        --------
        >>> with ExodusFile.open("results.exo", mode="r+") as f:
        ...     f.sync()
        """

        self._cache.clear()
        self._backend.sync()

    def __enter__(self) -> "ExodusFile":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def title(self) -> str:
        """Database title string stored in the file header.

        Returns
        -------
        str
            The title attribute of the Exodus database, or an empty string if
            no title was recorded.
        """

        return str(self._backend.attribute(AttributeName.TITLE.value, ""))

    @property
    def version(self) -> float | None:
        """Exodus database format version.

        Returns
        -------
        float or None
            The ``version`` global attribute cast to ``float``, or ``None`` if
            the attribute is absent from the file.
        """

        value = self._backend.attribute(AttributeName.VERSION.value, None)
        return None if value is None else float(value)

    @property
    def api_version(self) -> float | None:
        """Exodus API version used to write the file.

        Returns
        -------
        float or None
            The ``api_version`` global attribute cast to ``float``, or
            ``None`` if absent.
        """

        value = self._backend.attribute(AttributeName.API_VERSION.value, None)
        return None if value is None else float(value)

    @property
    def storage_type(self) -> str:
        """Floating-point storage type code.

        Returns
        -------
        str
            ``"f"`` when nodal/element data are stored as 32-bit floats,
            ``"d"`` when stored as 64-bit doubles.
        """

        word_size = self._backend.attribute(AttributeName.FLOATING_POINT_WORD_SIZE.value, None)
        if word_size is None:
            word_size = self._backend.attribute(
                AttributeName.FLOATING_POINT_WORD_SIZE_LEGACY.value, 8
            )

        return "f" if int(word_size) == 4 else "d"

    @property
    def int64(self) -> bool:
        """True when the file stores IDs, maps or bulk integers as int64.

        Uses the ``int64_status`` global attribute (SEACAS
        ``EX_ALL_INT64_DB`` bits) and falls back to the on-disk type of the ID
        maps and block IDs for files that lack the attribute.
        """

        status = self._backend.attribute(AttributeName.INT64_STATUS.value, None)
        if status is not None and int(status) != 0:
            return True

        for name in (
            VariableName.NODE_ID_MAP.value,
            VariableName.ELEMENT_ID_MAP.value,
            VariableName.ELEMENT_BLOCK_IDS.value,
        ):
            raw = self._backend.variable(name, default=None, raw=True)
            if raw is not None and np.dtype(raw.dtype).itemsize == 8:
                return True
        return False

    @property
    def dimension(self) -> int:
        """Spatial dimension of the mesh (1, 2, or 3).

        Returns
        -------
        int
            Number of spatial coordinates per node.  Returns ``0`` if the
            dimension is not recorded in the file.
        """

        return self.dimension_size(DimensionName.NUM_DIMENSIONS.value, default=0)

    @property
    def node_count(self) -> int:
        """Total number of nodes in the mesh.

        Returns
        -------
        int
            Number of nodes, or ``0`` if not present in the file.
        """

        return self.dimension_size(DimensionName.NUM_NODES.value, default=0)

    @property
    def edge_count(self) -> int:
        """Total number of edges in the mesh.

        Returns
        -------
        int
            Number of edges, or ``0`` if not present in the file.
        """

        return self.dimension_size(DimensionName.NUM_EDGES.value, default=0)

    @property
    def face_count(self) -> int:
        """Total number of faces in the mesh.

        Returns
        -------
        int
            Number of faces, or ``0`` if not present in the file.
        """

        return self.dimension_size(DimensionName.NUM_FACES.value, default=0)

    @property
    def element_count(self) -> int:
        """Total number of elements across all blocks.

        Returns
        -------
        int
            Number of elements, or ``0`` if not present in the file.
        """

        return self.dimension_size(DimensionName.NUM_ELEMENTS.value, default=0)

    @property
    def element_block_count(self) -> int:
        """Number of element blocks.

        Returns
        -------
        int
            Count of element blocks, or ``0`` if none are present.
        """

        return self.dimension_size(DimensionName.NUM_ELEMENT_BLOCKS.value, default=0)

    @property
    def node_set_count(self) -> int:
        """Number of node sets.

        Returns
        -------
        int
            Count of node sets, or ``0`` if none are present.
        """

        return self.dimension_size(DimensionName.NUM_NODE_SETS.value, default=0)

    @property
    def side_set_count(self) -> int:
        """Number of side sets.

        Returns
        -------
        int
            Count of side sets, or ``0`` if none are present.
        """

        return self.dimension_size(DimensionName.NUM_SIDE_SETS.value, default=0)

    def info_records(self) -> tuple[str, ...]:
        """Return Exodus information records stored in the file.

        Returns
        -------
        tuple of str
            Each element is one information record string with trailing
            whitespace and null bytes stripped.  Returns an empty tuple if no
            information records are present.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     for line in f.info_records():
        ...         print(line)
        """

        values = self._backend.variable(VariableName.INFO_RECORDS.value, default=None)
        if values is None:
            return ()

        decoded = string_array(values)
        return tuple(str(value).rstrip(" \x00") for value in decoded)

    def qa_records(self) -> tuple[tuple[str, str, str, str], ...]:
        """Return Exodus QA records stored in the file.

        Returns
        -------
        tuple of tuple of str
            Each inner tuple contains four strings:
            ``(code_name, code_qa, date, time)``.  Returns an empty tuple if
            no QA records are present.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     for code, qa, date, time in f.qa_records():
        ...         print(code, date)
        """

        raw = self._backend.variable(VariableName.QA_RECORDS.value, default=None, raw=True)
        if raw is None:
            return ()

        records: list[tuple[str, str, str, str]] = []

        # Fields may contain spaces or be empty: decode each one separately.
        if hasattr(raw, "dimensions") and len(raw.dimensions) == 3:
            if hasattr(raw, "set_auto_chartostring"):
                raw.set_auto_chartostring(False)
            chars = np.asarray(raw[...])
            if chars.size == 0:
                return ()
            for record in chars:
                fields = [_decode_char_field(field) for field in record]
                records.append(_four_fields(fields))
            return tuple(records)

        values = self._backend.variable(VariableName.QA_RECORDS.value, default=None)
        array = np.asarray(values)
        if array.size == 0:
            return ()

        if array.ndim == 1:
            for item in array:
                fields = _four_fields(str(item).split())
                records.append(fields)
            return tuple(records)

        if array.ndim == 3:
            for record in array:
                fields = _four_fields(list(_decode_name_table(record, expected_count=4)))
                records.append(fields)
            return tuple(records)

        return ()

    def set_ids(self, on: Entity | str, *, active_only: bool = False) -> npt.NDArray[np.int64]:
        """Return set IDs for a set entity type.

        Parameters
        ----------
        on : Entity or str
            Set entity type.  Accepts :class:`~exodusii.core.entities.Entity`
            values or string aliases such as ``"node_set"``, ``"side_set"``,
            ``"ns"``, ``"ss"``, etc.
        active_only : bool, optional
            When ``True``, return only IDs whose status flag is non-zero.
            Default is ``False``.

        Returns
        -------
        ndarray of int64
            Sorted array of set IDs.  Returns an empty array if no sets of
            the requested type exist.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     ids = f.set_ids("node_set")
        ...     print(ids)
        [1 2 5]
        """

        spec = set_spec(on)
        cache_key = f"set_ids:{spec.entity.value}"
        ids = self._cache.get(cache_key)
        if ids is None:
            values = self._backend.variable(spec.ids_variable, default=None)
            if values is None:
                ids = np.asarray([], dtype=np.int64)
            else:
                ids = np.asarray(values, dtype=np.int64)
            ids.setflags(write=False)
            self._cache[cache_key] = ids

        if active_only:
            status = self.set_status(spec.entity)
            ids = ids[status.astype(bool)]

        return ids

    def set_status(self, on: Entity | str) -> npt.NDArray[np.int64]:
        """Return set status flags."""

        spec = set_spec(on)
        count = self.dimension_size(spec.count_dimension, default=0)
        values = self._backend.variable(spec.status_variable, default=None)

        if values is None:
            return np.ones(count, dtype=np.int64)

        return np.asarray(values, dtype=np.int64)

    def set_is_active(self, on: Entity | str, set_id: int) -> bool:
        """Return true if a set is active."""

        index = self._set_index(on, set_id)
        status = self.set_status(on)
        if index - 1 >= len(status):
            return False
        return bool(status[index - 1])

    def set(self, on: Entity | str, set_id: int) -> SetInfo:
        """Return metadata and entry arrays for a set.

        Parameters
        ----------
        on : Entity or str
            Set entity type.  Accepts :class:`~exodusii.core.entities.Entity`
            values or string aliases such as ``"node_set"`` or ``"side_set"``.
        set_id : int
            Exodus set ID (one-based, as stored in the file).

        Returns
        -------
        SetInfo
            A frozen dataclass with the following attributes:

            * ``id`` — the Exodus set ID.
            * ``index`` — one-based position in the file's set list.
            * ``entity`` — the normalized :class:`~exodusii.core.entities.Entity`.
            * ``count`` — number of entries.
            * ``distribution_factors`` — number of distribution factor values.
            * ``name`` — optional string name of the set.
            * ``entries`` — ``int64`` array of primary entry IDs (node IDs for
              node sets, element IDs for side sets).
            * ``extra_entries`` — ``int64`` array of secondary entry IDs (side
              numbers for side sets), or ``None``.
            * ``distribution_values`` — ``float64`` distribution factor array,
              or ``None``.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     ns = f.set("node_set", 10)
        ...     print(ns.nodes)
        [3 7 12 ...]
        """

        spec = set_spec(on)
        set_index = self._set_index(spec.entity, set_id)

        entries = np.asarray(
            self._backend.variable(spec.entries_variable(set_index), default=[]), dtype=np.int64
        )

        extra_entries = None
        if spec.extra_entries_variable is not None:
            values = self._backend.variable(spec.extra_entries_variable(set_index), default=None)
            if values is not None:
                extra_entries = np.asarray(values, dtype=np.int64)

        dist_facts = self._backend.variable(spec.dist_factors_variable(set_index), default=None)
        dist_array = None if dist_facts is None else np.asarray(dist_facts, dtype=np.float64)

        return SetInfo(
            id=set_id,
            index=set_index,
            entity=spec.entity,
            count=len(entries),
            distribution_factors=0 if dist_array is None else len(dist_array),
            name=self._entity_name(spec.entity, set_index),
            entries=entries,
            extra_entries=extra_entries,
            distribution_values=dist_array,
        )

    def _side_factor_counts(self, side_set: SetInfo) -> npt.NDArray[np.int64] | None:
        """Return how many distribution factors each side of a side set owns.

        Normally one per node (see :meth:`_side_node_counts`); otherwise the
        same number for every side.  Returns ``None`` if the stored factors
        cannot be assigned to sides.
        """

        factors = side_set.dist_facts
        if side_set.elems is None or side_set.sides is None or factors is None:
            return None
        counts = self._side_node_counts(side_set)
        if counts is not None and int(counts.sum()) == len(factors):
            return counts
        count = len(np.asarray(side_set.elems))
        if count and len(factors) % count == 0:
            return np.full(count, len(factors) // count, dtype=np.int64)
        return None

    def _side_node_counts(self, side_set: SetInfo) -> npt.NDArray[np.int64] | None:
        """Return the node count of each side of a side set.

        Sides of mixed shape (wedges, pyramids, shells, several element types)
        have different counts.  Returns ``None`` if any side is not recognized.
        """

        if side_set.elems is None or side_set.sides is None:
            return None
        elements = np.asarray(side_set.elems, dtype=np.int64) - 1
        sides = np.asarray(side_set.sides, dtype=np.int64)
        count = len(elements)

        counts = np.zeros(count, dtype=np.int64)
        start = 0
        spec = block_spec(Entity.ELEMENT_BLOCK)
        for index, block_id in enumerate(self.element_block_ids(), start=1):
            stop = start + self.dimension_size(spec.object_count_dimension(index), default=0)
            rows = np.nonzero((elements >= start) & (elements < stop))[0]
            start = stop
            if not len(rows):
                continue
            block = self.element_block(int(block_id))
            for side in np.unique(sides[rows]):
                nodes = side_node_count(
                    block.element_type, block.nodes_per_entity, int(side), dimension=self.dimension
                )
                counts[rows[sides[rows] == side]] = nodes or 0

        return counts if np.all(counts > 0) else None

    def init_params(self) -> InitParams:
        """Return top-level initialization parameters for the database.

        Returns
        -------
        InitParams
            A frozen dataclass whose fields mirror the Exodus initialization
            structure: ``title``, ``dimension``, ``nodes``, ``elements``,
            ``element_blocks``, ``node_sets``, ``side_sets``, ``edges``,
            ``edge_blocks``, ``edge_sets``, ``faces``, ``face_blocks``,
            ``face_sets``, ``element_sets``, ``node_maps``, ``element_maps``,
            ``edge_maps``, and ``face_maps``.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     p = f.init_params()
        ...     print(p.nodes, p.elements, p.dimension)
        1024 512 3
        """

        return InitParams(
            title=self.title,
            dimension=self.dimension,
            nodes=self.node_count,
            elements=self.element_count,
            element_blocks=self.element_block_count,
            node_sets=self.node_set_count,
            side_sets=self.side_set_count,
            edges=self.edge_count,
            edge_blocks=self.dimension_size(DimensionName.NUM_EDGE_BLOCKS.value, default=0),
            edge_sets=self.dimension_size(DimensionName.NUM_EDGE_SETS.value, default=0),
            faces=self.face_count,
            face_blocks=self.dimension_size(DimensionName.NUM_FACE_BLOCKS.value, default=0),
            face_sets=self.dimension_size(DimensionName.NUM_FACE_SETS.value, default=0),
            element_sets=self.dimension_size(DimensionName.NUM_ELEMENT_SETS.value, default=0),
            node_maps=self.dimension_size(DimensionName.NUM_NODE_MAPS.value, default=0),
            element_maps=self.dimension_size(DimensionName.NUM_ELEMENT_MAPS.value, default=0),
            edge_maps=self.dimension_size(DimensionName.NUM_EDGE_MAPS.value, default=0),
            face_maps=self.dimension_size(DimensionName.NUM_FACE_MAPS.value, default=0),
        )

    def dimensions(self) -> tuple[str, ...]:
        """Return all NetCDF dimension names."""

        return self._backend.dimensions()

    def variables(self) -> tuple[str, ...]:
        """Return all NetCDF variable names."""

        return self._backend.variables()

    def dimension_size(self, name: str, *, default: int | None = None) -> int:
        """Return a dimension size."""

        value = self._backend.dimension(name, default)
        if value is None:
            raise ExodusLookupError(f"dimension {name!r} not found")
        return int(value)

    def variable(self, name: str, *, default: Any = None, raw: bool = False) -> Any:
        """Return a raw NetCDF variable value."""

        return self._backend.variable(name, default=default, raw=raw)

    def times(self) -> npt.NDArray[np.float64]:
        """Return all simulation time values stored in the database.

        Results are cached after the first call.

        Returns
        -------
        ndarray of float64, shape (n_steps,)
            Monotonically increasing time values, one per output step.
            Returns an empty array if the file has no time steps.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     t = f.times()
        ...     print(t)
        [0.   0.1  0.2  0.5  1.0]
        """

        cached = self._cache.get("times")
        if cached is None:
            values = self._backend.variable(VariableName.TIME.value, default=[])
            cached = np.asarray(values, dtype=np.float64)
            cached.setflags(write=False)
            self._cache["times"] = cached
        return cached

    def coordinate_names(self) -> npt.NDArray[np.str_]:
        """Return the coordinate axis names stored in the file.

        Returns
        -------
        ndarray of str, shape (dimension,)
            Axis labels in file order (e.g. ``["x", "y", "z"]`` for a 3-D
            mesh).  Falls back to ``["X", "Y", "Z"]`` when no names are
            stored.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     print(f.coordinate_names())
        ['x' 'y' 'z']
        """

        default = np.asarray(["X", "Y", "Z"][: self.dimension], dtype=object)
        values = self._backend.variable(VariableName.COORDINATE_NAMES.value, default=default)
        names = _decode_name_table(values, expected_count=self.dimension)
        return np.asarray(names[: self.dimension], dtype=str)

    def coordinates(
        self, *, time: TimeSelector = None, displaced: bool = False
    ) -> npt.NDArray[np.float64]:
        """Return nodal coordinates, optionally displaced at a time step.

        Supports both large-model files (separate ``coordx``/``coordy``/
        ``coordz`` variables, the modern default) and normal-model files (a
        combined 2-D ``coord`` variable with shape ``(num_dim, num_nodes)``),
        matching the ``ex_large_model`` branching in the SEACAS C library
        (``ex_get_coord.c``).

        If ``displaced`` is ``True``, displacement variables are added at the
        selected time step.

        Parameters
        ----------
        time : TimeSelector, optional
            Time step selector used only when ``displaced=True``.  May be a
            float (physical time), an integer step index, or ``None`` to use
            the last available step.
        displaced : bool, optional
            When ``True``, add nodal displacement values (looked up via
            :meth:`displacements`) to the reference coordinates before
            returning.  Default is ``False``.

        Returns
        -------
        ndarray of float64, shape (node_count, dimension)
            Coordinate matrix with one row per node and one column per spatial
            dimension.

        Raises
        ------
        ValueError
            If neither the per-component (``coordx``, …) nor the combined
            ``coord`` variable is found in the file.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     xyz = f.coordinates()
        ...     xyz.shape
        (1024, 3)

        Displaced coordinates at the last time step:

        >>> with ExodusFile.open("results.exo") as f:
        ...     xyz = f.coordinates(displaced=True)
        """

        if self.node_count == 0:
            return np.zeros((0, self.dimension), dtype=np.float64)

        # Try large-model format first (coordx / coordy / coordz).
        coord_names = [ExodusNames.coordinate(i) for i in range(self.dimension)]
        components = [self._backend.variable(name, default=None) for name in coord_names]

        if all(c is not None for c in components):
            coords = np.column_stack(components).astype(np.float64)
        else:
            # Fall back to normal-model combined ``coord`` variable
            # (shape: num_dim x num_nodes, stored row-major).
            combined = self._backend.variable(VariableName.COORDINATES.value, default=None)
            if combined is None:
                raise ValueError(
                    "nodal coordinates not found: neither 'coordx'/'coordy'/'coordz' "
                    "nor the combined 'coord' variable is present in the file"
                )
            # combined shape is (num_dim, num_nodes); transpose to (num_nodes, num_dim)
            coords = np.asarray(combined, dtype=np.float64).T

        if displaced:
            coords = coords + self.displacements(time="last" if time is None else time)

        return coords

    def displacement_variable_names(self) -> tuple[str, ...]:
        """Return the names of nodal displacement result variables.

        Searches the nodal variable list for names matching common patterns
        (``displx``/``disply``/``displz``, ``dispx``/``dispy``/``dispz``,
        ``displ_x``/``displ_y``/``displ_z``).

        Returns
        -------
        tuple of str
            Ordered displacement variable names, one per spatial dimension
            (e.g. ``("DISPLX", "DISPLY", "DISPLZ")`` for a 3-D mesh).
            Returns an empty tuple when no displacement variables are found.

        Raises
        ------
        ValueError
            If displacement-like variable names are found but there is not
            exactly one for each spatial dimension.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     print(f.displacement_variable_names())
        ('DISPLX', 'DISPLY', 'DISPLZ')
        """

        candidates = {
            f"{base}{axis}"
            for base in ("displ", "disp", "displ_")
            for axis in "xyz"[: self.dimension]
        }
        names = self.variable_names(Entity.NODE)
        found = tuple(name for name in names if name.lower() in candidates)

        if not found:
            return ()
        # File order is arbitrary; callers rely on x, y, z order.
        found = tuple(sorted(found, key=lambda name: name[-1].lower()))
        if "".join(name[-1].lower() for name in found) != "xyz"[: self.dimension]:
            raise ValueError("incorrect number of displacement variable names found")

        return found

    def displacements(self, *, time: TimeSelector = None) -> npt.NDArray[np.float64]:
        """Return nodal displacement vectors at a selected time step.

        Parameters
        ----------
        time : TimeSelector, optional
            Time step selector.  May be a float (physical time), an integer
            step index, ``"first"``/``"last"``, or ``None`` for the full time
            history (consistent with :meth:`values`).

        Returns
        -------
        ndarray of float64, shape (node_count, dimension) or (n_steps, node_count, dimension)
            Displacement vectors, one row per node and one column per spatial
            dimension; the full history has a leading time axis.  All zeros
            when no displacement variables are present.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     d = f.displacements(time=0.5)
        ...     d.shape
        (1024, 3)
        """

        names = self.displacement_variable_names()
        if not names:
            if time is None:
                return np.zeros((len(self.times()), self.node_count, self.dimension))
            return np.zeros((self.node_count, self.dimension), dtype=np.float64)

        return np.stack(
            [
                np.asarray(self.values(name, on=Entity.NODE, time=time), dtype=np.float64)
                for name in names
            ],
            axis=-1,
        )

    def ids(self, on: Entity | str) -> npt.NDArray[np.int64]:
        """Return Exodus IDs for a mesh object or map entity.

        For ``"node"`` and ``"element"`` entities the file may store explicit
        node/element maps; if the map variable is absent a contiguous
        ``[1, …, count]`` array is synthesised.  For block and set entities
        the block/set ID arrays are returned.

        Parameters
        ----------
        on : Entity or str
            Entity type.  Accepts :class:`~exodusii.core.entities.Entity`
            values or string aliases such as ``"node"``, ``"element"``,
            ``"element_block"``, ``"node_set"``, etc.

        Returns
        -------
        ndarray of int64
            Array of Exodus IDs for the requested entity type.  Returns an
            empty array when none exist.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     node_ids = f.ids("node")
        ...     elem_ids = f.ids("element")
        """

        ent = entity(on)
        name = ExodusNames.ids(ent)

        default: npt.NDArray[np.int64] | None
        if ent is Entity.NODE:
            default = np.arange(1, self.node_count + 1, dtype=np.int64)
        elif ent is Entity.ELEMENT:
            default = np.arange(1, self.element_count + 1, dtype=np.int64)
        elif ent is Entity.EDGE:
            default = np.arange(1, self.edge_count + 1, dtype=np.int64)
        elif ent is Entity.FACE:
            default = np.arange(1, self.face_count + 1, dtype=np.int64)
        else:
            default = None

        values = self._backend.variable(name, default=default)
        if values is None:
            return np.asarray([], dtype=np.int64)

        return np.asarray(values, dtype=np.int64)

    def element_block_ids(self, *, active_only: bool = False) -> npt.NDArray[np.int64]:
        """Return all element block IDs.

        Parameters
        ----------
        active_only : bool, optional
            When ``True``, return only IDs whose block status flag is
            non-zero.  Default is ``False``.

        Returns
        -------
        ndarray of int64
            Array of element block IDs.  Returns an empty array if no element
            blocks are present.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     print(f.element_block_ids())
        [1 2 3]
        """

        return self.block_ids(Entity.ELEMENT_BLOCK, active_only=active_only)

    def block_ids(self, on: Entity | str, *, active_only: bool = False) -> npt.NDArray[np.int64]:
        """Return block IDs for an element, edge, or face block entity.

        Results are cached after the first call for each entity type.

        Parameters
        ----------
        on : Entity or str
            Block entity type.  Accepts
            :class:`~exodusii.core.entities.Entity` values or string aliases
            such as ``"element_block"``, ``"edge_block"``, ``"face_block"``,
            ``"eb"``, etc.
        active_only : bool, optional
            When ``True``, return only IDs whose block status flag is
            non-zero.  Default is ``False``.

        Returns
        -------
        ndarray of int64
            Array of block IDs in file order.  Returns an empty array if no
            blocks of the requested type exist.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     print(f.block_ids("element_block"))
        [10 20 30]
        """

        spec = block_spec(on)
        cache_key = f"block_ids:{spec.entity.value}"
        ids = self._cache.get(cache_key)
        if ids is None:
            values = self._backend.variable(spec.ids_variable, default=None)
            if values is None:
                ids = np.asarray([], dtype=np.int64)
            else:
                ids = np.asarray(values, dtype=np.int64)
            ids.setflags(write=False)
            self._cache[cache_key] = ids

        if active_only:
            status = self.block_status(spec.entity)
            ids = ids[status.astype(bool)]

        return ids

    def block_status(self, on: Entity | str) -> npt.NDArray[np.int64]:
        """Return block status flags."""

        spec = block_spec(on)
        count = self.dimension_size(spec.count_dimension, default=0)
        values = self._backend.variable(spec.status_variable, default=None)

        if values is None:
            return np.ones(count, dtype=np.int64)

        return np.asarray(values, dtype=np.int64)

    def block_is_active(self, on: Entity | str, block_id: int) -> bool:
        """Return true if a block is active."""

        index = self._block_index(on, block_id)
        status = self.block_status(on)
        if index - 1 >= len(status):
            return False
        return bool(status[index - 1])

    def block(self, on: Entity | str, block_id: int) -> Block:
        """Return metadata for a single block.

        Parameters
        ----------
        on : Entity or str
            Block entity type.  Accepts
            :class:`~exodusii.core.entities.Entity` values or string aliases
            such as ``"element_block"``, ``"edge_block"``, ``"face_block"``.
        block_id : int
            Exodus block ID as stored in the file.

        Returns
        -------
        Block
            A frozen dataclass with the following attributes:

            * ``id`` — the Exodus block ID.
            * ``index`` — one-based position in the file's block list.
            * ``entity`` — normalized :class:`~exodusii.core.entities.Entity`.
            * ``element_type`` — element type string (e.g. ``"HEX8"``).
            * ``count`` — number of elements (or edges/faces) in the block.
            * ``nodes_per_entity`` — nodes per element.
            * ``edges_per_entity`` — edges per element (0 if not stored).
            * ``faces_per_entity`` — faces per element (0 if not stored).
            * ``attributes`` — number of per-element attributes.
            * ``name`` — optional string name.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     b = f.block("element_block", 1)
        ...     print(b.element_type, b.count, b.nodes_per_entity)
        HEX8 512 8
        """

        spec = block_spec(on)
        block_index = self._block_index(spec.entity, block_id)
        conn_name = spec.connectivity_variable(block_index)

        element_type = ""
        # NFACED blocks have no connect%d; the type is on facconn/ebconn.
        for candidate in (
            conn_name,
            spec.face_connectivity_variable(block_index) if spec.face_connectivity_variable else "",
            spec.edge_connectivity_variable(block_index) if spec.edge_connectivity_variable else "",
        ):
            if candidate and self._backend.has_variable(candidate):
                element_type = str(
                    self._backend.variable_attribute(
                        candidate, AttributeName.ELEMENT_TYPE.value, default=""
                    )
                )
                if element_type:
                    break

        attributes = (
            self.dimension_size(spec.attributes_dimension(block_index), default=0)
            if spec.attributes_dimension is not None
            else 0
        )
        edges_per_object = (
            self.dimension_size(spec.edges_per_object_dimension(block_index), default=0)
            if spec.edges_per_object_dimension is not None
            else 0
        )
        faces_per_object = (
            self.dimension_size(spec.faces_per_object_dimension(block_index), default=0)
            if spec.faces_per_object_dimension is not None
            else 0
        )

        return Block(
            id=block_id,
            index=block_index,
            entity=spec.entity,
            element_type=element_type,
            count=self.dimension_size(spec.object_count_dimension(block_index), default=0),
            nodes_per_entity=self.dimension_size(
                spec.nodes_per_object_dimension(block_index), default=0
            ),
            edges_per_entity=edges_per_object,
            faces_per_entity=faces_per_object,
            attributes=attributes,
            name=self._entity_name(spec.entity, block_index),
        )

    def block_connectivity(
        self, on: Entity | str, block_id: int, *, zero_based: bool = False
    ) -> npt.NDArray[np.int64]:
        """Return nodal connectivity for a block.

        Parameters
        ----------
        on : Entity or str
            Block entity type (``"element_block"``, ``"edge_block"``, or
            ``"face_block"``).
        block_id : int
            Exodus block ID as stored in the file.
        zero_based : bool, optional
            When ``True``, subtract 1 from all node indices so that the
            returned array uses 0-based indexing compatible with NumPy array
            indexing.  Default is ``False`` (Exodus 1-based convention).

        Returns
        -------
        ndarray of int64, shape (n_elems, nodes_per_elem)
            Connectivity table.  Each row lists the node IDs (1-based by
            default) for one element.  Returns an empty ``(0, 0)`` array if
            the block has no connectivity data.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     conn = f.block_connectivity("element_block", 1, zero_based=True)
        ...     conn.shape
        (512, 8)
        """

        spec = block_spec(on)
        block_index = self._block_index(spec.entity, block_id)
        values = self._backend.variable(spec.connectivity_variable(block_index), default=None)
        if values is None:
            return np.empty((0, 0), dtype=np.int64)
        array = np.asarray(values, dtype=np.int64)
        return array - 1 if zero_based else array

    def element_edge_connectivity(
        self, block_id: int, *, zero_based: bool = False
    ) -> npt.NDArray[np.int64] | None:
        """Return element-to-edge connectivity for an element block."""

        spec = block_spec(Entity.ELEMENT_BLOCK)
        block_index = self._block_index(Entity.ELEMENT_BLOCK, block_id)

        if spec.edge_connectivity_variable is None:
            return None

        name = spec.edge_connectivity_variable(block_index)
        values = self._backend.variable(name, default=None)
        if values is None:
            return None

        array = np.asarray(values, dtype=np.int64)
        return array - 1 if zero_based else array

    def element_face_connectivity(
        self, block_id: int, *, zero_based: bool = False
    ) -> npt.NDArray[np.int64] | None:
        """Return element-to-face connectivity for an element block."""

        spec = block_spec(Entity.ELEMENT_BLOCK)
        block_index = self._block_index(Entity.ELEMENT_BLOCK, block_id)

        if spec.face_connectivity_variable is None:
            return None

        name = spec.face_connectivity_variable(block_index)
        values = self._backend.variable(name, default=None)
        if values is None:
            return None

        array = np.asarray(values, dtype=np.int64)
        return array - 1 if zero_based else array

    def node_set_ids(self, *, active_only: bool = False) -> npt.NDArray[np.int64]:
        """Return all node set IDs.

        Parameters
        ----------
        active_only : bool, optional
            When ``True``, return only IDs whose status flag is non-zero.
            Default is ``False``.

        Returns
        -------
        ndarray of int64
            Array of node set IDs.  Returns an empty array if none exist.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     print(f.node_set_ids())
        [1 2]
        """

        return self.set_ids(Entity.NODE_SET, active_only=active_only)

    def side_set_ids(self, *, active_only: bool = False) -> npt.NDArray[np.int64]:
        """Return all side set IDs.

        Parameters
        ----------
        active_only : bool, optional
            When ``True``, return only IDs whose status flag is non-zero.
            Default is ``False``.

        Returns
        -------
        ndarray of int64
            Array of side set IDs.  Returns an empty array if none exist.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     print(f.side_set_ids())
        [10 20]
        """

        return self.set_ids(Entity.SIDE_SET, active_only=active_only)

    def edge_set_ids(self, *, active_only: bool = False) -> npt.NDArray[np.int64]:
        """Return all edge set IDs."""

        return self.set_ids(Entity.EDGE_SET, active_only=active_only)

    def face_set_ids(self, *, active_only: bool = False) -> npt.NDArray[np.int64]:
        """Return all face set IDs."""

        return self.set_ids(Entity.FACE_SET, active_only=active_only)

    def element_set_ids(self, *, active_only: bool = False) -> npt.NDArray[np.int64]:
        """Return all element set IDs."""

        return self.set_ids(Entity.ELEMENT_SET, active_only=active_only)

    def element_block(self, block_id: int) -> Block:
        """Return metadata for an element block.

        Parameters
        ----------
        block_id : int
            Exodus element block ID.

        Returns
        -------
        Block
            Metadata dataclass; see :meth:`block` for field descriptions.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     b = f.element_block(1)
        ...     print(b.element_type, b.count)
        HEX8 512
        """

        return self.block(Entity.ELEMENT_BLOCK, block_id)

    def edge_block(self, block_id: int) -> Block:
        """Return metadata for an edge block.

        Parameters
        ----------
        block_id : int
            Exodus edge block ID.

        Returns
        -------
        Block
            Metadata dataclass; see :meth:`block` for field descriptions.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     b = f.edge_block(1)
        ...     print(b.count)
        128
        """

        return self.block(Entity.EDGE_BLOCK, block_id)

    def face_block(self, block_id: int) -> Block:
        """Return metadata for a face block.

        Parameters
        ----------
        block_id : int
            Exodus face block ID.

        Returns
        -------
        Block
            Metadata dataclass; see :meth:`block` for field descriptions.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     b = f.face_block(1)
        ...     print(b.count)
        256
        """

        return self.block(Entity.FACE_BLOCK, block_id)

    def element_connectivity(
        self, block_id: int, *, zero_based: bool = False
    ) -> npt.NDArray[np.int64]:
        """Return the nodal connectivity table for an element block.

        Parameters
        ----------
        block_id : int
            Exodus element block ID.
        zero_based : bool, optional
            When ``True``, node indices are shifted to 0-based so the array
            can be used directly as NumPy indices.  Default is ``False``
            (Exodus 1-based convention).

        Returns
        -------
        ndarray of int64, shape (n_elems, nodes_per_elem)
            Connectivity table; each row contains the node IDs of one element.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     conn = f.element_connectivity(1, zero_based=True)
        ...     print(conn.shape)
        (512, 8)
        """

        return self.block_connectivity(Entity.ELEMENT_BLOCK, block_id, zero_based=zero_based)

    def edge_connectivity(
        self, block_id: int, *, zero_based: bool = False
    ) -> npt.NDArray[np.int64]:
        """Return edge-block nodal connectivity."""

        return self.block_connectivity(Entity.EDGE_BLOCK, block_id, zero_based=zero_based)

    def face_connectivity(
        self, block_id: int, *, zero_based: bool = False
    ) -> npt.NDArray[np.int64]:
        """Return face-block nodal connectivity."""

        return self.block_connectivity(Entity.FACE_BLOCK, block_id, zero_based=zero_based)

    def node_set(self, set_id: int) -> SetInfo:
        """Return metadata and entries for a node set.

        Parameters
        ----------
        set_id : int
            Exodus node set ID.

        Returns
        -------
        SetInfo
            Frozen dataclass with the following useful attributes:

            * ``nodes`` — ``int64`` array of node IDs belonging to the set.
            * ``dist_facts`` — ``float64`` distribution factor array, or
              ``None`` if no distribution factors are stored.
            * ``count`` — number of nodes.
            * ``name`` — optional string name of the set.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     ns = f.node_set(1)
        ...     print(ns.nodes[:5])
        [3 7 12 18 25]
        """

        return self.set(Entity.NODE_SET, set_id)

    def side_set(self, set_id: int) -> SetInfo:
        """Return metadata and entries for a side set.

        Parameters
        ----------
        set_id : int
            Exodus side set ID.

        Returns
        -------
        SetInfo
            Frozen dataclass with the following useful attributes:

            * ``elems`` — ``int64`` array of element IDs for each side.
            * ``sides`` — ``int64`` array of local side numbers (one per
              entry in ``elems``).
            * ``dist_facts`` — ``float64`` distribution factor array, or
              ``None`` if absent.
            * ``count`` — number of sides.
            * ``name`` — optional string name of the set.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     ss = f.side_set(10)
        ...     print(ss.elems[:3], ss.sides[:3])
        [5 6 7] [2 2 3]
        """

        return self.set(Entity.SIDE_SET, set_id)

    def edge_set(self, set_id: int) -> SetInfo:
        """Return edge-set metadata and entries."""

        return self.set(Entity.EDGE_SET, set_id)

    def face_set(self, set_id: int) -> SetInfo:
        """Return face-set metadata and entries."""

        return self.set(Entity.FACE_SET, set_id)

    def element_set(self, set_id: int) -> SetInfo:
        """Return element-set metadata and entries."""

        return self.set(Entity.ELEMENT_SET, set_id)

    def edge_block_ids(self, *, active_only: bool = False) -> npt.NDArray[np.int64]:
        """Return all edge block IDs.

        Parameters
        ----------
        active_only : bool, optional
            When ``True``, return only IDs whose status flag is non-zero.
            Default is ``False``.

        Returns
        -------
        ndarray of int64
            Array of edge block IDs.  Returns an empty array if none exist.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     print(f.edge_block_ids())
        [1]
        """

        return self.block_ids(Entity.EDGE_BLOCK, active_only=active_only)

    def face_block_ids(self, *, active_only: bool = False) -> npt.NDArray[np.int64]:
        """Return all face block IDs.

        Parameters
        ----------
        active_only : bool, optional
            When ``True``, return only IDs whose status flag is non-zero.
            Default is ``False``.

        Returns
        -------
        ndarray of int64
            Array of face block IDs.  Returns an empty array if none exist.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     print(f.face_block_ids())
        [1]
        """

        return self.block_ids(Entity.FACE_BLOCK, active_only=active_only)

    def property_names(self, on: Entity | str) -> tuple[str, ...]:
        """Return the names of user-defined properties for a block or set.

        Properties are integer scalars attached to each block or set and are
        accessed by name.  The first property is always ``"ID"`` (the Exodus
        ID itself).

        Parameters
        ----------
        on : Entity or str
            Block or set entity type.  Must be a block (``"element_block"``,
            ``"edge_block"``, ``"face_block"``) or set (``"node_set"``,
            ``"side_set"``, etc.) entity.

        Returns
        -------
        tuple of str
            Property names in file order.  Returns an empty tuple when no
            property variables are found or the entity type does not support
            properties.

        Raises
        ------
        ExodusInvalidEntityError
            If *on* is not a block or set entity type.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     print(f.property_names("element_block"))
        ('ID', 'MATL', 'REGION')
        """

        ent = entity(on)

        property_factory = None

        if ent.is_block:
            block_schema = block_spec(ent)
            property_factory = block_schema.property_variable
        elif ent.is_set:
            set_schema = set_spec(ent)
            property_factory = set_schema.property_variable
        else:
            raise ExodusInvalidEntityError(f"{ent.value!r} does not have properties")

        if property_factory is None:
            return ()

        names: list[str] = []
        index = 1
        while True:
            variable_name = property_factory(index)
            if not self._backend.has_variable(variable_name):
                break
            name = self._backend.variable_attribute(
                variable_name, AttributeName.PROPERTY_NAME.value, default=""
            )
            names.append(str(name))
            index += 1

        if names and not names[0]:
            names[0] = "ID"

        return tuple(names)

    def property_values(self, on: Entity | str, name: str) -> npt.NDArray[np.int64]:
        """Return all values for a named property across all blocks or sets.

        Parameters
        ----------
        on : Entity or str
            Block or set entity type.
        name : str
            Property name (case-insensitive).

        Returns
        -------
        ndarray of int64
            One value per block (or set), in file order.

        Raises
        ------
        ExodusInvalidEntityError
            If *on* is not a block or set entity.
        ExodusLookupError
            If *name* does not match any property name.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     print(f.property_values("element_block", "MATL"))
        [101 102 102]
        """

        ent = entity(on)
        property_index = self._property_index(ent, name)

        if ent.is_block:
            block_schema = block_spec(ent)
            property_factory = block_schema.property_variable
        elif ent.is_set:
            set_schema = set_spec(ent)
            property_factory = set_schema.property_variable
        else:
            raise ExodusInvalidEntityError(f"{ent.value!r} does not have properties")

        if property_factory is None:
            raise ExodusInvalidEntityError(f"{ent.value!r} does not have properties")

        variable_name = property_factory(property_index)
        return np.asarray(self._backend.variable(variable_name, default=[]), dtype=np.int64)

    def property_value(self, on: Entity | str, id_value: int, name: str) -> int:
        """Return the value of a named property for a single block or set ID.

        Parameters
        ----------
        on : Entity or str
            Block or set entity type.
        id_value : int
            Exodus block or set ID.
        name : str
            Property name (case-insensitive).

        Returns
        -------
        int
            The integer property value for the specified block/set ID.

        Raises
        ------
        ExodusInvalidEntityError
            If *on* is not a block or set entity.
        ExodusLookupError
            If *name* or *id_value* is not found.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     matl = f.property_value("element_block", 1, "MATL")
        ...     print(matl)
        101
        """

        ent = entity(on)
        values = self.property_values(ent, name)

        if ent.is_block:
            index = self._block_index(ent, id_value)
        elif ent.is_set:
            index = self._set_index(ent, id_value)
        else:
            raise ExodusInvalidEntityError(f"{ent.value!r} does not have properties")

        return int(values[index - 1])

    def _property_index(self, ent: Entity, name: str) -> int:
        requested = name.strip().lower()
        for index, property_name in enumerate(self.property_names(ent), start=1):
            if property_name.strip().lower() == requested:
                return index

        raise ExodusLookupError(f"property {name!r} not found for {ent.value}")

    def variable_names(self, on: Entity | str) -> tuple[str, ...]:
        """Return result variable names for a given entity location.

        Parameters
        ----------
        on : Entity or str
            Entity location.  Must be a variable location: ``"global"``,
            ``"node"``, ``"element"``, ``"edge"``, ``"face"``,
            ``"node_set"``, ``"side_set"``, ``"edge_set"``, ``"face_set"``,
            or ``"element_set"``.

        Returns
        -------
        tuple of str
            Variable names in file order, empty strings stripped.  Returns an
            empty tuple when no variables of that type exist.

        Raises
        ------
        ExodusInvalidEntityError
            If *on* is not a valid variable location.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     print(f.variable_names("node"))
        ('temperature', 'pressure', 'DISPLX', 'DISPLY', 'DISPLZ')
        """

        ent = entity(on)
        if not ent.is_variable_location:
            raise ExodusInvalidEntityError(f"{ent.value!r} is not a variable location")

        cache_key = f"variable_names:{ent.value}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        spec = variable_spec(ent)
        expected_count = self.dimension_size(spec.count_dimension, default=0)
        if expected_count == 0:
            self._cache[cache_key] = ()
            return ()

        result = tuple(name for name in self._variable_name_table(ent) if name)
        self._cache[cache_key] = result
        return result

    def _variable_name_table(self, ent: Entity) -> tuple[str, ...]:
        """Return the full ``name_*_var`` table, including blank slots.

        Positions in this table are the on-disk (1-based) variable indices, so
        index lookups must use it rather than :meth:`variable_names`, which
        omits blank names.
        """

        cache_key = f"variable_name_table:{ent.value}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        spec = variable_spec(ent)
        expected_count = self.dimension_size(spec.count_dimension, default=0)
        if expected_count == 0:
            result: tuple[str, ...] = ()
        else:
            values = self._backend.variable(spec.names_variable, default=[])
            result = _decode_name_table(values, expected_count=expected_count)
        self._cache[cache_key] = result
        return result

    def variable_truth_table(
        self, on: Entity | str, *, id: int | None = None
    ) -> npt.NDArray[np.int64] | None:
        """Return the variable truth table for block or set result variables.

        When no explicit truth table is stored in the file, the table is
        derived dynamically by probing whether each per-block/set result
        variable exists in the NetCDF file — matching the behaviour of
        ``ex_get_truth_table`` in the SEACAS C library
        (``ex_get_truth_table.c:162-178``).

        Returns ``None`` only when the entity type does not support a truth
        table (e.g. ``Entity.GLOBAL``).

        Parameters
        ----------
        on : Entity or str
            Block or set variable location (e.g. ``"element"``,
            ``"node_set"``).
        id : int, optional
            When provided, return only the single row of the truth table
            corresponding to the block or set with this Exodus ID.  When
            omitted the full 2-D table is returned.

        Returns
        -------
        ndarray of int64 or None
            * Full table: shape ``(n_blocks_or_sets, n_vars)``, values 0 or 1.
            * Single row (when *id* is given): shape ``(n_vars,)``.
            * ``None`` when the entity type has no truth table.

        Examples
        --------
        Return the full element truth table:

        >>> with ExodusFile.open("results.exo") as f:
        ...     tt = f.variable_truth_table("element")
        ...     print(tt.shape)
        (3, 5)

        Return the row for a single element block:

        >>> with ExodusFile.open("results.exo") as f:
        ...     row = f.variable_truth_table("element", id=2)
        ...     print(row)
        [1 1 0 1 1]
        """

        ent = entity(on)
        spec = variable_spec(ent)
        if spec.truth_table_variable is None:
            return None

        table = self._backend.variable(spec.truth_table_variable, default=None)
        if table is not None:
            array = np.asarray(table, dtype=np.int64)
        else:
            # Derive dynamically: probe whether vals_*_varN*M exists for every
            # (variable_index, location_index) pair — mirrors ex_get_truth_table.c.
            arr = self._derive_truth_table(spec)
            if arr is None:
                return None
            array = arr

        if id is None:
            return array

        if spec.location_entity is None:
            return array

        if spec.location_entity.is_block:
            index = self._block_index(spec.location_entity, id)
        elif spec.location_entity.is_set:
            index = self._set_index(spec.location_entity, id)
        else:
            return array

        return array[index - 1]

    def _derive_truth_table(self, spec: VariableSpec) -> npt.NDArray[np.int64] | None:
        """Derive truth table by probing per-block/set variable existence.

        Reproduces the dynamic derivation in ``ex_get_truth_table.c`` when no
        explicit truth table variable is stored.  Returns a ``(num_loc, num_var)``
        int64 array, or ``None`` if there are no variables of this type.
        """
        num_var = self.dimension_size(spec.count_dimension, default=0)
        if num_var == 0:
            return None

        if spec.location_entity is None:
            return None

        if spec.location_entity.is_block:
            ids = self.block_ids(spec.location_entity)
        elif spec.location_entity.is_set:
            ids = self.set_ids(spec.location_entity)
        else:
            return None

        num_loc = len(ids)
        if num_loc == 0:
            return None

        table = np.zeros((num_loc, num_var), dtype=np.int64)
        for loc_idx in range(num_loc):
            for var_idx in range(num_var):
                # variable_index and location_index are both 1-based
                nc_var = spec.values_variable(var_idx + 1, loc_idx + 1)
                if self._backend.has_variable(nc_var):
                    table[loc_idx, var_idx] = 1

        return table

    def values(
        self,
        name: str,
        *,
        on: Entity | str,
        time: TimeSelector = None,
        block: int | None = None,
        block_id: int | None = None,
        set_id: int | None = None,
        fill: float = np.nan,
    ) -> npt.NDArray[np.float64]:
        """Return result variable values for any entity location.

        This is the primary method for reading simulation output.  It
        dispatches to the appropriate internal reader based on *on* and
        returns either a full time history or a snapshot at a single step.

        Parameters
        ----------
        name : str
            Variable name as it appears in the file (case-insensitive lookup
            is attempted after an exact-match failure).
        on : Entity or str
            Entity location.  Accepted values: ``"global"``, ``"node"``,
            ``"element"``, ``"edge"``, ``"face"``, ``"node_set"``,
            ``"side_set"``, ``"edge_set"``, ``"face_set"``,
            ``"element_set"``.
        time : TimeSelector, optional
            Time step selector.  May be:

            * ``None`` (default) — return values for **all** time steps.
            * A ``float`` — select the step whose time is nearest to this
              physical value.
            * An ``int`` — select by 0-based step index.
        block_id : int, optional
            For element/edge/face variables, restrict output to a single
            block with this Exodus ID.  When omitted, values from all blocks
            are concatenated along the entity axis.
        block : int, optional
            Alias for *block_id*.  If both are supplied, *block_id* takes
            precedence.
        set_id : int, optional
            For set variables (node set, side set, etc.), restrict output to
            a single set with this Exodus ID.  When omitted, values from all
            sets are concatenated.
        fill : float, optional
            Value returned for blocks/sets where the variable is not stored
            (truth-table entry 0).  Default ``nan``.

        Returns
        -------
        ndarray of float64
            Shape depends on the combination of arguments:

            * **Global** — ``(n_steps,)`` (full history) or scalar-like
              ``(1,)`` / ``float`` (single step).
            * **Nodal / per-block / per-set with** ``time=None`` —
              ``(n_steps, n_entities)`` where *n_entities* is the node count,
              per-block element count, or set entry count.
            * **Nodal / per-block / per-set at a single time** —
              ``(n_entities,)``.
            * **Multi-block concatenation** (no *block_id*) with
              ``time=None`` — ``(n_steps, total_entities)``.
            * **Multi-block concatenation** at a single time —
              ``(total_entities,)``.

        Notes
        -----
        *block* is a historical alias for *block_id*; new code should prefer
        *block_id*.  All parameters after *name* are keyword-only.

        Raises
        ------
        ExodusLookupError
            If *name* is not found in the variable list for *on*.
        NotImplementedError
            If values for the requested entity type are not yet implemented.

        Examples
        --------
        Global variable — full history:

        >>> with ExodusFile.open("results.exo") as f:
        ...     ke = f.values("kinetic_energy", on="global")
        ...     ke.shape
        (50,)

        Nodal temperature at a specific time:

        >>> with ExodusFile.open("results.exo") as f:
        ...     temp = f.values("temperature", on="node", time=0.5)
        ...     temp.shape
        (1024,)

        Element stress in a single block, full history:

        >>> with ExodusFile.open("results.exo") as f:
        ...     sig = f.values("stress_xx", on="element", block_id=1)
        ...     sig.shape
        (50, 512)

        Element stress concatenated across all blocks at time 1.0:

        >>> with ExodusFile.open("results.exo") as f:
        ...     sig = f.values("stress_xx", on="element", time=1.0)
        ...     sig.shape
        (2048,)

        Node-set variable at a single time step:

        >>> with ExodusFile.open("results.exo") as f:
        ...     flux = f.values("heat_flux", on="node_set", set_id=1, time=0.1)
        ...     flux.shape
        (64,)
        """

        ent = entity(on)

        if ent is Entity.GLOBAL:
            return self._global_values(name, time=time)
        if ent is Entity.NODE:
            return self._node_values(name, time=time)
        if ent in {Entity.ELEMENT, Entity.EDGE, Entity.FACE}:
            return self._object_block_values(
                name,
                on=ent,
                time=time,
                block_id=block_id if block_id is not None else block,
                fill=fill,
            )
        if ent in {
            Entity.NODE_SET,
            Entity.SIDE_SET,
            Entity.EDGE_SET,
            Entity.FACE_SET,
            Entity.ELEMENT_SET,
        }:
            return self._set_values(name, on=ent, time=time, set_id=set_id, fill=fill)

        raise NotImplementedError(f"values for {ent.value!r} are not implemented yet")

    def region_stats(
        self,
        name: str,
        *,
        on: Entity | str = "element",
        block_id: int | None = None,
        blocks: str | None = None,
        region: Any,
        where: str | None = None,
        reduce: list[str] | str,
        time: TimeSelector | list[Any] | str = None,
        symmetry_factor: float = 1.0,
    ) -> Any:
        """Compute statistics of a result variable inside a geometric region.

        This is the primary convenience method for spatial reduction.  It
        computes element centroids, applies the region predicate, optionally
        applies a field-threshold predicate (*where*), and reduces the target
        variable with one or more aggregation functions.

        Parameters
        ----------
        name : str
            Result variable name (element variable recommended).
        on : Entity or str, optional
            Entity location.  Currently ``"element"`` is fully supported.
            Default ``"element"``.
        block_id : int or None, optional
            Restrict to one element block.  Mutually exclusive with *blocks*.
        blocks : str or None, optional
            Multi-block mode.  ``"auto"`` selects only non-empty blocks that
            define *name* (the natural "target material" for Alegra
            multi-material output).  ``"all"`` or ``None`` (default) selects
            all non-empty blocks.  Mutually exclusive with *block_id*.
        region : Region
            Geometric region implementing ``region.contains(points)``.
            Typical choices: :class:`~exodusii.mesh.regions.Cylinder`,
            :class:`~exodusii.mesh.regions.Sphere`,
            :class:`~exodusii.mesh.regions.Rectangle`.
        where : str or None, optional
            Optional field-threshold predicate in ``"VARNAME OP VALUE"`` form,
            e.g. ``"EQPS_2 > 1.0"``.  AND-ed with the region mask.
        reduce : str or list of str
            One or more of ``"mean"``, ``"max"``, ``"min"``, ``"sum"``,
            ``"count"``, ``"std"``.
        time : TimeSelector or list[TimeSelector] or 'all', optional
            * ``None`` — last available step; returns :class:`RegionStatsResult`.
            * ``'all'`` — every step; returns :class:`RegionStatsHistory`.
            * A ``list`` — those specific steps; returns
              :class:`RegionStatsHistory`.
            * Any other single selector — that step; returns
              :class:`RegionStatsResult`.
        symmetry_factor : float, optional
            Scale factor applied to extensive reducers (``"sum"``,
            ``"count"``).  Default ``1.0``.

        Returns
        -------
        RegionStatsResult
            Frozen dataclass with ``stats``, ``count_selected``,
            ``count_total``, ``blocks_used``, ``time_index``, ``time_value``,
            and ``symmetry_factor`` fields.

        Examples
        --------
        Single block:

        >>> from exodusii.mesh import Cylinder
        >>> with ExodusFile.open("results.exo") as f:
        ...     cyl = Cylinder([0, 0, 0], [0.05, 0, 0], radius=0.013)
        ...     r = f.region_stats("YIELD_STRESS_2", block_id=3, region=cyl,
        ...                        where="EQPS_2 > 1.0", reduce=["mean", "max"],
        ...                        time="last")
        ...     print(r.stats["mean"], r.count_selected)

        Target-material only (auto-selects blocks that define the variable):

        >>> with ExodusFile.open("results.exo") as f:
        ...     r = f.region_stats("YIELD_STRESS_2", blocks="auto", region=cyl,
        ...                        reduce="mean", time="last")
        ...     print(r.blocks_used)
        """
        from exodusii.api.region_reduce import region_stats as _region_stats

        return _region_stats(
            self,
            name,
            on=str(entity(on)),
            block_id=block_id,
            blocks=blocks,
            region=region,
            where=where,
            reduce=reduce,
            time=time,
            symmetry_factor=symmetry_factor,
        )

    def region_mass(
        self,
        *,
        block_id: int | None = None,
        region: Any,
        density_name: str = "DENSITY",
        volfrac_name: str | None = None,
        where: str | None = None,
        time: TimeSelector = None,
        symmetry_factor: float = 1.0,
    ) -> Any:
        """Compute the mass of material inside a geometric region.

        Mass is computed as::

            mass = symmetry_factor * sum(|vol_i| * density_i [* volfrac_i])

        for all elements whose centroid lies inside *region* (and that satisfy
        the optional *where* predicate).

        Parameters
        ----------
        block_id : int or None, optional
            Element block ID.  ``None`` (default) sums over every block that
            stores the density (and volume fraction).
        region : Region
            Geometric region predicate.
        density_name : str, optional
            Element density variable name.  Default ``"DENSITY"``.
        volfrac_name : str or None, optional
            Optional volume-fraction variable name (e.g. ``"VOLFRC_2"``).
        where : str or None, optional
            Optional field-threshold predicate, e.g. ``"EQPS_2 > 1.0"``.
        time : TimeSelector, optional
            Time step selector.  ``None`` selects the last available step.
        symmetry_factor : float, optional
            Symmetry scaling factor.  For a quarter-symmetry model use
            ``symmetry_factor=4.0``.  Default ``1.0``.

        Returns
        -------
        RegionMassResult
            Frozen dataclass with ``mass``, ``count_selected``,
            ``count_total``, ``time_index``, ``time_value``, and
            ``symmetry_factor`` fields.

        Examples
        --------
        >>> from exodusii.mesh import Cylinder
        >>> with ExodusFile.open("results.exo") as f:
        ...     cyl = Cylinder([0, 0, 0], [0.05, 0, 0], radius=0.013)
        ...     result = f.region_mass(block_id=3, region=cyl,
        ...                            density_name="DENSITY",
        ...                            volfrac_name="VOLFRC_2",
        ...                            time="last",
        ...                            symmetry_factor=4.0)
        ...     print(result.mass)
        """
        from exodusii.api.region_reduce import region_mass as _region_mass

        return _region_mass(
            self,
            block_id=block_id,
            region=region,
            density_name=density_name,
            volfrac_name=volfrac_name,
            where=where,
            time=time,
            symmetry_factor=symmetry_factor,
        )

    def tracer_ids(self, *, id_variable: str = "ID") -> npt.NDArray[np.int64]:
        """Return the tracer IDs stored as a nodal variable.

        Tracer files produced by Alegra typically store tracer particles as
        ``SPHERE`` element-block nodes with an ``ID`` nodal variable whose
        values are the user-assigned integer tracer IDs.  This method reads
        that variable at the first time step (IDs are constant across time)
        and returns them as a sorted ``int64`` array.

        Parameters
        ----------
        id_variable : str, optional
            Name of the nodal variable holding tracer IDs.  Default ``"ID"``.

        Returns
        -------
        ndarray of int64
            Sorted tracer IDs, shape ``(n_tracers,)``.

        Raises
        ------
        ExodusLookupError
            If *id_variable* is not found in the nodal variable list.

        Examples
        --------
        >>> with ExodusFile.open("tracers.exo") as tr:
        ...     ids = tr.tracer_ids()
        ...     print(ids)
        [11 12 13 14 21 22 23]
        """
        raw = np.asarray(self.values(id_variable, on="node", time=0), dtype=np.float64)
        return np.sort(raw.astype(np.int64))

    def tracer(
        self,
        name: str,
        *,
        ids: list[int] | npt.ArrayLike | None = None,
        time: TimeSelector = None,
        id_variable: str = "ID",
    ) -> dict[int, npt.NDArray[np.float64] | float]:
        """Return values of a nodal variable keyed by tracer ID.

        Reads the ``id_variable`` nodal variable to build a positional
        index → tracer-ID mapping, then extracts *name* values for each
        requested ID.

        Parameters
        ----------
        name : str
            Name of the nodal variable to extract (e.g. ``"VELX"``).
        ids : array_like of int or None, optional
            Tracer IDs to return.  When ``None`` all tracers are returned.
            Raises :exc:`~exodusii.core.errors.ExodusLookupError` if any
            requested ID is not present.
        time : TimeSelector, optional
            Time step selector.  ``None`` returns the full time history
            for each tracer as a 1-D array; a single selector returns a
            scalar float per tracer.
        id_variable : str, optional
            Name of the nodal variable holding tracer IDs.  Default ``"ID"``.

        Returns
        -------
        dict[int, ndarray or float]
            Mapping from tracer ID (int) to:

            * ``ndarray`` of shape ``(n_steps,)`` when *time* is ``None``
              (full history).
            * ``float`` when *time* is a single step selector.

        Raises
        ------
        ExodusLookupError
            If *id_variable* is not found, or any requested ID is absent.

        Examples
        --------
        Velocity at the last step for three specific tracers:

        >>> with ExodusFile.open("tracers.exo") as tr:
        ...     vel = tr.tracer("VELX", ids=[21, 22, 23], time="last")
        ...     print(vel[21])

        Full time histories for all tracers:

        >>> with ExodusFile.open("tracers.exo") as tr:
        ...     histories = tr.tracer("VELX")
        ...     for tid, arr in histories.items():
        ...         print(tid, arr.shape)
        """
        # Read IDs at time 0 (constant across time)
        raw_ids = np.asarray(self.values(id_variable, on="node", time=0), dtype=np.float64)
        int_ids = raw_ids.astype(np.int64)

        # Build mapping: tracer_id → 0-based node index
        id_to_index: dict[int, int] = {int(tid): i for i, tid in enumerate(int_ids)}

        # Determine which IDs to return
        if ids is None:
            requested = sorted(id_to_index.keys())
        else:
            requested = [int(i) for i in np.asarray(ids, dtype=np.int64).ravel()]
            missing = [i for i in requested if i not in id_to_index]
            if missing:
                available = sorted(id_to_index.keys())
                raise ExodusLookupError(
                    f"tracer IDs not found: {missing}; available IDs: {available}"
                )

        # Read the full variable array then slice per-tracer
        all_values = np.asarray(self.values(name, on="node", time=time), dtype=np.float64)

        result: dict[int, npt.NDArray[np.float64] | float] = {}
        if all_values.ndim == 1:
            # Single time step → scalar per tracer
            for tid in requested:
                result[tid] = float(all_values[id_to_index[tid]])
        else:
            # Full history → shape (n_steps, n_nodes); extract column per tracer
            for tid in requested:
                result[tid] = all_values[:, id_to_index[tid]]

        return result

    def attribute_names(self, on: Entity | str, block_id: int) -> tuple[str, ...]:
        """Return the names of per-element attributes for a block.

        Parameters
        ----------
        on : Entity or str
            Block entity type (``"element_block"``, ``"edge_block"``, or
            ``"face_block"``).
        block_id : int
            Exodus block ID.

        Returns
        -------
        tuple of str
            Attribute names in file order, empty strings omitted.  Returns an
            empty tuple when no attribute name variable is present or the
            block has no attributes.

        Raises
        ------
        ExodusInvalidEntityError
            If *on* is not a block entity.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     print(f.attribute_names("element_block", 1))
        ('density', 'youngs_modulus')
        """

        ent = entity(on)
        if not ent.is_block:
            raise ExodusInvalidEntityError(f"{ent.value!r} is not a block entity")

        return tuple(name for name in self._attribute_name_table(ent, block_id) if name)

    def _attribute_name_table(self, on: Entity | str, block_id: int) -> tuple[str, ...]:
        """Return all attribute names for a block, including blank slots.

        Positions in this table are the attribute column indices.
        """

        ent = entity(on)
        spec = block_spec(ent)
        if spec.attribute_names_variable is None:
            return ()

        block_index = self._block_index(ent, block_id)
        values = self._backend.variable(spec.attribute_names_variable(block_index), default=None)
        if values is None:
            return ()

        expected = self.dimension_size(
            spec.attributes_dimension(block_index) if spec.attributes_dimension is not None else "",
            default=0,
        )
        if expected == 0:
            return ()

        return _decode_name_table(values, expected_count=expected)

    def attributes(self, on: Entity | str, block_id: int) -> npt.NDArray[np.float64] | None:
        """Return all per-element attributes for a block as a 2-D array.

        Parameters
        ----------
        on : Entity or str
            Block entity type (``"element_block"``, ``"edge_block"``, or
            ``"face_block"``).
        block_id : int
            Exodus block ID.

        Returns
        -------
        ndarray of float64, shape (entity_count, attribute_count) or None
            Attribute matrix where rows correspond to elements (or
            edges/faces) and columns correspond to named attributes.  Returns
            ``None`` when the block has no attribute data.

        Raises
        ------
        ExodusInvalidEntityError
            If *on* is not a block entity.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     attrs = f.attributes("element_block", 1)
        ...     attrs.shape
        (512, 2)
        """

        ent = entity(on)
        if not ent.is_block:
            raise ExodusInvalidEntityError(f"{ent.value!r} is not a block entity")

        spec = block_spec(ent)
        if spec.attributes_variable is None:
            return None

        block_index = self._block_index(ent, block_id)
        values = self._backend.variable(spec.attributes_variable(block_index), default=None)
        if values is None:
            return None

        return np.asarray(values, dtype=np.float64)

    def attribute_values(
        self, on: Entity | str, block_id: int, name: str
    ) -> npt.NDArray[np.float64]:
        """Return the values of a single named attribute for all elements in a block.

        Parameters
        ----------
        on : Entity or str
            Block entity type.
        block_id : int
            Exodus block ID.
        name : str
            Attribute name (case-insensitive).

        Returns
        -------
        ndarray of float64, shape (entity_count,)
            One value per element (or edge/face) in the block.

        Raises
        ------
        ExodusLookupError
            If *name* does not match any attribute name for the block.

        Examples
        --------
        >>> with ExodusFile.open("results.exo") as f:
        ...     rho = f.attribute_values("element_block", 1, "density")
        ...     rho.shape
        (512,)
        """

        names = self._attribute_name_table(on, block_id)
        requested = name.lower()

        for index, attr_name in enumerate(names):
            if attr_name and attr_name.lower() == requested:
                attrs = self.attributes(on, block_id)
                if attrs is None:
                    return np.asarray([], dtype=np.float64)
                return np.asarray(attrs[:, index], dtype=np.float64)

        raise ExodusLookupError(f"attribute {name!r} not found")

    def _object_block_values(
        self,
        name: str,
        *,
        on: Entity,
        time: TimeSelector = None,
        block_id: int | None = None,
        fill: float = np.nan,
    ) -> npt.NDArray[np.float64]:
        spec = variable_spec(on)
        variable_index = self._variable_index(on, name)

        if spec.location_entity is None:
            raise ExodusInvalidEntityError(f"{on.value!r} does not have block variable locations")

        if block_id is None:
            block_ids = self.block_ids(spec.location_entity)
            chunks = [
                self._object_block_values(
                    name, on=on, time=time, block_id=int(current_id), fill=fill
                )
                for current_id in block_ids
            ]
            if not chunks:
                return np.asarray([], dtype=np.float64)
            return np.concatenate(chunks, axis=0 if time is not None else 1)

        block_index = self._block_index(spec.location_entity, block_id)
        variable_name = variable_value_name(on, variable_index, block_index)
        values = self._read_history(variable_name, time)

        if values is None:
            count = self.block(spec.location_entity, block_id).count
            if time is None:
                return np.full((len(self.times()), count), fill, dtype=np.float64)
            return np.full(count, fill, dtype=np.float64)

        return np.asarray(values, dtype=np.float64)

    def _set_values(
        self,
        name: str,
        *,
        on: Entity,
        time: TimeSelector = None,
        set_id: int | None = None,
        fill: float = np.nan,
    ) -> npt.NDArray[np.float64]:
        spec = variable_spec(on)
        variable_index = self._variable_index(on, name)

        if spec.location_entity is None:
            raise ExodusInvalidEntityError(f"{on.value!r} does not have set variable locations")

        if set_id is None:
            set_ids = self.set_ids(spec.location_entity)
            chunks = [
                self._set_values(name, on=on, time=time, set_id=int(current_id), fill=fill)
                for current_id in set_ids
            ]
            if not chunks:
                return np.asarray([], dtype=np.float64)
            return np.concatenate(chunks, axis=0 if time is not None else 1)

        index = self._set_index(spec.location_entity, set_id)
        variable_name = variable_value_name(on, variable_index, index)
        values = self._read_history(variable_name, time)

        if values is None:
            set_info = self.set(spec.location_entity, set_id)
            if time is None:
                return np.full((len(self.times()), set_info.count), fill, dtype=np.float64)
            return np.full(set_info.count, fill, dtype=np.float64)

        return np.asarray(values, dtype=np.float64)

    def _block_index(self, on: Entity | str, block_id: int) -> int:
        spec = block_spec(on)
        ids = self.block_ids(spec.entity)
        matches = np.nonzero(ids == block_id)[0]
        if not len(matches):
            raise ExodusLookupError(f"{spec.entity.value} ID {block_id} not found")
        return int(matches[0]) + 1

    def _set_index(self, on: Entity | str, set_id: int) -> int:
        spec = set_spec(on)
        ids = self.set_ids(spec.entity)
        matches = np.nonzero(ids == set_id)[0]
        if not len(matches):
            raise ExodusLookupError(f"{spec.entity.value} ID {set_id} not found")
        return int(matches[0]) + 1

    def _global_values(self, name: str, *, time: TimeSelector = None) -> npt.NDArray[np.float64]:
        variable_index = self._variable_index(Entity.GLOBAL, name)
        variable = VariableName.GLOBAL_VARIABLE_VALUES.value
        stored = self._backend.variable(variable, default=None, raw=True)
        if stored is None:
            raise ExodusVariableError(
                f"global variable {name!r} is defined but no values are stored"
            )
        step = self._time_key(time)
        step_count = len(self.times())
        if not step_count:
            return np.empty(0, dtype=np.float64)

        if len(stored.dimensions) == 2:
            values = self._backend.read_slice(variable, (step, variable_index - 1))
            return np.asarray(values, dtype=np.float64)

        table = np.asarray(self._backend.variable(variable), dtype=np.float64)
        return np.asarray(table.reshape(step_count, -1)[step, variable_index - 1])

    def _read_history(self, name: str, time: TimeSelector | slice) -> Any:
        """Read a ``(time_step, ...)`` variable: all steps, a range, or one step.

        Returns ``None`` if the variable is not stored.
        """

        if time is None:
            return self._backend.variable(name, default=None)
        if not self._backend.has_variable(name):
            return None
        return self._backend.read_slice(name, self._time_key(time))

    def _time_key(self, time: TimeSelector | slice) -> int | slice:
        if time is None:
            return slice(None)
        if isinstance(time, slice):
            return time
        return resolve_time(self.times(), time).index

    def _nodal_variable_values(
        self, variable_index: int, time: TimeSelector | slice = None
    ) -> npt.NDArray[np.float64]:
        """Return nodal values, ``(num_nodes,)`` or ``(time_step, num_nodes)``.

        Reads ``vals_nod_var%d`` or, in old ``file_size = 0`` files, the
        combined ``vals_nod_var(time_step, num_nod_var, num_nodes)``.
        """

        name = ExodusNames.node_variable(variable_index)
        values = self._read_history(name, time)
        if values is None:
            combined = VariableName.NODE_VARIABLE_VALUES_COMBINED.value
            if not self._backend.has_variable(combined):
                raise ExodusLookupError(
                    f"nodal variable {variable_index} has no stored values "
                    f"({name!r} or {combined!r})"
                )
            key = (self._time_key(time), variable_index - 1, slice(None))
            values = self._backend.read_slice(combined, key)
        return np.asarray(values, dtype=np.float64)

    def _node_values(self, name: str, *, time: TimeSelector = None) -> npt.NDArray[np.float64]:
        variable_index = self._variable_index(Entity.NODE, name)
        return self._nodal_variable_values(variable_index, time)

    def _element_values(
        self, name: str, *, time: TimeSelector = None, block: int | None = None
    ) -> npt.NDArray[np.float64]:
        return self._object_block_values(name, on=Entity.ELEMENT, time=time, block_id=block)

    def _variable_index(self, ent: Entity, name: str) -> int:
        cache_key = f"variable_index:{ent.value}:{name}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        names = self._variable_name_table(ent)
        index = _one_based_name_index(names, name)
        self._cache[cache_key] = index
        return index

    def _id_index(self, ent: Entity, id_value: int) -> int:
        ids = self.ids(ent)
        matches = np.nonzero(ids == id_value)[0]
        if not len(matches):
            raise ExodusLookupError(f"{ent.value} ID {id_value} not found")
        return int(matches[0]) + 1

    def _entity_name(self, ent: Entity, one_based_index: int) -> str:
        values = self._backend.variable(ExodusNames.names(ent), default=[])
        names = _decode_name_table(values)
        zero_based_index = one_based_index - 1

        if zero_based_index < 0 or zero_based_index >= len(names):
            return ""

        return names[zero_based_index]


def named_truth_table(source: Any, on: Entity) -> npt.NDArray[np.int64] | None:
    """Return the truth table columns matching ``source.variable_names(on)``.

    The stored table also has a column for every blank name.  Variables in such
    slots cannot be selected, so copies and joins leave them out (with a
    warning if any holds values).
    """

    table = source.variable_truth_table(on)
    if table is None:
        return None
    table = np.asarray(table, dtype=np.int64)
    if table.shape[1] == len(source.variable_names(on)):
        return table
    named = np.asarray([bool(name) for name in source._variable_name_table(on)], dtype=np.bool_)
    if np.any(table[:, ~named]):
        warnings.warn(f"dropping {on.value} variables that have no name", stacklevel=2)
    return table[:, named]


def _one_based_name_index(names: tuple[str, ...], requested: str) -> int:
    """Return the 1-based position of *requested* in a full name table.

    *names* must include blank slots so that positions match on-disk indices.
    Blank slots never match.
    """

    for index, name in enumerate(names, start=1):
        if name and name == requested:
            return index

    requested_lower = requested.lower()
    for index, name in enumerate(names, start=1):
        if name and name.lower() == requested_lower:
            return index

    available = ", ".join(name for name in names if name)
    raise ExodusLookupError(f"variable {requested!r} not found; available variables: {available}")


def _decode_char_field(chars: Any) -> str:
    """Decode one fixed-width NetCDF char field (stop at NUL, trim right)."""

    return decode_text(np.asarray(chars).reshape(-1).tobytes())


def _four_fields(values: list[str]) -> tuple[str, str, str, str]:
    padded = values[:4] + [""] * max(0, 4 - len(values))
    return (padded[0], padded[1], padded[2], padded[3])


def _decode_name_table(values: Any, *, expected_count: int | None = None) -> tuple[str, ...]:
    """Decode an Exodus fixed-width name table.

    Handles raw NetCDF character arrays and already-decoded netCDF4 arrays.
    """

    array = np.asarray(values)

    if (
        expected_count is not None
        and array.ndim == 1
        and len(array) == expected_count
        and array.dtype.kind in {"U", "S", "O"}
    ):
        return tuple(_strip_exodus_padding(decode_text(item)) for item in array)

    decoded = string_array(values)
    return tuple(_strip_exodus_padding(str(item)) for item in decoded)


class _WriteAwareCache(dict):
    """Cache that empties itself after any write through the backend (``r+``)."""

    def __init__(self, backend: Any) -> None:
        super().__init__()
        self._backend = backend
        self._seen = getattr(backend, "write_count", 0)

    def _check(self) -> None:
        count = getattr(self._backend, "write_count", 0)
        if count != self._seen:
            super().clear()
            self._seen = count

    def get(self, key: Any, default: Any = None) -> Any:
        self._check()
        return super().get(key, default)

    def __getitem__(self, key: Any) -> Any:
        self._check()
        return super().__getitem__(key)

    def __contains__(self, key: object) -> bool:
        self._check()
        return super().__contains__(key)


def _strip_exodus_padding(value: str) -> str:
    """Remove trailing NULs and whitespace (trailing zeros are significant)."""

    return value.rstrip(" \x00")


__all__ = ["ExodusFile"]

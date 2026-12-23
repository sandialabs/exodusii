# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

"""Parallel/multi-file Exodus reader using Exodus global ID maps."""

import logging
import os
import sys
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from exodusii.api.file import ExodusFile
from exodusii.api.file import named_truth_table
from exodusii.api.writer import ExodusWriter
from exodusii.core.entities import Entity
from exodusii.core.entities import entity
from exodusii.core.errors import ExodusConsistencyError
from exodusii.core.errors import ExodusInvalidEntityError
from exodusii.core.errors import ExodusLookupError
from exodusii.core.models import Block
from exodusii.core.models import SetInfo
from exodusii.core.names import DimensionName
from exodusii.core.names import VariableName
from exodusii.core.schema import block_spec
from exodusii.core.schema import variable_spec
from exodusii.core.schema import variable_value_name
from exodusii.core.time import TimeSelector
from exodusii.core.time import resolve_time

logger = logging.getLogger(__name__)

_PACKAGE_DIR = os.path.realpath(str(Path(__file__).resolve().parents[1]))

# Joining moves at most this much of one variable's history at a time.
_JOIN_BUFFER_BYTES = 256 * 2**20


@dataclass(frozen=True, slots=True)
class _FileMaps:
    node_lid_to_gid: npt.NDArray[np.int64]
    element_lid_to_gid: npt.NDArray[np.int64]
    edge_lid_to_gid: npt.NDArray[np.int64]
    face_lid_to_gid: npt.NDArray[np.int64]


class ParallelExodusFile:
    """Aggregate multiple decomposed Exodus files as one logical Exodus database.

    Each component file represents a spatial partition of the mesh.
    Global identity of nodes and elements is recovered from the per-file
    ``node_num_map`` (``node_id_map``) and ``elem_num_map``
    (``element_id_map``) variables written by Nemesis decomposers such as
    ``nem_slice``.  When either map is absent a sequential fallback is used,
    which is only correct for non-overlapping partitions without shared border
    nodes; one `UserWarning` per parallel set lists the affected files.
    Missing ``edge_num_map``/``face_num_map`` are common and only logged at
    ``DEBUG`` level (SEACAS ``ex_get_id_map`` silently uses ``1..n``).

    The logical output ordering of nodes and elements is determined by
    sorting their unique global IDs and re-labelling them contiguously
    starting from 1, matching the layout of a serial joined Exodus file.

    Parameters
    ----------
    *files : str or Path or ExodusFile
        Component files to aggregate.  Plain path arguments are sorted
        lexicographically before opening (preserving the behaviour of the
        legacy ``parallel_exodusii_file`` API).  Already-open
        :class:`~exodusii.api.file.ExodusFile` instances are used as-is and
        are *not* closed when the aggregator is closed.

    Raises
    ------
    ValueError
        If no files are supplied.
    ExodusConsistencyError
        If spatial dimension, time values, coordinate names, or global/nodal/
        element variable names differ across component files, or if a map
        length does not match the declared per-file entity count.

    Examples
    --------
    Open two Nemesis component files and read global coordinates:

    >>> pef = ParallelExodusFile("mesh.e.2.0", "mesh.e.2.1")
    >>> coords = pef.coordinates()
    >>> coords.shape
    (1024, 3)
    >>> pef.close()

    Using the context-manager form:

    >>> with ParallelExodusFile.open("mesh.e.2.0", "mesh.e.2.1") as pef:
    ...     print(pef.node_count)
    1024
    """

    def __init__(self, *files: str | Path | ExodusFile) -> None:
        if not files:
            raise ValueError("at least one file is required")

        self._owned: list[ExodusFile] = []
        self._files: list[ExodusFile] = []

        # Callers may rely on files[0] being rank 0.
        ordered_files: tuple[str | Path | ExodusFile, ...]
        if all(not isinstance(file, ExodusFile) for file in files):
            ordered_files = tuple(sorted(files, key=_rank_sort_key))
        else:
            ordered_files = files

        for file in ordered_files:
            if isinstance(file, ExodusFile):
                self._files.append(file)
            else:
                opened = ExodusFile.open(file)
                self._owned.append(opened)
                self._files.append(opened)

        self._check_consistency()
        self._maps = self._build_file_maps()
        # Sorted unique global IDs; an ID's position is its 0-based global row.
        self._node_gids = _unique_ids([maps.node_lid_to_gid for maps in self._maps])
        self._element_gids = _unique_ids([maps.element_lid_to_gid for maps in self._maps])
        self._edge_gids = _unique_ids([maps.edge_lid_to_gid for maps in self._maps])
        self._face_gids = _unique_ids([maps.face_lid_to_gid for maps in self._maps])
        # Each file's local node -> global row.
        self._node_rows = [
            np.searchsorted(self._node_gids, maps.node_lid_to_gid) for maps in self._maps
        ]
        self._block_gids_cache: dict[tuple[Entity, int], npt.NDArray[np.int64]] = {}
        self._block_rows_cache: dict[tuple[int, Entity, int], npt.NDArray[np.intp]] = {}
        self._validate_global_metadata()

    @classmethod
    def open(cls, *files: str | Path | ExodusFile) -> "ParallelExodusFile":
        """Open and aggregate multiple Exodus component files.

        This is the preferred factory method.  It is equivalent to calling
        the constructor directly but reads more naturally in application code.

        Parameters
        ----------
        *files : str or Path or ExodusFile
            Paths to Exodus/Nemesis component files, or already-open
            :class:`~exodusii.api.file.ExodusFile` instances.  Path arguments
            are sorted lexicographically before opening.

        Returns
        -------
        ParallelExodusFile
            Aggregated logical database backed by the supplied component files.

        Examples
        --------
        >>> pef = ParallelExodusFile.open("mesh.e.4.0", "mesh.e.4.1",
        ...                               "mesh.e.4.2", "mesh.e.4.3")
        >>> pef.node_count
        4096
        >>> pef.close()
        """

        return cls(*files)

    @property
    def files(self) -> tuple[ExodusFile, ...]:
        """Component files backing this aggregated database.

        Returns
        -------
        tuple of ExodusFile
            Ordered tuple of :class:`~exodusii.api.file.ExodusFile` instances,
            one per component file, in the order they were opened (lexicographic
            for path arguments).
        """

        return tuple(self._files)

    @property
    def path(self) -> str:
        """Comma-separated paths of all component files.

        Returns
        -------
        str
            A single string of the form ``"part0.exo,part1.exo,..."`` built
            from the :attr:`~exodusii.api.file.ExodusFile.path` attribute of
            each component file.
        """

        return ",".join(str(file.path) for file in self._files)

    @property
    def filename(self) -> str:
        """Legacy alias for :attr:`path`.

        Returns
        -------
        str
            Same value as :attr:`path`.
        """

        return self.path

    @property
    def title(self) -> str:
        """Logical title of the aggregated database.

        Returns
        -------
        str
            The longest title string found among all component files.  When
            all component files carry the same title this is that common title.
        """

        return max((file.title for file in self._files), key=len)

    @property
    def dimension(self) -> int:
        """Spatial dimension of the mesh (2 or 3).

        Returns
        -------
        int
            Spatial dimension taken from the first component file.  All
            component files are required to share the same spatial dimension;
            a :exc:`~exodusii.core.errors.ExodusConsistencyError` is raised
            during construction if they differ.
        """

        return self._files[0].dimension

    @property
    def node_count(self) -> int:
        """Number of unique global nodes across all component files.

        Returns
        -------
        int
            When the Nemesis global dimension ``num_nodes_global`` is present
            in the first component file that value is returned directly.
            Otherwise the count is derived from the number of distinct global
            node IDs assembled from all ``node_num_map`` arrays.

        Notes
        -----
        Shared border nodes that appear in more than one component file are
        counted only once.
        """

        value = self._global_dimension(DimensionName.NUM_NODES_GLOBAL.value)
        return int(value) if value is not None else len(self._node_gids)

    @property
    def edge_count(self) -> int:
        """Number of unique global edges across all component files.

        Returns
        -------
        int
            Number of distinct global edge IDs assembled from all component
            file ``edge_num_map`` arrays.  Returns 0 when no component file
            contains edge data.

        Notes
        -----
        When ``edge_num_map`` is absent from a component file that has edges a
        sequential fallback is used (logged at ``DEBUG`` level).  The fallback
        count is only correct for non-overlapping partitions.
        """
        return len(self._edge_gids)

    @property
    def face_count(self) -> int:
        """Number of unique global faces across all component files.

        Returns
        -------
        int
            Number of distinct global face IDs assembled from all component
            file ``face_num_map`` arrays.  Returns 0 when no component file
            contains face data.

        Notes
        -----
        When ``face_num_map`` is absent from a component file that has faces a
        sequential fallback is used (logged at ``DEBUG`` level).  The fallback
        count is only correct for non-overlapping partitions.
        """
        return len(self._face_gids)

    @property
    def element_count(self) -> int:
        """Number of unique global elements across all component files.

        Returns
        -------
        int
            When the Nemesis global dimension ``num_elem_global`` is present in
            the first component file that value is returned directly.  Otherwise
            the count is derived from the number of distinct global element IDs
            assembled from all ``elem_num_map`` arrays.
        """

        value = self._global_dimension(DimensionName.NUM_ELEMENTS_GLOBAL.value)
        return int(value) if value is not None else len(self._element_gids)

    @property
    def element_block_count(self) -> int:
        """Number of unique element blocks across all component files.

        Returns
        -------
        int
            When the Nemesis global dimension ``num_el_blk_global`` is present
            in the first component file that value is returned directly.
            Otherwise ``len(self.element_block_ids())`` is used.
        """

        value = self._global_dimension(DimensionName.NUM_ELEMENT_BLOCKS_GLOBAL.value)
        return int(value) if value is not None else len(self.element_block_ids())

    @property
    def node_set_count(self) -> int:
        """Number of unique node sets across all component files.

        Returns
        -------
        int
            When the Nemesis global dimension ``num_ns_global`` is present in
            the first component file that value is returned directly.  Otherwise
            ``len(self.node_set_ids())`` is used.
        """

        value = self._global_dimension(DimensionName.NUM_NODE_SETS_GLOBAL.value)
        return int(value) if value is not None else len(self.node_set_ids())

    @property
    def side_set_count(self) -> int:
        """Number of unique side sets across all component files.

        Returns
        -------
        int
            When the Nemesis global dimension ``num_ss_global`` is present in
            the first component file that value is returned directly.  Otherwise
            ``len(self.side_set_ids())`` is used.
        """

        value = self._global_dimension(DimensionName.NUM_SIDE_SETS_GLOBAL.value)
        return int(value) if value is not None else len(self.side_set_ids())

    @property
    def edge_block_count(self) -> int:
        """Number of unique edge blocks across all component files.

        Returns
        -------
        int
            ``len(self.edge_block_ids())``.  Returns 0 when no component file
            contains edge-block data.
        """
        return len(self.edge_block_ids())

    @property
    def face_block_count(self) -> int:
        """Number of unique face blocks across all component files.

        Returns
        -------
        int
            ``len(self.face_block_ids())``.  Returns 0 when no component file
            contains face-block data.
        """
        return len(self.face_block_ids())

    @property
    def storage_type(self) -> str:
        """Floating-point storage type."""

        return self._files[0].storage_type

    def close(self) -> None:
        """Close component files that were opened by this instance.

        Notes
        -----
        Only files opened internally (i.e. constructed from path arguments) are
        closed.  :class:`~exodusii.api.file.ExodusFile` instances that were
        passed in directly by the caller are left open.

        This method is called automatically when the instance is used as a
        context manager (``with`` statement).
        """

        for file in self._owned:
            file.close()

    def __enter__(self) -> "ParallelExodusFile":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def info_records(self) -> tuple[str, ...]:
        """Return informational text records from the first component file.

        Returns
        -------
        tuple of str
            Each element is one informational record string, as stored in the
            ``info_records`` variable of the first component file.  Returns an
            empty tuple when no records are present.
        """

        return self._files[0].info_records()

    def qa_records(self) -> tuple[tuple[str, str, str, str], ...]:
        """Return quality-assurance records from the first component file.

        Returns
        -------
        tuple of tuple of str
            Each inner tuple contains four strings:
            ``(code_name, code_version, date, time)``.  Returns an empty tuple
            when no QA records are present.
        """

        return self._files[0].qa_records()

    def _variable_index(self, on: Entity, name: str) -> int:
        """Return one-based variable index with caching."""

        cache = getattr(self, "_variable_index_cache", None)
        if cache is None:
            cache = {}
            self._variable_index_cache = cache

        key = (on, name.lower())
        if key in cache:
            return int(cache[key])

        index = self._files[0]._variable_index(on, name)
        cache[key] = index
        return index

    def _global_dimension(self, name: str) -> int | None:
        return self._files[0].backend.dimension(name, None)

    def _global_variable(self, name: str) -> npt.NDArray[np.int64] | None:
        values = self._files[0].variable(name, default=None)
        if values is None:
            return None
        return np.asarray(values, dtype=np.int64)

    def block_ids(self, on: Entity | str) -> npt.NDArray[np.int64]:
        """Return unique block IDs for the requested block entity type.

        Parameters
        ----------
        on : Entity or str
            Block entity type.  Must be one of ``Entity.ELEMENT_BLOCK``,
            ``Entity.EDGE_BLOCK``, or ``Entity.FACE_BLOCK`` (or the
            corresponding string values).

        Returns
        -------
        ndarray of int64
            Sorted array of unique block IDs found across all component files.

        Raises
        ------
        ExodusInvalidEntityError
            If *on* does not refer to a block entity type.
        """
        location = entity(on)
        if location is Entity.ELEMENT_BLOCK:
            return self.element_block_ids()
        if location is Entity.EDGE_BLOCK:
            return self.edge_block_ids()
        if location is Entity.FACE_BLOCK:
            return self.face_block_ids()
        raise ExodusInvalidEntityError(f"{location.value!r} is not a block entity")

    def edge_block_ids(self) -> npt.NDArray[np.int64]:
        """Return unique edge block IDs across all component files.

        Returns
        -------
        ndarray of int64
            Sorted array of unique edge block IDs.  Returns an empty array of
            shape ``(0,)`` when no component file contains edge blocks.
        """
        ids = [file.edge_block_ids() for file in self._files if file.edge_count]
        return _unique_sorted(np.concatenate(ids)) if ids else np.asarray([], dtype=np.int64)

    def face_block_ids(self) -> npt.NDArray[np.int64]:
        """Return unique face block IDs across all component files.

        Returns
        -------
        ndarray of int64
            Sorted array of unique face block IDs.  Returns an empty array of
            shape ``(0,)`` when no component file contains face blocks.
        """
        ids = [file.face_block_ids() for file in self._files if file.face_count]
        return _unique_sorted(np.concatenate(ids)) if ids else np.asarray([], dtype=np.int64)

    def block(self, on: Entity | str, block_id: int) -> Block:
        """Return the logical block descriptor for the given entity type and ID.

        The returned :class:`~exodusii.core.models.Block` reflects the global
        aggregated state: its ``count`` is the number of unique global objects
        (elements, edges, or faces) in the block, and its ``index`` is the
        one-based position of *block_id* within :meth:`block_ids`.

        Parameters
        ----------
        on : Entity or str
            Block entity type (``Entity.ELEMENT_BLOCK``, ``Entity.EDGE_BLOCK``,
            or ``Entity.FACE_BLOCK``).
        block_id : int
            Global block ID.

        Returns
        -------
        Block
            Aggregated block descriptor with global object count.

        Raises
        ------
        ExodusLookupError
            If *block_id* is not found in any component file.
        """
        location = entity(on)
        blocks = [
            file.block(location, block_id)
            for file in self._files
            if self._file_block_is_active(file, location, block_id)
        ]
        if not blocks:
            blocks = [
                file.block(location, block_id)
                for file in self._files
                if _contains(file.block_ids(location), block_id)
            ]
        if not blocks:
            raise ExodusLookupError(f"{location.value} ID {block_id} not found")

        # NULL local blocks carry no element type or nodes-per-entity.
        first = next((b for b in blocks if b.count), blocks[0])
        gids = self._block_object_gids(location, block_id)

        return Block(
            id=block_id,
            index=_one_based_index(self.block_ids(location), block_id),
            entity=location,
            element_type=first.element_type,
            count=len(gids),
            nodes_per_entity=first.nodes_per_entity,
            edges_per_entity=first.edges_per_entity,
            faces_per_entity=first.faces_per_entity,
            attributes=first.attributes,
            name=first.name,
        )

    def block_connectivity(
        self, on: Entity | str, block_id: int, *, zero_based: bool = False, labels: bool = False
    ) -> npt.NDArray[np.int64]:
        """Return the nodal connectivity for a block assembled from all component files.

        Local node IDs from each component file are translated to global node
        IDs via the per-file ``node_num_map``, then mapped to contiguous
        one-based indices that correspond to the row ordering of
        :meth:`coordinates`.

        Parameters
        ----------
        on : Entity or str
            Block entity type (``Entity.ELEMENT_BLOCK``, ``Entity.EDGE_BLOCK``,
            or ``Entity.FACE_BLOCK``).
        block_id : int
            Global block ID.
        zero_based : bool, optional
            If ``True``, return zero-based node indices.  Ignored when
            *labels* is ``True``.  Default is ``False``.
        labels : bool, optional
            If ``True``, return raw global node IDs (labels) instead of
            contiguous positional indices.  Default is ``False``.

        Returns
        -------
        ndarray of int64, shape (n_objects, nodes_per_entity)
            Connectivity table where rows correspond to global objects ordered
            by ascending global object ID and columns are node indices (or
            labels when *labels* is ``True``).
        """
        location = entity(on)
        spec = block_spec(location)

        block_gids = self._block_object_gids(location, block_id)
        block = self.block(location, block_id)
        connectivity = np.zeros((len(block_gids), block.nodes_per_entity), dtype=np.int64)

        for file_index, file in enumerate(self._files):
            if not self._file_block_is_active(file, location, block_id):
                continue
            local_conn = np.asarray(file.block_connectivity(location, block_id, zero_based=False))
            rows = self._block_rows(file_index, location, block_id)
            if not len(rows):
                continue
            local_nodes = local_conn[: len(rows)] - 1

            if labels:
                connectivity[rows] = self._maps[file_index].node_lid_to_gid[local_nodes]
            else:
                connectivity[rows] = self._node_rows[file_index][local_nodes] + 1

        return connectivity - 1 if zero_based and not labels else connectivity

    def edge_connectivity(
        self, block_id: int, *, zero_based: bool = False, labels: bool = False
    ) -> npt.NDArray[np.int64]:
        """Return the nodal connectivity for an edge block.

        Delegates to :meth:`block_connectivity` with ``on=Entity.EDGE_BLOCK``.

        Parameters
        ----------
        block_id : int
            Global edge block ID.
        zero_based : bool, optional
            If ``True``, return zero-based node indices.  Ignored when
            *labels* is ``True``.  Default is ``False``.
        labels : bool, optional
            If ``True``, return raw global node IDs instead of contiguous
            positional indices.  Default is ``False``.

        Returns
        -------
        ndarray of int64, shape (n_edges, nodes_per_edge)
            Connectivity table for the requested edge block.
        """
        return self.block_connectivity(
            Entity.EDGE_BLOCK, block_id, zero_based=zero_based, labels=labels
        )

    def face_connectivity(
        self, block_id: int, *, zero_based: bool = False, labels: bool = False
    ) -> npt.NDArray[np.int64]:
        """Return the nodal connectivity for a face block.

        Delegates to :meth:`block_connectivity` with ``on=Entity.FACE_BLOCK``.

        Parameters
        ----------
        block_id : int
            Global face block ID.
        zero_based : bool, optional
            If ``True``, return zero-based node indices.  Ignored when
            *labels* is ``True``.  Default is ``False``.
        labels : bool, optional
            If ``True``, return raw global node IDs instead of contiguous
            positional indices.  Default is ``False``.

        Returns
        -------
        ndarray of int64, shape (n_faces, nodes_per_face)
            Connectivity table for the requested face block.
        """
        return self.block_connectivity(
            Entity.FACE_BLOCK, block_id, zero_based=zero_based, labels=labels
        )

    def edge_block(self, block_id: int) -> Block:
        """Return the logical block descriptor for an edge block.

        Delegates to :meth:`block` with ``on=Entity.EDGE_BLOCK``.

        Parameters
        ----------
        block_id : int
            Global edge block ID.

        Returns
        -------
        Block
            Aggregated edge block descriptor with global edge count.

        Raises
        ------
        ExodusLookupError
            If *block_id* is not found in any component file.
        """
        return self.block(Entity.EDGE_BLOCK, block_id)

    def face_block(self, block_id: int) -> Block:
        """Return the logical block descriptor for a face block.

        Delegates to :meth:`block` with ``on=Entity.FACE_BLOCK``.

        Parameters
        ----------
        block_id : int
            Global face block ID.

        Returns
        -------
        Block
            Aggregated face block descriptor with global face count.

        Raises
        ------
        ExodusLookupError
            If *block_id* is not found in any component file.
        """
        return self.block(Entity.FACE_BLOCK, block_id)

    def times(self) -> npt.NDArray[np.float64]:
        """Return the simulation time values shared by all component files.

        Returns
        -------
        ndarray of float64, shape (n_steps,)
            Array of simulation times, one entry per time step.  All component
            files are required to carry identical time sequences; a
            :exc:`~exodusii.core.errors.ExodusConsistencyError` is raised
            during construction when they differ.

        Examples
        --------
        >>> with ParallelExodusFile.open("mesh.e.2.0", "mesh.e.2.1") as pef:
        ...     t = pef.times()
        ...     print(t)
        [0.   0.1  0.2  0.3]
        """

        return self._files[0].times()

    def coordinate_names(self) -> npt.NDArray[np.str_]:
        """Return the coordinate axis names.

        Returns
        -------
        ndarray of str_, shape (dimension,)
            Axis labels such as ``["x", "y", "z"]`` or
            ``["coordx", "coordy", "coordz"]``.

        Examples
        --------
        >>> with ParallelExodusFile.open("mesh.e.2.0", "mesh.e.2.1") as pef:
        ...     pef.coordinate_names()
        array(['x', 'y', 'z'], dtype='<U1')
        """

        return self._files[0].coordinate_names()

    def coordinates(
        self, *, time: TimeSelector = None, displaced: bool = False
    ) -> npt.NDArray[np.float64]:
        """Return nodal coordinates ordered by contiguous global node index.

        Local node positions from each component file are placed into the
        output array using the per-file ``node_num_map`` to resolve global
        IDs, then the global-to-contiguous-index map to determine output rows.

        Parameters
        ----------
        time : TimeSelector, optional
            Time at which to evaluate displaced coordinates.  Only relevant
            when *displaced* is ``True``.  ``None`` returns reference
            (undeformed) coordinates.
        displaced : bool, optional
            If ``True``, add displacement variable values to the reference
            coordinates to return the deformed configuration.  Requires
            displacement variables to be present.  Default is ``False``.

        Returns
        -------
        ndarray of float64, shape (node_count, dimension)
            Nodal coordinate array where row *i* corresponds to the node with
            contiguous global index *i+1*.

        Examples
        --------
        >>> with ParallelExodusFile.open("mesh.e.2.0", "mesh.e.2.1") as pef:
        ...     xyz = pef.coordinates()
        ...     xyz.shape
        (1024, 3)
        """

        coords = np.zeros((self.node_count, self.dimension), dtype=np.float64)

        for file_index, file in enumerate(self._files):
            local_coords = file.coordinates(time=time, displaced=displaced)
            rows = self._node_rows[file_index]
            coords[rows] = local_coords[: len(rows)]

        return coords

    def displacement_variable_names(self) -> tuple[str, ...]:
        """Return the names of recognized displacement variables.

        Returns
        -------
        tuple of str
            Variable names (e.g. ``("disp_x", "disp_y", "disp_z")``) that the
            first component file identifies as displacement variables.  Returns
            an empty tuple when no displacement variables are present.
        """

        return self._files[0].displacement_variable_names()

    def displacements(self, *, time: TimeSelector = None) -> npt.NDArray[np.float64]:
        """Return aggregate nodal displacement vectors.

        Parameters
        ----------
        time : TimeSelector, optional
            Time selector.  ``None`` returns the full time history as a
            3-D array of shape ``(n_steps, node_count, dimension)``.
            A specific time value or step index returns a 2-D array of shape
            ``(node_count, dimension)``.

        Returns
        -------
        ndarray of float64, shape (node_count, dimension) or (n_steps, node_count, dimension)
            Displacement vectors assembled from nodal displacement variables.
            Returns a zero array when no displacement variables are found.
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

    def variable_names(self, on: Entity | str) -> tuple[str, ...]:
        """Return the result variable names defined for an entity type.

        Parameters
        ----------
        on : Entity or str
            Entity type whose variable names are requested (e.g.
            ``Entity.NODE``, ``Entity.ELEMENT``, ``"node"``, ``"element"``).

        Returns
        -------
        tuple of str
            Variable names in the order they are stored in the first component
            file.  All component files are required to define the same
            global, nodal, and element variable names; a
            :exc:`~exodusii.core.errors.ExodusConsistencyError` is raised
            during construction when they differ.

        Examples
        --------
        >>> with ParallelExodusFile.open("mesh.e.2.0", "mesh.e.2.1") as pef:
        ...     pef.variable_names("node")
        ('disp_x', 'disp_y', 'disp_z', 'velocity_x', 'velocity_y')
        """

        return self._files[0].variable_names(on)

    def _variable_name_table(self, ent: Entity) -> tuple[str, ...]:
        return self._files[0]._variable_name_table(ent)

    def ids(self, on: Entity | str) -> npt.NDArray[np.int64]:
        """Return logical global IDs for nodes, elements, blocks, or sets.

        Parameters
        ----------
        on : Entity or str
            Entity type.  Supported values: ``Entity.NODE``,
            ``Entity.ELEMENT``, ``Entity.ELEMENT_BLOCK``,
            ``Entity.NODE_SET``, ``Entity.SIDE_SET``, ``Entity.EDGE``,
            ``Entity.FACE``.

        Returns
        -------
        ndarray of int64
            Sorted array of global IDs.  For nodes and elements these are the
            raw global IDs from the ``node_num_map`` / ``elem_num_map``
            variables.  For blocks and sets these are the unique block/set IDs
            across all component files.

        Raises
        ------
        ExodusInvalidEntityError
            If *on* is an entity type for which parallel ID assembly is not
            implemented.
        """

        location = entity(on)

        if location is Entity.NODE:
            return self._node_gids.copy()
        if location is Entity.ELEMENT:
            return self._element_gids.copy()
        if location is Entity.ELEMENT_BLOCK:
            return self.element_block_ids()
        if location is Entity.NODE_SET:
            return self.node_set_ids()
        if location is Entity.SIDE_SET:
            return self.side_set_ids()
        if location is Entity.EDGE:
            return self._edge_gids.copy()
        if location is Entity.FACE:
            return self._face_gids.copy()

        raise ExodusInvalidEntityError(f"parallel IDs for {location.value!r} are not implemented")

    def element_block_ids(self) -> npt.NDArray[np.int64]:
        """Return unique element block IDs across all component files.

        Returns
        -------
        ndarray of int64
            Sorted array of unique element block IDs.  When the Nemesis global
            variable ``eb_prop1_global`` is present it is returned directly;
            otherwise block IDs are collected from all component files and
            deduplicated.

        Examples
        --------
        >>> with ParallelExodusFile.open("mesh.e.2.0", "mesh.e.2.1") as pef:
        ...     pef.element_block_ids()
        array([1, 2, 3], dtype=int64)
        """

        ids = [file.element_block_ids() for file in self._files if file.element_block_count]
        local = _unique_sorted(np.concatenate(ids)) if ids else np.asarray([], dtype=np.int64)

        global_ids = self._global_variable(VariableName.ELEMENT_BLOCK_IDS_GLOBAL.value)
        if global_ids is not None and _plausible_global_ids(global_ids, local):
            return global_ids

        # Some writers (e.g. alegra per-rank files) allocate el_blk_ids_global
        # without filling it (all zeros).  exodusii < 2 used each file's
        # eb_prop1, so fall back to the component-file block IDs.
        return local

    def node_set_ids(self) -> npt.NDArray[np.int64]:
        """Return unique node set IDs across all component files.

        Returns
        -------
        ndarray of int64
            Sorted array of unique node set IDs.  When the Nemesis global
            variable ``ns_prop1_global`` is present it is returned directly.

        Examples
        --------
        >>> with ParallelExodusFile.open("mesh.e.2.0", "mesh.e.2.1") as pef:
        ...     pef.node_set_ids()
        array([10, 20], dtype=int64)
        """

        global_ids = self._global_variable(VariableName.NODE_SET_IDS_GLOBAL.value)
        if global_ids is not None:
            return global_ids

        ids = [file.node_set_ids() for file in self._files if file.node_set_count]
        return _unique_sorted(np.concatenate(ids)) if ids else np.asarray([], dtype=np.int64)

    def side_set_ids(self) -> npt.NDArray[np.int64]:
        """Return unique side set IDs across all component files.

        Returns
        -------
        ndarray of int64
            Sorted array of unique side set IDs.  When the Nemesis global
            variable ``ss_prop1_global`` is present it is returned directly.

        Examples
        --------
        >>> with ParallelExodusFile.open("mesh.e.2.0", "mesh.e.2.1") as pef:
        ...     pef.side_set_ids()
        array([100], dtype=int64)
        """

        global_ids = self._global_variable(VariableName.SIDE_SET_IDS_GLOBAL.value)
        if global_ids is not None:
            return global_ids

        ids = [file.side_set_ids() for file in self._files if file.side_set_count]
        return _unique_sorted(np.concatenate(ids)) if ids else np.asarray([], dtype=np.int64)

    def element_block(self, block_id: int) -> Block:
        """Return the logical block descriptor for an element block.

        Delegates to :meth:`block` with ``on=Entity.ELEMENT_BLOCK``.

        Parameters
        ----------
        block_id : int
            Global element block ID.

        Returns
        -------
        Block
            Aggregated element block descriptor with global element count.

        Raises
        ------
        ExodusLookupError
            If *block_id* is not found in any component file.
        """
        return self.block(Entity.ELEMENT_BLOCK, block_id)

    def element_connectivity(
        self, block_id: int, *, zero_based: bool = False, labels: bool = False
    ) -> npt.NDArray[np.int64]:
        """Return the nodal connectivity for an element block.

        Delegates to :meth:`block_connectivity` with
        ``on=Entity.ELEMENT_BLOCK``.

        Parameters
        ----------
        block_id : int
            Global element block ID.
        zero_based : bool, optional
            If ``True``, return zero-based node indices.  Ignored when
            *labels* is ``True``.  Default is ``False``.
        labels : bool, optional
            If ``True``, return raw global node IDs instead of contiguous
            positional indices.  Default is ``False``.

        Returns
        -------
        ndarray of int64, shape (n_elements, nodes_per_element)
            Connectivity table for the requested element block.
        """
        return self.block_connectivity(
            Entity.ELEMENT_BLOCK, block_id, zero_based=zero_based, labels=labels
        )

    def node_set(self, set_id: int) -> SetInfo:
        """Return the aggregated node set using global node labels.

        Node IDs from each component file are translated to global IDs via the
        per-file ``node_num_map``.  Global IDs that appear in more than one
        component file (shared border nodes) are deduplicated; the distribution
        factor from the last component file containing the node is kept (as
        SEACAS epu does), and files without factors contribute 1.0.

        Parameters
        ----------
        set_id : int
            Global node set ID.

        Returns
        -------
        SetInfo
            Aggregated node set.  ``SetInfo.entries`` contains the sorted
            unique global node IDs.  ``SetInfo.distribution_values`` is
            ``None`` when no component file stores distribution factors.

        Notes
        -----
        Shared border nodes that appear in multiple component files are counted
        and reported only once.

        Raises
        ------
        ExodusLookupError
            If *set_id* is not found in any component file.

        Examples
        --------
        >>> with ParallelExodusFile.open("mesh.e.2.0", "mesh.e.2.1") as pef:
        ...     ns = pef.node_set(10)
        ...     ns.count
        64
        """

        gid_parts: list[npt.NDArray[np.int64]] = []
        factor_parts: list[npt.NDArray[np.float64]] = []
        any_factors = False
        name = ""

        for file_index, file in enumerate(self._files):
            if not self._file_set_is_active(file, Entity.NODE_SET, set_id):
                continue

            node_set = file.node_set(set_id)
            name = name or node_set.name
            if node_set.nodes is None:
                continue

            count = len(node_set.nodes)
            gid_parts.append(self._local_set_global_labels(file_index, node_set, Entity.NODE_SET))
            local_factors = node_set.dist_facts
            if local_factors is not None and len(local_factors) == count:
                any_factors = True
                factor_parts.append(np.asarray(local_factors, dtype=np.float64))
            else:
                factor_parts.append(np.ones(count, dtype=np.float64))

        # As in epu: last processor wins; missing factors are 1.0.
        reversed_gids = _concatenate_ids(gid_parts)[::-1]
        nodes, last = np.unique(reversed_gids, return_index=True)
        if not len(nodes) and not _contains(self.node_set_ids(), set_id):
            raise ExodusLookupError(f"node_set ID {set_id} not found")

        dist_facts = np.concatenate(factor_parts)[::-1][last] if any_factors else None

        return SetInfo(
            id=set_id,
            index=_one_based_index(self.node_set_ids(), set_id),
            entity=Entity.NODE_SET,
            count=len(nodes),
            distribution_factors=0 if dist_facts is None else len(dist_facts),
            name=name,
            entries=nodes,
            distribution_values=dist_facts,
        )

    def side_set(self, set_id: int) -> SetInfo:
        """Return the aggregated side set using global element labels.

        Element IDs from each component file are translated to global IDs via
        the per-file ``elem_num_map``.  Duplicate ``(element_gid, side)`` pairs
        that arise from border elements shared across processor boundaries are
        deduplicated; the distribution factor for the first occurrence of each
        unique pair is retained.  Where only some component files store
        distribution factors, the others contribute 1.0.

        Parameters
        ----------
        set_id : int
            Global side set ID.

        Returns
        -------
        SetInfo
            Aggregated side set.  ``SetInfo.entries`` contains the global
            element IDs and ``SetInfo.extra_entries`` the corresponding side
            ordinals.  ``SetInfo.distribution_values`` is ``None`` when no
            component file stores distribution factors.

        Notes
        -----
        Duplicate ``(element_gid, side)`` pairs that occur when a boundary
        element is present in more than one component file are removed,
        keeping the entry from the first component file that contains it.
        This is consistent with the deduplication performed by :meth:`node_set`
        for shared border nodes.

        Raises
        ------
        ExodusLookupError
            If *set_id* is not found in any component file.

        Examples
        --------
        >>> with ParallelExodusFile.open("mesh.e.2.0", "mesh.e.2.1") as pef:
        ...     ss = pef.side_set(100)
        ...     ss.count
        32
        """

        gid_parts: list[npt.NDArray[np.int64]] = []
        side_parts: list[npt.NDArray[np.int64]] = []
        factor_parts: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]] | None] = []
        node_counts: list[npt.NDArray[np.int64] | None] = []
        name = ""

        for file_index, file in enumerate(self._files):
            if not self._file_set_is_active(file, Entity.SIDE_SET, set_id):
                continue

            side_set = file.side_set(set_id)
            name = name or side_set.name
            if side_set.elems is None or side_set.sides is None or not len(side_set.elems):
                continue

            gid_parts.append(self._local_set_global_labels(file_index, side_set, Entity.SIDE_SET))
            side_parts.append(np.asarray(side_set.sides, dtype=np.int64))
            node_counts.append(file._side_node_counts(side_set))
            factors = side_set.dist_facts
            if factors is None:
                factor_parts.append(None)
                continue
            counts = file._side_factor_counts(side_set)
            if counts is None:
                raise ExodusConsistencyError(
                    f"side_set {set_id} in {file.path}: cannot assign {len(factors)} "
                    f"distribution factors to {len(side_set.elems)} sides"
                )
            factor_parts.append((np.asarray(factors, dtype=np.float64), counts))

        if not gid_parts:
            return self._empty_set(Entity.SIDE_SET, set_id)

        complete_factors = _complete_side_factors(factor_parts, node_counts, set_id=set_id)

        # Keep the first occurrence of each (element, side), in encounter order.
        elements = np.concatenate(gid_parts)
        sides = np.concatenate(side_parts)
        codes = _pair_codes(elements, sides)
        kept = np.zeros(len(codes), dtype=np.bool_)
        kept[np.unique(codes, return_index=True)[1]] = True

        kept_factors: list[npt.NDArray[np.float64]] = []
        start = 0
        for values, counts in complete_factors:
            keep = kept[start : start + len(counts)]
            start += len(counts)
            kept_factors.append(values[np.repeat(keep, counts)])

        elements = elements[kept]
        sides = sides[kept]
        dist_facts = np.concatenate(kept_factors) if kept_factors else None

        return SetInfo(
            id=set_id,
            index=_one_based_index(self.side_set_ids(), set_id),
            entity=Entity.SIDE_SET,
            count=len(elements),
            distribution_factors=0 if dist_facts is None else len(dist_facts),
            name=name,
            entries=elements,
            extra_entries=sides,
            distribution_values=dist_facts,
        )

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
        """Return aggregate result variable values.

        Parameters
        ----------
        name : str
            Result variable name.
        on : Entity or str
            Variable location (e.g. ``Entity.NODE``, ``Entity.ELEMENT``,
            ``"node"``, ``"element"``).
        time : TimeSelector, optional
            Time selector.  ``None`` returns the full time history.  An
            integer is a zero-based time index (negative counts from the
            end), as in :meth:`ExodusFile.values`.  A float is matched to the
            nearest available time value.
        block : int, optional
            Backward-compatible alias for *block_id*.  Ignored when *block_id*
            is also supplied.
        block_id : int, optional
            Block ID for element, edge, or face variables.  When ``None`` and
            the location is a block-based entity, values are concatenated
            across all blocks in block-ID order.
        set_id : int, optional
            Set ID for node-set, side-set, edge-set, face-set, or element-set
            variables.  When ``None`` values are concatenated across all sets.

        Returns
        -------
        ndarray of float64
            For a specific time step: shape ``(n_objects,)`` for nodal /
            element / set variables, or ``(n_time_steps, n_objects)`` when
            *time* is ``None``.

        Examples
        --------
        Read all nodal ``disp_x`` values at the final time step:

        >>> with ParallelExodusFile.open("mesh.e.2.0", "mesh.e.2.1") as pef:
        ...     u = pef.values("disp_x", on="node", time=-1)
        ...     u.shape
        (1024,)

        Read the complete time history of element stress in block 1:

        >>> with ParallelExodusFile.open("mesh.e.2.0", "mesh.e.2.1") as pef:
        ...     s = pef.values("stress_xx", on="element", block_id=1)
        ...     s.shape
        (50, 256)
        """

        location = entity(on)
        requested_block_id = block_id if block_id is not None else block

        if location is Entity.GLOBAL:
            return self._files[0].values(name, on=location, time=time)

        if location is Entity.NODE:
            return self._node_values(name, time=time)

        if location in {Entity.ELEMENT, Entity.EDGE, Entity.FACE}:
            block_location = _variable_block_location(location)

            if requested_block_id is None:
                chunks = [
                    self.values(
                        name, on=location, time=time, block_id=int(current_block_id), fill=fill
                    )
                    for current_block_id in self.block_ids(block_location)
                ]
                if not chunks:
                    return np.asarray([], dtype=np.float64)
                return np.concatenate(chunks, axis=0 if time is not None else 1)

            return self._block_object_values(
                name, on=location, block=int(requested_block_id), time=time, fill=fill
            )

        if location in {
            Entity.NODE_SET,
            Entity.SIDE_SET,
            Entity.EDGE_SET,
            Entity.FACE_SET,
            Entity.ELEMENT_SET,
        }:
            return self._set_values(name, on=location, set_id=set_id, time=time, fill=fill)

        raise ExodusInvalidEntityError(f"values for {location.value!r} are not implemented")

    def _global_set_distribution_factor_count(self, on: Entity, set_id: int) -> int | None:
        """Return global distribution-factor count for a set if Nemesis metadata exists."""

        variable_names = {
            Entity.NODE_SET: VariableName.NODE_SET_DF_COUNT_GLOBAL.value,
            Entity.SIDE_SET: VariableName.SIDE_SET_DF_COUNT_GLOBAL.value,
            Entity.EDGE_SET: "es_df_cnt_global",
            Entity.FACE_SET: "fs_df_cnt_global",
            Entity.ELEMENT_SET: "els_df_cnt_global",
        }

        variable_name = variable_names.get(on)
        if variable_name is None:
            return None

        counts = self._global_variable(variable_name)
        if counts is None:
            return None

        set_ids = self.set_ids(on)
        index = _one_based_index(set_ids, set_id) - 1
        return int(counts[index])

    def _node_values(self, name: str, *, time: TimeSelector | slice) -> npt.NDArray[np.float64]:
        """Fast aggregate nodal variable values without serial name decoding."""

        variable_index = self._variable_index(Entity.NODE, name)
        step = self._time_key(time)
        output: npt.NDArray[np.float64] | None = None

        for file_index, file in enumerate(self._files):
            local_values = file._nodal_variable_values(variable_index, step)
            if output is None:
                # Leading axes are (time_step,) for a history, else empty.
                output = np.zeros((*local_values.shape[:-1], self.node_count), dtype=np.float64)
            rows = self._node_rows[file_index]
            output[..., rows] = local_values[..., : len(rows)]

        assert output is not None  # there is always at least one file
        return output

    def _set_values(
        self, name: str, *, on: Entity, set_id: int | None, time: TimeSelector, fill: float = np.nan
    ) -> npt.NDArray[np.float64]:
        if set_id is None:
            chunks = [
                self._set_values(name, on=on, set_id=int(current_id), time=time, fill=fill)
                for current_id in self.set_ids(on)
            ]
            if not chunks:
                return np.asarray([], dtype=np.float64)
            return np.concatenate(chunks, axis=0 if time is not None else 1)

        set_info = self.set(on, set_id)
        entries, extra = _set_value_keys(set_info, on)

        output: npt.NDArray[np.float64]
        if time is None:
            output = np.full((len(self.times()), len(entries)), fill, dtype=np.float64)
        else:
            output = np.full(len(entries), fill, dtype=np.float64)

        offset = 0
        for file_index, file in enumerate(self._files):
            if not self._file_set_is_active(file, on, set_id):
                continue

            local_set = file.set(on, set_id)
            local_labels = self._local_set_global_labels(file_index, local_set, on)
            _, local_extra = _set_value_keys(local_set, on)
            local_values = file.values(name, on=on, set_id=set_id, time=time, fill=fill)

            if on in {Entity.NODE_SET, Entity.SIDE_SET}:
                # Rows of the deduplicated set holding each local (label, side).
                count = len(entries)
                codes = _pair_codes(
                    np.concatenate([entries, local_labels]), np.concatenate([extra, local_extra])
                )
                rows = _positions(codes[count:], codes[:count])
            else:
                # Other sets keep every entry, repeats included, in file order.
                rows = np.arange(offset, offset + len(local_labels))
                offset += len(local_labels)
            output[..., rows] = local_values[..., : len(rows)]

        return output

    def set_ids(self, on: Entity | str) -> npt.NDArray[np.int64]:
        """Return unique set IDs for the requested set entity type.

        Parameters
        ----------
        on : Entity or str
            Set entity type.  Must be one of ``Entity.NODE_SET``,
            ``Entity.SIDE_SET``, ``Entity.EDGE_SET``, ``Entity.FACE_SET``,
            or ``Entity.ELEMENT_SET`` (or the corresponding string values).

        Returns
        -------
        ndarray of int64
            Sorted array of unique set IDs found across all component files.

        Raises
        ------
        ExodusInvalidEntityError
            If *on* does not refer to a set entity type.
        """
        location = entity(on)

        if location is Entity.NODE_SET:
            return self.node_set_ids()
        if location is Entity.SIDE_SET:
            return self.side_set_ids()
        if location is Entity.EDGE_SET:
            return self.edge_set_ids()
        if location is Entity.FACE_SET:
            return self.face_set_ids()
        if location is Entity.ELEMENT_SET:
            return self.element_set_ids()

        raise ExodusInvalidEntityError(f"{location.value!r} is not a set entity")

    def edge_set_ids(self) -> npt.NDArray[np.int64]:
        """Return unique edge set IDs across all component files.

        Returns
        -------
        ndarray of int64
            Sorted array of unique edge set IDs.  Returns an empty array of
            shape ``(0,)`` when no component file contains edge sets.
        """
        ids = [file.edge_set_ids() for file in self._files if len(file.edge_set_ids())]
        return _unique_sorted(np.concatenate(ids)) if ids else np.asarray([], dtype=np.int64)

    def face_set_ids(self) -> npt.NDArray[np.int64]:
        """Return unique face set IDs across all component files.

        Returns
        -------
        ndarray of int64
            Sorted array of unique face set IDs.  Returns an empty array of
            shape ``(0,)`` when no component file contains face sets.
        """
        ids = [file.face_set_ids() for file in self._files if len(file.face_set_ids())]
        return _unique_sorted(np.concatenate(ids)) if ids else np.asarray([], dtype=np.int64)

    def element_set_ids(self) -> npt.NDArray[np.int64]:
        """Return unique element set IDs across all component files.

        Returns
        -------
        ndarray of int64
            Sorted array of unique element set IDs.  Returns an empty array of
            shape ``(0,)`` when no component file contains element sets.
        """
        ids = [file.element_set_ids() for file in self._files if len(file.element_set_ids())]
        return _unique_sorted(np.concatenate(ids)) if ids else np.asarray([], dtype=np.int64)

    def edge_set(self, set_id: int) -> SetInfo:
        """Return the aggregated edge set for the given ID.

        Parameters
        ----------
        set_id : int
            Global edge set ID.

        Returns
        -------
        SetInfo
            Aggregated edge set with global edge IDs in ``SetInfo.entries``.

        Raises
        ------
        ExodusLookupError
            If *set_id* is not found in any component file.
        """
        return self._object_set(Entity.EDGE_SET, set_id)

    def face_set(self, set_id: int) -> SetInfo:
        """Return the aggregated face set for the given ID.

        Parameters
        ----------
        set_id : int
            Global face set ID.

        Returns
        -------
        SetInfo
            Aggregated face set with global face IDs in ``SetInfo.entries``.

        Raises
        ------
        ExodusLookupError
            If *set_id* is not found in any component file.
        """
        return self._object_set(Entity.FACE_SET, set_id)

    def element_set(self, set_id: int) -> SetInfo:
        """Return the aggregated element set for the given ID.

        Parameters
        ----------
        set_id : int
            Global element set ID.

        Returns
        -------
        SetInfo
            Aggregated element set with global element IDs in
            ``SetInfo.entries``.

        Raises
        ------
        ExodusLookupError
            If *set_id* is not found in any component file.
        """
        return self._object_set(Entity.ELEMENT_SET, set_id)

    def element_edge_connectivity(
        self, block_id: int, *, zero_based: bool = False, labels: bool = False
    ) -> npt.NDArray[np.int64] | None:
        """Return aggregate element-to-edge connectivity."""

        return self._element_subobject_connectivity(
            block_id, subobject=Entity.EDGE, zero_based=zero_based, labels=labels
        )

    def element_face_connectivity(
        self, block_id: int, *, zero_based: bool = False, labels: bool = False
    ) -> npt.NDArray[np.int64] | None:
        """Return aggregate element-to-face connectivity."""

        return self._element_subobject_connectivity(
            block_id, subobject=Entity.FACE, zero_based=zero_based, labels=labels
        )

    def _element_subobject_connectivity(
        self, block_id: int, *, subobject: Entity, zero_based: bool, labels: bool
    ) -> npt.NDArray[np.int64] | None:
        block_gids = self._block_object_gids(Entity.ELEMENT_BLOCK, block_id)
        output: npt.NDArray[np.int64] | None = None

        for file_index, file in enumerate(self._files):
            if not self._file_block_is_active(file, Entity.ELEMENT_BLOCK, block_id):
                continue

            if subobject is Entity.EDGE:
                local = file.element_edge_connectivity(block_id, zero_based=False)
                object_map = self._maps[file_index].edge_lid_to_gid
                object_gids = self._edge_gids
            elif subobject is Entity.FACE:
                local = file.element_face_connectivity(block_id, zero_based=False)
                object_map = self._maps[file_index].face_lid_to_gid
                object_gids = self._face_gids
            else:
                raise ExodusInvalidEntityError(f"{subobject.value!r} is not supported")

            if local is None:
                continue
            if output is None:
                output = np.zeros((len(block_gids), local.shape[1]), dtype=np.int64)

            rows = self._block_rows(file_index, Entity.ELEMENT_BLOCK, block_id)
            if not len(rows):
                continue
            object_ids = object_map[local[: len(rows)] - 1]
            output[rows] = object_ids if labels else np.searchsorted(object_gids, object_ids) + 1

        if output is None:
            return None
        return output - 1 if zero_based and not labels else output

    def _object_set(self, on: Entity, set_id: int) -> SetInfo:
        labels: list[npt.NDArray[np.int64]] = []
        extras: list[npt.NDArray[np.int64]] = []
        factors: list[npt.NDArray[np.float64]] = []
        any_factors = False
        name = ""

        for file_index, file in enumerate(self._files):
            if not self._file_set_is_active(file, on, set_id):
                continue

            local_set = file.set(on, set_id)
            name = name or local_set.name
            local_labels = self._local_set_global_labels(file_index, local_set, on)
            if not len(local_labels):
                continue

            labels.append(local_labels)
            positions = np.arange(len(local_labels))
            if local_set.extra_entries is not None:
                extras.append(np.asarray(local_set.extra_entries, dtype=np.int64)[positions])
            if local_set.dist_facts is not None:
                any_factors = True
                factors.append(np.asarray(local_set.dist_facts, dtype=np.float64)[positions])
            else:
                factors.append(np.ones(len(local_labels), dtype=np.float64))

        if not labels:
            return self._empty_set(on, set_id)

        # Do NOT deduplicate: element/edge/face sets may legitimately contain
        # duplicate entries (the same object referenced multiple times).  The
        # raw Exodus API (ex_get_set) returns entries without deduplication.
        entries = np.concatenate(labels)
        extra = np.concatenate(extras) if extras else None
        dist = np.concatenate(factors) if any_factors else None

        return SetInfo(
            id=set_id,
            index=_one_based_index(self.set_ids(on), set_id),
            entity=on,
            count=len(entries),
            distribution_factors=0 if dist is None else len(dist),
            name=name,
            entries=entries,
            extra_entries=extra,
            distribution_values=dist,
        )

    def _empty_set(self, on: Entity, set_id: int) -> SetInfo:
        """Return a set that is defined but has no entries in any file."""

        if not _contains(self.set_ids(on), set_id):
            raise ExodusLookupError(f"{on.value} ID {set_id} not found")

        names = (
            file.set(on, set_id).name for file in self._files if _contains(file.set_ids(on), set_id)
        )
        empty = np.asarray([], dtype=np.int64)
        return SetInfo(
            id=set_id,
            index=_one_based_index(self.set_ids(on), set_id),
            entity=on,
            count=0,
            name=next((name for name in names if name), ""),
            entries=empty,
            extra_entries=empty if on is Entity.SIDE_SET else None,
        )

    def _distribution_factors_for_write(
        self, on: Entity, set_info: SetInfo
    ) -> npt.NDArray[np.float64] | None:
        """Return distribution factors to write to a joined serial file.

        Follows SEACAS epu: node-set factors are always written (components
        without stored factors contribute 1.0); other sets have factors only
        if some component stores them.  Nemesis ``*_df_cnt_global`` counts are not
        authoritative -- they are routinely 0 even when every component stores
        factors (e.g. ``tests/data/mkmesh.par.*``).
        """

        if not set_info.count:
            return None

        if on is Entity.NODE_SET:
            # epu always writes node-set factors (1.0 where none are stored).
            if set_info.distribution_factors:
                return set_info.dist_facts
            return np.ones(set_info.count, dtype=np.float64)

        return set_info.dist_facts if set_info.distribution_factors else None

    def _local_set_global_labels(
        self, file_index: int, local_set: SetInfo, on: Entity
    ) -> npt.NDArray[np.int64]:
        if local_set.entries is None:
            return np.asarray([], dtype=np.int64)

        local_entries = np.asarray(local_set.entries, dtype=np.int64)

        if on is Entity.NODE_SET:
            object_map = self._maps[file_index].node_lid_to_gid
        elif on is Entity.SIDE_SET:
            object_map = self._maps[file_index].element_lid_to_gid
        elif on is Entity.EDGE_SET:
            object_map = self._maps[file_index].edge_lid_to_gid
        elif on is Entity.FACE_SET:
            object_map = self._maps[file_index].face_lid_to_gid
        elif on is Entity.ELEMENT_SET:
            object_map = self._maps[file_index].element_lid_to_gid
        else:
            raise ExodusInvalidEntityError(f"{on.value!r} is not a set entity")

        return object_map[local_entries - 1]

    def set(self, on: Entity | str, set_id: int) -> SetInfo:
        """Return the aggregated set for the given entity type and ID.

        Dispatches to the appropriate typed set method based on *on*.

        Parameters
        ----------
        on : Entity or str
            Set entity type.  Must be one of ``Entity.NODE_SET``,
            ``Entity.SIDE_SET``, ``Entity.EDGE_SET``, ``Entity.FACE_SET``,
            or ``Entity.ELEMENT_SET``.
        set_id : int
            Global set ID.

        Returns
        -------
        SetInfo
            Aggregated set descriptor with global object IDs.

        Raises
        ------
        ExodusInvalidEntityError
            If *on* does not refer to a set entity type.
        ExodusLookupError
            If *set_id* is not found in any component file.
        """
        location = entity(on)

        if location is Entity.NODE_SET:
            return self.node_set(set_id)
        if location is Entity.SIDE_SET:
            return self.side_set(set_id)
        if location is Entity.EDGE_SET:
            return self.edge_set(set_id)
        if location is Entity.FACE_SET:
            return self.face_set(set_id)
        if location is Entity.ELEMENT_SET:
            return self.element_set(set_id)

        raise ExodusInvalidEntityError(f"{location.value!r} is not a set entity")

    def region_stats(
        self,
        name: str,
        *,
        on: Any = "element",
        block_id: int | None = None,
        blocks: str | None = None,
        region: Any,
        where: str | None = None,
        reduce: Any,
        time: Any = None,
        symmetry_factor: float = 1.0,
    ) -> Any:
        """Compute statistics of a result variable inside a geometric region.

        Delegates to :func:`exodusii.api.region_reduce.region_stats` using
        this :class:`ParallelExodusFile` as the data source.  The parallel
        aggregation (coordinates and values assembled from all component
        files) is handled transparently.

        Parameters
        ----------
        name : str
            Result variable name.
        on : Entity or str, optional
            Entity location.  Default ``"element"``.
        block_id : int or None, optional
            Restrict to one element block.  Mutually exclusive with *blocks*.
        blocks : str or None, optional
            Multi-block mode.  ``"auto"`` selects only non-empty blocks that
            define *name*.  ``"all"`` or ``None`` selects all non-empty
            blocks.  Mutually exclusive with *block_id*.
        region : Region
            Geometric region predicate.
        where : str or None, optional
            Field-threshold predicate, e.g. ``"EQPS_2 > 1.0"``.
        reduce : str or list of str
            Reducer names: ``"mean"``, ``"max"``, ``"min"``, ``"sum"``,
            ``"count"``, ``"std"``.
        time : TimeSelector, optional
            Time step selector.  ``None`` selects the last available step.
        symmetry_factor : float, optional
            Scale factor for extensive reducers.  Default ``1.0``.

        Returns
        -------
        RegionStatsResult
        """
        from typing import cast

        from exodusii.api.region_reduce import region_stats as _region_stats
        from exodusii.core.entities import entity as _entity

        return _region_stats(
            cast(ExodusFile, self),
            name,
            on=str(_entity(on)),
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

        Delegates to :func:`exodusii.api.region_reduce.region_mass` using
        this :class:`ParallelExodusFile` as the data source.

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
            Optional volume-fraction variable name.
        where : str or None, optional
            Field-threshold predicate, e.g. ``"EQPS_2 > 1.0"``.
        time : TimeSelector, optional
            Time step selector.  ``None`` selects the last available step.
        symmetry_factor : float, optional
            Symmetry scaling factor.  Default ``1.0``.

        Returns
        -------
        RegionMassResult
        """
        from typing import cast

        from exodusii.api.region_reduce import region_mass as _region_mass

        return _region_mass(
            cast(ExodusFile, self),
            block_id=block_id,
            region=region,
            density_name=density_name,
            volfrac_name=volfrac_name,
            where=where,
            time=time,
            symmetry_factor=symmetry_factor,
        )

    def write(self, filename: str | Path) -> str:
        """Write the aggregated logical database to a serial Exodus file.

        All blocks, sets, coordinate data, and result variable histories are
        assembled from the component files and written to a single joined
        Exodus file.  The output file layout matches what a serial Exodus
        reader would produce for the equivalent non-decomposed mesh.

        Parameters
        ----------
        filename : str or Path
            Destination path for the joined serial Exodus file.

        Returns
        -------
        str
            String form of *filename*, identical to ``str(filename)``.

        Examples
        --------
        >>> with ParallelExodusFile.open("mesh.e.4.0", "mesh.e.4.1",
        ...                              "mesh.e.4.2", "mesh.e.4.3") as pef:
        ...     out = pef.write("joined.exo")
        ...     print(out)
        joined.exo
        """

        int64 = any(file.int64 for file in self._files) or any(
            np.iinfo(np.int32).max < int(np.max(ids))
            for ids in (self.ids(Entity.NODE), self.joined_object_order(Entity.ELEMENT))
            if len(ids)
        )
        with ExodusWriter.create(filename, int64=int64) as writer:
            self._write_to(writer)
        return str(filename)

    def get_mapping(
        self, name: Any, invert: bool = False, contiguous: bool = False
    ) -> dict[Any, Any]:
        """Return a legacy local-to-global ID mapping dictionary.

        Parameters
        ----------
        name : enum or str
            Mapping name.  Recognised values (as ``name.name`` or the plain
            string):

            ``"node_local_to_global"``
                Maps ``(file_index, local_node_index)`` to the global node ID.
            ``"elem_local_to_global"``
                Maps ``(file_index, local_element_index)`` to the global
                element ID.
            ``"elem_block_elem_local_to_global"``
                Maps ``(file_index, block_id, local_index_within_block)`` to
                the global element ID.
        invert : bool, optional
            If ``True``, return the inverse mapping (global ID → local key).
            Default is ``False``.
        contiguous : bool, optional
            If ``True``, replace raw global IDs with contiguous one-based
            indices before returning (or inverting).  Default is ``False``.

        Returns
        -------
        dict
            Mapping dictionary.  Keys are tuples as described above; values
            are global IDs (or contiguous indices when *contiguous* is
            ``True``).  When *invert* is ``True`` keys and values are swapped.

        Notes
        -----
        This method exists to support legacy callers that expect the dict-based
        mapping interface of the old ``parallel_exodusii_file`` API.  New code
        should prefer :attr:`files` and the per-file ``node_num_map`` /
        ``elem_num_map`` arrays directly.

        Raises
        ------
        ValueError
            If *name* is not one of the recognised mapping names.
        """

        map_name = getattr(name, "name", str(name))

        mapping: dict[Any, Any]
        if map_name == "node_local_to_global":
            mapping = {
                (file_index, local_index): int(gid)
                for file_index, maps in enumerate(self._maps)
                for local_index, gid in enumerate(maps.node_lid_to_gid, start=1)
            }
        elif map_name == "elem_local_to_global":
            mapping = {
                (file_index, local_index): int(gid)
                for file_index, maps in enumerate(self._maps)
                for local_index, gid in enumerate(maps.element_lid_to_gid, start=1)
            }
        elif map_name == "elem_block_elem_local_to_global":
            mapping = {}
            for file_index, file in enumerate(self._files):
                for block_id in file.element_block_ids():
                    for local_index, gid in enumerate(
                        self._block_element_gids_for_file(file_index, int(block_id)), start=1
                    ):
                        mapping[(file_index, int(block_id), local_index)] = int(gid)
        else:
            raise ValueError(f"invalid map name {name!r}")

        if contiguous:
            gids = sorted(set(mapping.values()))
            contiguous_map = {gid: index for index, gid in enumerate(gids, start=1)}
            mapping = {key: contiguous_map[gid] for key, gid in mapping.items()}

        if invert:
            return {value: key for key, value in mapping.items()}

        return mapping

    def _time_key(self, time: TimeSelector | slice) -> int | slice | None:
        """Resolve a selector to a step index; ``None`` and slices pass through."""

        if time is None or isinstance(time, slice):
            return time
        return resolve_time(self.times(), time).index

    def _element_values(
        self, name: str, *, block: int, time: TimeSelector
    ) -> npt.NDArray[np.float64]:
        return self._block_object_values(name, on=Entity.ELEMENT, block=block, time=time)

    def _write_to(self, writer: ExodusWriter) -> None:
        """Join the component files into *writer*, as SEACAS epu does.

        Objects are ordered by :meth:`joined_object_order`, which is also
        written as the ID maps and used to translate set entries.
        """

        writer.initialize(
            self.title,
            self.dimension,
            self.node_count,
            self.element_count,
            element_blocks=self.element_block_count,
            node_sets=self.node_set_count,
            side_sets=self.side_set_count,
            edge_count=self.edge_count,
            edge_blocks=self.edge_block_count,
            edge_sets=len(self.edge_set_ids()),
            face_count=self.face_count,
            face_blocks=self.face_block_count,
            face_sets=len(self.face_set_ids()),
            element_sets=len(self.element_set_ids()),
            floating_point_word_size=4 if self.storage_type == "f" else 8,
        )

        if self.node_count:
            writer.write_coordinates(self.coordinates(), names=self.coordinate_names().tolist())

        self._write_id_maps(writer)
        self._write_blocks(writer)
        self._write_sets(writer)
        self._write_records_and_properties(writer)

        global_names = self.variable_names(Entity.GLOBAL)
        node_names = self.variable_names(Entity.NODE)
        element_names = self.variable_names(Entity.ELEMENT)
        edge_names = self.variable_names(Entity.EDGE) if len(self.edge_block_ids()) else ()
        face_names = self.variable_names(Entity.FACE) if len(self.face_block_ids()) else ()
        node_set_names = self.variable_names(Entity.NODE_SET)
        side_set_names = self.variable_names(Entity.SIDE_SET)
        edge_set_names = self.variable_names(Entity.EDGE_SET) if len(self.edge_set_ids()) else ()
        face_set_names = self.variable_names(Entity.FACE_SET) if len(self.face_set_ids()) else ()
        element_set_names = (
            self.variable_names(Entity.ELEMENT_SET) if len(self.element_set_ids()) else ()
        )

        if global_names:
            writer.define_global_variables(global_names)
        if node_names:
            writer.define_node_variables(node_names)
        if element_names:
            writer.define_element_variables(
                element_names, truth_table=named_truth_table(self, Entity.ELEMENT)
            )
        if edge_names:
            writer.define_edge_variables(
                edge_names, truth_table=named_truth_table(self, Entity.EDGE)
            )
        if face_names:
            writer.define_face_variables(
                face_names, truth_table=named_truth_table(self, Entity.FACE)
            )
        if node_set_names:
            writer.define_node_set_variables(
                node_set_names, truth_table=named_truth_table(self, Entity.NODE_SET)
            )
        if side_set_names:
            writer.define_side_set_variables(
                side_set_names, truth_table=named_truth_table(self, Entity.SIDE_SET)
            )
        if edge_set_names:
            writer.define_edge_set_variables(
                edge_set_names, truth_table=named_truth_table(self, Entity.EDGE_SET)
            )
        if face_set_names:
            writer.define_face_set_variables(
                face_set_names, truth_table=named_truth_table(self, Entity.FACE_SET)
            )
        if element_set_names:
            writer.define_element_set_variables(
                element_set_names, truth_table=named_truth_table(self, Entity.ELEMENT_SET)
            )

        for step, time in enumerate(self.times(), start=1):
            writer.write_time(float(time), step=step)

        self._write_all_variable_histories(
            writer,
            global_names=global_names,
            node_names=node_names,
            element_names=element_names,
            edge_names=edge_names,
            face_names=face_names,
            node_set_names=node_set_names,
            side_set_names=side_set_names,
            edge_set_names=edge_set_names,
            face_set_names=face_set_names,
            element_set_names=element_set_names,
        )

    def _write_id_maps(self, writer: ExodusWriter) -> None:
        """Write global ID maps in joined-file order (SEACAS epu)."""

        if self.node_count:
            writer.write_node_id_map(self.ids(Entity.NODE))
        if self.element_count:
            writer.write_element_id_map(self.joined_object_order(Entity.ELEMENT))
        if self.edge_count and len(self.edge_block_ids()):
            writer.write_edge_id_map(self.joined_object_order(Entity.EDGE))
        if self.face_count and len(self.face_block_ids()):
            writer.write_face_id_map(self.joined_object_order(Entity.FACE))

    def _write_blocks(self, writer: ExodusWriter) -> None:
        for block_id in self.element_block_ids():
            block = self.element_block(int(block_id))
            if block.count == 0:
                writer.define_element_block(
                    block.id, block.element_type, np.zeros((0, 0), dtype=np.int64), name=block.name
                )
                continue

            nodal_conn = self.element_connectivity(block.id)
            if nodal_conn.size == 0:
                raise NotImplementedError(
                    f"element block {block.id} has no nodal connectivity; "
                    "edge/face-only element block writing is not implemented yet"
                )

            writer.define_element_block(block.id, block.element_type, nodal_conn, name=block.name)

            edge_conn = self.element_edge_connectivity(block.id)
            if edge_conn is not None:
                writer.write_element_edge_connectivity(block.id, edge_conn)
            face_conn = self.element_face_connectivity(block.id)
            if face_conn is not None:
                writer.write_element_face_connectivity(block.id, face_conn)
            self._write_block_attributes(writer, Entity.ELEMENT_BLOCK, block.id)

        for block_id in self.edge_block_ids():
            block = self.edge_block(int(block_id))
            conn = (
                self.edge_connectivity(block.id)
                if block.count
                else np.zeros((0, 0), dtype=np.int64)
            )
            writer.define_edge_block(block.id, block.element_type, conn, name=block.name)
            if block.count:
                self._write_block_attributes(writer, Entity.EDGE_BLOCK, block.id)

        for block_id in self.face_block_ids():
            block = self.face_block(int(block_id))
            conn = (
                self.face_connectivity(block.id)
                if block.count
                else np.zeros((0, 0), dtype=np.int64)
            )
            writer.define_face_block(block.id, block.element_type, conn, name=block.name)
            if block.count:
                self._write_block_attributes(writer, Entity.FACE_BLOCK, block.id)

    def attributes(self, on: Entity | str, block_id: int) -> npt.NDArray[np.float64] | None:
        """Return per-object block attributes assembled from all component files.

        Rows follow :meth:`block_connectivity` order (ascending global object
        ID within the block).  Returns ``None`` when no component stores
        attributes for the block.
        """

        location = entity(on)
        block_gids = self._block_object_gids_or_empty(location, block_id)
        output: npt.NDArray[np.float64] | None = None

        for file_index, file in enumerate(self._files):
            if not self._file_block_is_active(file, location, block_id):
                continue
            local = file.attributes(location, block_id)
            if local is None:
                continue
            local = np.asarray(local, dtype=np.float64)
            if output is None:
                output = np.zeros((len(block_gids), local.shape[1]), dtype=np.float64)
            rows = self._block_rows(file_index, location, block_id)
            output[rows] = local[: len(rows)]
        return output

    def attribute_names(self, on: Entity | str, block_id: int) -> tuple[str, ...]:
        """Return block attribute names from the first component that has them."""

        location = entity(on)
        for file in self._files:
            if _contains(file.block_ids(location), block_id):
                names = file._attribute_name_table(location, block_id)
                if names:
                    return names
        return ()

    def _write_block_attributes(self, writer: ExodusWriter, on: Entity, block_id: int) -> None:
        attrs = self.attributes(on, block_id)
        if attrs is None:
            return
        names = self.attribute_names(on, block_id)
        writer.write_block_attributes(
            on, block_id, attrs, names=list(names) if len(names) == attrs.shape[1] else None
        )

    def _write_sets(self, writer: ExodusWriter) -> None:
        element_order = self.joined_object_order(Entity.ELEMENT)

        for set_id in self.node_set_ids():
            node_set = self.node_set(int(set_id))
            nodes = (
                _positions(node_set.nodes, self._node_gids) + 1
                if node_set.nodes is not None
                else np.asarray([], dtype=np.int64)
            )
            writer.define_node_set(
                node_set.id,
                nodes,
                distribution_factors=self._distribution_factors_for_write(
                    Entity.NODE_SET, node_set
                ),
                name=node_set.name,
            )

        for set_id in self.side_set_ids():
            side_set = self.side_set(int(set_id))
            elements = (
                _positions(side_set.elems, element_order) + 1
                if side_set.elems is not None
                else np.asarray([], dtype=np.int64)
            )
            writer.define_side_set(
                side_set.id,
                elements,
                side_set.sides if side_set.sides is not None else [],
                distribution_factors=self._distribution_factors_for_write(
                    Entity.SIDE_SET, side_set
                ),
                name=side_set.name,
            )

        for on, objects in (
            (Entity.EDGE_SET, Entity.EDGE),
            (Entity.FACE_SET, Entity.FACE),
            (Entity.ELEMENT_SET, Entity.ELEMENT),
        ):
            for set_id in self.set_ids(on):
                object_set = self.set(on, int(set_id))
                entries = (
                    _positions(object_set.entries, self.joined_object_order(objects)) + 1
                    if object_set.entries is not None
                    else np.asarray([], dtype=np.int64)
                )
                writer.define_set(
                    on,
                    object_set.id,
                    entries,
                    extra_entries=object_set.extra_entries
                    if on is not Entity.ELEMENT_SET
                    else None,
                    distribution_factors=self._distribution_factors_for_write(on, object_set),
                    name=object_set.name,
                )

    def _write_records_and_properties(self, writer: ExodusWriter) -> None:
        qa = self.qa_records()
        if qa:
            writer.write_qa_records(qa)
        info = self.info_records()
        if info:
            writer.write_info_records(info)

        for on in (
            Entity.ELEMENT_BLOCK,
            Entity.EDGE_BLOCK,
            Entity.FACE_BLOCK,
            Entity.NODE_SET,
            Entity.SIDE_SET,
            Entity.EDGE_SET,
            Entity.FACE_SET,
            Entity.ELEMENT_SET,
        ):
            ids = self.block_ids(on) if on.is_block else self.set_ids(on)
            if not len(ids):
                continue
            for name, values in self._merged_properties(on, ids).items():
                writer.define_property(on, name, values)

    def _merged_properties(self, on: Entity, ids: npt.NDArray[np.int64]) -> dict[str, list[int]]:
        """Merge user properties (not ``ID``) across components by entity ID."""

        merged: dict[str, dict[int, int]] = {}
        for file in self._files:
            local_ids = file.block_ids(on) if on.is_block else file.set_ids(on)
            if not len(local_ids):
                continue
            for name in file.property_names(on):
                if not name or name.upper() == "ID":
                    continue
                values = file.property_values(on, name)
                slot = merged.setdefault(name, {})
                for local_id, value in zip(local_ids, values, strict=False):
                    slot.setdefault(int(local_id), int(value))

        return {
            name: [by_id.get(int(entity_id), 0) for entity_id in ids]
            for name, by_id in merged.items()
        }

    def variable_truth_table(
        self, on: Entity | str, *, id: int | None = None
    ) -> npt.NDArray[np.int64] | None:
        """Return the global truth table: the OR of the component tables.

        A (block/set, variable) entry is 1 when any component stores that
        variable for that block/set.  Blocks/sets that are empty on every
        processor get 0.
        """

        ent = entity(on)
        spec = variable_spec(ent)
        if spec.truth_table_variable is None or spec.location_entity is None:
            return None

        location = spec.location_entity
        ids = self.block_ids(location) if location.is_block else self.set_ids(location)
        names = self.variable_names(ent)
        if not len(ids) or not names:
            return None

        table = np.zeros((len(ids), len(self._files[0]._variable_name_table(ent))), dtype=np.int64)
        for file in self._files:
            local_ids = file.block_ids(location) if location.is_block else file.set_ids(location)
            if not len(local_ids):
                continue
            local_table = file.variable_truth_table(ent)
            if local_table is None:
                continue
            for local_row, local_id in enumerate(local_ids):
                active = (
                    self._file_block_is_active(file, location, int(local_id))
                    if location.is_block
                    else self._file_set_is_active(file, location, int(local_id))
                )
                if not active:
                    continue
                row = _one_based_index(ids, int(local_id)) - 1
                table[row] |= np.asarray(local_table[local_row], dtype=np.int64)

        if id is not None:
            return table[_one_based_index(ids, id) - 1]
        return table

    def _write_all_variable_histories(
        self,
        writer: ExodusWriter,
        *,
        global_names: tuple[str, ...],
        node_names: tuple[str, ...],
        element_names: tuple[str, ...],
        edge_names: tuple[str, ...],
        face_names: tuple[str, ...],
        node_set_names: tuple[str, ...],
        side_set_names: tuple[str, ...],
        edge_set_names: tuple[str, ...],
        face_set_names: tuple[str, ...],
        element_set_names: tuple[str, ...],
    ) -> None:
        """Write all variable histories in bulk.

        This avoids repeated per-time-step parallel aggregation, which is very
        slow for large decomposed legacy fixtures.  Node and block variables
        are moved in ranges of time steps to bound memory use.
        """

        if not len(self.times()):
            return

        if global_names:
            values = np.column_stack(
                [self.values(name, on=Entity.GLOBAL, time=None) for name in global_names]
            )
            writer.backend.write_variable(variable_value_name(Entity.GLOBAL, 1), values)

        for name in node_names:
            variable_index = writer._name_index(variable_spec(Entity.NODE).names_variable, name)
            target = variable_value_name(Entity.NODE, variable_index)
            for steps in self._step_ranges(self.node_count):
                values = self._node_values(name, time=steps)
                writer.backend.write_slice(target, steps, values)

        self._write_block_variable_histories(
            writer, Entity.ELEMENT, element_names, self.element_block_ids()
        )
        self._write_block_variable_histories(writer, Entity.EDGE, edge_names, self.edge_block_ids())
        self._write_block_variable_histories(writer, Entity.FACE, face_names, self.face_block_ids())

        self._write_set_variable_histories(
            writer, Entity.NODE_SET, node_set_names, self.node_set_ids()
        )
        self._write_set_variable_histories(
            writer, Entity.SIDE_SET, side_set_names, self.side_set_ids()
        )
        self._write_set_variable_histories(
            writer, Entity.EDGE_SET, edge_set_names, self.edge_set_ids()
        )
        self._write_set_variable_histories(
            writer, Entity.FACE_SET, face_set_names, self.face_set_ids()
        )
        self._write_set_variable_histories(
            writer, Entity.ELEMENT_SET, element_set_names, self.element_set_ids()
        )

    def _step_ranges(self, count: int) -> Iterator[slice]:
        """Split the time steps so ``count`` doubles per step fit the join buffer."""

        total = len(self.times())
        length = max(1, _JOIN_BUFFER_BYTES // (8 * max(count, 1)))
        for start in range(0, total, length):
            yield slice(start, min(start + length, total))

    def _write_block_variable_histories(
        self, writer: ExodusWriter, on: Entity, names: tuple[str, ...], block_ids: npt.ArrayLike
    ) -> None:
        if not names:
            return

        spec = variable_spec(on)
        if spec.location_entity is None:
            return

        block_id_array = np.asarray(block_ids, dtype=np.int64).reshape(-1)

        for name in names:
            variable_index = writer._name_index(spec.names_variable, name)
            for block_id_value in block_id_array:
                block_id_int = int(block_id_value)
                location_index = writer._location_index(spec.location_entity, block_id_int)
                target = variable_value_name(on, variable_index, location_index)
                if not writer.backend.has_variable(target):
                    continue  # truth table 0 or NULL block
                count = len(self._block_object_gids(spec.location_entity, block_id_int))
                for steps in self._step_ranges(count):
                    values = self._block_object_values(name, on=on, block=block_id_int, time=steps)
                    writer.backend.write_slice(target, steps, values)

    def _write_set_variable_histories(
        self, writer: ExodusWriter, on: Entity, names: tuple[str, ...], set_ids: npt.ArrayLike
    ) -> None:
        if not names:
            return

        spec = variable_spec(on)
        if spec.location_entity is None:
            return

        set_id_array = np.asarray(set_ids, dtype=np.int64).reshape(-1)

        for name in names:
            variable_index = writer._name_index(spec.names_variable, name)
            for set_id_value in set_id_array:
                set_id_int = int(set_id_value)
                location_index = writer._location_index(spec.location_entity, set_id_int)
                target = variable_value_name(on, variable_index, location_index)
                if not writer.backend.has_variable(target):
                    continue  # truth table 0 or NULL set
                writer.backend.write_variable(
                    target, self.values(name, on=on, set_id=set_id_int, time=None)
                )

    def _file_block_is_active(self, file: ExodusFile, location: Entity, block_id: int) -> bool:
        if not _contains(file.block_ids(location), block_id):
            return False
        return file.block_is_active(location, block_id)

    def _file_set_is_active(self, file: ExodusFile, location: Entity, set_id: int) -> bool:
        if not _contains(file.set_ids(location), set_id):
            return False
        return file.set_is_active(location, set_id)

    def _build_file_maps(self) -> list[_FileMaps]:
        maps: list[_FileMaps] = []
        node_offset = 0
        element_offset = 0
        edge_offset = 0
        face_offset = 0
        missing: dict[str, list[str]] = {"node_num_map": [], "elem_num_map": []}

        for file in self._files:
            node_map = file.variable(VariableName.NODE_ID_MAP.value, default=None)
            if node_map is None:
                missing["node_num_map"].append(str(file.path))
                node_map = np.arange(node_offset + 1, node_offset + file.node_count + 1)
            node_map = np.asarray(node_map, dtype=np.int64)

            element_map = file.variable(VariableName.ELEMENT_ID_MAP.value, default=None)
            if element_map is None:
                missing["elem_num_map"].append(str(file.path))
                element_map = np.arange(element_offset + 1, element_offset + file.element_count + 1)
            element_map = np.asarray(element_map, dtype=np.int64)

            # Edge/face maps are routinely omitted (SEACAS ex_get_id_map then
            # generates 1..n without complaint); nothing a caller can act on.
            edge_map = file.variable(VariableName.EDGE_ID_MAP.value, default=None)
            if edge_map is None:
                if file.edge_count > 0:
                    logger.debug(
                        "%s: 'edge_num_map' not found; using sequential fallback", file.path
                    )
                edge_map = np.arange(edge_offset + 1, edge_offset + file.edge_count + 1)
            edge_map = np.asarray(edge_map, dtype=np.int64)

            face_map = file.variable(VariableName.FACE_ID_MAP.value, default=None)
            if face_map is None:
                if file.face_count > 0:
                    logger.debug(
                        "%s: 'face_num_map' not found; using sequential fallback", file.path
                    )
                face_map = np.arange(face_offset + 1, face_offset + file.face_count + 1)
            face_map = np.asarray(face_map, dtype=np.int64)

            if len(node_map) != file.node_count:
                raise ExodusConsistencyError(f"node map length mismatch in {file.path}")
            if len(element_map) != file.element_count:
                raise ExodusConsistencyError(f"element map length mismatch in {file.path}")
            if len(edge_map) != file.edge_count:
                raise ExodusConsistencyError(f"edge map length mismatch in {file.path}")
            if len(face_map) != file.face_count:
                raise ExodusConsistencyError(f"face map length mismatch in {file.path}")

            maps.append(
                _FileMaps(
                    node_lid_to_gid=node_map,
                    element_lid_to_gid=element_map,
                    edge_lid_to_gid=edge_map,
                    face_lid_to_gid=face_map,
                )
            )

            node_offset += file.node_count
            element_offset += file.element_count
            edge_offset += file.edge_count
            face_offset += file.face_count

        _warn_missing_id_maps(missing, total=len(self._files))

        return maps

    def _block_object_values(
        self, name: str, *, on: Entity, block: int, time: TimeSelector | slice, fill: float = np.nan
    ) -> npt.NDArray[np.float64]:
        """Fast aggregate element/edge/face block variable values.

        This intentionally avoids calling ``file.values(...)`` for each component
        file because that path repeatedly decodes variable-name character arrays
        and is too slow for large decomposed legacy fixtures.
        """

        block_location = _variable_block_location(on)
        count = len(self._block_object_gids(block_location, block))
        variable_index = self._variable_index(on, name)
        output: npt.NDArray[np.float64] | None = None
        step: int | slice | None = None

        for file_index, file in enumerate(self._files):
            if not self._file_block_is_active(file, block_location, block):
                continue

            local_block_index = file._block_index(block_location, block)
            variable_name = variable_value_name(on, variable_index, local_block_index)
            if not file.backend.has_variable(variable_name):
                continue

            if output is None:
                step = self._time_key(time)
            local_values = np.asarray(file._read_history(variable_name, step), dtype=np.float64)
            if output is None:
                # Leading axes are (time_step,) for a history, else empty.
                output = np.full((*local_values.shape[:-1], count), fill, dtype=np.float64)

            rows = self._block_rows(file_index, block_location, block)
            output[..., rows] = local_values[..., : len(rows)]

        if output is not None:
            return output
        if time is None:
            return np.full((len(self.times()), count), fill, dtype=np.float64)
        if isinstance(time, slice):
            return np.full((len(self.times()[time]), count), fill, dtype=np.float64)
        return np.full(count, fill, dtype=np.float64)

    def _block_rows(self, file_index: int, location: Entity, block_id: int) -> npt.NDArray[np.intp]:
        """Return the aggregate block row of each of one file's block objects."""

        key = (file_index, location, block_id)
        rows = self._block_rows_cache.get(key)
        if rows is None:
            rows = np.searchsorted(
                self._block_object_gids_or_empty(location, block_id),
                self._block_object_gids_for_file(file_index, location, block_id),
            )
            self._block_rows_cache[key] = rows
        return rows

    def _block_object_gids(self, location: Entity, block_id: int) -> npt.NDArray[np.int64]:
        gids = self._block_object_gids_or_empty(location, block_id)
        if not len(gids) and not _contains(self.block_ids(location), block_id):
            raise ExodusLookupError(f"{location.value} ID {block_id} not found")
        return gids

    def joined_object_order(self, location: Entity | str) -> npt.NDArray[np.int64]:
        """Return global object IDs in joined-file order.

        A joined file stores objects block by block, sorted by global ID within
        each block, so entry ``k`` is the global ID at 1-based position
        ``k + 1`` (the joined ``elem_num_map``).  This generally differs from
        ``ids(...)``; set entries must be translated with this order.

        Parameters
        ----------
        location : Entity or str
            ``Entity.ELEMENT``, ``Entity.EDGE`` or ``Entity.FACE`` (or the
            corresponding block entity).
        """

        loc = entity(location)
        block_location = {
            Entity.ELEMENT: Entity.ELEMENT_BLOCK,
            Entity.EDGE: Entity.EDGE_BLOCK,
            Entity.FACE: Entity.FACE_BLOCK,
        }.get(loc, loc)
        if not block_location.is_block:
            raise ExodusInvalidEntityError(f"{loc.value!r} is not an object or block entity")

        cache = self.__dict__.setdefault("_joined_order_cache", {})
        cached = cache.get(block_location)
        if cached is not None:
            return cached

        order = _concatenate_ids(
            [
                self._block_object_gids_or_empty(block_location, int(block_id))
                for block_id in self.block_ids(block_location)
            ]
        )
        # Objects outside every block (malformed files) go last.
        all_gids = {
            Entity.ELEMENT_BLOCK: self._element_gids,
            Entity.EDGE_BLOCK: self._edge_gids,
            Entity.FACE_BLOCK: self._face_gids,
        }[block_location]
        if len(order) != len(all_gids):
            order = np.concatenate([order, np.setdiff1d(all_gids, order)])
        cache[block_location] = order
        return order

    def _block_object_gids_or_empty(self, location: Entity, block_id: int) -> npt.NDArray[np.int64]:
        """Return the sorted unique global IDs of a block's objects."""

        cached = self._block_gids_cache.get((location, block_id))
        if cached is not None:
            return cached

        gids = _unique_ids(
            [
                self._block_object_gids_for_file(file_index, location, block_id)
                for file_index, file in enumerate(self._files)
                if self._file_block_is_active(file, location, block_id)
            ]
        )
        if not len(gids):
            gids = _unique_ids(
                [
                    self._block_object_gids_for_file(file_index, location, block_id)
                    for file_index, file in enumerate(self._files)
                    if _contains(file.block_ids(location), block_id)
                ]
            )

        gids.setflags(write=False)
        self._block_gids_cache[location, block_id] = gids
        return gids

    def _block_object_gids_for_file(
        self, file_index: int, location: Entity, block_id: int, *, require_active: bool = False
    ) -> npt.NDArray[np.int64]:
        """Return the global object IDs for a block from one component file.

        .. note:: **Specification assumption**

           This method maps local object indices to global IDs by accumulating
           per-block element counts across blocks in the order returned by
           ``file.block_ids(location)``.  This relies on the conventional
           Nemesis/Exodus layout where ``elem_num_map`` (or ``edge_num_map`` /
           ``face_num_map``) lists all objects contiguously per block, in the
           same order as the block ID list.

           Standard decomposers (e.g., ``nem_slice``) write files in this
           layout, but the Exodus/Nemesis specification does not formally
           guarantee it.  Files produced by non-standard decomposers that store
           objects in a different order within the map will produce incorrect
           GID assignments here.
        """
        file = self._files[file_index]
        spec = block_spec(location)

        if require_active and not self._file_block_is_active(file, location, block_id):
            return np.asarray([], dtype=np.int64)

        if location is Entity.ELEMENT_BLOCK:
            object_map = self._maps[file_index].element_lid_to_gid
        elif location is Entity.EDGE_BLOCK:
            object_map = self._maps[file_index].edge_lid_to_gid
        elif location is Entity.FACE_BLOCK:
            object_map = self._maps[file_index].face_lid_to_gid
        else:
            raise ExodusInvalidEntityError(f"{location.value!r} is not a block entity")

        start = 0
        local_block_ids = file.block_ids(location)

        for local_block_position, current_block_id in enumerate(local_block_ids, start=1):
            # Do not call file.block(...) here.  In parallel/Nemesis files, inactive
            # local blocks may have status metadata but no connectivity variable.
            count = file.dimension_size(
                spec.object_count_dimension(local_block_position), default=0
            )
            stop = start + count

            if int(current_block_id) == block_id:
                return object_map[start:stop]

            start = stop

        return np.asarray([], dtype=np.int64)

    def _block_element_gids(self, block_id: int) -> npt.NDArray[np.int64]:
        return self._block_object_gids(Entity.ELEMENT_BLOCK, block_id)

    def _block_element_gids_for_file(self, file_index: int, block_id: int) -> npt.NDArray[np.int64]:
        return self._block_object_gids_for_file(file_index, Entity.ELEMENT_BLOCK, block_id)

    def _check_consistency(self) -> None:
        dimension = self._files[0].dimension
        times = self._files[0].times()
        coord_names = self._files[0].coordinate_names().tolist()

        processors = self._files[0].backend.dimension(DimensionName.NUM_PROCESSORS.value, None)
        if processors is not None and int(processors) != len(self._files):
            warnings.warn(
                f"{len(self._files)} component files given but the files were written "
                f"for {int(processors)} processors",
                stacklevel=3,
            )

        for file in self._files[1:]:
            if file.dimension != dimension:
                raise ExodusConsistencyError("spatial dimension not consistent across files")
            file_times = file.times()
            if file_times.shape != times.shape:
                raise ExodusConsistencyError(
                    f"number of time steps not consistent across files "
                    f"({len(times)} in {self._files[0].path}, {len(file_times)} in {file.path})"
                )
            if not np.allclose(file_times, times, equal_nan=True):
                raise ExodusConsistencyError("time values not consistent across files")
            if file.coordinate_names().tolist() != coord_names:
                raise ExodusConsistencyError("coordinate names not consistent across files")

            for location in (Entity.GLOBAL, Entity.NODE, Entity.ELEMENT):
                if file.variable_names(location) != self._files[0].variable_names(location):
                    raise ExodusConsistencyError(
                        f"{location.value} variable names not consistent across files"
                    )

    def _validate_global_metadata(self) -> None:
        expected_nodes = self._global_dimension(DimensionName.NUM_NODES_GLOBAL.value)
        if expected_nodes is not None and expected_nodes != len(self._node_gids):
            raise ExodusConsistencyError(
                f"computed global node count {len(self._node_gids)} "
                f"does not match {DimensionName.NUM_NODES_GLOBAL.value}={expected_nodes}"
            )

        expected_elements = self._global_dimension(DimensionName.NUM_ELEMENTS_GLOBAL.value)
        if expected_elements is not None and expected_elements != len(self._element_gids):
            raise ExodusConsistencyError(
                f"computed global element count {len(self._element_gids)} "
                f"does not match {DimensionName.NUM_ELEMENTS_GLOBAL.value}={expected_elements}"
            )

        expected_blocks = self._global_dimension(DimensionName.NUM_ELEMENT_BLOCKS_GLOBAL.value)
        if expected_blocks is not None and expected_blocks != len(self.element_block_ids()):
            raise ExodusConsistencyError(
                f"computed global element block count {len(self.element_block_ids())} "
                f"does not match {DimensionName.NUM_ELEMENT_BLOCKS_GLOBAL.value}={expected_blocks}"
            )

        expected_node_sets = self._global_dimension(DimensionName.NUM_NODE_SETS_GLOBAL.value)
        if expected_node_sets is not None and expected_node_sets != len(self.node_set_ids()):
            raise ExodusConsistencyError(
                f"computed global node set count {len(self.node_set_ids())} "
                f"does not match {DimensionName.NUM_NODE_SETS_GLOBAL.value}={expected_node_sets}"
            )

        expected_side_sets = self._global_dimension(DimensionName.NUM_SIDE_SETS_GLOBAL.value)
        if expected_side_sets is not None and expected_side_sets != len(self.side_set_ids()):
            raise ExodusConsistencyError(
                f"computed global side set count {len(self.side_set_ids())} "
                f"does not match {DimensionName.NUM_SIDE_SETS_GLOBAL.value}={expected_side_sets}"
            )

    def get_time_step(self, target: float, pcttol: float = 1.0e-5) -> int:
        """Return the one-based index of the time step nearest to *target*.

        Parameters
        ----------
        target : float
            Desired simulation time value.
        pcttol : float, optional
            Relative tolerance for warning about a mismatch between *target*
            and the nearest available time.  A logging warning is emitted when
            ``abs(t_nearest - target) / abs(target) > pcttol``.
            Default is ``1e-5``.

        Returns
        -------
        int
            One-based index of the time step whose time value is closest to
            *target*.

        Raises
        ------
        ValueError
            If the database contains no time steps.
        """

        times = np.asarray(self.times(), dtype=np.float64)
        if times.size == 0:
            raise ValueError("no time steps found")

        index = int(np.argmin(np.abs(times - target)))

        if abs(target) > 0.0:
            relerr = abs(float(times[index]) - target) / abs(target)
            if relerr > pcttol:
                import logging

                logging.warning("Solution time differs significantly from desired solution time.")

        return index + 1


def _warn_missing_id_maps(missing: dict[str, list[str]], *, total: int) -> None:
    """Emit one warning for the whole parallel set about missing node/element maps.

    Without these maps shared border nodes cannot be identified, so the joined
    mesh is only correct for non-overlapping partitions.
    """

    parts = [
        f"'{name}' missing in {len(paths)} of {total} file(s) ({_summarize_paths(paths)})"
        for name, paths in missing.items()
        if paths
    ]
    if not parts:
        return
    _warn_external(
        "; ".join(parts) + ". Using sequential fallback numbering, which is only "
        "correct for non-overlapping partitions with no shared nodes."
    )


def _warn_external(message: str) -> None:
    """Warn from the first stack frame outside exodusii internals."""
    try:
        frame = sys._getframe(1)
    except ValueError:
        frame = None
    try:
        while frame is not None:
            module_name = str(frame.f_globals.get("__name__", ""))
            filename = os.path.realpath(frame.f_code.co_filename)
            if not module_name.startswith("exodusii") and not filename.startswith(_PACKAGE_DIR):
                break
            frame = frame.f_back
        if frame is None:
            warnings.warn(message, UserWarning, stacklevel=2)
            return
        warnings.warn_explicit(
            message,
            UserWarning,
            frame.f_code.co_filename,
            frame.f_lineno,
            module=frame.f_globals.get("__name__"),
        )
    finally:
        del frame


def _summarize_paths(paths: list[str], limit: int = 3) -> str:
    shown = ", ".join(paths[:limit])
    return shown if len(paths) <= limit else f"{shown}, ... +{len(paths) - limit} more"


def _contains(values: npt.ArrayLike, value: int) -> bool:
    return bool(np.any(np.asarray(values) == value))


def _unique_sorted(values: npt.ArrayLike) -> npt.NDArray[np.int64]:
    return np.unique(np.asarray(values, dtype=np.int64))


def _concatenate_ids(parts: list[npt.NDArray[np.int64]]) -> npt.NDArray[np.int64]:
    return np.concatenate(parts) if parts else np.asarray([], dtype=np.int64)


def _unique_ids(parts: list[npt.NDArray[np.int64]]) -> npt.NDArray[np.int64]:
    return np.unique(_concatenate_ids(parts))


def _positions(labels: npt.ArrayLike, order: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Return the 0-based position in *order* of each label (last one if repeated)."""

    wanted = np.asarray(labels, dtype=np.int64).reshape(-1)
    if not len(wanted):
        return wanted
    by_label = np.argsort(order, kind="stable")
    found = np.searchsorted(order, wanted, side="right", sorter=by_label) - 1
    positions = by_label[found] if len(order) else found
    missing = found < 0
    if len(order):
        missing |= order[positions] != wanted
    if missing.any():
        raise KeyError(int(wanted[missing][0]))
    return np.asarray(positions, dtype=np.int64)


def _pair_codes(
    first: npt.NDArray[np.int64], second: npt.NDArray[np.int64]
) -> npt.NDArray[np.int64]:
    """Return integers that are equal exactly where the ``(first, second)`` pairs are."""

    _, major = np.unique(first, return_inverse=True)
    minors, minor = np.unique(second, return_inverse=True)
    return np.asarray(major * len(minors) + minor, dtype=np.int64)


def _complete_side_factors(
    parts: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]] | None],
    node_counts: list[npt.NDArray[np.int64] | None],
    *,
    set_id: int,
) -> list[tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]]:
    """Return ``(factors, factors per side)`` for every component file.

    Exodus takes missing factors as 1.0.  If only some files store them, the
    others must be filled in or the factors that follow shift to other sides.
    Returns an empty list if no file stores factors.
    """

    stored = [
        (part[1], nodes) for part, nodes in zip(parts, node_counts, strict=True) if part is not None
    ]
    if not stored:
        return []

    per_node = all(nodes is not None and np.array_equal(counts, nodes) for counts, nodes in stored)
    widths = np.unique(np.concatenate([counts for counts, _ in stored]))

    complete: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]] = []
    for part, nodes in zip(parts, node_counts, strict=True):
        if part is not None:
            complete.append(part)
            continue
        if per_node and nodes is not None:
            counts = nodes
        elif not per_node and len(widths) == 1 and nodes is not None:
            counts = np.full(len(nodes), widths[0], dtype=np.int64)
        else:
            raise ExodusConsistencyError(
                f"side_set {set_id}: only some component files store distribution factors, "
                "and the number missing from the others cannot be determined"
            )
        complete.append((np.ones(int(counts.sum()), dtype=np.float64), counts))
    return complete


def _plausible_global_ids(global_ids: npt.ArrayLike, local_ids: npt.ArrayLike) -> bool:
    """Return true if Nemesis global block IDs look written (not fill values).

    Valid Exodus block IDs are positive and unique, and every block present
    in a component file must appear among the global IDs.
    """

    ids = np.asarray(global_ids, dtype=np.int64)
    if ids.size == 0 or np.any(ids <= 0) or len(set(ids.tolist())) != ids.size:
        return False
    return set(np.asarray(local_ids, dtype=np.int64).tolist()) <= set(ids.tolist())


def _rank_sort_key(path: object) -> tuple[str, int, str]:
    """Sort ``base.exo.<nproc>.<rank>`` paths by numeric rank."""

    text = str(path)
    stem, dot, rank = text.rpartition(".")
    if dot and rank.isdigit():
        return (stem, int(rank), text)
    return (text, -1, text)


def _one_based_index(values: npt.ArrayLike, value: int) -> int:
    matches = np.nonzero(np.asarray(values) == value)[0]
    if not len(matches):
        raise ExodusLookupError(f"ID {value} not found")
    return int(matches[0]) + 1


def _variable_block_location(location: Entity) -> Entity:
    if location is Entity.ELEMENT:
        return Entity.ELEMENT_BLOCK
    if location is Entity.EDGE:
        return Entity.EDGE_BLOCK
    if location is Entity.FACE:
        return Entity.FACE_BLOCK
    raise ExodusInvalidEntityError(f"{location.value!r} is not a block variable entity")


def _set_primary_labels(set_info: SetInfo, on: Entity) -> npt.NDArray[np.int64]:
    if set_info.entries is None:
        return np.asarray([], dtype=np.int64)
    return np.asarray(set_info.entries, dtype=np.int64)


def _set_value_keys(
    set_info: SetInfo, on: Entity
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return the ``(entry, side)`` arrays identifying set values; sides are 0 if unused."""

    if set_info.entries is None:
        empty = np.asarray([], dtype=np.int64)
        return empty, empty

    entries = np.asarray(set_info.entries, dtype=np.int64)
    if on is Entity.SIDE_SET and set_info.extra_entries is not None:
        return entries, np.asarray(set_info.extra_entries, dtype=np.int64)
    return entries, np.zeros_like(entries)

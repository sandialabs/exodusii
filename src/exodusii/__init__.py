# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

"""Modern Python interface for Exodus II finite element databases.

exodusii provides a clean, NumPy-based API for reading, writing, querying,
comparing, and inspecting Sandia Exodus II finite-element databases, which are
NetCDF files produced by simulation codes such as Sierra, Alegra, and many
open-source solvers.

Primary entry points
--------------------
:class:`ExodusFile`
    Read an Exodus database: coordinates, connectivity, result variables,
    sets, blocks, and time history.
:class:`ExodusWriter`
    Create a new Exodus database from NumPy arrays.
:class:`ParallelExodusFile`
    Aggregate decomposed parallel (Nemesis) component files into a single
    logical database by merging global ID maps.
:func:`diff`
    Compare two databases with exodiff-style per-variable tolerance checking.
:func:`query`
    Extract result variables as structured NumPy arrays.
:func:`allclose` / :func:`similar`
    Quick data-equality and layout-similarity checks.
:func:`copy` / :func:`copy_file`
    Copy database contents between files.

Quick start
-----------
Read a database and extract values::

    import exodusii

    with exodusii.ExodusFile.open("mesh.exo") as exo:
        times  = exo.times()
        coords = exo.coordinates()
        temp   = exo.values("TEMP", on="node", time="last")

Write a minimal mesh::

    import numpy as np
    import exodusii

    coords = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    with exodusii.ExodusWriter.create("out.exo") as w:
        w.initialize("title", 2, 4, 1, element_blocks=1)
        w.write_coordinates(coords)
        w.define_element_block(10, "quad", [[1, 2, 3, 4]])
        w.define_node_variables(["TEMP"])
        w.write_time(0.0)
        w.write_node_values("TEMP", [100.0, 200.0, 300.0, 400.0])

Compare two databases::

    result = exodusii.diff("gold.exo", "test.exo")
    if not result:
        for vd in result.variable_diffs:
            print(f"{vd.entity}/{vd.name}: max_delta={vd.max_delta:.3e}")

Notes
-----
Requires Python >= 3.11 and the ``netCDF4`` package.

Exodus II is a finite-element data model developed at Sandia National
Laboratories.  For the binary format specification see the SEACAS project
at https://github.com/sandialabs/seacas.
"""

import importlib
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version

from exodusii.api.command_file import CommandFileError
from exodusii.api.command_file import CommandFileReader
from exodusii.api.command_file import CommandFileResult
from exodusii.api.command_file import ExodiffCommandFileReader
from exodusii.api.command_file import YamlCommandFileReader
from exodusii.api.command_file import command_file_reader
from exodusii.api.command_file import diff_options_to_yaml
from exodusii.api.command_file import read_command_file
from exodusii.api.command_file import write_command_file
from exodusii.api.compare import ComparisonResult
from exodusii.api.compare import allclose
from exodusii.api.compare import similar
from exodusii.api.diff import DiffOptions
from exodusii.api.diff import DiffResult
from exodusii.api.diff import TimeSelection
from exodusii.api.diff import VariableDiff
from exodusii.api.diff import diff
from exodusii.api.file import ExodusFile
from exodusii.api.lineout import Lineout
from exodusii.api.lineout import lineout
from exodusii.api.parallel import ParallelExodusFile
from exodusii.api.query import QueryResult
from exodusii.api.query import print_query
from exodusii.api.query import query
from exodusii.api.region_reduce import BLOCKS_ALL
from exodusii.api.region_reduce import BLOCKS_AUTO
from exodusii.api.region_reduce import RegionMassResult
from exodusii.api.region_reduce import RegionStatsHistory
from exodusii.api.region_reduce import RegionStatsResult
from exodusii.api.region_reduce import region_mass
from exodusii.api.region_reduce import region_stats
from exodusii.api.writer import ExodusWriter
from exodusii.compat import ExodusIIFile
from exodusii.compat import File
from exodusii.compat import MFExodusIIFile
from exodusii.compat import ParallelExodusIIFile
from exodusii.compat import exodusii_file
from exodusii.compat import find_element_data_in_region
from exodusii.compat import find_node_data_in_region
from exodusii.compat import parallel_exodusii_file
from exodusii.compat import write_globals
from exodusii.core.tolerance import Tolerance
from exodusii.core.tolerance import ToleranceMode
from exodusii.extension import compute_edge_centers
from exodusii.extension import compute_element_centers
from exodusii.extension import compute_element_volumes
from exodusii.extension import compute_face_centers
from exodusii.extension import compute_node_volumes
from exodusii.extension import compute_volume_averaged_elem_variable

region = importlib.import_module("exodusii.region")

# Legacy shim submodules that share a name with a public callable.  Import
# them through the submodule so it is registered in sys.modules *before* the
# package attribute is bound to the callable; otherwise a later
# ``import exodusii.exoread`` (or pytest collecting src/) rebinds
# ``exodusii.exoread`` to the module and ``exodusii.exoread(argv)`` fails
# with "'module' object is not callable".  exodusii < 2 did the same.
from exodusii.copy import copy  # noqa: E402
from exodusii.copy import copy_file  # noqa: E402
from exodusii.exoread import main as exoread  # noqa: E402

exo_file = File
get_element_centers = compute_element_centers

try:
    __version__ = version("exodusii")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0+unknown"

__all__ = [
    "BLOCKS_ALL",
    "BLOCKS_AUTO",
    "CommandFileError",
    "CommandFileReader",
    "CommandFileResult",
    "ComparisonResult",
    "DiffOptions",
    "DiffResult",
    "ExodiffCommandFileReader",
    "ExodusFile",
    "ExodusIIFile",
    "ExodusWriter",
    "File",
    "Lineout",
    "MFExodusIIFile",
    "ParallelExodusFile",
    "ParallelExodusIIFile",
    "QueryResult",
    "RegionMassResult",
    "RegionStatsHistory",
    "RegionStatsResult",
    "TimeSelection",
    "Tolerance",
    "ToleranceMode",
    "VariableDiff",
    "YamlCommandFileReader",
    "__version__",
    "allclose",
    "command_file_reader",
    "compute_edge_centers",
    "compute_element_centers",
    "compute_element_volumes",
    "compute_face_centers",
    "compute_node_volumes",
    "compute_volume_averaged_elem_variable",
    "copy",
    "copy_file",
    "diff",
    "diff_options_to_yaml",
    "exo_file",
    "exodusii_file",
    "exoread",
    "find_element_data_in_region",
    "find_node_data_in_region",
    "get_element_centers",
    "lineout",
    "parallel_exodusii_file",
    "print_query",
    "query",
    "read_command_file",
    "region",
    "region_mass",
    "region_stats",
    "similar",
    "write_command_file",
    "write_globals",
]

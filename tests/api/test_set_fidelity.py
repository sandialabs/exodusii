# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

"""Repeated set entries, side sets of mixed shape, and ambiguous mesh matches."""

from pathlib import Path

import numpy as np
import pytest

from exodusii.api.diff import DiffOptions
from exodusii.api.diff import diff
from exodusii.api.file import ExodusFile
from exodusii.api.parallel import ParallelExodusFile
from exodusii.api.writer import ExodusWriter
from exodusii.core.entities import Entity
from exodusii.mesh.elements import side_node_count
from exodusii.mesh.matching import MeshMatchError
from exodusii.mesh.matching import build_mesh_map

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
WEDGE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=float)


def test_repeated_element_set_entries_keep_their_values(tmp_path: Path) -> None:
    path = tmp_path / "set.exo.1.0"
    with ExodusWriter.create(path) as w:
        w.initialize("set", 2, 4, 1, element_blocks=1, element_sets=1)
        w.write_coordinates(SQUARE)
        w.write_node_id_map([1, 2, 3, 4])
        w.write_element_id_map([1])
        w.define_element_block(1, "quad4", [[1, 2, 3, 4]])
        w.define_set("element_set", 1, [1, 1])
        w.define_variables("element_set", ["z"])
        w.write_time(0.0)
        w.write_values("z", [5.0, 6.0], on="element_set", set_id=1)

    with ParallelExodusFile.open(path) as pef:
        values = pef.values("z", on=Entity.ELEMENT_SET, set_id=1, time=0)
    np.testing.assert_array_equal(values, [5.0, 6.0])


def _write_wedge(path: Path, sides: list[int], factors: list[float]) -> Path:
    with ExodusWriter.create(path) as w:
        w.initialize("wedge", 3, 6, 1, element_blocks=1, side_sets=1)
        w.write_coordinates(WEDGE)
        w.write_node_id_map(range(1, 7))
        w.write_element_id_map([1])
        w.define_element_block(1, "wedge6", [[1, 2, 3, 4, 5, 6]])
        w.define_side_set(1, [1] * len(sides), sides, distribution_factors=factors)
    return path


def test_mixed_side_set_keeps_every_distribution_factor(tmp_path: Path) -> None:
    # Side 1 is a quad (4 factors) and side 4 a triangle (3 factors).
    factors = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    path = _write_wedge(tmp_path / "w.exo.1.0", [1, 4], factors)
    with ParallelExodusFile.open(path) as pef:
        np.testing.assert_array_equal(pef.side_set(1).dist_facts, factors)


def test_diff_aligns_mixed_side_set_factors(tmp_path: Path) -> None:
    quad, triangle = [1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0]
    first = _write_wedge(tmp_path / "a.exo", [1, 4], quad + triangle)
    second = _write_wedge(tmp_path / "b.exo", [4, 1], triangle + quad)
    changed = _write_wedge(tmp_path / "c.exo", [4, 1], [5.0, 6.0, 8.0, *quad])
    options = DiffOptions(compare_sideset_df=True)

    assert diff(first, second, options=options)
    assert not diff(first, changed, options=options)


@pytest.mark.parametrize(
    ("element_type", "nodes", "side", "dimension", "expected"),
    [
        ("hex8", 8, 6, 3, 4),
        ("tetra10", 10, 1, 3, 6),
        ("wedge6", 6, 3, 3, 4),
        ("wedge6", 6, 4, 3, 3),
        ("pyramid5", 5, 1, 3, 3),
        ("pyramid5", 5, 5, 3, 4),
        ("quad4", 4, 1, 2, 2),
        ("shell4", 4, 2, 3, 4),
        ("shell4", 4, 3, 3, 2),
        ("shell8", 8, 6, 3, 3),
        ("tri6", 6, 3, 2, 3),
        ("hex8", 8, 7, 3, None),
        ("sphere", 1, 1, 3, None),
    ],
)
def test_side_node_count(
    element_type: str, nodes: int, side: int, dimension: int, expected: int | None
) -> None:
    assert side_node_count(element_type, nodes, side, dimension=dimension) == expected


def test_coincident_elements_are_not_a_unique_match(tmp_path: Path) -> None:
    path = tmp_path / "overlaid.exo"
    with ExodusWriter.create(path) as w:
        w.initialize("overlaid", 2, 8, 2, element_blocks=1)
        w.write_coordinates(np.vstack([SQUARE, SQUARE]))
        w.define_element_block(1, "quad4", [[1, 2, 3, 4], [5, 6, 7, 8]])

    with (
        ExodusFile.open(path) as a,
        ExodusFile.open(path) as b,
        pytest.warns(UserWarning, match="several candidates"),
    ):
        with pytest.raises(MeshMatchError, match="share a match"):
            build_mesh_map(a, b)
        build_mesh_map(a, b, require_unique_mapping=False)

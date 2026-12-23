# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

"""Files with unusual but valid contents.

Sets that are empty or lack distribution factors in some component files,
variables stored in an unexpected order or without a name, and files without
time steps.
"""

from pathlib import Path

import numpy as np
import pytest

from exodusii.api.copy import copy_file
from exodusii.api.diff import STEP_OFFSET_AUTOMATIC
from exodusii.api.diff import DiffOptions
from exodusii.api.diff import diff
from exodusii.api.file import ExodusFile
from exodusii.api.parallel import ParallelExodusFile
from exodusii.api.query import query
from exodusii.api.writer import ExodusWriter
from exodusii.core.errors import ExodusConsistencyError
from exodusii.core.errors import ExodusInvalidTimeError
from exodusii.core.errors import ExodusLookupError

# Two unit quads side by side; rank r owns element r + 1.
COORDS = np.asarray([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]], dtype=float)
RANK_NODES = {0: [1, 2, 5, 4], 1: [2, 3, 6, 5]}


def _write_ranks(
    tmp_path: Path,
    *,
    sides: tuple[list[int], list[int]] = ([1], [1]),
    side_factors: tuple[list[float] | None, list[float] | None] = (None, None),
    element_factors: tuple[list[float] | None, list[float] | None] = (None, None),
    element_type: str = "QUAD4",
    global_names: tuple[str, ...] = (),
) -> list[Path]:
    paths = []
    for rank, nodes in RANK_NODES.items():
        path = tmp_path / f"part.exo.2.{rank}"
        with ExodusWriter.create(path) as w:
            w.initialize("t", 2, 4, 1, element_blocks=1, side_sets=1, element_sets=1)
            w.write_coordinates(COORDS[np.asarray(nodes) - 1])
            w.write_node_id_map(nodes)
            w.write_element_id_map([rank + 1])
            w.define_element_block(1, element_type, [[1, 2, 3, 4]])
            elements = [1] * len(sides[rank])
            w.define_side_set(
                20, elements, sides[rank], distribution_factors=side_factors[rank], name="edge"
            )
            w.define_element_set(
                30, elements, distribution_factors=element_factors[rank], name="cells"
            )
            if global_names:
                w.define_global_variables(global_names)
        paths.append(path)
    return paths


def _write_mesh(
    path: Path,
    *,
    steps: int = 0,
    node_names: tuple[str, ...] = ("T",),
    node_ids: tuple[int, ...] = (1, 2, 3, 4),
) -> Path:
    square = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    with ExodusWriter.create(path) as w:
        w.initialize("t", 2, 4, 1, element_blocks=1)
        w.write_coordinates(square[np.asarray(node_ids) - 1])
        w.write_node_id_map(node_ids)
        w.define_element_block(1, "QUAD4", [np.argsort(node_ids) + 1])
        w.define_node_variables(node_names)
        for step in range(steps):
            w.write_time(float(step))
            for index, name in enumerate(node_names, start=1):
                w.write_node_values(name, np.full(4, float(index)))
    return path


def test_side_factors_missing_from_one_rank_are_ones(tmp_path: Path) -> None:
    paths = _write_ranks(tmp_path, side_factors=(None, [7.0, 8.0]))
    joined = tmp_path / "joined.exo"
    with ParallelExodusFile.open(*paths) as pef:
        np.testing.assert_array_equal(pef.side_set(20).dist_facts, [1.0, 1.0, 7.0, 8.0])
        pef.write(joined)
    with ExodusFile.open(joined) as exo:
        side_set = exo.side_set(20)
        np.testing.assert_array_equal(side_set.elems, [1, 2])
        np.testing.assert_array_equal(side_set.dist_facts, [1.0, 1.0, 7.0, 8.0])


def test_missing_side_factors_follow_one_factor_per_side(tmp_path: Path) -> None:
    paths = _write_ranks(tmp_path, side_factors=([5.0], None))
    with ParallelExodusFile.open(*paths) as pef:
        np.testing.assert_array_equal(pef.side_set(20).dist_facts, [5.0, 1.0])


def test_undeterminable_missing_side_factors_raise(tmp_path: Path) -> None:
    paths = _write_ranks(tmp_path, side_factors=(None, [7.0, 8.0]), element_type="CUSTOM")
    with (
        ParallelExodusFile.open(*paths) as pef,
        pytest.raises(ExodusConsistencyError, match="side_set 20"),
    ):
        pef.side_set(20)


def test_element_set_factors_missing_from_one_rank_are_ones(tmp_path: Path) -> None:
    paths = _write_ranks(tmp_path, element_factors=(None, [7.0]))
    joined = tmp_path / "joined.exo"
    with ParallelExodusFile.open(*paths) as pef:
        pef.write(joined)
    with ExodusFile.open(joined) as exo:
        np.testing.assert_array_equal(exo.element_set(30).dist_facts, [1.0, 7.0])


def test_sets_empty_on_every_rank(tmp_path: Path) -> None:
    paths = _write_ranks(tmp_path, sides=([], []))
    joined = tmp_path / "joined.exo"
    with ParallelExodusFile.open(*paths) as pef:
        assert pef.side_set(20).count == 0
        assert pef.side_set(20).name == "edge"
        assert pef.element_set(30).count == 0
        with pytest.raises(ExodusLookupError):
            pef.side_set(99)
        pef.write(joined)
    with ExodusFile.open(joined) as exo:
        assert exo.side_set_ids().tolist() == [20]
        assert exo.side_set(20).count == 0
        assert exo.element_set(30).name == "cells"


def test_global_variables_without_time_steps(tmp_path: Path) -> None:
    paths = _write_ranks(tmp_path, global_names=("A", "B"))
    joined = tmp_path / "joined.exo"
    with ParallelExodusFile.open(*paths) as pef:
        assert pef.values("B", on="global").shape == (0,)
        pef.write(joined)
    with ExodusFile.open(joined) as exo:
        assert exo.variable_names("global") == ("A", "B")
        with pytest.raises(ExodusInvalidTimeError):
            exo.values("A", on="global", time=0)


def test_displacements_follow_axis_order(tmp_path: Path) -> None:
    path = _write_mesh(tmp_path / "d.exo", steps=1, node_names=("DISPLY", "T", "DISPLX"))
    with ExodusFile.open(path) as exo:
        assert exo.displacement_variable_names() == ("DISPLX", "DISPLY")
        np.testing.assert_array_equal(exo.displacements(time=0)[0], [3.0, 1.0])
        moved = exo.coordinates(time=0, displaced=True) - exo.coordinates()
        np.testing.assert_array_equal(moved[0], [3.0, 1.0])


def test_displacements_need_one_name_per_axis(tmp_path: Path) -> None:
    path = _write_mesh(tmp_path / "d.exo", steps=1, node_names=("DISPX", "DISPLX"))
    with ExodusFile.open(path) as exo, pytest.raises(ValueError, match="displacement"):
        exo.displacement_variable_names()


def test_query_coordinates_without_time_steps(tmp_path: Path) -> None:
    path = _write_mesh(tmp_path / "m.exo")
    with ExodusFile.open(path) as exo:
        result = query(exo, "n/coordinates")
        np.testing.assert_array_equal(result.data["COORDX"], [0.0, 1.0, 1.0, 0.0])
        assert "time" not in result.metadata
        np.testing.assert_array_equal(query(exo, "e/coordinates").data["COORDY"], [0.5])
        with pytest.raises(ExodusInvalidTimeError):
            query(exo, "n/T")


def test_diff_renumbered_meshes_without_time_steps(tmp_path: Path) -> None:
    first = _write_mesh(tmp_path / "a.exo")
    second = _write_mesh(tmp_path / "b.exo", node_ids=(3, 1, 4, 2))
    assert diff(first, second).same


def test_diff_reports_impossible_automatic_offset(tmp_path: Path) -> None:
    first = _write_mesh(tmp_path / "a.exo", steps=1)
    second = _write_mesh(tmp_path / "b.exo", steps=3)
    result = diff(first, second, DiffOptions(time_step_offset=STEP_OFFSET_AUTOMATIC))
    assert not result.same
    assert any("STEP OFFSET AUTOMATIC" in error for error in result.errors)


def _write_blank_name(path: Path, value: float) -> Path:
    """Write element variable A after an unused slot without a name."""

    with ExodusWriter.create(path) as w:
        w.initialize("t", 2, 4, 1, element_blocks=1)
        w.write_coordinates([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        w.define_element_block(1, "QUAD4", [[1, 2, 3, 4]])
        w.define_element_variables(["", "A"], truth_table=[[0, 1]])
        w.write_time(0.0)
        w.write_element_values("A", [value], block_id=1)
    return path


def test_blank_variable_names_do_not_shift_the_truth_table(tmp_path: Path) -> None:
    first = _write_blank_name(tmp_path / "a.exo", 1.0)
    second = _write_blank_name(tmp_path / "b.exo", 99.0)
    result = diff(first, second)
    assert [vd.name for vd in result.variable_diffs] == ["A"]

    copied, joined = tmp_path / "copy.exo", tmp_path / "joined.exo"
    copy_file(first, copied)
    with ParallelExodusFile.open(first) as pef:
        pef.write(joined)
    for path in (copied, joined):
        with ExodusFile.open(path) as exo:
            assert exo.variable_names("element") == ("A",)
            np.testing.assert_array_equal(exo.values("A", on="element", time=0), [1.0])


def _write_node_set(path: Path, set_id: int, nodes: list[int]) -> Path:
    with ExodusWriter.create(path) as w:
        w.initialize("t", 2, 4, 0, node_sets=1)
        w.write_coordinates([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        w.define_node_set(set_id, nodes)
    return path


def test_diff_warns_about_differing_sets(tmp_path: Path) -> None:
    first = _write_node_set(tmp_path / "a.exo", 1, [1, 2])
    other_id = _write_node_set(tmp_path / "b.exo", 2, [1, 2])
    other_nodes = _write_node_set(tmp_path / "c.exo", 1, [3, 4])
    reordered = _write_node_set(tmp_path / "d.exo", 1, [2, 1])

    result = diff(first, other_id)
    assert result.same  # as in exodiff
    assert result.warnings == [
        "node_set 1 is in the first file but not the second",
        "node_set 2 is in the second file but not the first",
    ]
    assert "node lists are not the same" in diff(first, other_nodes).warnings[0]
    assert diff(first, reordered).warnings == []


@pytest.mark.parametrize("where", ["coordinates", "times"])
def test_diff_reports_nan_coordinates_and_times(tmp_path: Path, where: str) -> None:
    paths = [tmp_path / "a.exo", tmp_path / "b.exo"]
    for path, value in zip(paths, (1.0, float("nan")), strict=True):
        with ExodusWriter.create(path) as w:
            w.initialize("t", 2, 2, 0)
            w.write_coordinates([[0.0, 0.0], [value if where == "coordinates" else 1.0, 0.0]])
            w.write_time(value if where == "times" else 1.0)
    for first, second in (paths, paths[::-1], [paths[1], paths[1]]):
        assert not diff(first, second).same
        assert diff(first, second, DiffOptions(ignore_nans=True)).same

# Copyright NTESS. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: MIT

"""``diff`` compares variable histories in bounded ranges of steps."""

from pathlib import Path

import numpy as np
import pytest

from exodusii.api import diff as diff_module
from exodusii.api.diff import DiffOptions
from exodusii.api.diff import DiffResult
from exodusii.api.diff import TimeSelection
from exodusii.api.diff import diff
from exodusii.api.writer import ExodusWriter

NODES = 4
STEPS = 7


def _write(path: Path, changes: dict[tuple[int, int], float]) -> Path:
    values = np.arange(1.0, STEPS * NODES + 1).reshape(STEPS, NODES)
    for index, value in changes.items():
        values[index] = value
    with ExodusWriter.create(path) as w:
        w.initialize("t", 2, NODES, 1, element_blocks=1, node_sets=1)
        w.write_coordinates([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        w.define_element_block(1, "QUAD4", [[1, 2, 3, 4]])
        w.define_node_set(1, [4, 2, 1, 3])
        w.define_global_variables(["G"])
        w.define_node_variables(["T"])
        w.define_element_variables(["E"])
        w.define_node_set_variables(["S"])
        for step, row in enumerate(values):
            w.write_time(float(step))
            w.write_global_values(row[:1])
            w.write_node_values("T", row)
            w.write_element_values("E", row[1:2], block_id=1)
            w.write_node_set_values("S", row, set_id=1)
    return path


def _compare(first: Path, second: Path, options: DiffOptions) -> str:
    result: DiffResult = diff(first, second, options)
    return repr(result.variable_diffs) + repr(result.errors) + str(result.same)


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {(1, 1): 7.0, (5, 2): 99.0},  # the largest difference is in a later range
        {(1, 1): 99.0, (5, 2): 24.0},  # ... in an earlier range
        {(1, 1): float("inf"), (4, 1): float("nan")},  # NaN wins
        {(0, 0): float("nan"), (6, 3): float("nan")},  # the first NaN is reported
    ],
)
@pytest.mark.parametrize("ignore_nans", [False, True])
@pytest.mark.parametrize("interpolating", [False, True])
def test_result_does_not_depend_on_the_range(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changes: dict[tuple[int, int], float],
    ignore_nans: bool,
    interpolating: bool,
) -> None:
    first = _write(tmp_path / "a.exo", {})
    second = _write(tmp_path / "b.exo", changes)
    selection = TimeSelection(interpolating=interpolating, time_value_scale=0.75)
    options = DiffOptions(time_selection=selection, ignore_nans=ignore_nans, show_all=True)

    whole = _compare(first, second, options)
    for values in (1, 2 * NODES, 3 * NODES):
        monkeypatch.setattr(diff_module, "_COMPARE_BUFFER_VALUES", values)
        assert _compare(first, second, options) == whole

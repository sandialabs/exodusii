# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

"""Tests for the ``exodiff`` command-line interface."""

import json
from io import StringIO
from pathlib import Path

import numpy as np

from exodusii.api.command_file import read_command_file
from exodusii.api.diff import DiffOptions
from exodusii.api.diff import TimeSelection
from exodusii.api.writer import ExodusWriter
from exodusii.cli.exodiff import Diff
from exodusii.cli.exodiff import main
from exodusii.core.tolerance import Tolerance
from exodusii.core.tolerance import ToleranceMode

_SAME = 0
_ERROR = 1
_DIFFERENT = 2


def _coords() -> np.ndarray:
    return np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=float)


def _write(path: Path, *, temp_offset: float = 0.0) -> None:
    with ExodusWriter.create(path) as writer:
        writer.initialize("cli", 2, 4, 1, element_blocks=1)
        writer.write_coordinates(_coords())
        writer.define_element_block(10, "quad", [[1, 2, 3, 4]])
        writer.define_global_variables(["TM_STEP"])
        writer.define_node_variables(["TEMP"])
        writer.write_time(0.0)
        writer.write_global_values([0.0])
        writer.write_node_values("TEMP", [10.0, 20.0, 30.0, 40.0])
        writer.write_time(1.0)
        writer.write_global_values([1.0])
        writer.write_node_values("TEMP", np.array([11.0, 21.0, 31.0, 41.0]) + temp_offset)


# ---------------------------------------------------------------------------
# Text mode
# ---------------------------------------------------------------------------


def test_identical_files_return_zero(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b)
    stream = StringIO()

    status = main([str(a), str(b)], file=stream)

    assert status == _SAME
    assert "Files are the same" in stream.getvalue()


def test_different_files_return_two(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b, temp_offset=5.0)
    stream = StringIO()

    status = main([str(a), str(b)], file=stream)

    assert status == _DIFFERENT
    text = stream.getvalue()
    assert "Files are different" in text
    assert "TEMP" in text


def test_missing_file_returns_error(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    _write(a)
    missing = tmp_path / "does_not_exist.exo"
    stream = StringIO()

    status = main([str(a), str(missing)], file=stream)

    assert status == _ERROR


def test_tolerance_flag_absorbs_difference(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b, temp_offset=1.0e-4)
    stream = StringIO()

    # Loose absolute tolerance -> same.
    status = main(["--absolute", "-t", "1.0", str(a), str(b)], file=stream)
    assert status == _SAME


def test_exclude_flag(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b, temp_offset=5.0)
    stream = StringIO()

    status = main(["-x", "TEMP", str(a), str(b)], file=stream)
    assert status == _SAME


def test_quiet_suppresses_variable_listing(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b, temp_offset=5.0)
    stream = StringIO()

    status = main(["-q", str(a), str(b)], file=stream)
    assert status == _DIFFERENT
    text = stream.getvalue()
    # The per-variable line is suppressed, but the verdict remains.
    assert "TEMP:" not in text
    assert "Files are different" in text


# ---------------------------------------------------------------------------
# JSON mode
# ---------------------------------------------------------------------------


def test_json_output_same(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b)
    stream = StringIO()

    status = main(["--format", "json", str(a), str(b)], file=stream)
    assert status == _SAME
    payload = json.loads(stream.getvalue())
    assert payload["ok"] is True
    assert payload["same"] is True
    assert payload["variable_diffs"] == []


def test_json_output_different(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b, temp_offset=5.0)
    stream = StringIO()

    status = main(["--format", "json", str(a), str(b)], file=stream)
    assert status == _DIFFERENT
    payload = json.loads(stream.getvalue())
    assert payload["ok"] is True
    assert payload["same"] is False
    names = {vd["name"] for vd in payload["variable_diffs"]}
    assert "TEMP" in names


def test_json_output_error(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    _write(a)
    stream = StringIO()

    status = main(["--format", "json", str(a), str(tmp_path / "missing.exo")], file=stream)
    assert status == _ERROR
    payload = json.loads(stream.getvalue())
    assert payload["ok"] is False
    assert "error" in payload


def test_json_terse_is_single_line(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b)
    stream = StringIO()

    main(["--format", "json", "--terse", str(a), str(b)], file=stream)
    output = stream.getvalue().strip()
    assert "\n" not in output


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def test_parser_builds() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    Diff.setup_parser(parser)
    args = parser.parse_args(["one.exo", "two.exo", "--absolute", "-t", "1e-3"])
    assert args.file1 == "one.exo"
    assert args.file2 == "two.exo"
    assert args.mode == "absolute"
    assert args.tolerance == 1e-3


# ---------------------------------------------------------------------------
# Phase 2 — time-step selection flags (CLI)
# ---------------------------------------------------------------------------


def _write_ms(path: Path, *, n_steps: int = 4, temp_fn=None) -> None:
    """Write a minimal 4-node multi-step file."""
    coords = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=float)
    with ExodusWriter.create(path) as writer:
        writer.initialize("ms", 2, 4, 1, element_blocks=1)
        writer.write_coordinates(coords)
        writer.define_element_block(10, "quad", [[1, 2, 3, 4]])
        writer.define_node_variables(["TEMP"])
        for s in range(n_steps):
            writer.write_time(float(s))
            val = temp_fn(s) if temp_fn else float(s)
            writer.write_node_values("TEMP", np.full(4, val))


def test_start_flag(tmp_path: Path) -> None:
    """--start 3 skips steps 1-2 even when they differ."""
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write_ms(a, n_steps=4)
    # Steps 0-1 (1-based 1-2) differ; steps 2-3 (1-based 3-4) match.
    _write_ms(b, n_steps=4, temp_fn=lambda s: float(s) if s >= 2 else float(s) + 100.0)
    stream = StringIO()
    assert main(["--start", "3", str(a), str(b)], file=stream) == _SAME


def test_stop_flag(tmp_path: Path) -> None:
    """--stop 2 compares only steps 1-2; later differing steps are ignored."""
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write_ms(a, n_steps=4)
    _write_ms(b, n_steps=4, temp_fn=lambda s: float(s) if s < 2 else float(s) + 100.0)
    stream = StringIO()
    assert main(["--stop", "2", str(a), str(b)], file=stream) == _SAME


def test_increment_flag(tmp_path: Path) -> None:
    """--increment 2 skips even-indexed steps (1-based 2, 4) that differ."""
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write_ms(a, n_steps=4)
    _write_ms(b, n_steps=4, temp_fn=lambda s: float(s) if s % 2 == 0 else float(s) + 100.0)
    stream = StringIO()
    assert main(["--increment", "2", str(a), str(b)], file=stream) == _SAME


def test_last_flag(tmp_path: Path) -> None:
    """--start LAST compares only the final step on each file."""
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write_ms(a, n_steps=3)
    _write_ms(b, n_steps=3, temp_fn=lambda s: float(s) if s == 2 else float(s) + 50.0)
    stream = StringIO()
    assert main(["--start", "LAST", str(a), str(b)], file=stream) == _SAME


def test_exclude_steps_flag(tmp_path: Path) -> None:
    """--exclude-steps 2,4 skips those steps even when they differ."""
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write_ms(a, n_steps=4)
    _write_ms(b, n_steps=4, temp_fn=lambda s: float(s) if s in (0, 2) else float(s) + 200.0)
    stream = StringIO()
    assert main(["--exclude-steps", "2,4", str(a), str(b)], file=stream) == _SAME


def test_interpolate_flag(tmp_path: Path) -> None:
    """--interpolate with midpoint file-1 times gives same values via interpolation."""
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    coords = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=float)

    with ExodusWriter.create(a) as writer:
        writer.initialize("i", 2, 4, 1, element_blocks=1)
        writer.write_coordinates(coords)
        writer.define_element_block(10, "quad", [[1, 2, 3, 4]])
        writer.define_node_variables(["TEMP"])
        for s in range(3):
            writer.write_time(float(s) + 0.5)
            writer.write_node_values("TEMP", np.full(4, (s + 0.5) * 10.0))

    with ExodusWriter.create(b) as writer:
        writer.initialize("i", 2, 4, 1, element_blocks=1)
        writer.write_coordinates(coords)
        writer.define_element_block(10, "quad", [[1, 2, 3, 4]])
        writer.define_node_variables(["TEMP"])
        for s in range(4):
            writer.write_time(float(s))
            writer.write_node_values("TEMP", np.full(4, float(s * 10)))

    stream = StringIO()
    status = main(
        [
            "--interpolate",
            "--absolute",
            "-t",
            "1e-10",
            "--final-time-tolerance",
            "0.5",
            "--no-coordinates",
            str(a),
            str(b),
        ],
        file=stream,
    )
    assert status == _SAME, stream.getvalue()

    # Without a final-time tolerance the final times (2.5 vs 3.0) differ.
    stream = StringIO()
    status = main(
        ["--interpolate", "--absolute", "-t", "1e-10", "--no-coordinates", str(a), str(b)],
        file=stream,
    )
    assert status == _DIFFERENT
    assert "final database times differ" in stream.getvalue()


# ---------------------------------------------------------------------------
# `python -m exodusii diff` subcommand (same logic, routed through cli.main)
# ---------------------------------------------------------------------------


def test_module_diff_subcommand_same(tmp_path: Path) -> None:
    from exodusii.cli.main import main as module_main

    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b)
    stream = StringIO()

    status = module_main(["diff", str(a), str(b)], file=stream)

    assert status == _SAME
    assert "Files are the same" in stream.getvalue()


def test_module_diff_subcommand_different(tmp_path: Path) -> None:
    from exodusii.cli.main import main as module_main

    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b, temp_offset=5.0)
    stream = StringIO()

    status = module_main(["diff", str(a), str(b)], file=stream)

    assert status == _DIFFERENT
    text = stream.getvalue()
    assert "Files are different" in text
    assert "TEMP" in text


def test_module_diff_subcommand_json_terse(tmp_path: Path) -> None:
    from exodusii.cli.main import main as module_main

    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b)
    stream = StringIO()

    status = module_main(["diff", str(a), str(b), "--format", "json", "--terse"], file=stream)

    assert status == _SAME
    text = stream.getvalue().strip()
    assert "\n" not in text  # terse == single line
    payload = json.loads(text)
    assert payload["ok"] is True
    assert payload["same"] is True


def test_module_diff_matches_standalone(tmp_path: Path) -> None:
    """The diff subcommand and the standalone exodiff main agree bit-for-bit."""
    from exodusii.cli.main import main as module_main

    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b, temp_offset=5.0)

    standalone = StringIO()
    standalone_rc = main([str(a), str(b), "--format", "json"], file=standalone)

    via_module = StringIO()
    module_rc = module_main(["diff", str(a), str(b), "--format", "json"], file=via_module)

    assert standalone_rc == module_rc
    assert standalone.getvalue() == via_module.getvalue()


# ---------------------------------------------------------------------------
# Command file (-f / --command-file)
# ---------------------------------------------------------------------------


def test_command_file_loose_tolerance_makes_same(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b, temp_offset=0.5)  # TEMP differs by 0.5

    cmd = tmp_path / "cmds"
    cmd.write_text("DEFAULT TOLERANCE absolute 1.0\n")
    stream = StringIO()

    status = main(["-f", str(cmd), str(a), str(b)], file=stream)

    assert status == _SAME
    assert "Files are the same" in stream.getvalue()


def test_command_file_exclude_hides_difference(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b, temp_offset=5.0)

    cmd = tmp_path / "cmds"
    cmd.write_text("NODAL VARIABLES (all)\n\t!TEMP\n")
    stream = StringIO()

    status = main(["-f", str(cmd), str(a), str(b)], file=stream)

    assert status == _SAME


def test_cli_flag_overrides_command_file(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b, temp_offset=0.5)

    # File says "loose" (same), but a tight CLI tolerance overrides -> different.
    cmd = tmp_path / "cmds"
    cmd.write_text("DEFAULT TOLERANCE absolute 1.0\nNODAL VARIABLES (all)\n")
    stream = StringIO()

    status = main(
        ["-f", str(cmd), "--absolute", "--tolerance", "1e-9", str(a), str(b)], file=stream
    )

    assert status == _DIFFERENT


def test_command_file_inert_directive_warns(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b)

    cmd = tmp_path / "cmds"
    cmd.write_text("PEDANTIC\n")
    stream = StringIO()

    status = main(["-f", str(cmd), str(a), str(b)], file=stream)

    assert status == _SAME
    assert "no effect" in stream.getvalue()


def test_command_file_bad_directive_is_error(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b)

    cmd = tmp_path / "cmds"
    cmd.write_text("NONSENSE directive\n")
    stream = StringIO()

    status = main(["-f", str(cmd), str(a), str(b), "--format", "json"], file=stream)

    assert status == _ERROR
    payload = json.loads(stream.getvalue())
    assert payload["ok"] is False
    assert payload["error"]["type"] == "CommandFileError"


# ---------------------------------------------------------------------------
# YAML command file + --emit-options
# ---------------------------------------------------------------------------


def test_yaml_command_file_loose_tolerance(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b, temp_offset=0.5)

    cmd = tmp_path / "opts.yaml"
    cmd.write_text("tolerances:\n  default: {mode: absolute, value: 1.0}\n")
    stream = StringIO()

    status = main(["-f", str(cmd), str(a), str(b)], file=stream)

    assert status == _SAME
    assert "Files are the same" in stream.getvalue()


def test_emit_options_to_stdout(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b)
    stream = StringIO()

    status = main(["--absolute", "-t", "1e-8", "--emit-options", "-", str(a), str(b)], file=stream)

    assert status == _SAME
    text = stream.getvalue()
    assert "version: 1" in text
    assert "mode: absolute" in text
    # No diff was performed.
    assert "Files are" not in text


def test_emit_options_to_file_then_reload(tmp_path: Path) -> None:
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    _write(a)
    _write(b, temp_offset=0.5)

    emitted = tmp_path / "emitted.yaml"

    # Emit options that would make the files compare equal (loose absolute tol).
    rc_emit = main(
        ["--absolute", "-t", "1.0", "--emit-options", str(emitted), str(a), str(b)], file=StringIO()
    )
    assert rc_emit == _SAME
    assert emitted.exists()

    # Feed the emitted YAML back in as the command file.
    stream = StringIO()
    status = main(["-f", str(emitted), str(a), str(b)], file=stream)
    assert status == _SAME


def test_time_tolerance_follows_default_tolerance(tmp_path: Path) -> None:
    # exodiff applies the default tolerance (-t / mode / floor) to time values.
    a = tmp_path / "a.exo"
    b = tmp_path / "b.exo"
    for path, t in ((a, 1.0), (b, 1.001)):
        with ExodusWriter.create(path) as writer:
            writer.initialize("t", 1, 1, 0)
            writer.write_coordinates([[0.0]])
            writer.write_time(t)

    assert main([str(a), str(b)], file=StringIO()) == _DIFFERENT
    assert main(["--absolute", "-t", "0.01", str(a), str(b)], file=StringIO()) == _SAME


# ---------------------------------------------------------------------------
# Command-line flags on top of a command file
# ---------------------------------------------------------------------------


def _effective_options(tmp_path: Path, text: str, *flags: str) -> DiffOptions:
    command_file = tmp_path / "commands.txt"
    command_file.write_text(text)
    emitted = tmp_path / "effective.yaml"
    argv = ["a.exo", "b.exo", "-f", str(command_file), "--emit-options", str(emitted), *flags]
    assert main(argv) == 0
    return read_command_file(emitted).options


def test_time_flags_keep_the_rest_of_the_command_file(tmp_path: Path) -> None:
    text = "INTERPOLATE\nEXCLUDE TIMES 2\nSTEP OFFSET 1\n"
    options = _effective_options(tmp_path, text, "--stop", "5", "--exclude-steps", "3")
    assert options.time_selection == TimeSelection(
        stop=5, interpolating=True, time_step_offset=1, exclude_steps=frozenset({2, 3})
    )


def test_tolerance_flags_keep_the_rest_of_the_command_file(tmp_path: Path) -> None:
    text = "DEFAULT TOLERANCE RELATIVE 1e-3\n"
    options = _effective_options(tmp_path, text, "--floor", "1e-12")
    assert options.default_tolerance == Tolerance(ToleranceMode.RELATIVE, 1.0e-3, 1.0e-12)


def test_flag_equal_to_its_default_overrides_the_command_file(tmp_path: Path) -> None:
    text = "DEFAULT TOLERANCE RELATIVE 1e-3\nCOORDINATES ABSOLUTE 1e-2\nSTEP OFFSET 1\n"
    flags = ("-t", "1e-6", "--coordinate-tolerance", "1e-6", "-T", "0")
    options = _effective_options(tmp_path, text, *flags)
    assert options.default_tolerance.value == 1.0e-6
    assert options.coordinate_tolerance.value == 1.0e-6
    assert options.time_selection is None


def test_infinite_value_exits_different(tmp_path: Path) -> None:
    first, second = tmp_path / "a.exo", tmp_path / "b.exo"
    _write_ms(first, temp_fn=lambda s: 1.0)
    _write_ms(second, temp_fn=lambda s: float("inf") if s == 3 else 1.0)
    assert main([str(first), str(second)]) == 2


def test_command_file_without_variables_warns(tmp_path: Path, capsys) -> None:
    first, second = tmp_path / "a.exo", tmp_path / "b.exo"
    _write_ms(first)
    _write_ms(second)
    command_file = tmp_path / "commands.txt"
    command_file.write_text("DEFAULT TOLERANCE RELATIVE 1e-3\n")
    assert main([str(first), str(second), "-f", str(command_file)]) == 0
    assert "no variables were compared" in capsys.readouterr().out

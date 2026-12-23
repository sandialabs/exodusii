# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

"""Command-line interface for exodiff-style comparison.

Provides ``exodiff``-like behavior on top of :mod:`exodusii.api.diff`.
Supports matched mesh ordering and coordinate-based mesh matching
(``--match-coordinates``), and offers both a human-readable and a JSON
output mode.  Time-step selection and linear interpolation (Phase 2) are
fully supported.

Return codes follow the SEACAS ``exodiff`` convention:

* ``0`` -- files are the same
* ``1`` -- an error occurred (I/O, structural mismatch)
* ``2`` -- files differ
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from typing import Any
from typing import TextIO

from exodusii.api.diff import STEP_OFFSET_AUTOMATIC
from exodusii.api.diff import STEP_OFFSET_MATCH
from exodusii.api.diff import DiffOptions
from exodusii.api.diff import DiffResult
from exodusii.api.diff import TimeSelection
from exodusii.api.diff import diff
from exodusii.cli._command import Command
from exodusii.core.tolerance import Tolerance
from exodusii.core.tolerance import ToleranceMode

__all__ = ["COMMAND", "Diff", "add_arguments", "run_diff"]

COMMAND = "diff"

_SAME = 0
_ERROR = 1
_DIFFERENT = 2


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add all exodiff arguments to *parser*.

    Shared by the standalone ``exodiff`` parser and the ``python -m exodusii
    diff`` subparser so the two interfaces stay in lock-step.
    """
    parser.add_argument("file1", help="First Exodus database path.")
    parser.add_argument("file2", help="Second Exodus database path.")

    parser.add_argument(
        "-f",
        "--command-file",
        default=None,
        metavar="PATH",
        help=(
            "Read tolerances and comparison directives from a command file.  "
            "The format is auto-detected: YAML (preferred, modern) or the "
            "legacy SEACAS exodiff text grammar.  Explicit command-line "
            "tolerance/selection flags override values from the file."
        ),
    )
    parser.add_argument(
        "--emit-options",
        default=None,
        metavar="PATH",
        help=(
            "Write the effective diff options (after applying the command "
            "file and any CLI flags) to PATH as a YAML command file, then "
            "exit without comparing.  Use '-' to write to stdout."
        ),
    )

    tol = parser.add_argument_group("tolerance")
    tol.add_argument(
        "-t",
        "--tolerance",
        type=float,
        default=None,
        metavar="VALUE",
        help="Default tolerance value. [default: 1e-6]",
    )
    mode = tol.add_mutually_exclusive_group()
    mode.add_argument(
        "--relative",
        dest="mode",
        action="store_const",
        const="relative",
        help="Use relative tolerance. [default]",
    )
    mode.add_argument(
        "--absolute",
        dest="mode",
        action="store_const",
        const="absolute",
        help="Use absolute tolerance.",
    )
    mode.add_argument(
        "--combined",
        dest="mode",
        action="store_const",
        const="combined",
        help="Use combined tolerance.",
    )
    mode.add_argument(
        "--eigen-relative",
        dest="mode",
        action="store_const",
        const="eigenrel",
        help="Use eigen relative tolerance.",
    )
    mode.add_argument(
        "--eigen-absolute",
        dest="mode",
        action="store_const",
        const="eigenabs",
        help="Use eigen absolute tolerance.",
    )
    mode.add_argument(
        "--eigen-combined",
        dest="mode",
        action="store_const",
        const="eigencom",
        help="Use eigen combined tolerance.",
    )
    mode.add_argument(
        "--ulps-float",
        dest="mode",
        action="store_const",
        const="ulps_float",
        help="Use single-precision ULPs tolerance.",
    )
    mode.add_argument(
        "--ulps-double",
        dest="mode",
        action="store_const",
        const="ulps_double",
        help="Use double-precision ULPs tolerance.",
    )
    tol.add_argument(
        "--floor",
        type=float,
        default=None,
        metavar="VALUE",
        help="Floor below which values are treated as equal. [default: 0]",
    )
    tol.add_argument(
        "--use-old-floor", action="store_true", help="Use the older floor definition |a-b| < floor."
    )
    tol.add_argument(
        "--coordinate-tolerance",
        type=float,
        default=None,
        metavar="VALUE",
        help="Absolute tolerance for nodal coordinates. [default: 1e-6]",
    )

    sel = parser.add_argument_group("selection")
    sel.add_argument(
        "-x",
        "--exclude",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Exclude a variable by name (repeatable).  Note: in SEACAS exodiff "
            "-x excludes time steps; use --exclude-steps for that."
        ),
    )
    sel.add_argument(
        "--case-sensitive",
        action="store_true",
        help="Match variable names case-sensitively (default: case-insensitive).",
    )
    sel.add_argument(
        "--no-coordinates", action="store_true", help="Do not compare nodal coordinates."
    )
    sel.add_argument(
        "--no-attributes", action="store_true", help="Do not compare block attributes."
    )
    sel.add_argument(
        "--ignore-nans",
        action="store_true",
        help=(
            "Skip NaN values (exodiff -ignore_nans).  By default any NaN in "
            "either file is a difference."
        ),
    )

    ts = parser.add_argument_group("time-step selection")
    ts.add_argument(
        "-T",
        "--time-step-offset",
        type=int,
        default=None,
        metavar="N",
        help="Offset: file1_step = file2_step + N.",
    )
    ts.add_argument(
        "--start",
        type=str,
        default=None,
        metavar="N|LAST",
        help=(
            "First file-2 step to compare (1-based). [default: 1]  "
            "Use 'LAST' to compare only the final step on each file."
        ),
    )
    ts.add_argument(
        "--stop",
        type=int,
        default=None,
        metavar="N",
        help="Last file-2 step to compare, inclusive. [default: all]",
    )
    ts.add_argument(
        "--increment", type=int, default=None, metavar="N", help="Step stride. [default: 1]"
    )
    ts.add_argument(
        "--exclude-steps",
        type=str,
        default=None,
        metavar="N[,N...]",
        help="Comma-separated 1-based file-2 step numbers to skip.",
    )
    ts.add_argument(
        "--time-scale",
        type=float,
        default=None,
        metavar="S",
        help="Multiply file-1 time values by S before matching. [default: 1.0]",
    )
    ts.add_argument(
        "--time-offset",
        type=float,
        default=None,
        metavar="O",
        help="Add O to file-1 time values before matching. [default: 0.0]",
    )
    ts.add_argument(
        "--final-time-tolerance",
        type=float,
        default=None,
        metavar="VALUE",
        help=(
            "With --interpolate, the last file-1 time must match the last file-2 "
            "time within this (relative) tolerance. [default: 0.0]"
        ),
    )
    ts.add_argument(
        "-TA",
        "--auto-step-offset",
        action="store_true",
        help="Automatic step offset: align the last steps of both files (exodiff -TA).",
    )
    ts.add_argument(
        "-TM",
        "--match-step-offset",
        action="store_true",
        help=(
            "Automatic step offset: align file-2's first time with the closest "
            "file-1 time (exodiff -TM)."
        ),
    )
    ts.add_argument(
        "--interpolate",
        action="store_true",
        help=(
            "Interpolate file-2 values to each file-1 time.  "
            "Steps whose file-1 time is outside the file-2 time range are skipped."
        ),
    )

    mm = parser.add_argument_group("mesh matching")
    mm.add_argument(
        "--match-coordinates",
        action="store_true",
        help=(
            "Enable coordinate-based mesh matching.  Builds a permutation map "
            "from spatial coordinates before comparison, allowing files whose "
            "nodes and elements are in different orders to be compared correctly."
        ),
    )
    mm.add_argument(
        "--match-file-order",
        action="store_true",
        help=(
            "Match nodes and elements by file position instead of by global ID "
            "(exodiff -match_file_order); differing ID maps are then a "
            "difference.  By default entities are matched by their ID maps."
        ),
    )
    mm.add_argument(
        "--matching-tolerance",
        type=float,
        default=None,
        metavar="VALUE",
        help=(
            "Per-axis spatial tolerance used when building the mesh map. "
            "[default: 1e-6]  Independent of --coordinate-tolerance."
        ),
    )
    mm.add_argument(
        "--allow-partial-match",
        action="store_true",
        help=(
            "When coordinate matching cannot find a unique match for every "
            "node or element, issue a warning rather than aborting.  "
            "By default, a failed match is a fatal error."
        ),
    )

    out = parser.add_argument_group("output")
    out.add_argument(
        "--format", choices=("text", "json"), default="text", help="Output format. [default: text]"
    )
    out.add_argument("--terse", action="store_true", help="For JSON output, emit compact JSON.")
    out.add_argument(
        "--show-all",
        action="store_true",
        help="Report every compared variable, not only those exceeding tolerance.",
    )
    out.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress the per-variable difference listing (text mode).",
    )


class Diff(Command):
    """Compare two ExodusII databases (pure-Python exodiff).

    Supports both matched mesh ordering (default) and coordinate-based
    mesh matching (--match-coordinates).  Return codes follow the SEACAS
    exodiff convention: 0 same / 1 error / 2 different.
    """

    name = "diff"

    @staticmethod
    def setup_parser(parser: argparse.ArgumentParser) -> None:
        """Register exodiff arguments on *parser*.

        Note: the ``--terse`` flag from the common parent is intentionally
        not passed here because :func:`add_arguments` defines its own
        ``--terse`` with a distinct meaning (compact JSON for
        ``--format json``).
        """
        add_arguments(parser)

    def execute(
        self,
        parser: argparse.ArgumentParser,
        args: argparse.Namespace,
        *,
        file: TextIO | None = None,
    ) -> int:
        """Run the diff and return a SEACAS-style exit code."""
        return run_diff(args, file=file)


def _parse_start(value: str | None) -> int:
    """Return the 1-based start step or -1 for LAST."""
    if value is None:
        return 1
    if value.strip().upper() == "LAST":
        return -1
    return int(value)


def _parse_exclude_steps(value: str | None) -> frozenset[int]:
    """Parse ``--exclude-steps`` (``"2"``, ``"1,4"``, ``"2-5"``, ``"1-3,7"``)."""
    if not value:
        return frozenset()
    from exodusii.api.command_file import parse_step_list

    return frozenset(parse_step_list(value))


def _options_from_args(args: argparse.Namespace) -> tuple[DiffOptions, list[str]]:
    """Build :class:`DiffOptions` from parsed *args*.

    Returns the options plus any warnings (e.g. from parsing a command file).
    When ``--command-file`` is given, the file provides the base options and
    any *explicitly set* command-line flags override the corresponding fields.
    """
    # Flags the user did not give are None (or empty), so that a value equal to
    # a flag's default still overrides the command file.
    warnings: list[str] = []
    overrides: dict[str, Any] = {}
    if args.command_file:
        from exodusii.api.command_file import read_command_file

        parsed = read_command_file(args.command_file)
        base = parsed.options
        warnings.extend(parsed.warnings)
        if _tolerance_flags_set(args):
            overrides["time_tolerance"] = _override_tolerance(base.time_tolerance, args)
    else:
        base = DiffOptions()
        # As in exodiff, times use the default tolerance.
        overrides["time_tolerance"] = _override_tolerance(base.default_tolerance, args)

    if _tolerance_flags_set(args):
        default_tol = _override_tolerance(base.default_tolerance, args)
        overrides["default_tolerance"] = default_tol
        # Category defaults inherited from DEFAULT TOLERANCE follow -t too.
        for field_name in _CATEGORY_TOLERANCE_FIELDS:
            if getattr(base, field_name) == base.default_tolerance:
                overrides[field_name] = default_tol
    if args.coordinate_tolerance is not None:
        overrides["coordinate_tolerance"] = Tolerance(
            ToleranceMode.ABSOLUTE,
            args.coordinate_tolerance,
            0.0,
            use_old_floor=bool(args.use_old_floor),
        )
    if args.exclude:
        overrides["exclude"] = base.exclude | frozenset(args.exclude)
    if args.case_sensitive:
        overrides["ignore_case"] = False
    if args.no_coordinates:
        overrides["compare_coordinates"] = False
    if args.no_attributes:
        overrides["compare_attributes"] = False
    if args.show_all:
        overrides["show_all"] = True
    if args.match_coordinates:
        overrides["coordinate_matching"] = True
    if args.matching_tolerance is not None:
        overrides["matching_tolerance"] = args.matching_tolerance
    if args.allow_partial_match:
        overrides["require_unique_mapping"] = False
    if args.match_file_order:
        overrides["match_ids"] = False
    if args.ignore_nans:
        overrides["ignore_nans"] = True
    if args.final_time_tolerance is not None:
        overrides["final_time_tolerance"] = Tolerance(
            ToleranceMode.RELATIVE, args.final_time_tolerance, 0.0
        )
    overrides["time_selection"] = _override_time_selection(base._effective_time_selection(), args)

    return replace(base, **overrides), warnings


_CATEGORY_TOLERANCE_FIELDS = (
    "global_tolerance",
    "nodal_tolerance",
    "element_tolerance",
    "edge_tolerance",
    "face_tolerance",
    "node_set_tolerance",
    "side_set_tolerance",
    "edge_set_tolerance",
    "face_set_tolerance",
    "element_set_tolerance",
    "attribute_tolerance",
)


def _tolerance_flags_set(args: argparse.Namespace) -> bool:
    """Return true if any flag changing the default tolerance was given."""
    return (
        args.mode is not None
        or args.tolerance is not None
        or args.floor is not None
        or args.use_old_floor
    )


def _override_tolerance(base: Tolerance, args: argparse.Namespace) -> Tolerance:
    """Return *base* with the parts given on the command line replaced."""
    changes: dict[str, Any] = {}
    if args.mode is not None:
        changes["mode"] = ToleranceMode.parse(args.mode)
    if args.tolerance is not None:
        changes["value"] = args.tolerance
    if args.floor is not None:
        changes["floor"] = args.floor
    if args.use_old_floor:
        changes["use_old_floor"] = True
    return replace(base, **changes)


def _override_time_selection(base: TimeSelection, args: argparse.Namespace) -> TimeSelection:
    """Return *base* with the parts given on the command line replaced."""
    changes: dict[str, Any] = {}
    if args.start is not None:
        changes["start"] = _parse_start(args.start)
    if args.stop is not None:
        changes["stop"] = args.stop
    if args.increment is not None:
        changes["increment"] = args.increment
    if args.auto_step_offset:
        changes["time_step_offset"] = STEP_OFFSET_AUTOMATIC
    elif args.match_step_offset:
        changes["time_step_offset"] = STEP_OFFSET_MATCH
    elif args.time_step_offset is not None:
        changes["time_step_offset"] = args.time_step_offset
    if args.exclude_steps:
        # Adds to the command file's steps, like -x.
        changes["exclude_steps"] = base.exclude_steps | _parse_exclude_steps(args.exclude_steps)
    if args.time_scale is not None:
        changes["time_value_scale"] = args.time_scale
    if args.time_offset is not None:
        changes["time_value_offset"] = args.time_offset
    if args.interpolate:
        changes["interpolating"] = True
    return replace(base, **changes)


def _result_to_json(result: DiffResult) -> dict[str, object]:
    return {
        "same": result.same,
        "file1": result.file1,
        "file2": result.file2,
        "errors": list(result.errors),
        "differences": list(result.differences),
        "warnings": list(result.warnings),
        "coordinate_max_delta": result.coordinate_max_delta,
        "mesh_map_built": result.mesh_map_built,
        "unmatched_nodes": result.unmatched_nodes,
        "unmatched_elems": result.unmatched_elems,
        "variable_diffs": [
            {
                "entity": vd.entity,
                "name": vd.name,
                "max_delta": vd.max_delta,
                "tolerance_mode": vd.tolerance_mode,
                "exceeded": vd.exceeded,
                "time_index": vd.time_index,
                "entry_index": vd.entry_index,
                "block_id": vd.block_id,
                "set_id": vd.set_id,
                "value1": vd.value1,
                "value2": vd.value2,
            }
            for vd in result.variable_diffs
        ],
    }


def _print_text(result: DiffResult, args: argparse.Namespace, out: TextIO) -> None:
    for warning in result.warnings:
        print(f"WARNING: {warning}", file=out)
    for error in result.errors:
        print(f"ERROR: {error}", file=out)
    for difference in result.differences:
        print(f"DIFFERENCE: {difference}", file=out)

    if not args.quiet:
        exceeded = [vd for vd in result.variable_diffs if vd.exceeded or args.show_all]
        for vd in exceeded:
            loc = []
            if vd.block_id is not None:
                loc.append(f"block {vd.block_id}")
            if vd.set_id is not None:
                loc.append(f"set {vd.set_id}")
            if vd.time_index is not None:
                loc.append(f"step {vd.time_index + 1}")
            if vd.entry_index is not None:
                loc.append(f"entry {vd.entry_index}")
            where = f" ({', '.join(loc)})" if loc else ""
            flag = "" if vd.exceeded else " [within tol]"
            print(
                f"{vd.entity} {vd.name}: max {vd.tolerance_mode} diff ="
                f" {vd.max_delta:.6e}{where}{flag}",
                file=out,
            )

    if result.same:
        print("exodiff: Files are the same", file=out)
    else:
        print("exodiff: Files are different", file=out)


def run_diff(args: argparse.Namespace, *, file: TextIO | None = None) -> int:
    """Run a diff from parsed *args* and return an exit code.

    Shared by the standalone ``exodiff`` entry point and the ``python -m
    exodusii diff`` subcommand.
    """
    out = file or sys.stdout

    try:
        options, cmdfile_warnings = _options_from_args(args)
    except Exception as exc:
        if args.format == "json":
            payload = {"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}}
            json.dump(payload, out, indent=None if args.terse else 2)
            out.write("\n")
        else:
            print(f"exodiff: error: {exc}", file=sys.stderr)
        return _ERROR

    # Emit the effective options as a YAML command file and exit (no compare).
    if getattr(args, "emit_options", None):
        from exodusii.api.command_file import diff_options_to_yaml

        yaml_text = diff_options_to_yaml(options)
        if args.emit_options == "-":
            out.write(yaml_text)
        else:
            from pathlib import Path

            Path(args.emit_options).write_text(yaml_text)
        return _SAME

    try:
        result = diff(args.file1, args.file2, options)
    except Exception as exc:
        if args.format == "json":
            payload = {"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}}
            json.dump(payload, out, indent=None if args.terse else 2)
            out.write("\n")
        else:
            print(f"exodiff: error: {exc}", file=sys.stderr)
        return _ERROR

    if cmdfile_warnings:
        # Surface command-file parse warnings alongside diff warnings.
        result.warnings[:0] = cmdfile_warnings

    if args.format == "json":
        payload = {"ok": True, **_result_to_json(result)}
        json.dump(payload, out, indent=None if args.terse else 2)
        out.write("\n")
    else:
        _print_text(result, args, out)

    if result.errors:
        return _ERROR
    return _SAME if result.same else _DIFFERENT


def main(argv: list[str] | None = None, *, file: TextIO | None = None) -> int:
    """Run the ``exodiff`` CLI and return an exit code."""
    parser = argparse.ArgumentParser(
        prog="exodiff",
        description=(
            "Compare two ExodusII databases. "
            "A pure-Python, exodusii-based counterpart to SEACAS exodiff. "
            "Supports both matched mesh ordering (default) and coordinate-based "
            "mesh matching (--match-coordinates)."
        ),
    )
    Diff.setup_parser(parser)
    args = parser.parse_args(argv)
    return run_diff(args, file=file)


if __name__ == "__main__":
    raise SystemExit(main())

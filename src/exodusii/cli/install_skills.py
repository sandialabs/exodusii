# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

"""``python -m exodusii install-skills`` -- install agent guidance and skills.

Usage::

    python -m exodusii install-skills               # AGENTS.md + .agents/skills/
    python -m exodusii install-skills --claude      # CLAUDE.md + .claude/skills/
    python -m exodusii install-skills --opencode    # AGENTS.md + .opencode/skills/
    python -m exodusii install-skills --all         # every layout
"""

import argparse
import sys
from pathlib import Path
from typing import TextIO

from exodusii.agent import TARGETS
from exodusii.agent import install_skills
from exodusii.cli._command import Command

__all__ = ["InstallSkills", "main"]


class InstallSkills(Command):
    """Install exodusii's skills and agent guidance (CLAUDE.md / AGENTS.md)."""

    name = "install-skills"

    @staticmethod
    def setup_parser(parser: argparse.ArgumentParser) -> None:
        """Register the layout flags."""
        for target in TARGETS:
            default = " [default]" if target == "generic" else ""
            parser.add_argument(
                f"--{target}",
                dest="targets",
                action="append_const",
                const=target,
                help=f"Install the {target} layout.{default}",
            )
        parser.add_argument(
            "--all",
            dest="targets",
            action="store_const",
            const=list(TARGETS),
            help="Install every layout.",
        )
        parser.add_argument(
            "-C",
            "--directory",
            default=".",
            help="Directory to write into. [default: current directory]",
        )
        Command.add_terse_argument(parser)

    def execute(
        self,
        parser: argparse.ArgumentParser,
        args: argparse.Namespace,
        *,
        file: TextIO | None = None,
    ) -> int:
        """Install the requested layouts and emit a JSON summary of the written files."""
        terse = bool(getattr(args, "terse", False))
        targets = args.targets or ["generic"]
        try:
            written = install_skills(targets, root=args.directory)
        except Exception as exc:
            self.emit_json(
                {"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}},
                terse=terse,
                file=file or sys.stderr,
            )
            return 1
        self.emit_json(
            {
                "ok": True,
                "command": "install-skills",
                "targets": list(dict.fromkeys(targets)),
                "directory": str(Path(args.directory).absolute()),
                "files": [str(p) for p in written],
            },
            terse=terse,
            file=file,
        )
        return 0


def main(argv: list[str] | None = None, *, file: TextIO | None = None) -> int:
    """Standalone entry point for the ``install-skills`` subcommand."""
    parser = argparse.ArgumentParser(
        prog="python -m exodusii install-skills", description=InstallSkills.__doc__
    )
    InstallSkills.setup_parser(parser)
    args = parser.parse_args(argv)
    return InstallSkills().execute(parser, args, file=file)


if __name__ == "__main__":
    raise SystemExit(main())

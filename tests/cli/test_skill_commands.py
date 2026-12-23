# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

"""The commands the agent datasets teach must exist and parse.

Every ``python -m exodusii ...`` command quoted in the skills, the capabilities dataset and
the agent guidance template is parsed with the real CLI parser, and every
``learn capabilities TOPIC`` / ``learn skills NAME`` lookup must resolve.  This keeps the
datasets from drifting away from the code.
"""

import contextlib
import io
import json
import re
import shlex
from collections.abc import Iterator
from importlib import resources

import pytest

from exodusii.cli.learn import load_skill_dataset
from exodusii.cli.main import build_parser
from exodusii.cli.main import main

_COMMAND_RE = re.compile(r"python -m exodusii ([^\n`]*)")
# Usage synopses, not runnable commands: [OPTIONAL], (A | B), "...", COMMAND.
_PLACEHOLDER_RE = re.compile(r"[\[\]()|]|\.\.\.|\bCOMMAND\b|\bSUBCMD\b")


def _strings(obj: object) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _strings(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _strings(value)


def _sources() -> Iterator[tuple[str, str]]:
    for name, skill in load_skill_dataset().items():
        yield f"skill {name}", skill["body"]
    data = resources.files("exodusii").joinpath("data")
    capabilities = json.loads(data.joinpath("capabilities.json").read_text(encoding="utf-8"))
    for text in _strings(capabilities):
        yield "capabilities", text
    yield "guidance.md.in", data.joinpath("agent", "guidance.md.in").read_text(encoding="utf-8")


def _commands() -> list[tuple[str, str]]:
    found: dict[str, str] = {}
    for source, text in _sources():
        for match in _COMMAND_RE.finditer(text.replace("\\\n", " ")):
            command = match.group(1).split(" #")[0].strip().rstrip(".,;:")
            if command.count("'") % 2:  # closing quote of the surrounding prose
                command = command.rstrip("'").rstrip(".,;:")
            # A bare subcommand name is a mention in prose ("run `... inspect` first").
            if " " in command and not _PLACEHOLDER_RE.search(command):
                found.setdefault(command, source)
    return sorted((source, command) for command, source in found.items())


COMMANDS = _commands()


def test_datasets_quote_commands() -> None:
    assert len(COMMANDS) > 40


@pytest.mark.parametrize(("source", "command"), COMMANDS, ids=[c for _, c in COMMANDS])
def test_quoted_command_parses(source: str, command: str) -> None:
    parser, _ = build_parser()
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            parser.parse_args(shlex.split(command))
    except SystemExit as exc:
        if exc.code:
            message = stderr.getvalue().strip().splitlines()[-1]
            pytest.fail(f"{source}: 'python -m exodusii {command}' does not parse: {message}")


LEARN = sorted(
    {
        tuple(shlex.split(command)[:3])
        for _, command in COMMANDS
        if command.startswith(("learn capabilities ", "learn skills "))
        and len(shlex.split(command)) >= 3
        and not shlex.split(command)[2].isupper()  # TOPIC, SKILL placeholders
    }
)


@pytest.mark.parametrize("argv", LEARN, ids=[" ".join(a) for a in LEARN])
def test_quoted_learn_lookup_resolves(argv: tuple[str, ...]) -> None:
    stream = io.StringIO()
    assert main([*argv, "--terse"], file=stream) == 0, stream.getvalue()


def test_orientation_lists_every_skill() -> None:
    skills = load_skill_dataset()
    body = skills["exodusii-agent-orientation"]["body"]
    related = body.split("## Related skills", 1)[1]
    missing = [
        name for name in skills if name != "exodusii-agent-orientation" and name not in related
    ]
    assert not missing, f"orientation 'Related skills' does not list {missing}"

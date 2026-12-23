# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

"""Tests for ``python -m exodusii install-skills``."""

import io
import json
from pathlib import Path

import pytest

from exodusii.agent import BEGIN
from exodusii.agent import CORE_SKILLS
from exodusii.agent import END
from exodusii.agent import install_skills
from exodusii.cli.learn import load_skill_dataset
from exodusii.cli.main import main

SKILLS = sorted(load_skill_dataset())


def _files(root: Path) -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}


def _run_json(argv: list[str]) -> tuple[int, dict]:
    stream = io.StringIO()
    code = main(argv, file=stream)
    return code, json.loads(stream.getvalue())


def test_core_skills_are_installed() -> None:
    assert set(CORE_SKILLS) <= set(SKILLS)


@pytest.mark.parametrize(
    "target,guidance,skills,title",
    [
        ("claude", "CLAUDE.md", ".claude/skills", "# exodusii Guidance for Claude Code"),
        ("opencode", "AGENTS.md", ".opencode/skills", "# exodusii Guidance"),
        ("generic", "AGENTS.md", ".agents/skills", "# exodusii Guidance"),
    ],
)
def test_install_writes_guidance_block_and_skills(
    tmp_path: Path, target: str, guidance: str, skills: str, title: str
) -> None:
    written = install_skills([target], root=tmp_path)

    expected = {f"{skills}/{name}/SKILL.md" for name in SKILLS} | {guidance}
    assert {str(p) for p in written} == expected == _files(tmp_path)
    text = (tmp_path / guidance).read_text()
    assert text.startswith(f"{BEGIN}\n{title}\n")
    assert text.endswith(f"{END}\n")
    assert f"installed under `{skills}/`" in text
    assert "@@" not in text
    for name in CORE_SKILLS:
        assert f"- `{name}`" in text
    for name in SKILLS:
        skill = (tmp_path / skills / name / "SKILL.md").read_text()
        assert skill.startswith(f"---\nname: {name}\n")


def test_install_appends_block_to_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "AGENTS.md"
    path.write_text("# Project guidance\n\nKeep this.\n")

    install_skills(["generic"], root=tmp_path)

    text = path.read_text()
    assert text.startswith(f"# Project guidance\n\nKeep this.\n\n{BEGIN}\n")
    assert text.count(BEGIN) == 1


def test_install_refreshes_existing_block_only(tmp_path: Path) -> None:
    path = tmp_path / "CLAUDE.md"
    path.write_text(f"# mine\n\n{BEGIN}\nstale\n{END}\nafter\n")

    install_skills(["claude"], root=tmp_path)
    install_skills(["claude"], root=tmp_path)

    text = path.read_text()
    assert text.startswith(f"# mine\n\n{BEGIN}\n")
    assert text.endswith(f"{END}\nafter\n")
    assert text.count(BEGIN) == 1
    assert "stale" not in text


def test_install_leaves_other_tools_blocks_alone(tmp_path: Path) -> None:
    path = tmp_path / "AGENTS.md"
    other = "<!-- BEGIN CANARY GUIDANCE -->\ncanary\n<!-- END CANARY GUIDANCE -->\n"
    path.write_text(other)

    install_skills(["generic"], root=tmp_path)

    assert path.read_text().startswith(other)


def test_agents_md_names_every_installed_skills_directory(tmp_path: Path) -> None:
    install_skills(["opencode"], root=tmp_path)
    install_skills(["generic"], root=tmp_path)

    text = (tmp_path / "AGENTS.md").read_text()
    assert "installed under `.opencode/skills/` and `.agents/skills/`" in text


def test_install_overwrites_existing_skill_files(tmp_path: Path) -> None:
    path = tmp_path / ".claude/skills" / SKILLS[0] / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text("not exodusii's\n")

    install_skills(["claude"], root=tmp_path)

    assert path.read_text().startswith(f"---\nname: {SKILLS[0]}\n")


def test_unknown_target_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported target 'vim'"):
        install_skills(["vim"], root=tmp_path)
    assert _files(tmp_path) == set()


def test_cli_emits_json_summary(tmp_path: Path) -> None:
    code, payload = _run_json(["install-skills", "--claude", "-C", str(tmp_path)])
    assert code == 0
    assert payload["ok"] is True
    assert payload["targets"] == ["claude"]
    assert payload["directory"] == str(tmp_path)
    assert payload["files"][-1] == "CLAUDE.md"
    assert set(payload["files"]) == _files(tmp_path)


def test_cli_defaults_to_generic_in_cwd(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    code, payload = _run_json(["install-skills"])
    assert code == 0
    assert payload["targets"] == ["generic"]
    assert (tmp_path / "AGENTS.md").is_file()
    assert (tmp_path / ".agents/skills" / CORE_SKILLS[0] / "SKILL.md").is_file()


def test_cli_all_installs_every_layout(tmp_path: Path) -> None:
    code, payload = _run_json(["install-skills", "--all", "-C", str(tmp_path)])
    assert code == 0
    assert payload["targets"] == ["claude", "opencode", "generic"]
    assert {"CLAUDE.md", "AGENTS.md"} <= set(payload["files"])
    assert (tmp_path / ".opencode/skills").is_dir() and (tmp_path / ".agents/skills").is_dir()

# Copyright NTESS. See LICENSE file for details.
#
# SPDX-License-Identifier: BSD-2-Clause-Views

"""Install exodusii's skills and agent guidance into a repository.

This backs ``python -m exodusii install-skills`` and mirrors ``canary install-skills``.
Each target layout writes one ``SKILL.md`` per skill and refreshes the exodusii block,
between :data:`BEGIN` and :data:`END`, in its guidance file:

``claude``
    ``CLAUDE.md`` and ``.claude/skills/<skill>/SKILL.md``.
``opencode``
    ``AGENTS.md`` and ``.opencode/skills/<skill>/SKILL.md``.
``generic``
    ``AGENTS.md`` and ``.agents/skills/<skill>/SKILL.md``.

Only the exodusii block is replaced (or appended when the file has none); the rest of
the guidance file is left alone.  Skill files are always rewritten.  Skill content comes
from the installed static skills dataset (``python -m exodusii learn skills``).
"""

import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "BEGIN",
    "CORE_SKILLS",
    "END",
    "LAYOUTS",
    "TARGETS",
    "install_skills",
    "render_guidance",
    "skill_to_markdown",
]

BEGIN = "<!-- BEGIN EXODUSII GUIDANCE -->"
END = "<!-- END EXODUSII GUIDANCE -->"

CORE_SKILLS = (
    "exodusii-agent-orientation",
    "exodusii-querying",
    "exodusii-python-api",
    "exodusii-comparison",
)

_TEMPLATE_TOKEN_RE = re.compile(r"@@[A-Z0-9_]+@@")


@dataclass(frozen=True)
class Layout:
    guidance: Path
    skills: Path
    title: str


LAYOUTS: dict[str, Layout] = {
    "claude": Layout(
        Path("CLAUDE.md"), Path(".claude/skills"), "exodusii Guidance for Claude Code"
    ),
    "opencode": Layout(Path("AGENTS.md"), Path(".opencode/skills"), "exodusii Guidance"),
    "generic": Layout(Path("AGENTS.md"), Path(".agents/skills"), "exodusii Guidance"),
}

#: The layouts ``python -m exodusii install-skills`` writes.
TARGETS = tuple(LAYOUTS)


def install_skills(targets: list[str], root: str | Path = ".") -> list[Path]:
    """Write each target's skill files and refresh the exodusii block in its guidance file.

    Args:
        targets: Names from :data:`TARGETS`.
        root: Directory to write into.  Defaults to the current directory.

    Returns:
        The written paths, relative to *root*.

    Raises:
        ValueError: If a target is unknown.
    """
    base = Path(root)
    unknown = [t for t in targets if t not in LAYOUTS]
    if unknown:
        choices = ", ".join(TARGETS)
        raise ValueError(f"unsupported target {unknown[0]!r}; expected one of: {choices}")
    skills = curated_skills()
    written: list[Path] = []
    for target in dict.fromkeys(targets):
        layout = LAYOUTS[target]
        for skill in skills:
            path = layout.skills / skill["name"] / "SKILL.md"
            (base / path).parent.mkdir(parents=True, exist_ok=True)
            (base / path).write_text(skill_to_markdown(skill), encoding="utf-8")
            written.append(path)
    for guidance in dict.fromkeys(LAYOUTS[t].guidance for t in targets):
        refresh_guidance(base / guidance, render_guidance(guidance, base))
        written.append(guidance)
    return written


def curated_skills() -> list[dict[str, Any]]:
    """Return the installed skill objects sorted by name."""
    from exodusii.cli.learn import load_skill_dataset

    data = load_skill_dataset()
    return [data[name] for name in sorted(data)]


def render_guidance(guidance: Path, root: str | Path = ".") -> str:
    """Render the fenced exodusii block for *guidance* (``CLAUDE.md`` or ``AGENTS.md``).

    An ``AGENTS.md`` block names every exodusii skills directory present under *root*,
    so installing the ``opencode`` and ``generic`` layouts one after the other keeps both.
    """
    base = Path(root)
    layouts = [layout for layout in LAYOUTS.values() if layout.guidance == guidance]
    dirs = [layout.skills for layout in layouts if (base / layout.skills / CORE_SKILLS[0]).is_dir()]
    dirs = dirs or [layouts[0].skills]
    where = " and ".join(f"`{d}/`" for d in dirs)
    location = f"exodusii skills are installed under {where}, one `<skill-name>/SKILL.md` each."
    if guidance.name == "AGENTS.md":
        location += " When a task matches a skill below, read its `SKILL.md` before starting."
    skills = curated_skills()
    text = render_template(
        "guidance.md.in",
        {
            "TITLE": layouts[0].title,
            "SKILLS_LOCATION": location,
            "CORE_BOOTSTRAP_SKILLS": "\n".join(f"- `{name}`" for name in CORE_SKILLS),
            "SKILL_MAP": "\n".join(f"- `{s['name']}`: {s['description']}" for s in skills),
        },
    )
    return f"{BEGIN}\n{text}{END}\n"


def refresh_guidance(path: Path, block: str) -> None:
    """Replace the exodusii block in *path*, append it if absent, or create the file."""
    if not path.exists():
        path.write_text(block, encoding="utf-8")
        return
    existing = path.read_text(encoding="utf-8")
    start = existing.find(BEGIN)
    end = existing.find(END, start + 1) if start != -1 else -1
    if start != -1 and end != -1:
        block_end = end + len(END)
        while block_end < len(existing) and existing[block_end] in " \t":
            block_end += 1
        if block_end < len(existing) and existing[block_end] == "\n":
            block_end += 1
        updated = existing[:start] + block + existing[block_end:]
    elif existing:
        separator = "" if existing.endswith("\n") else "\n"
        updated = f"{existing}{separator}\n{block}"
    else:
        updated = block
    path.write_text(updated, encoding="utf-8")


def skill_to_markdown(skill: dict[str, Any]) -> str:
    """Convert a skill object to ``SKILL.md`` Markdown with YAML frontmatter."""
    body = skill.get("body", "")
    if not isinstance(body, str):
        raise ValueError("skill object must contain a string field: body")
    frontmatter = {key: value for key, value in skill.items() if key != "body"}
    name = frontmatter.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("skill object must contain a non-empty string field: name")
    if not isinstance(frontmatter.get("description"), str):
        raise ValueError("skill object must contain a string field: description")

    frontmatter_text = yaml.safe_dump(
        frontmatter, sort_keys=False, allow_unicode=True, default_flow_style=False
    ).rstrip()
    markdown = f"---\n{frontmatter_text}\n---\n\n{body}"
    if not markdown.endswith("\n"):
        markdown += "\n"
    return markdown


def render_template(name: str, replacements: dict[str, str]) -> str:
    template = (
        resources.files("exodusii").joinpath("data", "agent", name).read_text(encoding="utf-8")
    )
    for key, value in replacements.items():
        template = template.replace(f"@@{key}@@", value)
    if remaining := sorted(set(_TEMPLATE_TOKEN_RE.findall(template))):
        raise ValueError(f"unresolved agent template token(s) in {name}: {', '.join(remaining)}")
    return template if template.endswith("\n") else template + "\n"

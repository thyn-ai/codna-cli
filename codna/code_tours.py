"""AI PR Code Tours (`tour.json`, VS Code `.tours/*.tour`, and Markdown walkthroughs).

Parses unified Git diffs into structured hunks, classifies each file/hunk into architectural
layers (`entrypoint` -> `schema_contract` -> `core_logic` -> `persistence_io` -> `tests` -> `docs_config`),
and synthesizes ordered multi-file Code Tours compatible with:
1. VS Code CodeTour `.tours/<slug>.tour` schema (`https://aka.ms/codetour-schema`),
2. Codna `tour.json` schema with layer metadata and hunk line spans, and
3. Human-readable Markdown PR walkthroughs.

Supports deterministic narrative synthesis out-of-the-box plus optional LLM step-enricher callback.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Final, Literal, Mapping

__all__ = [
    "CODETOUR_SCHEMA_URL",
    "CodeTour",
    "CodeTourError",
    "CodeTourStep",
    "DiffHunk",
    "TourLayer",
    "classify_file_layer",
    "export_markdown_walkthrough",
    "export_vscode_codetour",
    "generate_code_tour",
    "generate_code_tour_from_git",
    "parse_unified_diff_hunks",
    "write_code_tour_artifacts",
]

CODETOUR_SCHEMA_URL: Final = "https://aka.ms/codetour-schema"

TourLayer = Literal[
    "entrypoint",
    "schema_contract",
    "core_logic",
    "persistence_io",
    "tests",
    "docs_config",
]

_LAYER_ORDER: Final[dict[TourLayer, int]] = {
    "entrypoint": 0,
    "schema_contract": 1,
    "core_logic": 2,
    "persistence_io": 3,
    "tests": 4,
    "docs_config": 5,
}

_LAYER_TITLES: Final[dict[TourLayer, str]] = {
    "entrypoint": "Entrypoint & Interface Surface",
    "schema_contract": "Schemas, Types & Contracts",
    "core_logic": "Core Domain & Execution Logic",
    "persistence_io": "Storage, Transport & External I/O",
    "tests": "Verification & Regression Tests",
    "docs_config": "Configuration & Documentation",
}


class CodeTourError(ValueError):
    """Structured error raised on invalid diff input or tour export failures."""

    def __init__(self, message: str, *, code: str, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details: dict[str, Any] = dict(details or {})


@dataclass(frozen=True)
class DiffHunk:
    file_path: str
    start_line: int
    end_line: int
    header_context: str
    added_lines: tuple[str, ...]
    removed_lines: tuple[str, ...]


@dataclass(frozen=True)
class CodeTourStep:
    step_number: int
    file: str
    line: int
    end_line: int
    layer: TourLayer
    title: str
    description: str
    symbol_hint: str = ""

    def to_codetour_step(self) -> dict[str, Any]:
        step_obj: dict[str, Any] = {
            "file": self.file,
            "line": self.line,
            "title": self.title,
            "description": self.description,
        }
        if self.end_line > self.line:
            step_obj["selection"] = {
                "start": {"line": self.line, "character": 1},
                "end": {"line": self.end_line, "character": 1},
            }
        return step_obj

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_number": self.step_number,
            "file": self.file,
            "line": self.line,
            "end_line": self.end_line,
            "layer": self.layer,
            "title": self.title,
            "description": self.description,
            "symbol_hint": self.symbol_hint,
        }


@dataclass(frozen=True)
class CodeTour:
    title: str
    description: str
    ref: str
    steps: tuple[CodeTourStep, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "title": self.title,
            "description": self.description,
            "ref": self.ref,
            "step_count": len(self.steps),
            "steps": [s.to_dict() for s in self.steps],
        }


_DIFF_FILE_B_RE = re.compile(r"^\+\+\+\s+(?:b/)?(.+)$")
_HUNK_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,(\d+))?\s+@@\s*(.*)$")
_SYMBOL_DEF_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:def|class|function|interface|type|fn|pub\s+fn|struct)\s+([A-Za-z_][A-Za-z0-9_]*)"
)


def parse_unified_diff_hunks(diff_text: str) -> list[DiffHunk]:
    """Parse unified git diff text into structured `DiffHunk` records."""
    hunks: list[DiffHunk] = []
    current_file: str | None = None
    in_hunk = False
    start_line = 1
    current_new_line = 1
    last_added_or_ctx_line = 1
    header_ctx = ""
    added: list[str] = []
    removed: list[str] = []

    def _flush() -> None:
        nonlocal in_hunk, added, removed
        if not in_hunk or current_file is None or current_file == "/dev/null":
            in_hunk = False
            added = []
            removed = []
            return
        end_ln = max(start_line, last_added_or_ctx_line)
        hunks.append(
            DiffHunk(
                file_path=current_file,
                start_line=max(1, start_line),
                end_line=max(1, end_ln),
                header_context=header_ctx.strip(),
                added_lines=tuple(added),
                removed_lines=tuple(removed),
            )
        )
        in_hunk = False
        added = []
        removed = []

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("diff --git "):
            _flush()
            current_file = None
            continue
        m_file = _DIFF_FILE_B_RE.match(raw_line)
        if m_file and not in_hunk:
            target = m_file.group(1).strip()
            current_file = None if target == "/dev/null" else target
            continue
        m_hunk = _HUNK_RE.match(raw_line)
        if m_hunk:
            _flush()
            in_hunk = True
            start_line = int(m_hunk.group(1))
            count = int(m_hunk.group(2)) if m_hunk.group(2) is not None else 1
            current_new_line = start_line
            last_added_or_ctx_line = start_line + max(0, count - 1)
            header_ctx = m_hunk.group(3)
            continue
        if not in_hunk:
            continue
        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            added.append(raw_line[1:])
            last_added_or_ctx_line = current_new_line
            current_new_line += 1
        elif raw_line.startswith("-") and not raw_line.startswith("---"):
            removed.append(raw_line[1:])
        elif raw_line.startswith(" "):
            current_new_line += 1

    _flush()
    return hunks


def classify_file_layer(file_path: str, hunk: DiffHunk | None = None) -> TourLayer:
    """Deterministically classify a file/hunk into its architectural tour order layer."""
    norm = file_path.replace("\\", "/").lower()
    base = norm.rsplit("/", 1)[-1]

    if (
        "/tests/" in f"/{norm}"
        or "/test/" in f"/{norm}"
        or "/__tests__/" in f"/{norm}"
        or base.startswith("test_")
        or base.endswith(("_test.py", ".test.ts", ".test.tsx", ".spec.ts", ".spec.tsx", "_test.go"))
    ):
        return "tests"

    if norm.endswith((".md", ".mdx", ".rst", ".txt", ".yaml", ".yml", ".toml", ".json")):
        if any(tok in base for tok in ("schema", "openapi", "proto", "contract")):
            return "schema_contract"
        return "docs_config"

    if any(
        tok in norm
        for tok in (
            "cli.py",
            "_cli.py",
            "/routes/",
            "/api/",
            "/controllers/",
            "/handlers/",
            "main.py",
            "main.ts",
            "index.ts",
            "server.ts",
            "server.py",
            "app.py",
        )
    ):
        return "entrypoint"

    if any(tok in norm for tok in ("schema", "types", "models", "protocol", "contract", "dto")):
        return "schema_contract"

    if any(
        tok in norm
        for tok in (
            "adapter",
            "transport",
            "client",
            "db",
            "store",
            "sink",
            "export",
            "repo",
            "persistence",
            "siem",
        )
    ):
        return "persistence_io"

    if hunk is not None:
        joined = "\n".join(hunk.added_lines).lower()
        if "@app." in joined or "argparse" in joined or "router." in joined:
            return "entrypoint"

    return "core_logic"


def _extract_symbol_hint(hunk: DiffHunk) -> str:
    for line in hunk.added_lines:
        m = _SYMBOL_DEF_RE.match(line)
        if m:
            return m.group(1)
    if hunk.header_context:
        m = _SYMBOL_DEF_RE.match(hunk.header_context)
        if m:
            return m.group(1)
        return hunk.header_context[:60]
    return ""


def _synthesize_step_narrative(hunk: DiffHunk, layer: TourLayer, symbol: str) -> tuple[str, str]:
    short_file = hunk.file_path.rsplit("/", 1)[-1]
    focus = f"`{symbol}` in `{short_file}`" if symbol else f"`{short_file}` (lines {hunk.start_line}-{hunk.end_line})"
    title = f"[{_LAYER_TITLES[layer].split('&')[0].strip()}] {symbol or short_file}"
    add_cnt = len(hunk.added_lines)
    rem_cnt = len(hunk.removed_lines)
    change_verb = (
        f"Introduces {add_cnt} added line(s)"
        if rem_cnt == 0
        else f"Updates {focus} (+{add_cnt} / -{rem_cnt} lines)"
    )
    desc = (
        f"**{_LAYER_TITLES[layer]}** — {change_verb} at `{hunk.file_path}:{hunk.start_line}`."
    )
    if symbol:
        desc += f" Primary symbol touched: `{symbol}`."
    return title, desc


StepNarratorFn = Callable[[DiffHunk, TourLayer, str], tuple[str, str]]


def generate_code_tour(
    diff_text: str,
    *,
    title: str = "PR Walkthrough",
    description: str = "Ordered architectural walkthrough from entrypoints to core logic and tests.",
    ref: str = "HEAD",
    max_steps: int = 30,
    narrator_fn: StepNarratorFn | None = None,
) -> CodeTour:
    """Build an ordered `CodeTour` grouping diff hunks from entrypoints -> core logic -> tests."""
    if max_steps < 1:
        raise CodeTourError("max_steps must be >= 1", code="codetour_invalid_max_steps")

    hunks = parse_unified_diff_hunks(diff_text)
    classified: list[tuple[int, str, int, DiffHunk, TourLayer, str]] = []
    for hunk in hunks:
        layer = classify_file_layer(hunk.file_path, hunk)
        symbol = _extract_symbol_hint(hunk)
        classified.append((_LAYER_ORDER[layer], hunk.file_path, hunk.start_line, hunk, layer, symbol))

    classified.sort(key=lambda item: (item[0], item[1], item[2]))
    narrate = narrator_fn or _synthesize_step_narrative

    steps: list[CodeTourStep] = []
    for idx, (_rank, _path, _line, hunk, layer, symbol) in enumerate(classified[:max_steps], start=1):
        step_title, step_desc = narrate(hunk, layer, symbol)
        steps.append(
            CodeTourStep(
                step_number=idx,
                file=hunk.file_path,
                line=hunk.start_line,
                end_line=hunk.end_line,
                layer=layer,
                title=step_title,
                description=step_desc,
                symbol_hint=symbol,
            )
        )

    return CodeTour(
        title=title.strip() or "PR Walkthrough",
        description=description.strip(),
        ref=ref.strip() or "HEAD",
        steps=tuple(steps),
    )


def generate_code_tour_from_git(
    repo_root: str | Path,
    *,
    base_ref: str = "main",
    head_ref: str = "HEAD",
    title: str | None = None,
    max_steps: int = 30,
) -> CodeTour:
    """Compute git diff between `base_ref...head_ref` and generate an ordered `CodeTour`."""
    root = Path(repo_root).resolve()
    proc = subprocess.run(
        ["git", "diff", "--unified=3", f"{base_ref}...{head_ref}"],
        cwd=str(root),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise CodeTourError(
            f"git diff failed: {(proc.stderr or proc.stdout).strip()}",
            code="codetour_git_diff_failed",
        )
    rev_proc = subprocess.run(
        ["git", "rev-parse", "--verify", head_ref],
        cwd=str(root),
        text=True,
        capture_output=True,
        check=False,
    )
    resolved_ref = rev_proc.stdout.strip() if rev_proc.returncode == 0 else head_ref
    tour_title = title or f"Walkthrough: {base_ref} -> {head_ref}"
    return generate_code_tour(
        proc.stdout,
        title=tour_title,
        ref=resolved_ref,
        max_steps=max_steps,
    )


def export_vscode_codetour(tour: CodeTour) -> dict[str, Any]:
    """Serialize `CodeTour` to VS Code CodeTour `.tour` JSON schema."""
    return {
        "$schema": CODETOUR_SCHEMA_URL,
        "title": tour.title,
        "description": tour.description,
        "ref": tour.ref,
        "steps": [step.to_codetour_step() for step in tour.steps],
    }


def export_markdown_walkthrough(tour: CodeTour) -> str:
    """Render `CodeTour` as a structured Markdown PR walkthrough grouped by architectural phase."""
    lines: list[str] = [
        f"# {tour.title}",
        "",
        tour.description,
        "",
        f"- **Ref**: `{tour.ref}`",
        f"- **Total Steps**: {len(tour.steps)}",
        "",
    ]
    current_layer: TourLayer | None = None
    for step in tour.steps:
        if step.layer != current_layer:
            current_layer = step.layer
            lines.append(f"## {_LAYER_TITLES[current_layer]}")
            lines.append("")
        span = f"{step.line}-{step.end_line}" if step.end_line > step.line else f"{step.line}"
        lines.append(f"{step.step_number}. **{step.title}** (`{step.file}:{span}`)")
        lines.append(f"   {step.description}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_code_tour_artifacts(
    tour: CodeTour,
    output_dir: str | Path,
    *,
    slug: str = "pr-walkthrough",
) -> dict[str, str]:
    """Write `.tours/<slug>.tour`, `tour.json`, and `WALKTHROUGH.md` into `output_dir`."""
    clean_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", slug.strip()).strip("-") or "pr-walkthrough"
    out = Path(output_dir).resolve()
    tours_dir = out / ".tours"
    tours_dir.mkdir(parents=True, exist_ok=True)

    vscode_path = tours_dir / f"{clean_slug}.tour"
    codna_json_path = out / "tour.json"
    markdown_path = out / "WALKTHROUGH.md"

    _atomic_write_text(vscode_path, json.dumps(export_vscode_codetour(tour), indent=2) + "\n")
    _atomic_write_text(codna_json_path, json.dumps(tour.to_dict(), indent=2) + "\n")
    _atomic_write_text(markdown_path, export_markdown_walkthrough(tour))

    return {
        "vscode_tour": str(vscode_path),
        "tour_json": str(codna_json_path),
        "markdown": str(markdown_path),
    }


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)

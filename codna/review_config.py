"""Bugbot / Codna Review Config, Linked Markdown Rules, `git patch-id` Skip Hashing, Learned Rules, & PR Summary.

Capabilities:
1. Parse `.codna/bugbot.yaml`, `.cursor/config/bugbot.yaml`, and fallback `codna.yaml` review settings
   with strict schema validation (`BugbotConfig`, `BugbotConfigError`).
2. Load `BUGBOT.md` / `.codna/BUGBOT.md` / `.cursor/BUGBOT.md` and recursively follow relative markdown
   rule links (`[Rule Name](./rules/sql.md)`) while preventing path traversal outside the repository
   and cyclic link loops.
3. Compute deterministic `git patch-id --stable` local-to-PR review skip hashes (`compute_git_patch_id`,
   `should_skip_unchanged_patch`) so rebasing a branch with zero patch delta skips redundant PR reviews.
4. Parse `@codna remember <rule>` (and `@cursor remember <rule>`) PR comment directives and persist
   deduplicated learned review rules into `.codna/rules/learned-review-rules.mdc` with valid frontmatter.
5. Generate structured Markdown PR summary descriptions (`generate_pr_summary_markdown`) grouping changed
   files by subsystem, Change Overview table, and review findings rollup.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

__all__ = [
    "BUGBOT_CONFIG_PATHS",
    "BUGBOT_MARKDOWN_PATHS",
    "LEARNED_RULES_REL_PATH",
    "BugbotConfig",
    "BugbotConfigError",
    "LearnedRuleEntry",
    "LinkedRuleDocument",
    "PrFileDelta",
    "compute_git_patch_id",
    "extract_remember_directives",
    "generate_pr_summary_markdown",
    "load_bugbot_config",
    "load_bugbot_markdown_rules",
    "persist_learned_review_rule",
    "read_learned_review_rules",
    "should_skip_unchanged_patch",
]

BUGBOT_CONFIG_PATHS: Final[tuple[str, ...]] = (
    ".codna/bugbot.yaml",
    ".codna/bugbot.yml",
    ".cursor/config/bugbot.yaml",
    ".cursor/config/bugbot.yml",
)

BUGBOT_MARKDOWN_PATHS: Final[tuple[str, ...]] = (
    ".codna/BUGBOT.md",
    ".cursor/BUGBOT.md",
    "BUGBOT.md",
)

LEARNED_RULES_REL_PATH: Final = ".codna/rules/learned-review-rules.mdc"

_PATCH_ID_STAMP_RE = re.compile(r"<!--\s*codna:patch-id=([0-9a-f]{40})\s*-->")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_REMEMBER_RE = re.compile(
    r"(?:^|\s)@(?:codna|cursor)\s+remember(?:\s*:|\s+)(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_ALLOWED_EFFORTS: Final[frozenset[str]] = frozenset({"low", "medium", "high"})
_ALLOWED_SEVERITIES: Final[frozenset[str]] = frozenset({"low", "medium", "high", "critical"})


class BugbotConfigError(ValueError):
    """Structured configuration error for `.codna/bugbot.yaml` / `.cursor/config/bugbot.yaml`."""

    def __init__(self, message: str, *, code: str, source_path: str = "") -> None:
        super().__init__(f"{source_path}: {message}" if source_path else message)
        self.code = code
        self.source_path = source_path


@dataclass(frozen=True)
class BugbotConfig:
    enabled: bool = True
    auto_review: bool = True
    review_drafts: bool = False
    skip_unchanged_patch_id: bool = True
    approve_when_clean: bool = True
    effort: str = "medium"
    min_confidence: float = 0.75
    max_comments: int = 10
    min_severity: str = "low"
    ignore_globs: tuple[str, ...] = ()
    focus_globs: tuple[str, ...] = ()
    rule_files: tuple[str, ...] = ()
    summary_enabled: bool = True
    source_path: str | None = None


@dataclass(frozen=True)
class LinkedRuleDocument:
    rel_path: str
    content: str
    linked_from: str | None = None


@dataclass(frozen=True)
class LearnedRuleEntry:
    rule_id: str
    rule_text: str
    author: str = ""
    source_pr: str = ""


@dataclass(frozen=True)
class PrFileDelta:
    path: str
    additions: int = 0
    deletions: int = 0
    status: str = "modified"  # "added" | "modified" | "deleted" | "renamed"


def _parse_yaml_or_json(raw: str, *, source_path: str) -> Mapping[str, Any]:
    stripped = raw.strip()
    if not stripped:
        return {}
    if yaml is not None:
        try:
            loaded = yaml.safe_load(stripped)
        except Exception as exc:  # noqa: BLE001
            raise BugbotConfigError(
                f"malformed YAML: {exc}",
                code="bugbot_yaml_invalid",
                source_path=source_path,
            ) from exc
    else:
        try:
            loaded = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise BugbotConfigError(
                f"malformed config JSON: {exc}",
                code="bugbot_yaml_invalid",
                source_path=source_path,
            ) from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, Mapping):
        raise BugbotConfigError(
            "top-level bugbot config must be a mapping/object.",
            code="bugbot_schema_invalid",
            source_path=source_path,
        )
    return loaded


def _expect_bool(mapping: Mapping[str, Any], key: str, default: bool, *, source_path: str) -> bool:
    if key not in mapping:
        return default
    val = mapping[key]
    if not isinstance(val, bool):
        raise BugbotConfigError(
            f"field {key!r} must be a boolean, got {type(val).__name__}",
            code="bugbot_schema_invalid",
            source_path=source_path,
        )
    return val


def _expect_str_list(
    mapping: Mapping[str, Any],
    key: str,
    *,
    source_path: str,
) -> tuple[str, ...]:
    if key not in mapping or mapping[key] is None:
        return ()
    val = mapping[key]
    if not isinstance(val, Sequence) or isinstance(val, (str, bytes, bytearray)):
        raise BugbotConfigError(
            f"field {key!r} must be a list of strings.",
            code="bugbot_schema_invalid",
            source_path=source_path,
        )
    out: list[str] = []
    for item in val:
        if not isinstance(item, str) or not item.strip():
            raise BugbotConfigError(
                f"field {key!r} must contain non-empty strings.",
                code="bugbot_schema_invalid",
                source_path=source_path,
            )
        out.append(item.strip())
    return tuple(out)


def load_bugbot_config(repo_root: str | Path, explicit_path: str | Path | None = None) -> BugbotConfig:
    """Load `.codna/bugbot.yaml` or `.cursor/config/bugbot.yaml` (first existing wins)."""
    root = Path(repo_root).resolve()
    target: Path | None = None
    if explicit_path is not None:
        cand = Path(explicit_path)
        target = cand if cand.is_absolute() else (root / cand)
        if not target.is_file():
            raise BugbotConfigError(
                "explicit bugbot config file does not exist.",
                code="bugbot_config_missing",
                source_path=str(target),
            )
    else:
        for rel in BUGBOT_CONFIG_PATHS:
            cand = root / rel
            if cand.is_file():
                target = cand
                break

    if target is None:
        return BugbotConfig()

    rel_source = str(target.relative_to(root)) if target.is_relative_to(root) else str(target)
    data = _parse_yaml_or_json(target.read_text(encoding="utf-8"), source_path=rel_source)

    known_keys = {
        "enabled",
        "auto_review",
        "autoReview",
        "review_drafts",
        "reviewDrafts",
        "skip_unchanged_patch_id",
        "skipUnchangedPatchId",
        "approve_when_clean",
        "approveWhenClean",
        "effort",
        "min_confidence",
        "minConfidence",
        "max_comments",
        "maxComments",
        "min_severity",
        "minSeverity",
        "ignore",
        "ignore_globs",
        "focus",
        "focus_globs",
        "rules",
        "rule_files",
        "summary",
        "summary_enabled",
    }
    unknown = sorted(set(data.keys()) - known_keys)
    if unknown:
        raise BugbotConfigError(
            f"unknown bugbot config field(s): {', '.join(unknown)}",
            code="bugbot_unknown_field",
            source_path=rel_source,
        )

    effort = str(data.get("effort", "medium")).strip().lower()
    if effort not in _ALLOWED_EFFORTS:
        raise BugbotConfigError(
            f"effort must be one of {sorted(_ALLOWED_EFFORTS)}, got {effort!r}",
            code="bugbot_schema_invalid",
            source_path=rel_source,
        )

    min_sev = str(data.get("min_severity", data.get("minSeverity", "low"))).strip().lower()
    if min_sev not in _ALLOWED_SEVERITIES:
        raise BugbotConfigError(
            f"min_severity must be one of {sorted(_ALLOWED_SEVERITIES)}, got {min_sev!r}",
            code="bugbot_schema_invalid",
            source_path=rel_source,
        )

    raw_conf = data.get("min_confidence", data.get("minConfidence", 0.75))
    if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)) or not (0.0 <= float(raw_conf) <= 1.0):
        raise BugbotConfigError(
            "min_confidence must be a number between 0.0 and 1.0.",
            code="bugbot_schema_invalid",
            source_path=rel_source,
        )

    raw_max = data.get("max_comments", data.get("maxComments", 10))
    if isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max < 0:
        raise BugbotConfigError(
            "max_comments must be a non-negative integer.",
            code="bugbot_schema_invalid",
            source_path=rel_source,
        )

    ignore = _expect_str_list(data, "ignore_globs", source_path=rel_source) or _expect_str_list(
        data, "ignore", source_path=rel_source
    )
    focus = _expect_str_list(data, "focus_globs", source_path=rel_source) or _expect_str_list(
        data, "focus", source_path=rel_source
    )
    rules = _expect_str_list(data, "rule_files", source_path=rel_source) or _expect_str_list(
        data, "rules", source_path=rel_source
    )

    auto_rev_key = "auto_review" if "auto_review" in data else "autoReview"
    drafts_key = "review_drafts" if "review_drafts" in data else "reviewDrafts"
    skip_key = "skip_unchanged_patch_id" if "skip_unchanged_patch_id" in data else "skipUnchangedPatchId"
    approve_key = "approve_when_clean" if "approve_when_clean" in data else "approveWhenClean"
    summary_key = "summary_enabled" if "summary_enabled" in data else "summary"

    return BugbotConfig(
        enabled=_expect_bool(data, "enabled", True, source_path=rel_source),
        auto_review=_expect_bool(data, auto_rev_key, True, source_path=rel_source),
        review_drafts=_expect_bool(data, drafts_key, False, source_path=rel_source),
        skip_unchanged_patch_id=_expect_bool(data, skip_key, True, source_path=rel_source),
        approve_when_clean=_expect_bool(data, approve_key, True, source_path=rel_source),
        effort=effort,
        min_confidence=float(raw_conf),
        max_comments=int(raw_max),
        min_severity=min_sev,
        ignore_globs=ignore,
        focus_globs=focus,
        rule_files=rules,
        summary_enabled=_expect_bool(data, summary_key, True, source_path=rel_source),
        source_path=rel_source,
    )


def _resolve_repo_markdown_target(
    repo_root: Path,
    base_dir: Path,
    raw_link: str,
) -> Path | None:
    cleaned = raw_link.split("#", 1)[0].split("?", 1)[0].strip()
    if not cleaned:
        return None
    if "://" in cleaned or cleaned.startswith(("mailto:", "javascript:")):
        return None
    if not cleaned.lower().endswith((".md", ".mdc", ".markdown")):
        return None

    candidate = (repo_root / cleaned.lstrip("/")) if cleaned.startswith("/") else (base_dir / cleaned)
    resolved = candidate.resolve()
    if not resolved.is_relative_to(repo_root):
        raise BugbotConfigError(
            f"linked rule path escapes repository root: {raw_link!r}",
            code="bugbot_rule_path_traversal",
            source_path=str(base_dir),
        )
    return resolved if resolved.is_file() else None


def load_bugbot_markdown_rules(
    repo_root: str | Path,
    *,
    config: BugbotConfig | None = None,
    max_files: int = 32,
) -> list[LinkedRuleDocument]:
    """Load `BUGBOT.md` + configured `rule_files` and recursively follow relative markdown links."""
    root = Path(repo_root).resolve()
    cfg = config or load_bugbot_config(root)

    queue: list[tuple[Path, str | None]] = []
    for rel in BUGBOT_MARKDOWN_PATHS:
        cand = (root / rel).resolve()
        if cand.is_file() and cand.is_relative_to(root):
            queue.append((cand, None))

    for rel in cfg.rule_files:
        cand = (root / rel.lstrip("/")).resolve()
        if not cand.is_relative_to(root):
            raise BugbotConfigError(
                f"configured rule_file escapes repository root: {rel!r}",
                code="bugbot_rule_path_traversal",
                source_path=cfg.source_path or "",
            )
        if cand.is_file():
            queue.append((cand, cfg.source_path))

    learned = (root / LEARNED_RULES_REL_PATH).resolve()
    if learned.is_file() and learned.is_relative_to(root):
        queue.append((learned, None))

    visited: set[Path] = set()
    docs: list[LinkedRuleDocument] = []

    while queue and len(docs) < max_files:
        current, parent_rel = queue.pop(0)
        if current in visited:
            continue
        visited.add(current)

        rel_path = current.relative_to(root).as_posix()
        content = current.read_text(encoding="utf-8")
        docs.append(LinkedRuleDocument(rel_path=rel_path, content=content, linked_from=parent_rel))

        for _label, href in _MD_LINK_RE.findall(content):
            linked = _resolve_repo_markdown_target(root, current.parent, href)
            if linked is not None and linked not in visited:
                queue.append((linked, rel_path))

    return docs


# -- `git patch-id --stable` local-to-PR skip hashing -------------------------------------------


def compute_git_patch_id(diff_text: str, *, repo_root: str | Path | None = None) -> str:
    """Compute a 40-hex stable patch ID over a unified diff via `git patch-id --stable`.

    Strips commit SHA headers and line-offset drift so pure rebases yield the exact same patch-id.
    Returns `""` when the diff contains no patch hunks.
    """
    if not diff_text or not diff_text.strip():
        return ""
    proc = subprocess.run(
        ["git", "patch-id", "--stable"],
        input=diff_text,
        cwd=str(repo_root) if repo_root else None,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0:
        line = proc.stdout.strip().splitlines()
        if line:
            parts = line[0].split()
            if parts and re.fullmatch(r"[0-9a-f]{40}", parts[0]):
                return parts[0]
        return ""

    # Fallback canonical patch normalizer if `git` binary is unavailable in minimal container
    normalized_lines: list[str] = []
    for raw_line in diff_text.splitlines():
        if raw_line.startswith(("index ", "@@ ")):
            continue
        if raw_line.startswith(("diff --git ", "--- ", "+++ ", "+", "-")):
            normalized_lines.append(" ".join(raw_line.split()))
    if not normalized_lines:
        return ""
    return hashlib.sha1("\n".join(normalized_lines).encode("utf-8")).hexdigest()  # noqa: S324 - git patch-id compatible


def stamp_patch_id_marker(markdown: str, patch_id: str) -> str:
    if not patch_id:
        return markdown
    marker = f"<!-- codna:patch-id={patch_id} -->"
    if marker in markdown:
        return markdown
    return f"{markdown.rstrip()}\n\n{marker}"


def extract_reviewed_patch_ids(comment_bodies: Sequence[str]) -> set[str]:
    found: set[str] = set()
    for body in comment_bodies:
        for match in _PATCH_ID_STAMP_RE.finditer(body or ""):
            found.add(match.group(1))
    return found


def should_skip_unchanged_patch(
    *,
    current_diff: str,
    previous_review_bodies: Sequence[str],
    repo_root: str | Path | None = None,
) -> tuple[bool, str]:
    """Return `(should_skip, patch_id)` by comparing `current_diff` patch-id against prior PR reviews."""
    patch_id = compute_git_patch_id(current_diff, repo_root=repo_root)
    if not patch_id:
        return False, ""
    prior = extract_reviewed_patch_ids(previous_review_bodies)
    return (patch_id in prior), patch_id


# -- `@codna remember <rule>` learned review rules ----------------------------------------------


def extract_remember_directives(comment_body: str) -> list[str]:
    """Extract normalized rule texts from `@codna remember <rule>` / `@cursor remember <rule>` comments."""
    if not comment_body:
        return []
    rules: list[str] = []
    for match in _REMEMBER_RE.finditer(comment_body):
        cleaned = " ".join(match.group(1).strip().split())
        # Strip surrounding quotes or backticks if user wrapped the rule
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"', "`"):
            cleaned = cleaned[1:-1].strip()
        if cleaned:
            rules.append(cleaned)
    return rules


def _rule_hash_id(rule_text: str) -> str:
    norm = " ".join(rule_text.strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


def read_learned_review_rules(repo_root: str | Path) -> list[LearnedRuleEntry]:
    path = Path(repo_root).resolve() / LEARNED_RULES_REL_PATH
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    entries: list[LearnedRuleEntry] = []
    pattern = re.compile(
        r"^- `\[(?P<id>[0-9a-f]{12})\]` (?P<rule>.+?)(?: <!-- meta:(?P<meta>[^>]+) -->)?$",
        re.MULTILINE,
    )
    for m in pattern.finditer(text):
        meta_raw = m.group("meta") or ""
        author = ""
        source_pr = ""
        if meta_raw:
            try:
                meta = json.loads(meta_raw)
                author = str(meta.get("author") or "")
                source_pr = str(meta.get("source_pr") or "")
            except json.JSONDecodeError:
                pass
        entries.append(
            LearnedRuleEntry(
                rule_id=m.group("id"),
                rule_text=m.group("rule").strip(),
                author=author,
                source_pr=source_pr,
            )
        )
    return entries


def persist_learned_review_rule(
    repo_root: str | Path,
    rule_text: str,
    *,
    author: str = "",
    source_pr: str = "",
) -> tuple[LearnedRuleEntry, bool]:
    """Persist a learned review rule into `.codna/rules/learned-review-rules.mdc`.

    Returns `(entry, created)` where `created` is `False` if an identical normalized rule already exists.
    """
    cleaned = " ".join(rule_text.strip().split())
    if not cleaned:
        raise BugbotConfigError("learned review rule text must not be empty.", code="learned_rule_empty")
    if "\n" in cleaned or "-->" in cleaned:
        cleaned = cleaned.replace("-->", "-- >")

    root = Path(repo_root).resolve()
    existing = read_learned_review_rules(root)
    rule_id = _rule_hash_id(cleaned)
    for item in existing:
        if item.rule_id == rule_id:
            return item, False

    new_entry = LearnedRuleEntry(
        rule_id=rule_id,
        rule_text=cleaned,
        author=author.strip(),
        source_pr=source_pr.strip(),
    )
    all_entries = [*existing, new_entry]

    lines = [
        "---",
        'description: "Learned team code review rules captured via @codna remember"',
        "alwaysApply: true",
        "---",
        "",
        "# Learned Code Review Rules",
        "",
    ]
    for entry in all_entries:
        meta_obj = {}
        if entry.author:
            meta_obj["author"] = entry.author
        if entry.source_pr:
            meta_obj["source_pr"] = entry.source_pr
        meta_suffix = (
            f" <!-- meta:{json.dumps(meta_obj, sort_keys=True, separators=(',', ':'))} -->"
            if meta_obj
            else ""
        )
        lines.append(f"- `[{entry.rule_id}]` {entry.rule_text}{meta_suffix}")
    lines.append("")

    target = root / LEARNED_RULES_REL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".mdc.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, target)
    return new_entry, True


# -- Structured PR Summary Description Generator -------------------------------------------------


def generate_pr_summary_markdown(
    *,
    title: str,
    files: Sequence[PrFileDelta],
    findings_count_by_severity: Mapping[str, int] | None = None,
    patch_id: str = "",
    risk_tier: str = "",
    suggested_reviewers: Sequence[str] = (),
) -> str:
    """Generate deterministic, scannable Markdown PR summary description."""
    total_add = sum(max(0, f.additions) for f in files)
    total_del = sum(max(0, f.deletions) for f in files)

    groups: dict[str, list[PrFileDelta]] = {}
    for f in files:
        norm = f.path.strip().lstrip("/")
        top = norm.split("/", 1)[0] if "/" in norm else "root"
        groups.setdefault(top, []).append(f)

    out: list[str] = [
        f"## Codna PR Summary: {title.strip() or 'Pull Request'}",
        "",
        f"**Files Changed:** {len(files)} (`+{total_add}` / `-{total_del}`)",
    ]
    if risk_tier:
        out.append(f"**Risk Tier:** `{risk_tier}`")
    if suggested_reviewers:
        formatted_revs = ", ".join(
            r if r.startswith("@") else f"@{r}" for r in suggested_reviewers
        )
        out.append(f"**Recommended Reviewers:** {formatted_revs}")
    out.append("")

    if files:
        out.append("### Subsystem Breakdown")
        out.append("")
        out.append("| Area | Files | Delta | Key Paths |")
        out.append("| :--- | ---: | :--- | :--- |")
        for area in sorted(groups.keys()):
            area_files = groups[area]
            add = sum(max(0, x.additions) for x in area_files)
            rem = sum(max(0, x.deletions) for x in area_files)
            sample = ", ".join(f"`{x.path}`" for x in area_files[:3])
            if len(area_files) > 3:
                sample += f" (+{len(area_files) - 3} more)"
            out.append(f"| `{area}` | {len(area_files)} | `+{add}` / `-{rem}` | {sample} |")
        out.append("")

    if findings_count_by_severity is not None:
        high = int(findings_count_by_severity.get("high", 0))
        med = int(findings_count_by_severity.get("medium", 0))
        low = int(findings_count_by_severity.get("low", 0))
        total_findings = high + med + low
        if total_findings == 0:
            out.append("### Review Verdict")
            out.append("")
            out.append("No actionable defects detected.")
        else:
            out.append("### Review Findings")
            out.append("")
            out.append(f"- **High:** {high}")
            out.append(f"- **Medium:** {med}")
            out.append(f"- **Low:** {low}")
        out.append("")

    rendered = "\n".join(out).rstrip()
    return stamp_patch_id_marker(rendered, patch_id)

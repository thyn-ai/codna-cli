"""Plugin manifest loader and workspace/user plugin discovery for Codna.

Discovers ``plugin.json`` manifests from:
  * ``<workspace>/.codna-plugin/plugin.json``
  * ``<workspace>/.cursor-plugin/plugin.json``
  * ``<workspace>/plugin.json``
  * ``<workspace>/.codna/plugins/*/plugin.json`` (and ``.codna-plugin/plugin.json``, ``.cursor-plugin/plugin.json``)
  * ``<workspace>/.cursor/plugins/*/plugin.json`` (and ``.codna-plugin/plugin.json``, ``.cursor-plugin/plugin.json``)
  * ``~/.codna/plugins/*/plugin.json`` (and ``.codna-plugin/plugin.json``, ``.cursor-plugin/plugin.json``)

Validates manifest schema (``name``, ``version``, ``rules``, ``skills``, ``agents``, ``hooks``,
``mcpServers``, ``variables``), resolves ``${variable}`` substitutions from ``.codna/settings.json``
and environment variables, and surfaces plugin rules, skills, subagents, hooks, and MCP servers.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, replace
from typing import Mapping

from . import discovery as _rule_discovery
from . import fsutil
from . import skills as _skill_discovery
from . import agents as _agent_discovery
from .agent_model import Agent, AgentScope
from .model import Rule, Scope
from .skill_model import Skill, SkillScope

__all__ = [
    "BUILTIN_AUTHORING_SKILLS",
    "PluginDiscovery",
    "PluginManifest",
    "PluginRefusal",
    "PluginVariableSpec",
    "PluginWarning",
    "builtin_authoring_skills",
    "discover_plugins",
    "interpolate_variables",
    "load_workspace_settings_variables",
]

_PLUGIN_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
_VAR_TOKEN_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_.-]*)\}")
_ALLOWED_MANIFEST_KEYS = frozenset({
    "name",
    "version",
    "description",
    "author",
    "homepage",
    "license",
    "rules",
    "skills",
    "agents",
    "hooks",
    "mcpServers",
    "mcp_servers",
    "variables",
})


@dataclass(frozen=True)
class PluginVariableSpec:
    """One variable declared in a plugin manifest's ``variables`` map."""

    name: str
    description: str = ""
    default: str | None = None
    required: bool = False
    secret: bool = False


@dataclass(frozen=True)
class PluginWarning:
    """Structured non-fatal diagnostic emitted during plugin discovery."""

    code: str
    message: str
    source_path: str = ""


@dataclass(frozen=True)
class PluginRefusal:
    """Structured refusal when a candidate plugin manifest is invalid or unsafe."""

    code: str
    message: str
    source_path: str = ""


@dataclass(frozen=True)
class PluginManifest:
    """Validated and resolved plugin manifest."""

    name: str
    version: str
    root_dir: str
    manifest_path: str
    source_label: str
    is_user: bool = False
    description: str = ""
    rule_paths: tuple[str, ...] = ()
    skill_paths: tuple[str, ...] = ()
    agent_paths: tuple[str, ...] = ()
    hook_paths: tuple[str, ...] = ()
    mcp_servers: dict[str, dict[str, object]] = field(default_factory=dict)
    variables: dict[str, PluginVariableSpec] = field(default_factory=dict)
    resolved_variables: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PluginDiscovery:
    """Complete result of discovering plugins and their contributed assets."""

    plugins: tuple[PluginManifest, ...] = ()
    rules: tuple[Rule, ...] = ()
    skills: tuple[Skill, ...] = ()
    agents: tuple[Agent, ...] = ()
    hook_files: tuple[str, ...] = ()
    mcp_servers: dict[str, dict[str, object]] = field(default_factory=dict)
    plugin_paths: tuple[str, ...] = ()
    refusals: tuple[PluginRefusal, ...] = ()
    warnings: tuple[PluginWarning, ...] = ()


# ---------------------------------------------------------------------------------------------
# Built-in first-party authoring skills catalog
# ---------------------------------------------------------------------------------------------

BUILTIN_AUTHORING_SKILLS: tuple[tuple[str, str, str], ...] = (
    (
        "create-skill",
        "Author a new Codna/Cursor SKILL.md package with valid frontmatter, progressive disclosure, and optional scripts/references.",
        "# Create Skill (`/create-skill`)\n\n"
        "Create a reusable skill under `.codna/skills/<skill-name>/SKILL.md` (or `.cursor/skills/<skill-name>/SKILL.md`).\n\n"
        "## Required Structure\n"
        "1. Choose a lowercase hyphenated directory name (`<skill-name>`).\n"
        "2. Add YAML frontmatter with `name`, `description`, optional `paths` globs, and `disable-model-invocation` (`true` for manual `/slash` invocation only).\n"
        "3. Keep instructions concise, deterministic, and actionable; move large templates or helper scripts into `references/`, `scripts/`, or `assets/`.\n",
    ),
    (
        "create-hook",
        "Create deterministic lifecycle hooks in `.codna/hooks.json` or `.cursor/hooks.json` (`command`, `http`, or `prompt`).",
        "# Create Hook (`/create-hook`)\n\n"
        "Configure lifecycle hooks in `.codna/hooks.json` (project) or `~/.codna/hooks.json` (user).\n\n"
        "## Supported Hook Types & Events\n"
        "- Events: `workspaceOpen`, `sessionStart`, `beforeSubmitPrompt`, `preToolUse`, `postToolUse`, `beforeShellExecution`, `afterShellExecution`, `beforeMCPExecution`, `afterMCPExecution`, `beforeReadFile`, `afterFileEdit`, `subagentStart`, `subagentStop`, `stop`.\n"
        "- Types:\n"
        "  - `command`: executes shell command receiving JSON on stdin; exit `2` or output `{\"permission\": \"deny\"}` to block.\n"
        "  - `http`: POSTs JSON payload to `url` with optional env-interpolated `headers`, `timeout`, and `failClosed`.\n"
        "  - `prompt`: runs a single-shot judge prompt returning `{\"allow\": boolean, \"reason\": string}`.\n",
    ),
    (
        "create-subagent",
        "Define a specialized subagent in `.codna/agents/<name>.md` or `.cursor/agents/<name>.md` with model parameters and isolation controls.",
        "# Create Subagent (`/create-subagent`)\n\n"
        "Author a custom subagent markdown file in `.codna/agents/<name>.md` or `.cursor/agents/<name>.md`.\n\n"
        "## Frontmatter Schema\n"
        "- `name`: lowercase letters, digits, and single hyphens (defaults to filename stem).\n"
        "- `description`: clear criteria telling the parent agent when to delegate.\n"
        "- `model`: `inherit` or explicit model with optional parameters `model-id[effort=high,fast=true,context=200k]`.\n"
        "- `readonly`: `true` to restrict the subagent to read-only exploration/review tools.\n"
        "- `is_background`: `true` to spawn asynchronously in an isolated child session with live progress events.\n",
    ),
    (
        "migrate-to-skills",
        "Convert monolithic rules (`AGENTS.md`, `CLAUDE.md`, `.cursorrules`) into modular rules and on-demand `SKILL.md` definitions.",
        "# Migrate to Skills (`/migrate-to-skills`)\n\n"
        "Refactor oversized always-on instruction files into lean core rules plus on-demand skills:\n\n"
        "1. Audit `AGENTS.md`, `CLAUDE.md`, `.cursorrules`, and `.cursor/rules/`.\n"
        "2. Keep universal invariants in `AGENTS.md` or `alwaysApply: true` rules.\n"
        "3. Extract workflow-specific playbooks (deployments, migrations, PR formatting, scaffolds) into `.codna/skills/<name>/SKILL.md`.\n"
        "4. Scope file-type conventions using `globs:` on rules or `paths:` on skills to minimize per-turn context overhead.\n",
    ),
    (
        "split-to-prs",
        "Decompose a large branch or working tree diff into small, atomic, dependency-ordered pull requests.",
        "# Split to PRs (`/split-to-prs`)\n\n"
        "Split a multi-concern change set into reviewable, independently testable stacked or parallel branches:\n\n"
        "1. Inspect `git status` and `git diff` against the base branch to map file clusters and symbol dependencies.\n"
        "2. Group changes into foundational schema/types, core logic, API/wiring, and UI/CLI layers.\n"
        "3. Create clean branches per slice, cherry-picking or staging hunks so every slice builds and passes `pnpm lint` + `pnpm test`.\n"
        "4. Open or summarize PRs in dependency order with clear scope boundaries.\n",
    ),
    (
        "canvas",
        "Build interactive React/HTML analytical views, architecture diagrams, and data visualizations side-by-side.",
        "# Canvas (`/canvas`)\n\n"
        "Produce structured, self-contained interactive visual artifacts (`.canvas.tsx` or standalone HTML/SVG views) for data-heavy analyses, architecture reviews, benchmarks, and timelines:\n\n"
        "1. Structure data deterministically with typed props and clear hierarchy (KPI summary cards, interactive filters, charts, detail tables).\n"
        "2. Ensure full accessibility, responsive layout, and zero external secret leakage.\n"
        "3. Verify component syntax and data bindings before presenting.\n",
    ),
)


def builtin_authoring_skills() -> tuple[Skill, ...]:
    """Return the built-in first-party authoring skills shipped out of the box."""
    return tuple(
        Skill(
            name=name,
            description=description,
            body=body,
            source_path=f"builtin://skills/{name}/SKILL.md",
            scope=SkillScope.BUILTIN,
            bundled=(),
            paths=(),
            disable_model_invocation=True,
            extra={},
        )
        for name, description, body in BUILTIN_AUTHORING_SKILLS
    )


# ---------------------------------------------------------------------------------------------
# Settings & Variable Interpolation
# ---------------------------------------------------------------------------------------------

def load_workspace_settings_variables(
    repo_dir: str,
    home: str | None = None,
) -> dict[str, str]:
    """Load variable values from user and workspace ``.codna/settings.json`` (and ``.cursor/settings.json``)."""
    merged: dict[str, str] = {}
    candidates: list[str] = []
    if home:
        candidates.append(os.path.join(home, ".codna", "settings.json"))
    candidates.append(os.path.join(repo_dir, ".cursor", "settings.json"))
    candidates.append(os.path.join(repo_dir, ".codna", "settings.json"))

    for settings_path in candidates:
        if not os.path.isfile(settings_path):
            continue
        text = fsutil.read_text(settings_path)
        if not text:
            continue
        try:
            data = json.loads(text)
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        # Top-level scalar strings/numbers/booleans + nested `variables` or `pluginVariables` maps
        for key, val in data.items():
            if isinstance(val, (str, int, float, bool)):
                merged[str(key)] = str(val)
        for subkey in ("variables", "pluginVariables", "plugins"):
            sub = data.get(subkey)
            if isinstance(sub, dict):
                for key, val in sub.items():
                    if isinstance(val, (str, int, float, bool)):
                        merged[str(key)] = str(val)
                    elif isinstance(val, dict):
                        for pkey, pval in val.items():
                            if isinstance(pval, (str, int, float, bool)):
                                merged[f"{key}.{pkey}"] = str(pval)
                                merged.setdefault(str(pkey), str(pval))
    return merged


def interpolate_variables(
    value: object,
    variables: Mapping[str, str],
    *,
    plugin_root: str = "",
) -> tuple[object, list[str]]:
    """Recursively substitute ``${var}`` tokens in strings, lists, and dicts.

    Also supports ``${PLUGIN_ROOT}`` / ``${CLAUDE_PLUGIN_ROOT}`` / ``${CURSOR_PLUGIN_ROOT}``.
    Returns ``(resolved_value, missing_variable_names)``.
    """
    missing: list[str] = []
    builtins = {}
    if plugin_root:
        builtins["PLUGIN_ROOT"] = plugin_root
        builtins["CODNA_PLUGIN_ROOT"] = plugin_root
        builtins["CURSOR_PLUGIN_ROOT"] = plugin_root
        builtins["CLAUDE_PLUGIN_ROOT"] = plugin_root

    def _replace_str(raw: str) -> str:
        def _sub(match: re.Match[str]) -> str:
            token = match.group(1)
            if token in builtins:
                return builtins[token]
            if token in variables:
                return variables[token]
            if token not in missing:
                missing.append(token)
            return match.group(0)

        return _VAR_TOKEN_RE.sub(_sub, raw)

    def _walk(node: object) -> object:
        if isinstance(node, str):
            return _replace_str(node)
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, dict):
            return {str(k): _walk(v) for k, v in node.items()}
        return node

    return _walk(value), missing


# ---------------------------------------------------------------------------------------------
# Manifest validation & asset extraction
# ---------------------------------------------------------------------------------------------

def _parse_string_or_list(raw: object, field_name: str) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        stripped = raw.strip()
        return [stripped] if stripped else []
    if isinstance(raw, list) and all(isinstance(item, str) and item.strip() for item in raw):
        return [item.strip() for item in raw]
    raise ValueError(f"'{field_name}' must be a non-empty string or array of strings")


def _parse_variables_spec(raw: object) -> dict[str, PluginVariableSpec]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("'variables' must be an object mapping variable names to specs or defaults")
    specs: dict[str, PluginVariableSpec] = {}
    for key, val in raw.items():
        name = str(key).strip()
        if not name:
            raise ValueError("'variables' keys must be non-empty strings")
        if isinstance(val, (str, int, float, bool)):
            specs[name] = PluginVariableSpec(name=name, default=str(val))
        elif isinstance(val, dict):
            default_raw = val.get("default")
            default_val = str(default_raw) if isinstance(default_raw, (str, int, float, bool)) else None
            required = val.get("required", False)
            if not isinstance(required, bool):
                raise ValueError(f"variables.{name}.required must be a boolean")
            secret = val.get("secret", False)
            if not isinstance(secret, bool):
                raise ValueError(f"variables.{name}.secret must be a boolean")
            desc = str(val.get("description", "")) if val.get("description") is not None else ""
            specs[name] = PluginVariableSpec(
                name=name,
                description=desc,
                default=default_val,
                required=required,
                secret=secret,
            )
        else:
            raise ValueError(f"variables.{name} must be a primitive default or spec object")
    return specs


def _resolve_plugin_path(plugin_root: str, real_plugin_root: str, rel_or_abs: str) -> str | None:
    cleaned = rel_or_abs.strip()
    if not cleaned:
        return None
    candidate = cleaned if os.path.isabs(cleaned) else os.path.join(plugin_root, cleaned)
    normalized = os.path.abspath(candidate)
    if not fsutil.contained(real_plugin_root, normalized):
        return None
    return normalized


def _candidate_manifests(repo_root: str, home: str | None, include_user: bool) -> list[tuple[str, str, str, bool]]:
    """Return ``(plugin_root, manifest_path, source_label, is_user)`` in precedence order."""
    out: list[tuple[str, str, str, bool]] = []

    # 1. Direct workspace plugin manifests
    direct = (
        (repo_root, os.path.join(repo_root, ".codna-plugin", "plugin.json"), ".codna-plugin/plugin.json"),
        (repo_root, os.path.join(repo_root, ".cursor-plugin", "plugin.json"), ".cursor-plugin/plugin.json"),
        (repo_root, os.path.join(repo_root, "plugin.json"), "plugin.json"),
    )
    for p_root, m_path, label in direct:
        if os.path.isfile(m_path):
            out.append((p_root, m_path, label, False))

    # 2. Workspace plugin directories: `.codna/plugins/*` and `.cursor/plugins/*`
    for container_rel in (".codna/plugins", ".cursor/plugins"):
        container = os.path.join(repo_root, container_rel)
        if not os.path.isdir(container) or os.path.islink(container):
            continue
        try:
            entries = sorted(os.listdir(container))
        except OSError:
            continue
        for entry in entries:
            p_root = os.path.join(container, entry)
            if not os.path.isdir(p_root) or os.path.islink(p_root):
                continue
            for sub_rel in (".codna-plugin/plugin.json", ".cursor-plugin/plugin.json", "plugin.json"):
                m_path = os.path.join(p_root, sub_rel)
                if os.path.isfile(m_path):
                    out.append((p_root, m_path, f"{container_rel}/{entry}/{sub_rel}", False))
                    break

    # 3. User plugin directories: `~/.codna/plugins/*`
    if include_user and home:
        user_container = os.path.join(home, ".codna", "plugins")
        if os.path.isdir(user_container) and not os.path.islink(user_container):
            try:
                entries = sorted(os.listdir(user_container))
            except OSError:
                entries = []
            for entry in entries:
                p_root = os.path.join(user_container, entry)
                if not os.path.isdir(p_root) or os.path.islink(p_root):
                    continue
                for sub_rel in (".codna-plugin/plugin.json", ".cursor-plugin/plugin.json", "plugin.json"):
                    m_path = os.path.join(p_root, sub_rel)
                    if os.path.isfile(m_path):
                        out.append((p_root, m_path, f"~/.codna/plugins/{entry}/{sub_rel}", True))
                        break

    return out


def discover_plugins(
    repo_dir: str | os.PathLike[str] | None,
    *,
    home: str | os.PathLike[str] | None = None,
    user_home: str | os.PathLike[str] | None = None,
    include_user: bool = True,
    include_user_plugins: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> PluginDiscovery:
    """Discover and validate all workspace and user plugins, resolving variables and assets."""
    root = os.path.abspath(os.path.expanduser(os.fspath(repo_dir) if repo_dir is not None else "."))
    if not os.path.isdir(root):
        return PluginDiscovery(
            warnings=(
                PluginWarning(
                    code="plugins_root_missing",
                    message="not a directory; no plugins were read",
                    source_path=fsutil.posix(root),
                ),
            )
        )

    effective_include_user = include_user if include_user_plugins is None else include_user_plugins
    chosen_home = user_home if user_home is not None else home

    effective_home: str | None
    if chosen_home is not None:
        h_str = os.fspath(chosen_home)
        effective_home = os.path.abspath(os.path.expanduser(h_str)) if h_str else None
    else:
        try:
            expanded = os.path.expanduser("~")
            effective_home = expanded if expanded and expanded != "~" and os.path.isdir(expanded) else None
        except (KeyError, RuntimeError):
            effective_home = None

    effective_env = dict(os.environ if env is None else env)
    settings_vars = load_workspace_settings_variables(root, effective_home)

    real_repo_root = os.path.realpath(root)
    plugins: list[PluginManifest] = []
    rules: list[Rule] = []
    skills: list[Skill] = []
    agents: list[Agent] = []
    hook_files: list[str] = []
    mcp_servers: dict[str, dict[str, object]] = {}
    plugin_paths: list[str] = []
    refusals: list[PluginRefusal] = []
    warnings: list[PluginWarning] = []
    seen_plugin_names: dict[str, str] = {}

    for plugin_root, manifest_path, label, is_user in _candidate_manifests(
        root, effective_home, effective_include_user
    ):
        real_p_root = os.path.realpath(plugin_root)
        if not is_user and not fsutil.contained(real_repo_root, manifest_path):
            refusals.append(
                PluginRefusal(
                    code="plugin_manifest_outside_repository",
                    message="manifest resolves outside the repository; skipped",
                    source_path=label,
                )
            )
            continue

        raw_text = fsutil.read_text(manifest_path)
        if raw_text is None:
            refusals.append(
                PluginRefusal(
                    code="plugin_manifest_unreadable",
                    message="manifest could not be read or exceeds maximum size",
                    source_path=label,
                )
            )
            continue

        try:
            parsed = json.loads(raw_text)
        except ValueError as exc:
            refusals.append(
                PluginRefusal(
                    code="plugin_manifest_invalid_json",
                    message=f"invalid JSON in plugin manifest: {exc}",
                    source_path=label,
                )
            )
            continue

        if not isinstance(parsed, dict):
            refusals.append(
                PluginRefusal(
                    code="plugin_manifest_invalid_schema",
                    message="plugin manifest root must be a JSON object",
                    source_path=label,
                )
            )
            continue

        unknown_keys = sorted(set(parsed.keys()) - _ALLOWED_MANIFEST_KEYS)
        if unknown_keys:
            warnings.append(
                PluginWarning(
                    code="plugin_manifest_unknown_keys",
                    message=f"ignoring unrecognized manifest keys: {', '.join(unknown_keys)}",
                    source_path=label,
                )
            )

        name = parsed.get("name")
        version = parsed.get("version")
        if not isinstance(name, str) or not _PLUGIN_NAME_RE.fullmatch(name.strip()):
            refusals.append(
                PluginRefusal(
                    code="plugin_manifest_invalid_schema",
                    message="'name' is required and must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$",
                    source_path=label,
                )
            )
            continue
        name = name.strip()

        if not isinstance(version, str) or not version.strip():
            refusals.append(
                PluginRefusal(
                    code="plugin_manifest_invalid_schema",
                    message="'version' is required and must be a non-empty string",
                    source_path=label,
                )
            )
            continue
        version = version.strip()

        if name.casefold() in seen_plugin_names:
            warnings.append(
                PluginWarning(
                    code="plugin_name_shadowed",
                    message=f"plugin {name!r} already loaded from {seen_plugin_names[name.casefold()]}; shadowed",
                    source_path=label,
                )
            )
            continue

        try:
            var_specs = _parse_variables_spec(parsed.get("variables"))
            raw_rules = _parse_string_or_list(parsed.get("rules"), "rules")
            raw_skills = _parse_string_or_list(parsed.get("skills"), "skills")
            raw_agents = _parse_string_or_list(parsed.get("agents"), "agents")
            raw_hooks = _parse_string_or_list(parsed.get("hooks"), "hooks")
        except ValueError as exc:
            refusals.append(
                PluginRefusal(
                    code="plugin_manifest_invalid_schema",
                    message=str(exc),
                    source_path=label,
                )
            )
            continue

        raw_mcp = parsed.get("mcpServers") if "mcpServers" in parsed else parsed.get("mcp_servers")
        if raw_mcp is not None and not isinstance(raw_mcp, (dict, str)):
            refusals.append(
                PluginRefusal(
                    code="plugin_manifest_invalid_schema",
                    message="'mcpServers' must be an object or a relative path to an mcp.json file",
                    source_path=label,
                )
            )
            continue

        # Resolve variables: settings.json > environment > manifest default
        resolved_vars: dict[str, str] = {}
        missing_required: list[str] = []
        for var_name, spec in var_specs.items():
            scoped_key = f"{name}.{var_name}"
            if scoped_key in settings_vars:
                resolved_vars[var_name] = settings_vars[scoped_key]
            elif var_name in settings_vars:
                resolved_vars[var_name] = settings_vars[var_name]
            elif var_name in effective_env and effective_env[var_name] != "":
                resolved_vars[var_name] = effective_env[var_name]
            elif spec.default is not None:
                resolved_vars[var_name] = spec.default
            elif spec.required:
                missing_required.append(var_name)

        # Also allow settings_vars and effective_env for ad-hoc `${VAR}` references
        lookup_map: dict[str, str] = {**effective_env, **settings_vars, **resolved_vars}
        if missing_required:
            refusals.append(
                PluginRefusal(
                    code="plugin_missing_variable",
                    message=f"missing required plugin variable(s): {', '.join(sorted(missing_required))}",
                    source_path=label,
                )
            )
            continue

        # Default conventional directories inside plugin root when manifest omits explicit arrays
        if "rules" not in parsed and os.path.isdir(os.path.join(plugin_root, "rules")):
            raw_rules = ["rules"]
        if "skills" not in parsed and os.path.isdir(os.path.join(plugin_root, "skills")):
            raw_skills = ["skills"]
        if "agents" not in parsed and os.path.isdir(os.path.join(plugin_root, "agents")):
            raw_agents = ["agents"]
        if "hooks" not in parsed and os.path.isfile(os.path.join(plugin_root, "hooks", "hooks.json")):
            raw_hooks = ["hooks/hooks.json"]
        if raw_mcp is None and os.path.isfile(os.path.join(plugin_root, ".mcp.json")):
            raw_mcp = ".mcp.json"

        interp_rules, missing_r = interpolate_variables(raw_rules, lookup_map, plugin_root=real_p_root)
        interp_skills, missing_s = interpolate_variables(raw_skills, lookup_map, plugin_root=real_p_root)
        interp_agents, missing_a = interpolate_variables(raw_agents, lookup_map, plugin_root=real_p_root)
        interp_hooks, missing_h = interpolate_variables(raw_hooks, lookup_map, plugin_root=real_p_root)

        escaped_entry: str | None = None
        for cand_list in (interp_rules, interp_skills, interp_agents, interp_hooks):
            if isinstance(cand_list, list):
                for cand_item in cand_list:
                    if _resolve_plugin_path(plugin_root, real_p_root, str(cand_item)) is None:
                        escaped_entry = str(cand_item)
                        break
            if escaped_entry is not None:
                break
        if escaped_entry is not None:
            refusals.append(
                PluginRefusal(
                    code="plugin_path_escape",
                    message=f"plugin asset path {escaped_entry!r} escapes plugin root; refused",
                    source_path=label,
                )
            )
            continue
        unresolved = sorted(set(missing_r + missing_s + missing_a + missing_h))
        if unresolved:
            warnings.append(
                PluginWarning(
                    code="plugin_variable_unresolved",
                    message=f"unresolved variable reference(s): {', '.join(unresolved)}",
                    source_path=label,
                )
            )

        # Load MCP servers (inline dict or external JSON path)
        plugin_mcp: dict[str, dict[str, object]] = {}
        if isinstance(raw_mcp, str):
            mcp_file = _resolve_plugin_path(plugin_root, real_p_root, raw_mcp)
            if mcp_file and os.path.isfile(mcp_file):
                mcp_text = fsutil.read_text(mcp_file)
                if mcp_text:
                    try:
                        mcp_json = json.loads(mcp_text)
                        mcp_block = mcp_json.get("mcpServers", mcp_json) if isinstance(mcp_json, dict) else {}
                        if isinstance(mcp_block, dict):
                            raw_mcp = mcp_block
                    except ValueError as exc:
                        warnings.append(
                            PluginWarning(
                                code="plugin_mcp_invalid_json",
                                message=f"invalid MCP JSON at {raw_mcp}: {exc}",
                                source_path=label,
                            )
                        )
                        raw_mcp = None
            else:
                warnings.append(
                    PluginWarning(
                        code="plugin_mcp_missing",
                        message=f"MCP config {raw_mcp!r} not found or escapes plugin root",
                        source_path=label,
                    )
                )
                raw_mcp = None

        if isinstance(raw_mcp, dict):
            resolved_mcp, missing_mcp = interpolate_variables(raw_mcp, lookup_map, plugin_root=real_p_root)
            if missing_mcp:
                warnings.append(
                    PluginWarning(
                        code="plugin_variable_unresolved",
                        message=f"unresolved MCP variable reference(s): {', '.join(sorted(missing_mcp))}",
                        source_path=label,
                    )
                )
            if isinstance(resolved_mcp, dict):
                for srv_name, srv_cfg in resolved_mcp.items():
                    if isinstance(srv_cfg, dict):
                        plugin_mcp[str(srv_name)] = dict(srv_cfg)
                        mcp_servers.setdefault(str(srv_name), dict(srv_cfg))

        def _interp_str(s: str) -> str:
            val, _ = interpolate_variables(s, lookup_map, plugin_root=real_p_root)
            return str(val)

        # Load plugin rules
        resolved_rule_paths: list[str] = []
        rule_scope = Scope.USER if is_user else Scope.PROJECT
        for entry in interp_rules if isinstance(interp_rules, list) else []:
            target = _resolve_plugin_path(plugin_root, real_p_root, str(entry))
            if target is None:
                warnings.append(
                    PluginWarning(
                        code="plugin_asset_outside_root",
                        message=f"rule path {entry!r} escapes plugin root; skipped",
                        source_path=label,
                    )
                )
                continue
            resolved_rule_paths.append(target)
            if os.path.isfile(target) and target.lower().endswith((".md", ".mdc")):
                disp = f"plugin:{name}/{fsutil.posix(os.path.relpath(target, plugin_root))}"
                rule, r_warns = _rule_discovery._rule_from_file(
                    target,
                    rel_dir="",
                    scope=rule_scope,
                    in_rules_dir=True,
                    legacy_default_always=False,
                    display=disp,
                )
                for rw in r_warns:
                    warnings.append(PluginWarning(code=rw.code, message=rw.message, source_path=rw.source_path))
                if rule is not None:
                    rules.append(replace(rule, description=_interp_str(rule.description), body=_interp_str(rule.body)))
            elif os.path.isdir(target):
                for cur, dirs, files in os.walk(target, followlinks=False):
                    dirs[:] = sorted(
                        d for d in dirs if d not in fsutil.SKIP_DIRS and not os.path.islink(os.path.join(cur, d))
                    )
                    for fname in sorted(files):
                        if not fname.lower().endswith((".md", ".mdc")):
                            continue
                        fpath = os.path.join(cur, fname)
                        if not fsutil.contained(real_p_root, fpath):
                            continue
                        disp = f"plugin:{name}/{fsutil.posix(os.path.relpath(fpath, plugin_root))}"
                        rule, r_warns = _rule_discovery._rule_from_file(
                            fpath,
                            rel_dir="",
                            scope=rule_scope,
                            in_rules_dir=True,
                            legacy_default_always=False,
                            display=disp,
                        )
                        for rw in r_warns:
                            warnings.append(PluginWarning(code=rw.code, message=rw.message, source_path=rw.source_path))
                        if rule is not None:
                            rules.append(replace(rule, description=_interp_str(rule.description), body=_interp_str(rule.body)))

        # Load plugin skills
        resolved_skill_paths: list[str] = []
        for entry in interp_skills if isinstance(interp_skills, list) else []:
            target = _resolve_plugin_path(plugin_root, real_p_root, str(entry))
            if target is None:
                warnings.append(
                    PluginWarning(
                        code="plugin_asset_outside_root",
                        message=f"skill path {entry!r} escapes plugin root; skipped",
                        source_path=label,
                    )
                )
                continue
            resolved_skill_paths.append(target)
            if os.path.isfile(target) and os.path.basename(target) == "SKILL.md":
                sdir = os.path.dirname(target)
                disp = f"plugin:{name}/{fsutil.posix(os.path.relpath(target, plugin_root))}"
                skill, s_warns = _skill_discovery._skill_from_dir(
                    sdir,
                    rel_dir=os.path.basename(sdir),
                    scope=SkillScope.PLUGIN,
                    display=disp,
                    real_root=real_p_root,
                )
                for sw in s_warns:
                    warnings.append(PluginWarning(code=sw.code, message=sw.message, source_path=sw.source_path))
                if skill is not None:
                    skills.append(replace(skill, description=_interp_str(skill.description), body=_interp_str(skill.body)))
            elif os.path.isdir(target):
                for sdir, rel_sdir in fsutil.iter_dirs_containing(target, "SKILL.md"):
                    disp = f"plugin:{name}/{fsutil.posix(os.path.relpath(os.path.join(sdir, 'SKILL.md'), plugin_root))}"
                    skill, s_warns = _skill_discovery._skill_from_dir(
                        sdir,
                        rel_dir=rel_sdir,
                        scope=SkillScope.PLUGIN,
                        display=disp,
                        real_root=real_p_root,
                    )
                    for sw in s_warns:
                        warnings.append(PluginWarning(code=sw.code, message=sw.message, source_path=sw.source_path))
                    if skill is not None:
                        skills.append(replace(skill, description=_interp_str(skill.description), body=_interp_str(skill.body)))

        # Load plugin agents
        resolved_agent_paths: list[str] = []
        for entry in interp_agents if isinstance(interp_agents, list) else []:
            target = _resolve_plugin_path(plugin_root, real_p_root, str(entry))
            if target is None:
                warnings.append(
                    PluginWarning(
                        code="plugin_asset_outside_root",
                        message=f"agent path {entry!r} escapes plugin root; skipped",
                        source_path=label,
                    )
                )
                continue
            resolved_agent_paths.append(target)
            if os.path.isfile(target) and target.lower().endswith(".md"):
                disp = f"plugin:{name}/{fsutil.posix(os.path.relpath(target, plugin_root))}"
                ag, ag_ref, ag_warns = _agent_discovery._agent_from_file(
                    target, display=disp, scope=AgentScope.PLUGIN, real_root=real_p_root
                )
                for aw in ag_warns:
                    warnings.append(PluginWarning(code=aw.code, message=aw.message, source_path=aw.source_path))
                if ag_ref is not None:
                    refusals.append(PluginRefusal(code=ag_ref.code, message=ag_ref.message, source_path=ag_ref.source_path))
                if ag is not None:
                    agents.append(replace(ag, description=_interp_str(ag.description), body=_interp_str(ag.body)))
            elif os.path.isdir(target):
                for apath, _rel in _agent_discovery._markdown_files(target):
                    disp = f"plugin:{name}/{fsutil.posix(os.path.relpath(apath, plugin_root))}"
                    ag, ag_ref, ag_warns = _agent_discovery._agent_from_file(
                        apath, display=disp, scope=AgentScope.PLUGIN, real_root=real_p_root
                    )
                    for aw in ag_warns:
                        warnings.append(PluginWarning(code=aw.code, message=aw.message, source_path=aw.source_path))
                    if ag_ref is not None:
                        refusals.append(PluginRefusal(code=ag_ref.code, message=ag_ref.message, source_path=ag_ref.source_path))
                    if ag is not None:
                        agents.append(replace(ag, description=_interp_str(ag.description), body=_interp_str(ag.body)))

        # Load plugin hooks files
        resolved_hook_paths: list[str] = []
        for entry in interp_hooks if isinstance(interp_hooks, list) else []:
            target = _resolve_plugin_path(plugin_root, real_p_root, str(entry))
            if target is None:
                warnings.append(
                    PluginWarning(
                        code="plugin_asset_outside_root",
                        message=f"hook path {entry!r} escapes plugin root; skipped",
                        source_path=label,
                    )
                )
                continue
            if os.path.isdir(target):
                candidate_hook = os.path.join(target, "hooks.json")
                if os.path.isfile(candidate_hook) and fsutil.contained(real_p_root, candidate_hook):
                    resolved_hook_paths.append(candidate_hook)
                    hook_files.append(candidate_hook)
            elif os.path.isfile(target):
                resolved_hook_paths.append(target)
                hook_files.append(target)

        description = str(parsed.get("description", "")).strip() if isinstance(parsed.get("description"), str) else ""
        seen_plugin_names[name.casefold()] = label
        plugin_paths.append(real_p_root)
        plugins.append(
            PluginManifest(
                name=name,
                version=version,
                root_dir=real_p_root,
                manifest_path=manifest_path,
                source_label=label,
                is_user=is_user,
                description=description,
                rule_paths=tuple(resolved_rule_paths),
                skill_paths=tuple(resolved_skill_paths),
                agent_paths=tuple(resolved_agent_paths),
                hook_paths=tuple(resolved_hook_paths),
                mcp_servers=plugin_mcp,
                variables=var_specs,
                resolved_variables=resolved_vars,
            )
        )

    return PluginDiscovery(
        plugins=tuple(plugins),
        rules=tuple(rules),
        skills=tuple(skills),
        agents=tuple(agents),
        hook_files=tuple(hook_files),
        mcp_servers=mcp_servers,
        plugin_paths=tuple(plugin_paths),
        refusals=tuple(refusals),
        warnings=tuple(warnings),
    )

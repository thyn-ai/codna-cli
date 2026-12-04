"""Plugins CLI (`codna plugin {list,validate,install,remove}`).

Discovers and validates `.codna-plugin/plugin.json`, `.cursor-plugin/plugin.json`, and
`plugin.json` following the Agent Plugins standard (`name`, `version`, `description`,
`rules`, `skills`, `agents`, `hooks`, `mcpServers`, `variables`), installing local path
or git-cloned plugins into `~/.codna/plugins/<name>` (`0700`) with strict schema and
containment validation.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any, Mapping

from .sessions_cli import state_root

__all__ = [
    "MANIFEST_CANDIDATES",
    "PluginCliError",
    "PluginManifest",
    "PluginValidationReport",
    "cmd_plugin",
    "install_plugin",
    "list_installed_plugins",
    "locate_plugin_manifest",
    "plugins_dir",
    "register",
    "remove_plugin",
    "validate_plugin_directory",
]

MANIFEST_CANDIDATES: tuple[str, ...] = (
    ".codna-plugin/plugin.json",
    ".cursor-plugin/plugin.json",
    "plugin.json",
)

_PLUGIN_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.-]+)?(?:\+[A-Za-z0-9.-]+)?$")
_OWNER_DIR_MODE = stat.S_IRWXU


class PluginCliError(RuntimeError):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": str(self),
                "details": self.details,
            }
        }


@dataclass(frozen=True)
class PluginManifest:
    name: str
    version: str
    description: str
    rules: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()
    agents: tuple[str, ...] = ()
    hooks: str | dict[str, Any] | None = None
    mcp_servers: dict[str, Any] = field(default_factory=dict)
    variables: list[dict[str, Any]] | dict[str, Any] = field(default_factory=dict)
    manifest_rel_path: str = "plugin.json"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "rules": list(self.rules),
            "skills": list(self.skills),
            "agents": list(self.agents),
            "hooks": self.hooks,
            "mcpServers": self.mcp_servers,
            "variables": self.variables,
            "manifest_rel_path": self.manifest_rel_path,
        }


@dataclass(frozen=True)
class PluginValidationReport:
    valid: bool
    plugin_root: str
    manifest_path: str | None
    manifest: PluginManifest | None
    errors: list[dict[str, Any]]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "plugin_root": self.plugin_root,
            "manifest_path": self.manifest_path,
            "manifest": self.manifest.to_dict() if self.manifest else None,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def plugins_dir(root: Path | None = None) -> Path:
    base = root if root is not None else state_root()
    return base / "plugins"


def _ensure_owner_dir(path: Path) -> None:
    if path.is_symlink():
        raise PluginCliError(
            "plugin_symlink_rejected",
            f"Refusing symlinked plugins directory: {path}",
            {"path": str(path)},
        )
    path.mkdir(parents=True, exist_ok=True, mode=_OWNER_DIR_MODE)
    if os.name != "nt":
        try:
            os.chmod(path, _OWNER_DIR_MODE)
        except OSError:
            pass


def locate_plugin_manifest(plugin_dir: Path) -> tuple[Path, str] | None:
    for rel in MANIFEST_CANDIDATES:
        candidate = plugin_dir / rel
        if candidate.is_file() and not candidate.is_symlink():
            return candidate, rel
    return None


def _check_relative_path_inside(plugin_root: Path, rel_entry: str, field_name: str, errors: list[dict[str, Any]]) -> None:
    cleaned = rel_entry.strip()
    if not cleaned:
        errors.append({"code": "plugin_empty_path", "field": field_name, "message": f"{field_name} contains an empty path."})
        return
    p = Path(cleaned)
    if p.is_absolute() or ".." in p.parts:
        errors.append(
            {
                "code": "plugin_path_escape",
                "field": field_name,
                "path": cleaned,
                "message": f"{field_name} entry {cleaned!r} must be a relative path inside the plugin root.",
            }
        )
        return
    resolved = (plugin_root / p).resolve()
    root_resolved = plugin_root.resolve()
    if resolved != root_resolved and not str(resolved).startswith(str(root_resolved) + os.sep):
        errors.append(
            {
                "code": "plugin_path_escape",
                "field": field_name,
                "path": cleaned,
                "message": f"{field_name} entry {cleaned!r} resolves outside plugin root.",
            }
        )
        return
    if not resolved.exists():
        errors.append(
            {
                "code": "plugin_asset_missing",
                "field": field_name,
                "path": cleaned,
                "message": f"Referenced {field_name} path does not exist: {cleaned}",
            }
        )


def _normalize_path_list(
    raw: Any,
    *,
    field_name: str,
    plugin_root: Path,
    errors: list[dict[str, Any]],
) -> tuple[str, ...]:
    if raw is None:
        return ()
    items: list[Any]
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, list):
        items = raw
    else:
        errors.append(
            {
                "code": "plugin_invalid_field_type",
                "field": field_name,
                "message": f"{field_name} must be a relative path string or array of strings.",
            }
        )
        return ()

    normalized: list[str] = []
    for idx, entry in enumerate(items):
        if not isinstance(entry, str):
            errors.append(
                {
                    "code": "plugin_invalid_field_type",
                    "field": f"{field_name}[{idx}]",
                    "message": f"{field_name}[{idx}] must be a string.",
                }
            )
            continue
        _check_relative_path_inside(plugin_root, entry, field_name, errors)
        normalized.append(entry.strip())
    return tuple(normalized)


def validate_plugin_directory(plugin_dir: str | Path) -> PluginValidationReport:
    root = Path(plugin_dir).expanduser().resolve()
    errors: list[dict[str, Any]] = []
    warnings: list[str] = []

    if not root.is_dir():
        return PluginValidationReport(
            valid=False,
            plugin_root=str(root),
            manifest_path=None,
            manifest=None,
            errors=[{"code": "plugin_dir_not_found", "message": f"Directory does not exist: {root}"}],
            warnings=[],
        )

    located = locate_plugin_manifest(root)
    if located is None:
        return PluginValidationReport(
            valid=False,
            plugin_root=str(root),
            manifest_path=None,
            manifest=None,
            errors=[
                {
                    "code": "plugin_manifest_missing",
                    "message": f"No plugin manifest found in {root}; expected one of {', '.join(MANIFEST_CANDIDATES)}.",
                }
            ],
            warnings=[],
        )

    manifest_file, rel_manifest = located
    try:
        raw_doc = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return PluginValidationReport(
            valid=False,
            plugin_root=str(root),
            manifest_path=str(manifest_file),
            manifest=None,
            errors=[{"code": "plugin_manifest_invalid_json", "message": f"Invalid JSON in {manifest_file}: {exc}"}],
            warnings=[],
        )

    if not isinstance(raw_doc, dict):
        return PluginValidationReport(
            valid=False,
            plugin_root=str(root),
            manifest_path=str(manifest_file),
            manifest=None,
            errors=[{"code": "plugin_manifest_not_object", "message": "Plugin manifest must be a JSON object."}],
            warnings=[],
        )

    name = raw_doc.get("name")
    if not isinstance(name, str) or not _PLUGIN_NAME_RE.match(name.strip()):
        errors.append(
            {
                "code": "plugin_invalid_name",
                "field": "name",
                "message": "Manifest `name` is required and must match `^[a-z0-9][a-z0-9._-]{0,63}$`.",
            }
        )
        clean_name = str(name or "").strip()
    else:
        clean_name = name.strip()

    version = raw_doc.get("version")
    if version is None:
        clean_version = "0.1.0"
        warnings.append("Manifest omitted `version`; defaulting to '0.1.0'.")
    elif not isinstance(version, str) or not _SEMVER_RE.match(version.strip()):
        errors.append(
            {
                "code": "plugin_invalid_version",
                "field": "version",
                "message": "Manifest `version` must be a valid semver string (e.g. '1.0.0').",
            }
        )
        clean_version = str(version)
    else:
        clean_version = version.strip()

    desc = raw_doc.get("description")
    if desc is None:
        clean_desc = ""
        warnings.append("Manifest omitted `description`.")
    elif not isinstance(desc, str):
        errors.append({"code": "plugin_invalid_description", "field": "description", "message": "`description` must be a string."})
        clean_desc = ""
    else:
        clean_desc = desc.strip()

    rules = _normalize_path_list(raw_doc.get("rules"), field_name="rules", plugin_root=root, errors=errors)
    skills = _normalize_path_list(raw_doc.get("skills"), field_name="skills", plugin_root=root, errors=errors)
    agents = _normalize_path_list(raw_doc.get("agents"), field_name="agents", plugin_root=root, errors=errors)

    hooks_raw = raw_doc.get("hooks")
    hooks_val: str | dict[str, Any] | None = None
    if hooks_raw is not None:
        if isinstance(hooks_raw, str):
            _check_relative_path_inside(root, hooks_raw, "hooks", errors)
            hooks_val = hooks_raw.strip()
        elif isinstance(hooks_raw, Mapping):
            hooks_val = dict(hooks_raw)
        else:
            errors.append(
                {
                    "code": "plugin_invalid_hooks",
                    "field": "hooks",
                    "message": "`hooks` must be a relative file path string or inline hooks object.",
                }
            )

    mcp_raw = raw_doc.get("mcpServers")
    mcp_val: dict[str, Any] = {}
    if mcp_raw is not None:
        if isinstance(mcp_raw, str):
            _check_relative_path_inside(root, mcp_raw, "mcpServers", errors)
            mcp_path = (root / mcp_raw.strip()).resolve()
            if mcp_path.is_file():
                try:
                    loaded_mcp = json.loads(mcp_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_mcp, Mapping):
                        mcp_val = dict(loaded_mcp.get("mcpServers") if isinstance(loaded_mcp.get("mcpServers"), Mapping) else loaded_mcp)
                    else:
                        errors.append({"code": "plugin_invalid_mcp", "field": "mcpServers", "message": "MCP file must contain a JSON object."})
                except ValueError as exc:
                    errors.append({"code": "plugin_invalid_mcp", "field": "mcpServers", "message": f"Invalid JSON in {mcp_raw}: {exc}"})
        elif isinstance(mcp_raw, Mapping):
            for srv_name, srv_cfg in mcp_raw.items():
                if not isinstance(srv_cfg, Mapping) or (not srv_cfg.get("command") and not srv_cfg.get("url")):
                    errors.append(
                        {
                            "code": "plugin_invalid_mcp_server",
                            "field": f"mcpServers.{srv_name}",
                            "message": f"MCP server {srv_name!r} must define `command` or `url`.",
                        }
                    )
            mcp_val = dict(mcp_raw)
        else:
            errors.append(
                {
                    "code": "plugin_invalid_mcp",
                    "field": "mcpServers",
                    "message": "`mcpServers` must be an object or relative JSON path.",
                }
            )

    vars_raw = raw_doc.get("variables")
    vars_val: list[dict[str, Any]] | dict[str, Any] = {}
    if vars_raw is not None:
        if isinstance(vars_raw, list):
            for idx, v in enumerate(vars_raw):
                if not isinstance(v, Mapping) or not isinstance(v.get("name"), str) or not v["name"].strip():
                    errors.append(
                        {
                            "code": "plugin_invalid_variable",
                            "field": f"variables[{idx}]",
                            "message": "Each variable item must be an object with a non-empty `name` string.",
                        }
                    )
            vars_val = [dict(v) for v in vars_raw if isinstance(v, Mapping)]
        elif isinstance(vars_raw, Mapping):
            vars_val = dict(vars_raw)
        else:
            errors.append(
                {
                    "code": "plugin_invalid_variables",
                    "field": "variables",
                    "message": "`variables` must be an array of variable specs or an object map.",
                }
            )

    manifest_obj = (
        PluginManifest(
            name=clean_name,
            version=clean_version,
            description=clean_desc,
            rules=rules,
            skills=skills,
            agents=agents,
            hooks=hooks_val,
            mcp_servers=mcp_val,
            variables=vars_val,
            manifest_rel_path=rel_manifest,
        )
        if not errors
        else None
    )

    return PluginValidationReport(
        valid=(len(errors) == 0),
        plugin_root=str(root),
        manifest_path=str(manifest_file),
        manifest=manifest_obj,
        errors=errors,
        warnings=warnings,
    )


def _is_git_source(source: str) -> bool:
    s = source.strip()
    return (
        s.startswith(("https://", "http://", "ssh://", "git@", "file://"))
        or s.endswith(".git")
    )


def _copy_plugin_tree_safe(src: Path, dst: Path) -> None:
    """Copy `src` into `dst` skipping `.git` and rejecting symlinks that escape `src`."""
    src_real = src.resolve()
    for root_str, dirs, files in os.walk(src_real, followlinks=False):
        if ".git" in dirs:
            dirs.remove(".git")
        cur_src = Path(root_str)
        rel = cur_src.relative_to(src_real)
        cur_dst = dst / rel
        cur_dst.mkdir(parents=True, exist_ok=True, mode=_OWNER_DIR_MODE)

        for d in list(dirs):
            dp = cur_src / d
            if dp.is_symlink():
                target = dp.resolve()
                if target != src_real and not str(target).startswith(str(src_real) + os.sep):
                    raise PluginCliError(
                        "plugin_symlink_escape",
                        f"Plugin contains directory symlink escaping plugin root: {dp}",
                        {"path": str(dp)},
                    )

        for fname in files:
            fp = cur_src / fname
            if fp.is_symlink():
                target = fp.resolve()
                if target != src_real and not str(target).startswith(str(src_real) + os.sep):
                    raise PluginCliError(
                        "plugin_symlink_escape",
                        f"Plugin contains file symlink escaping plugin root: {fp}",
                        {"path": str(fp)},
                    )
            shutil.copy2(fp, cur_dst / fname, follow_symlinks=True)


def install_plugin(
    source: str,
    *,
    force: bool = False,
    subpath: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    cleaned_source = (source or "").strip()
    if not cleaned_source:
        raise PluginCliError("plugin_source_empty", "Plugin source path or git URL is required.")

    temp_clone_dir: str | None = None
    try:
        if _is_git_source(cleaned_source):
            temp_clone_dir = tempfile.mkdtemp(prefix="codna-plugin-clone-")
            proc = subprocess.run(
                ["git", "clone", "--depth", "1", cleaned_source, temp_clone_dir],
                capture_output=True,
                text=True,
                timeout=90.0,
                check=False,
            )
            if proc.returncode != 0:
                raise PluginCliError(
                    "plugin_git_clone_failed",
                    f"git clone failed for {cleaned_source!r}: {proc.stderr.strip()}",
                    {"source": cleaned_source, "stderr": proc.stderr.strip()},
                )
            candidate_dir = Path(temp_clone_dir)
        else:
            candidate_dir = Path(cleaned_source).expanduser().resolve()

        if subpath:
            sub_clean = Path(subpath)
            if sub_clean.is_absolute() or ".." in sub_clean.parts:
                raise PluginCliError("plugin_subpath_invalid", f"Invalid plugin subpath: {subpath!r}")
            candidate_dir = (candidate_dir / sub_clean).resolve()

        report = validate_plugin_directory(candidate_dir)
        if not report.valid or report.manifest is None:
            raise PluginCliError(
                "plugin_validation_failed",
                f"Plugin at {candidate_dir} failed schema validation.",
                {"report": report.to_dict()},
            )

        manifest = report.manifest
        pdir = plugins_dir(root)
        _ensure_owner_dir(pdir)
        dest = pdir / manifest.name

        if dest.exists():
            if not force:
                raise PluginCliError(
                    "plugin_already_installed",
                    f"Plugin {manifest.name!r} is already installed at {dest}. Pass `--force` to overwrite.",
                    {"name": manifest.name, "path": str(dest)},
                )
            shutil.rmtree(dest)

        staging = pdir / f".staging-{manifest.name}-{os.getpid()}"
        if staging.exists():
            shutil.rmtree(staging)
        try:
            _copy_plugin_tree_safe(candidate_dir, staging)
            if os.name != "nt":
                os.chmod(staging, _OWNER_DIR_MODE)
            os.replace(staging, dest)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

        return {
            "ok": True,
            "name": manifest.name,
            "version": manifest.version,
            "install_path": str(dest),
            "source": cleaned_source,
            "manifest": manifest.to_dict(),
        }
    finally:
        if temp_clone_dir:
            shutil.rmtree(temp_clone_dir, ignore_errors=True)


def list_installed_plugins(*, root: Path | None = None) -> list[dict[str, Any]]:
    pdir = plugins_dir(root)
    if not pdir.is_dir() or pdir.is_symlink():
        return []
    installed: list[dict[str, Any]] = []
    for child in sorted(pdir.iterdir()):
        if child.name.startswith(".") or not child.is_dir() or child.is_symlink():
            continue
        report = validate_plugin_directory(child)
        if report.manifest is not None:
            installed.append(
                {
                    "name": report.manifest.name,
                    "version": report.manifest.version,
                    "description": report.manifest.description,
                    "path": str(child),
                    "valid": report.valid,
                    "manifest": report.manifest.to_dict(),
                }
            )
        else:
            installed.append(
                {
                    "name": child.name,
                    "version": "invalid",
                    "description": "",
                    "path": str(child),
                    "valid": False,
                    "errors": report.errors,
                }
            )
    return installed


def remove_plugin(name: str, *, root: Path | None = None) -> dict[str, Any]:
    clean = (name or "").strip()
    if not clean or not _PLUGIN_NAME_RE.match(clean):
        raise PluginCliError("plugin_invalid_name", f"Invalid plugin name: {name!r}", {"name": name})
    pdir = plugins_dir(root)
    target = (pdir / clean).resolve()
    if target.parent != pdir.resolve() or not target.exists():
        raise PluginCliError(
            "plugin_not_installed",
            f"Plugin {clean!r} is not installed.",
            {"name": clean},
        )
    shutil.rmtree(target)
    return {"ok": True, "removed": clean, "path": str(target)}


def cmd_plugin(args: argparse.Namespace) -> int:
    action = getattr(args, "plugin_action", None) or "list"
    as_json = bool(getattr(args, "as_json", False))

    try:
        if action == "list":
            items = list_installed_plugins()
            if as_json:
                print(json.dumps({"plugins": items, "count": len(items)}, indent=2))
            elif not items:
                print("No plugins installed.")
            else:
                for p in items:
                    status = "ok" if p["valid"] else "invalid"
                    print(f"{p['name']:<24} {p['version']:<12} [{status}] {p['description']}")
            return 0

        if action == "validate":
            target_dir = getattr(args, "path", None) or "."
            report = validate_plugin_directory(target_dir)
            if as_json:
                print(json.dumps(report.to_dict(), indent=2))
            elif report.valid and report.manifest:
                print(f"Valid plugin `{report.manifest.name}@{report.manifest.version}` ({report.manifest_path})")
            else:
                print(json.dumps(report.to_dict(), indent=2), file=sys.stderr)
            return 0 if report.valid else 1

        if action == "install":
            res = install_plugin(
                args.source,
                force=bool(getattr(args, "force", False)),
                subpath=getattr(args, "subpath", None),
            )
            if as_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"Installed plugin `{res['name']}@{res['version']}` -> {res['install_path']}")
            return 0

        if action == "remove":
            res = remove_plugin(args.name)
            if as_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"Removed plugin `{res['removed']}`.")
            return 0

        raise PluginCliError("plugin_unknown_action", f"Unknown plugin subcommand: {action!r}")
    except PluginCliError as exc:
        print(json.dumps(exc.to_dict(), indent=2), file=sys.stderr)
        return 1


def register(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "plugin",
        help="List, validate, install, and remove Agent Plugins (.codna-plugin / .cursor-plugin).",
    )
    p.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")
    sub = p.add_subparsers(dest="plugin_action")

    p_list = sub.add_parser("list", help="List installed plugins in ~/.codna/plugins.")
    p_list.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")
    p_list.set_defaults(func=cmd_plugin, plugin_action="list")

    p_val = sub.add_parser("validate", help="Validate a plugin directory against the Agent Plugins schema.")
    p_val.add_argument("path", nargs="?", default=".", help="Plugin directory path (default: current directory)")
    p_val.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")
    p_val.set_defaults(func=cmd_plugin, plugin_action="validate")

    p_inst = sub.add_parser("install", help="Install a plugin from a local directory or git repository URL.")
    p_inst.add_argument("source", help="Local directory path or git repository URL")
    p_inst.add_argument("--subpath", default=None, help="Optional subdirectory inside git repo containing plugin")
    p_inst.add_argument("-f", "--force", action="store_true", help="Overwrite existing installed plugin")
    p_inst.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")
    p_inst.set_defaults(func=cmd_plugin, plugin_action="install")

    p_rm = sub.add_parser("remove", help="Remove an installed plugin by name.")
    p_rm.add_argument("name", help="Installed plugin name")
    p_rm.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")
    p_rm.set_defaults(func=cmd_plugin, plugin_action="remove")

    p.set_defaults(func=cmd_plugin, plugin_action="list")

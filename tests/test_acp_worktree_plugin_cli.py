"""Tests for `codna agent`, `codna worktree`, and `codna plugin` CLIs."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from codna import cli
from codna.acp_cli import (
    AcpCliError,
    install_editor_acp_config,
    locate_acp_stdio_script,
)
from codna.plugin_cli import (
    PluginCliError,
    install_plugin,
    list_installed_plugins,
    remove_plugin,
    validate_plugin_directory,
)
from codna.worktree_cli import (
    WorktreeCliError,
    apply_worktree_changes,
    create_managed_worktree,
    gc_worktrees,
    list_git_worktrees,
    remove_managed_worktree,
    resolve_setup_commands,
)


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@codna.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Codna Test"], cwd=repo, check=True)
    (repo / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)


# ---- ACP CLI (`codna agent`) ------------------------------------------------------------------

def test_acp_locate_script_and_install_jetbrains_zed(tmp_path: Path, capsys):
    script = locate_acp_stdio_script()
    assert script.name == "acp-stdio-server.ts"
    assert script.is_file()

    # --print outputs standalone snippet without touching disk
    jb_cfg = tmp_path / "jetbrains" / "acp.json"
    rc = cli.main(["agent", "install-jetbrains", "--print", "--config-path", str(jb_cfg)])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == {"agent_servers": {"codna": {"command": "codna", "args": ["agent", "stdio"]}}}
    assert not jb_cfg.exists()

    # --dry-run previews merged config with existing entries preserved
    zed_cfg = tmp_path / "zed" / "settings.json"
    zed_cfg.parent.mkdir(parents=True)
    zed_cfg.write_text(json.dumps({"theme": "One Dark", "agent_servers": {"other": {"command": "other"}}}), encoding="utf-8")

    dry = install_editor_acp_config("zed", config_path=zed_cfg, dry_run=True)
    assert dry["written"] is False
    assert dry["merged_config"]["theme"] == "One Dark"
    assert "other" in dry["merged_config"]["agent_servers"]
    assert "codna" in dry["merged_config"]["agent_servers"]

    # Real write updates file atomically
    written = install_editor_acp_config("zed", config_path=zed_cfg, dry_run=False)
    assert written["written"] is True
    on_disk = json.loads(zed_cfg.read_text(encoding="utf-8"))
    assert on_disk["agent_servers"]["codna"] == {"command": "codna", "args": ["agent", "stdio"]}

    # Malformed JSON in target config fails closed
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(AcpCliError) as exc:
        install_editor_acp_config("jetbrains", config_path=bad_cfg)
    assert exc.value.code == "acp_config_invalid_json"


# ---- Worktree CLI (`codna worktree`) & worktrees.json Setup Runner ----------------------------

def test_worktree_setup_runner_interpolation_and_apply_conflict_preflight(tmp_path: Path, capsys):
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    wt_root_store = tmp_path / "codna_state"

    # Configure `.cursor/worktrees.json` using `$ROOT_WORKTREE_PATH`
    (repo / "shared_seed.txt").write_text("seeded-from-root-worktree\n", encoding="utf-8")
    (repo / ".cursor").mkdir()
    (repo / ".cursor" / "worktrees.json").write_text(
        json.dumps({
            "setup-worktree-unix": [
                'cp "$ROOT_WORKTREE_PATH/shared_seed.txt" ./copied_seed.txt',
                "echo setup_done > .setup_stamp",
            ],
            "setup-worktree-windows": ["copy %ROOT_WORKTREE_PATH%\\shared_seed.txt copied_seed.txt"],
        }),
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "shared_seed.txt", ".cursor/worktrees.json"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add worktrees.json"], cwd=repo, check=True)

    # Platform selector verification
    cfg = json.loads((repo / ".cursor" / "worktrees.json").read_text(encoding="utf-8"))
    assert "cp " in resolve_setup_commands(cfg, platform_name="posix")[0]
    assert "copy " in resolve_setup_commands(cfg, platform_name="nt")[0]

    # Create worktree + execute setup
    created = create_managed_worktree(repo, name="feat-login", root=wt_root_store)
    wt_path = Path(created["path"])
    assert wt_path.is_dir()
    assert created["branch"] == "codna/feat-login"
    assert len(created["setup_steps"]) == 2
    assert (wt_path / "copied_seed.txt").read_text(encoding="utf-8") == "seeded-from-root-worktree\n"

    # Clean up untracked setup files in wt and commit a real change on `codna/feat-login`
    (wt_path / "copied_seed.txt").unlink()
    (wt_path / ".setup_stamp").unlink()
    (wt_path / "app.py").write_text("def greet():\n    return 'hello from worktree'\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=wt_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "update greet"], cwd=wt_path, check=True)

    # Dirty target checkout must be refused before any mutation!
    (repo / "app.py").write_text("# dirty uncommitted\n", encoding="utf-8")
    with pytest.raises(WorktreeCliError) as dirty_exc:
        apply_worktree_changes(repo, "feat-login")
    assert dirty_exc.value.code == "worktree_target_dirty"
    subprocess.run(["git", "checkout", "--", "app.py"], cwd=repo, check=True)

    # Clean cherry-pick apply onto `main`
    applied = apply_worktree_changes(repo, "feat-login")
    assert applied["ok"] is True
    assert applied["mode"] == "cherry-pick"
    assert len(applied["applied_commits"]) == 1
    assert "hello from worktree" in (repo / "app.py").read_text(encoding="utf-8")

    # Conflicting commit in another worktree fails preflight cleanly without leaving conflict markers
    wt2 = create_managed_worktree(repo, name="conflict-wt", base_ref="HEAD~1", skip_setup=True, root=wt_root_store)
    wt2_path = Path(wt2["path"])
    (wt2_path / "app.py").write_text("def greet():\n    return 'conflicting branch edit'\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=wt2_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "conflicting edit"], cwd=wt2_path, check=True)

    with pytest.raises(WorktreeCliError) as conf_exc:
        apply_worktree_changes(repo, "conflict-wt")
    assert conf_exc.value.code == "worktree_apply_conflict"
    # Verify target checkout remains completely clean!
    assert subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True).stdout.strip() == ""

    # CLI `codna worktree list --json`, `rm`, and `gc`
    rc_list = cli.main(["worktree", "-C", str(repo), "list", "--json"])
    assert rc_list == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["count"] == 3

    remove_managed_worktree(repo, "feat-login", force=True, delete_branch=True)
    remove_managed_worktree(repo, "conflict-wt", force=True, delete_branch=True)
    gc_res = gc_worktrees(repo)
    assert gc_res["remaining_count"] == 1
    assert len(list_git_worktrees(repo)) == 1


# ---- Plugins CLI (`codna plugin`) -------------------------------------------------------------

def test_plugin_validate_install_local_and_git_and_remove(tmp_path: Path, monkeypatch, capsys):
    state_dir = tmp_path / "codna_home"
    monkeypatch.delenv("CODNA_RUNTIME_ROOT", raising=False)
    monkeypatch.setenv("CODNA_HOME", str(state_dir))

    # Build a valid Agent Plugin using `.cursor-plugin/plugin.json`
    src_plugin = tmp_path / "sec-audit-plugin"
    (src_plugin / ".cursor-plugin").mkdir(parents=True)
    (src_plugin / "rules").mkdir()
    (src_plugin / "skills" / "scan").mkdir(parents=True)
    (src_plugin / "agents").mkdir()
    (src_plugin / "hooks").mkdir()
    (src_plugin / "rules" / "owasp.mdc").write_text("Always parameterize SQL queries.\n", encoding="utf-8")
    (src_plugin / "skills" / "scan" / "SKILL.md").write_text("---\nname: scan\n---\nRun SAST.\n", encoding="utf-8")
    (src_plugin / "agents" / "auditor.md").write_text("Security auditor agent.\n", encoding="utf-8")
    (src_plugin / "hooks" / "hooks.json").write_text(json.dumps({"hooks": {}}), encoding="utf-8")
    (src_plugin / ".cursor-plugin" / "plugin.json").write_text(
        json.dumps({
            "name": "sec-audit",
            "version": "1.2.0",
            "description": "OWASP security rules, skills, and MCP server",
            "rules": ["rules/owasp.mdc"],
            "skills": ["skills/scan/SKILL.md"],
            "agents": ["agents/auditor.md"],
            "hooks": "hooks/hooks.json",
            "mcpServers": {
                "semgrep": {"command": "semgrep", "args": ["mcp"]},
            },
            "variables": [
                {"name": "SEMGREP_APP_TOKEN", "description": "Optional token", "required": False},
            ],
        }),
        encoding="utf-8",
    )

    report = validate_plugin_directory(src_plugin)
    assert report.valid is True
    assert report.manifest is not None
    assert report.manifest.name == "sec-audit"

    # Install from local path -> 0700 directory permissions
    inst = install_plugin(str(src_plugin), root=state_dir)
    assert inst["ok"] is True
    dest = Path(inst["install_path"])
    assert dest.is_dir()
    if os.name != "nt":
        assert (dest.stat().st_mode & 0o777) == 0o700

    # Duplicate install without --force fails closed
    with pytest.raises(PluginCliError) as dup_exc:
        install_plugin(str(src_plugin), root=state_dir)
    assert dup_exc.value.code == "plugin_already_installed"

    # Install from a git repository (`file://...`) with `--force`
    subprocess.run(["git", "init", "-q"], cwd=src_plugin, check=True)
    subprocess.run(["git", "config", "user.email", "p@codna.local"], cwd=src_plugin, check=True)
    subprocess.run(["git", "config", "user.name", "Plugin Author"], cwd=src_plugin, check=True)
    subprocess.run(["git", "add", "."], cwd=src_plugin, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "v1.2.0"], cwd=src_plugin, check=True)

    git_inst = install_plugin(f"file://{src_plugin}", force=True, root=state_dir)
    assert git_inst["ok"] is True
    assert not (Path(git_inst["install_path"]) / ".git").exists()

    installed_list = list_installed_plugins(root=state_dir)
    assert len(installed_list) == 1
    assert installed_list[0]["name"] == "sec-audit"

    # CLI `codna plugin list --json` and `remove`
    rc_list = cli.main(["plugin", "list", "--json"])
    assert rc_list == 0
    assert json.loads(capsys.readouterr().out)["count"] == 1

    rm_res = remove_plugin("sec-audit", root=state_dir)
    assert rm_res["ok"] is True
    assert list_installed_plugins(root=state_dir) == []


def test_plugin_validation_rejects_path_traversal_and_bad_schema(tmp_path: Path):
    bad = tmp_path / "bad-plugin"
    (bad / ".codna-plugin").mkdir(parents=True)
    (bad / ".codna-plugin" / "plugin.json").write_text(
        json.dumps({
            "name": "INVALID NAME!",
            "version": "not-semver",
            "rules": ["../outside.mdc"],
            "mcpServers": {"broken": {}},
        }),
        encoding="utf-8",
    )

    rep = validate_plugin_directory(bad)
    assert rep.valid is False
    codes = {e["code"] for e in rep.errors}
    assert "plugin_invalid_name" in codes
    assert "plugin_invalid_version" in codes
    assert "plugin_path_escape" in codes
    assert "plugin_invalid_mcp_server" in codes

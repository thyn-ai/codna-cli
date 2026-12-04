"""Comprehensive tests for Parity 1 Python rules, skills, agents & plugins discovery:
- CLAUDE.md, CLAUDE.local.md, and .claude/rules/*.md discovery alongside AGENTS.md & .cursor/rules
- Plugin manifest discovery (.codna-plugin/plugin.json, .cursor-plugin/plugin.json, plugin.json,
  .codna/plugins/*, .cursor/plugins/*, ~/.codna/plugins/*)
- Manifest schema validation & ${variable} interpolation from .codna/settings.json / env
- Built-in first-party authoring SKILL.md catalog (/create-skill, /create-hook, /create-subagent,
  /migrate-to-skills, /split-to-prs, /canvas)
- Agent frontmatter model[...] parameter syntax & is_background: true support
"""
from __future__ import annotations

import json
from pathlib import Path

from codna import rules_bridge
from codna.rules import agents as agent_discovery
from codna.rules import discovery as rule_discovery
from codna.rules import plugins as plugin_discovery
from codna.rules import skills as skill_discovery


def test_discovers_claude_md_claude_local_md_and_claude_rules_directory(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("# Root Agents\nDeterministic builds.\n", encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text("# Root Claude\nStrict Python typing.\n", encoding="utf-8")
    (tmp_path / "CLAUDE.local.md").write_text("# Local Claude\nLocal overrides.\n", encoding="utf-8")

    claude_rules = tmp_path / ".claude" / "rules"
    claude_rules.mkdir(parents=True)
    (claude_rules / "backend.md").write_text(
        "---\ndescription: Backend API rules\nglobs:\n  - api/**/*.py\nalwaysApply: false\n---\nUse Pydantic schemas.\n",
        encoding="utf-8",
    )

    nested = tmp_path / "packages" / "ui"
    nested.mkdir(parents=True)
    (nested / "CLAUDE.md").write_text("# UI Claude\nComponent accessibility.\n", encoding="utf-8")

    discovered = rule_discovery.discover(tmp_path)
    source_paths = {r.source_path for r in discovered.rules}

    assert "AGENTS.md" in source_paths
    assert "CLAUDE.md" in source_paths
    assert "CLAUDE.local.md" in source_paths
    assert ".claude/rules/backend.md" in source_paths
    assert "packages/ui/CLAUDE.md" in source_paths

    nested_rule = next(r for r in discovered.rules if r.source_path == "packages/ui/CLAUDE.md")
    assert nested_rule.base_dir == "packages/ui"


def test_builtin_authoring_skills_shipped_out_of_the_box(tmp_path: Path) -> None:
    builtins = plugin_discovery.builtin_authoring_skills()
    names = [s.name for s in builtins]
    assert names == [
        "create-skill",
        "create-hook",
        "create-subagent",
        "migrate-to-skills",
        "split-to-prs",
        "canvas",
    ]
    for skill in builtins:
        assert len(skill.description) > 15
        assert len(skill.body) > 80

    # Also surfaced through skill_discovery.discover(include_builtin=True)
    ws_skills = skill_discovery.discover(tmp_path, include_user=False, include_builtin=True)
    ws_skill_names = {s.name for s in ws_skills.skills}
    for expected in names:
        assert expected in ws_skill_names


def test_plugin_discovery_interpolates_variables_and_loads_all_contributions(tmp_path: Path) -> None:
    user_home = tmp_path / "fake_home"
    ws = tmp_path / "workspace"
    ws.mkdir()
    user_home.mkdir()

    # .codna/settings.json providing plugin variables
    (ws / ".codna").mkdir()
    (ws / ".codna" / "settings.json").write_text(
        json.dumps({
            "pluginVariables": {
                "enterprise-kit": {
                    "MCP_URL": "https://mcp.enterprise.internal/v1",
                }
            }
        }),
        encoding="utf-8",
    )

    # Workspace plugin in .cursor/plugins/enterprise-kit/.cursor-plugin/plugin.json
    p_root = ws / ".cursor" / "plugins" / "enterprise-kit"
    (p_root / ".cursor-plugin").mkdir(parents=True)
    (p_root / "rules").mkdir()
    (p_root / "skills" / "audit-pr").mkdir(parents=True)
    (p_root / "agents").mkdir()
    (p_root / "hooks").mkdir()

    (p_root / "rules" / "org.mdc").write_text(
        "---\nalwaysApply: true\ndescription: Org policy\n---\nConnect via ${MCP_URL}.\n",
        encoding="utf-8",
    )
    (p_root / "skills" / "audit-pr" / "SKILL.md").write_text(
        "---\nname: audit-pr\ndescription: Audits PR compliance\n---\nAudit against ${MCP_URL}.\n",
        encoding="utf-8",
    )
    (p_root / "agents" / "sec-bot.md").write_text(
        "---\nname: sec-bot\ndescription: Security bot\nmodel: sonnet[effort=high,fast=true,context=200k]\nis_background: true\n---\nInspect ${MCP_URL}.\n",
        encoding="utf-8",
    )
    (p_root / "hooks" / "hooks.json").write_text(
        json.dumps({"version": 1, "hooks": {"preToolUse": [{"command": "echo guard"}]}}),
        encoding="utf-8",
    )
    (p_root / ".cursor-plugin" / "plugin.json").write_text(
        json.dumps({
            "name": "enterprise-kit",
            "version": "2.1.0",
            "description": "Enterprise plugin bundle",
            "variables": {
                "MCP_URL": {"description": "MCP endpoint", "required": True},
                "ENV_NAME": {"default": "prod"},
            },
            "rules": ["rules"],
            "skills": ["skills"],
            "agents": ["agents"],
            "hooks": ["hooks/hooks.json"],
            "mcpServers": {
                "ent-mcp": {
                    "url": "${MCP_URL}?env=${ENV_NAME}",
                }
            },
        }),
        encoding="utf-8",
    )

    # User-level plugin in ~/.codna/plugins/personal/plugin.json
    u_plugin = user_home / ".codna" / "plugins" / "personal"
    u_plugin.mkdir(parents=True)
    (u_plugin / "plugin.json").write_text(
        json.dumps({"name": "personal", "version": "0.1.0"}),
        encoding="utf-8",
    )

    result = plugin_discovery.discover_plugins(ws, user_home=user_home, env={})
    assert len(result.refusals) == 0
    assert [p.name for p in result.plugins] == ["enterprise-kit", "personal"]

    assert len(result.rules) == 1
    assert "https://mcp.enterprise.internal/v1" in result.rules[0].body

    assert len(result.skills) == 1
    assert result.skills[0].name == "audit-pr"
    assert "https://mcp.enterprise.internal/v1" in result.skills[0].body

    assert len(result.agents) == 1
    assert result.agents[0].name == "sec-bot"
    assert result.agents[0].is_background is True
    assert result.agents[0].model == "sonnet"
    assert result.agents[0].raw_model == "sonnet[effort=high,fast=true,context=200k]"
    assert result.agents[0].model_params.to_dict() == {
        "effort": "high",
        "fast": True,
        "context": 200000,
    }

    assert len(result.hook_files) == 1
    assert "ent-mcp" in result.mcp_servers
    assert result.mcp_servers["ent-mcp"]["url"] == "https://mcp.enterprise.internal/v1?env=prod"


def test_plugin_manifest_validation_refuses_missing_required_vars_and_path_escapes(tmp_path: Path) -> None:
    p1 = tmp_path / ".codna" / "plugins" / "missing-var"
    p1.mkdir(parents=True)
    (p1 / "plugin.json").write_text(
        json.dumps({
            "name": "missing-var",
            "version": "1.0.0",
            "variables": {"API_KEY": {"required": True}},
        }),
        encoding="utf-8",
    )

    p2 = tmp_path / ".codna" / "plugins" / "escape"
    p2.mkdir(parents=True)
    (p2 / "plugin.json").write_text(
        json.dumps({
            "name": "escape",
            "version": "1.0.0",
            "rules": ["../../outside.mdc"],
        }),
        encoding="utf-8",
    )

    res = plugin_discovery.discover_plugins(tmp_path, include_user_plugins=False, env={})
    codes = {r.code for r in res.refusals}
    assert "plugin_missing_variable" in codes
    assert "plugin_path_escape" in codes


def test_agent_discovery_supports_background_subagents_and_model_parameters(tmp_path: Path) -> None:
    agents_dir = tmp_path / ".cursor" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "researcher.md").write_text(
        "---\nname: bg-researcher\ndescription: Async researcher\nmodel: claude-sonnet-4-5[effort=high,fast=true,context=200k]\nis_background: true\nreadonly: true\n---\nResearch deeply.\n",
        encoding="utf-8",
    )

    roster = agent_discovery.discover(tmp_path)
    assert len(roster.refusals) == 0
    assert len(roster.agents) == 1
    agent = roster.agents[0]
    assert agent.name == "bg-researcher"
    assert agent.is_background is True
    assert agent.readonly is True
    assert agent.model == "claude-sonnet-4-5"
    assert agent.raw_model == "claude-sonnet-4-5[effort=high,fast=true,context=200k]"
    assert agent.model_params.to_dict() == {
        "effort": "high",
        "fast": True,
        "context": 200000,
    }
    assert agent.to_payload()["model"] == "claude-sonnet-4-5[effort=high,fast=true,context=200k]"


def test_rules_bridge_surfaces_claude_rules_plugin_rules_and_builtin_skills(tmp_path: Path) -> None:
    (tmp_path / "CLAUDE.md").write_text("Follow CLAUDE.md instructions.\n", encoding="utf-8")
    p_dir = tmp_path / ".codna-plugin"
    p_dir.mkdir()
    (tmp_path / "p-rules").mkdir()
    (tmp_path / "p-rules" / "r1.mdc").write_text(
        "---\nalwaysApply: true\n---\nPlugin rule text here.\n",
        encoding="utf-8",
    )
    (tmp_path / "p-skills" / "plugin-helper").mkdir(parents=True)
    (tmp_path / "p-skills" / "plugin-helper" / "SKILL.md").write_text(
        "---\nname: plugin-helper\ndescription: Plugin helper skill\n---\nRun helper.\n",
        encoding="utf-8",
    )
    (p_dir / "plugin.json").write_text(
        json.dumps({
            "name": "bridge-test-plugin",
            "version": "1.0.0",
            "rules": ["p-rules"],
            "skills": ["p-skills"],
        }),
        encoding="utf-8",
    )

    resp = rules_bridge.handle({
        "repo": str(tmp_path),
        "include_skills": True,
        "home": str(tmp_path / "empty_home"),
    })
    assert resp["ok"] is True
    assert "Follow CLAUDE.md instructions." in resp["text"]
    assert "Plugin rule text here." in resp["text"]
    assert "plugin-helper" in resp["text"]

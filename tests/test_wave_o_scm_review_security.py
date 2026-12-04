"""Comprehensive tests for Wave O Deliverables 3 & 4:
- `codna.scm_adapters`: GitLab MR discussions & pipeline statuses, Bitbucket PR comments & build statuses,
  Azure DevOps PR threads & statuses, GitHub PR reviews, and duplicate comment fingerprint skipping.
- `codna.review_config`: `.codna/bugbot.yaml` & `.cursor/config/bugbot.yaml` parsing, relative Markdown
  rule link resolution (with traversal protection), `git patch-id` review skip hashing, `@codna remember`
  learned review rule persistence (`.codna/rules/learned-review-rules.mdc`), and PR summary generation.
- `codna.approval_routing`: `CODEOWNERS` parsing, `git log` history reviewer mining, `APPROVAL_POLICY.md`
  parsing, and deterministic risk-tier scoring (`low` / `medium` / `high` / `critical`).
- `codna.security_scanner`: Threat model loading/Tree-sitter synthesis, OWASP Top 10 (2021/2025) & CWE
  mapping, multi-ecosystem lockfile parsing (`package-lock.json`, `pnpm-lock.yaml`, `pyproject.toml`,
  `uv.lock`, `requirements.txt`, `Cargo.lock`, `go.sum`), OSV batch scanning + symbol reachability,
  JSON/Markdown/CSV SLA reports, and 2-stage exploit-regression test plans.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from codna.approval_routing import (
    compute_approval_routing,
    owners_for_path,
    parse_codeowners,
)
from codna.findings import Classification
from codna.review_config import (
    BugbotConfigError,
    PrFileDelta,
    compute_git_patch_id,
    extract_remember_directives,
    generate_pr_summary_markdown,
    load_bugbot_config,
    load_bugbot_markdown_rules,
    persist_learned_review_rule,
    read_learned_review_rules,
    should_skip_unchanged_patch,
)
from codna.scm_adapters import (
    AzureDevOpsPullRequestClient,
    BitbucketPullRequestClient,
    GitHubPullRequestClient,
    GitLabMergeRequestClient,
    InlineReviewComment,
    embed_fingerprint_marker,
)
from codna.security_scanner import (
    export_security_csv,
    export_security_json,
    export_security_markdown,
    parse_dependency_lockfiles,
    run_full_security_scan,
)


# ── 1. Multi-SCM Review Adapters (GitLab, Bitbucket, Azure DevOps, GitHub) ───


def test_gitlab_bitbucket_ado_and_github_review_adapters() -> None:
    comment = InlineReviewComment(
        path="src/auth/login.py",
        line=42,
        body="SQL query concatenates untrusted user input.",
        severity="high",
    )
    existing_fp = comment.effective_fingerprint()

    # --- GitLab ---
    gl_calls: list[tuple[str, str, Any]] = []

    def gl_transport(req: Any, _timeout: float) -> tuple[int, bytes]:
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        gl_calls.append((req.get_method(), req.full_url, body))
        if req.get_method() == "GET":
            return 200, json.dumps([{"notes": [{"body": "unrelated note"}]}]).encode("utf-8")
        return 201, json.dumps({"id": "disc-101"}).encode("utf-8")

    gl = GitLabMergeRequestClient(
        project_id="org/backend",
        mr_iid=17,
        token="glpat-test",
        transport=gl_transport,
    )
    gl_res = gl.post_review(
        summary_markdown="### Summary\nFound 1 issue.",
        comments=[comment],
        base_sha="aaaa1111",
        head_sha="bbbb2222",
    )
    assert gl_res.posted_inline == 1
    assert "/api/v4/projects/org%2Fbackend/merge_requests/17/discussions" in gl_calls[1][1]
    assert gl_calls[1][2]["position"]["new_path"] == "src/auth/login.py"
    assert gl_calls[1][2]["position"]["new_line"] == 42
    gl_status = gl.post_commit_status(sha="bbbb2222", state="success")
    assert gl_status.provider == "gitlab"

    # --- Bitbucket Cloud (including duplicate fingerprint skip) ---
    bb_calls: list[tuple[str, str, Any]] = []

    def bb_transport(req: Any, _timeout: float) -> tuple[int, bytes]:
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        bb_calls.append((req.get_method(), req.full_url, body))
        if req.get_method() == "GET":
            return 200, json.dumps(
                {"values": [{"content": {"raw": embed_fingerprint_marker("prev", existing_fp)}}]}
            ).encode("utf-8")
        return 201, json.dumps({"id": 555}).encode("utf-8")

    bb = BitbucketPullRequestClient(
        workspace="acme",
        repo_slug="payments",
        pr_id=9,
        token="bb-tok",
        transport=bb_transport,
    )
    bb_res = bb.post_review(
        summary_markdown="Summary",
        comments=[comment, InlineReviewComment(path="src/new.py", line=10, body="New issue")],
        base_sha="a1",
        head_sha="b2",
    )
    assert bb_res.skipped_duplicates == 1
    assert bb_res.posted_inline == 1
    assert bb_calls[1][2]["inline"] == {"path": "src/new.py", "to": 10}
    bb_status = bb.post_commit_status(sha="b2", state="failed")
    assert bb_status.state == "failed"

    # --- Azure DevOps ---
    ado_calls: list[tuple[str, str, Any]] = []

    def ado_transport(req: Any, _timeout: float) -> tuple[int, bytes]:
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        ado_calls.append((req.get_method(), req.full_url, body))
        if req.get_method() == "GET":
            return 200, json.dumps({"value": []}).encode("utf-8")
        return 200, json.dumps({"id": 777}).encode("utf-8")

    ado = AzureDevOpsPullRequestClient(
        organization="contoso",
        project="platform",
        repository="api",
        pr_id=44,
        pat_or_bearer="ado-pat",
        transport=ado_transport,
    )
    ado_res = ado.post_review(
        summary_markdown="ADO Summary",
        comments=[comment],
        base_sha="a1",
        head_sha="b2",
    )
    assert ado_res.posted_inline == 1
    assert ado_calls[1][2]["threadContext"]["filePath"] == "/src/auth/login.py"
    assert ado_calls[1][2]["threadContext"]["rightFileStart"]["line"] == 42
    ado_status = ado.post_commit_status(sha="b2", state="success")
    assert ado_status.provider == "azure_devops"

    # --- GitHub ---
    gh = GitHubPullRequestClient(
        owner="thyn-ai",
        repo="codna",
        pr_number=12,
        token="ghp_test",
        transport=lambda req, _t: (
            (200, b"[]") if req.get_method() == "GET" else (200, b'{"id": 901}')
        ),
    )
    gh_res = gh.post_review(summary_markdown="GH Summary", comments=[comment], base_sha="a1", head_sha="b2")
    assert gh_res.posted_inline == 1


# ── 2. Bugbot Config, Linked Rules, Patch-ID Skip, & Learned Rules ───────────


def test_bugbot_config_linked_rules_patch_id_and_remember(tmp_path: Path) -> None:
    cfg_dir = tmp_path / ".cursor" / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "bugbot.yaml").write_text(
        "enabled: true\neffort: high\nmin_confidence: 0.85\nmax_comments: 8\nignore_globs:\n  - 'dist/**'\n",
        encoding="utf-8",
    )
    cfg = load_bugbot_config(tmp_path)
    assert cfg.effort == "high"
    assert cfg.min_confidence == 0.85
    assert cfg.max_comments == 8
    assert cfg.ignore_globs == ("dist/**",)

    # Reject unknown fields strictly
    (tmp_path / ".codna").mkdir()
    (tmp_path / ".codna" / "bugbot.yaml").write_text("bogus_key: 123\n", encoding="utf-8")
    with pytest.raises(BugbotConfigError):
        load_bugbot_config(tmp_path)
    (tmp_path / ".codna" / "bugbot.yaml").unlink()

    # Linked BUGBOT.md rules + path escape protection
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "sql-rules.md").write_text("Always use parameterized SQL queries.\n", encoding="utf-8")
    (tmp_path / "BUGBOT.md").write_text(
        "# Review Rules\nSee [SQL Security](./docs/sql-rules.md) and [Escape](../../etc/passwd).\n",
        encoding="utf-8",
    )
    docs = load_bugbot_markdown_rules(tmp_path)
    rel_paths = [d.rel_path for d in docs]
    assert rel_paths == ["BUGBOT.md", "docs/sql-rules.md"]

    # git patch-id skip detection
    sample_diff = (
        "diff --git a/foo.py b/foo.py\n"
        "index 1111111..2222222 100644\n"
        "--- a/foo.py\n"
        "+++ b/foo.py\n"
        "@@ -1,1 +1,2 @@\n"
        " x = 1\n"
        "+y = 2\n"
    )
    pid = compute_git_patch_id(sample_diff)
    assert len(pid) == 40
    summary_md = generate_pr_summary_markdown(
        title="Add y",
        files=[PrFileDelta(path="foo.py", additions=1, deletions=0)],
        findings_count_by_severity={},
        patch_id=pid,
    )
    skip, matched_pid = should_skip_unchanged_patch(current_diff=sample_diff, previous_review_bodies=[summary_md])
    assert skip is True
    assert matched_pid == pid

    # @codna remember learned rules persistence
    directives = extract_remember_directives(
        "Nice catch! @codna remember: Never call time.sleep() inside async FastAPI handlers\n"
        "Also @cursor remember Always set timeout on httpx.Client"
    )
    assert len(directives) == 2
    for d in directives:
        persist_learned_review_rule(tmp_path, d, author="alice", source_pr="#42")
    # Deduplicate repeat
    _, created_again = persist_learned_review_rule(tmp_path, directives[0], author="alice", source_pr="#42")
    assert created_again is False
    learned = read_learned_review_rules(tmp_path)
    assert len(learned) == 2


# ── 3. CODEOWNERS + git log History + Risk-Tier Approval Routing ─────────────


def test_codeowners_git_history_and_risk_tier_routing(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Bob Expert"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "bob@example.com"], cwd=tmp_path, check=True)

    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "CODEOWNERS").write_text(
        "*\t@core-maintainers\n/src/auth/\t@sec-team @carol\n",
        encoding="utf-8",
    )
    (tmp_path / "APPROVAL_POLICY.md").write_text(
        "---\n"
        "tiers:\n"
        "  low:\n"
        "    min_approvals: 1\n"
        "  medium:\n"
        "    min_approvals: 1\n"
        "  high:\n"
        "    min_approvals: 2\n"
        "  critical:\n"
        "    min_approvals: 2\n"
        "rules:\n"
        "  - pattern: 'src/auth/**'\n"
        "    risk_tier: critical\n"
        "    required_approvers: ['@sec-lead']\n"
        "    min_approvals: 2\n"
        "---\n"
        "# Enterprise Approval Policy\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "auth").mkdir(parents=True)
    (tmp_path / "src" / "auth" / "jwt.py").write_text("def verify(): return True\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "Initial auth"], cwd=tmp_path, check=True, capture_output=True)

    rules = parse_codeowners((tmp_path / ".github" / "CODEOWNERS").read_text(encoding="utf-8"))
    assert owners_for_path(rules, "src/auth/jwt.py") == ("@sec-team", "@carol")

    plan = compute_approval_routing(
        tmp_path,
        changed_paths=["src/auth/jwt.py"],
        diff_lines=120,
        pr_author="alice@example.com",
    )
    assert plan.risk_tier == "critical"
    assert plan.min_approvals >= 2
    assert "@sec-team" in plan.codeowners_reviewers
    assert "@sec-lead" in plan.policy_approvers
    assert "bob" in plan.history_reviewers


# ── 4. Security Scanner: Threat Model, OWASP Top 10, Lockfiles & OSV ─────────


def test_security_scanner_owasp_lockfiles_osv_and_exports(tmp_path: Path) -> None:
    src_dir = tmp_path / "app"
    src_dir.mkdir()
    (src_dir / "api.py").write_text(
        "import subprocess\n"
        "import requests\n\n"
        "def run_diag(host_arg: str) -> str:\n"
        "    return subprocess.check_output(f'ping -c 1 {host_arg}', shell=True, text=True)\n",
        encoding="utf-8",
    )

    # Create multi-ecosystem manifests: requirements.txt, package-lock.json, Cargo.lock, go.sum
    (tmp_path / "requirements.txt").write_text("requests==2.25.0\nurllib3==1.26.4\n", encoding="utf-8")
    (tmp_path / "package-lock.json").write_text(
        json.dumps(
            {
                "name": "web",
                "lockfileVersion": 3,
                "packages": {
                    "": {"name": "web", "version": "1.0.0"},
                    "node_modules/lodash": {"version": "4.17.20"},
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "Cargo.lock").write_text(
        '[[package]]\nname = "hyper"\nversion = "0.14.10"\n',
        encoding="utf-8",
    )
    (tmp_path / "go.sum").write_text(
        "golang.org/x/net v0.7.0 h1:abc=\ngolang.org/x/net v0.7.0/go.mod h1:def=\n",
        encoding="utf-8",
    )

    pkgs = parse_dependency_lockfiles(tmp_path)
    ecosystems = {(p.ecosystem, p.name, p.version) for p in pkgs}
    assert ("PyPI", "requests", "2.25.0") in ecosystems
    assert ("npm", "lodash", "4.17.20") in ecosystems
    assert ("crates.io", "hyper", "0.14.10") in ecosystems
    assert ("Go", "golang.org/x/net", "0.7.0") in ecosystems

    osv_fixture = tmp_path / "osv_fixture.json"
    osv_fixture.write_text(
        json.dumps(
            {
                "PyPI:requests@2.25.0": [
                    {
                        "id": "GHSA-j8r2-6x86-q33q",
                        "aliases": ["CVE-2023-32681"],
                        "summary": "Unintended leak of Proxy-Authorization header in requests",
                        "database_specific": {"severity": "HIGH"},
                        "affected": [
                            {
                                "package": {"name": "requests", "ecosystem": "PyPI"},
                                "ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "2.31.0"}]}],
                            }
                        ],
                    }
                ],
                "npm:lodash@4.17.20": [
                    {
                        "id": "GHSA-35jh-r3h4-6jhm",
                        "aliases": ["CVE-2021-23337"],
                        "summary": "Command injection in lodash template",
                        "database_specific": {"severity": "HIGH"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    report = run_full_security_scan(tmp_path, offline_osv_fixture=osv_fixture)
    assert len(report.code_findings) >= 1
    cwe_ids = {f.cwe_id for f in report.code_findings}
    assert "CWE-78" in cwe_ids
    assert any("Injection" in f.owasp_2021 for f in report.code_findings)
    assert len(report.exploit_plans) >= 1

    # `requests` is imported in app/api.py -> PRODUCTION_REACHABLE; `lodash` is never imported -> UNREACHABLE
    hits_by_pkg = {h.package.name: h for h in report.osv_hits}
    assert hits_by_pkg["requests"].reachability == Classification.PRODUCTION_REACHABLE
    assert hits_by_pkg["lodash"].reachability == Classification.UNREACHABLE

    json_str = export_security_json(report)
    csv_str = export_security_csv(report)
    md_str = export_security_markdown(report)
    assert "CVE-2023-32681" in json_str
    assert "CVE-2023-32681" in csv_str
    assert "OWASP Top 10" in md_str

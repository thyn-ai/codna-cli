"""Standalone Security Threat-Model Scanner, Live OSV CVE Scanner, Symbol Reachability, & OWASP Reports.

Capabilities:
1. **Threat Model Synthesis & Loading** (`load_or_synthesize_threat_model`):
   - Reads base-branch `.codna/SECURITY_REVIEW.md` or `.grok_build/SECURITY_REVIEW.md`.
   - When absent, auto-synthesizes repository entrypoints, trust boundaries, and sensitive sinks
     using Codna's structural `codeunits` / Tree-sitter symbol extraction (`extract_repo`).
2. **Deterministic + LLM-Assisted Diff & Repo Security Review** (`scan_code_security`):
   - Maps every finding to **OWASP Top 10 (2021 & 2025)** categories and **CWE IDs**, plus canonical
     `NormalizedFinding` IDs (`codna.findings`).
   - Supports optional injected `LlmSecurityReviewer` callback for deep semantic verification on top
     of deterministic AST/pattern taint & sink detectors.
3. **Multi-Ecosystem Lockfile Parser & Live OSV.dev Batch Vulnerability Scanner** (`parse_dependency_lockfiles`, `query_osv_vulnerabilities`):
   - Parses `package-lock.json`, `pnpm-lock.yaml`, `pyproject.toml`, `uv.lock`, `requirements.txt`,
     `Cargo.lock`, and `go.sum` into typed `DependencyPackage` records.
   - Queries `https://api.osv.dev/v1/querybatch` (with offline fixture/airgap JSON support) and
     intersects vulnerable packages against repository import/symbol reachability (`Classification.PRODUCTION_REACHABLE` vs `Classification.UNREACHABLE` compatible with `cli/codna/secure.py`).
4. **Structured JSON, Markdown, CSV SLA Reports & 2-Stage Exploit-Regression Test Plans**
   (`export_security_json`, `export_security_markdown`, `export_security_csv`, `build_two_stage_exploit_plan`).
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Final, Mapping, Protocol, Sequence

from .findings import (
    Classification,
    FindingKind,
    Location,
    NormalizedFinding,
    Severity,
    compute_canonical_id,
)

__all__ = [
    "OSV_BATCH_URL",
    "OWASP_MAPPING",
    "SLA_DAYS_BY_SEVERITY",
    "THREAT_MODEL_PATHS",
    "DependencyPackage",
    "ExploitRegressionPlan",
    "LlmSecurityReviewer",
    "OsvVulnerabilityHit",
    "SecurityFindingRecord",
    "SecurityScanReport",
    "SecurityScannerError",
    "ThreatModelSummary",
    "analyze_package_reachability",
    "build_two_stage_exploit_plan",
    "export_security_csv",
    "export_security_json",
    "export_security_markdown",
    "load_or_synthesize_threat_model",
    "parse_dependency_lockfiles",
    "query_osv_vulnerabilities",
    "run_full_security_scan",
    "scan_code_security",
]

OSV_BATCH_URL: Final = "https://api.osv.dev/v1/querybatch"

THREAT_MODEL_PATHS: Final[tuple[str, ...]] = (
    ".codna/SECURITY_REVIEW.md",
    ".grok_build/SECURITY_REVIEW.md",
)

SLA_DAYS_BY_SEVERITY: Final[Mapping[str, int]] = {
    "critical": 7,
    "high": 14,
    "medium": 30,
    "low": 90,
    "info": 180,
}

# Maps CWE IDs -> (OWASP 2021, OWASP 2025)
OWASP_MAPPING: Final[Mapping[str, tuple[str, str]]] = {
    "CWE-89": ("A03:2021-Injection", "A05:2025-Injection"),
    "CWE-78": ("A03:2021-Injection", "A05:2025-Injection"),
    "CWE-79": ("A03:2021-Injection", "A05:2025-Injection"),
    "CWE-94": ("A03:2021-Injection", "A05:2025-Injection"),
    "CWE-502": ("A08:2021-Software and Data Integrity Failures", "A08:2025-Software or Data Integrity Failures"),
    "CWE-918": ("A10:2021-Server-Side Request Forgery (SSRF)", "A01:2025-Broken Access Control"),
    "CWE-22": ("A01:2021-Broken Access Control", "A01:2025-Broken Access Control"),
    "CWE-798": ("A07:2021-Identification and Authentication Failures", "A07:2025-Authentication Failures"),
    "CWE-327": ("A02:2021-Cryptographic Failures", "A04:2025-Cryptographic Failures"),
    "CWE-611": ("A05:2021-Security Misconfiguration", "A02:2025-Security Misconfiguration"),
    "CWE-1395": ("A06:2021-Vulnerable and Outdated Components", "A03:2025-Software Supply Chain Failures"),
}


class SecurityScannerError(RuntimeError):
    """Structured error raised on invalid inputs, lockfile errors, or OSV transport failures."""

    def __init__(self, message: str, *, code: str, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details: dict[str, Any] = dict(details or {})


@dataclass(frozen=True)
class ThreatModelSummary:
    source: str  # file path or "synthesized:tree-sitter"
    entrypoints: tuple[str, ...]
    trust_boundaries: tuple[str, ...]
    sensitive_sinks: tuple[str, ...]
    markdown: str


@dataclass(frozen=True)
class DependencyPackage:
    name: str
    version: str
    ecosystem: str  # OSV ecosystem: "npm" | "PyPI" | "crates.io" | "Go"
    manifest_path: str


@dataclass(frozen=True)
class SecurityFindingRecord:
    canonical_id: str
    rule_id: str
    title: str
    description: str
    severity: str  # "critical" | "high" | "medium" | "low"
    cwe_id: str
    owasp_2021: str
    owasp_2025: str
    path: str
    line: int
    reachability: Classification
    sla_days: int
    sla_due_iso: str
    remediation: str
    snippet: str = ""

    def to_normalized_finding(self) -> NormalizedFinding:
        loc = Location(uri=self.path, start_line=self.line)
        sev = Severity(self.severity) if self.severity in Severity._value2member_map_ else Severity.MEDIUM
        kind = FindingKind.SCA if self.cwe_id == "CWE-1395" else FindingKind.TAINT
        return NormalizedFinding(
            canonical_id=self.canonical_id,
            rule_id=self.rule_id,
            kind=kind,
            severity=sev,
            message=self.description,
            primary_location=loc,
            cwe_ids=[self.cwe_id],
        )


@dataclass(frozen=True)
class OsvVulnerabilityHit:
    vuln_id: str
    aliases: tuple[str, ...]
    package: DependencyPackage
    severity: str
    summary: str
    fixed_version: str
    reachability: Classification
    imported_in_files: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExploitRegressionPlan:
    finding_canonical_id: str
    rule_id: str
    target_path: str
    stage1_exploit_poc: str
    stage2_regression_assertion: str
    verification_command: str


@dataclass(frozen=True)
class SecurityScanReport:
    threat_model: ThreatModelSummary
    code_findings: tuple[SecurityFindingRecord, ...]
    osv_hits: tuple[OsvVulnerabilityHit, ...]
    exploit_plans: tuple[ExploitRegressionPlan, ...]
    scanned_packages_count: int
    generated_at_iso: str


class LlmSecurityReviewer(Protocol):
    def review(
        self,
        *,
        threat_model: ThreatModelSummary,
        candidate_files: Mapping[str, str],
    ) -> Sequence[Mapping[str, Any]]: ...


# -- 1. Threat Model Loader & Tree-sitter Synthesizer --------------------------------------------

_ENTRYPOINT_HINT_RE = re.compile(
    r"(?:route|router|handler|endpoint|controller|webhook|cli|main|serve|app\.get|app\.post|@app\.|FastAPI|APIRouter)",
    re.IGNORECASE,
)
_SINK_HINT_RE = re.compile(
    r"(?:subprocess|exec|eval|pickle|yaml\.load|cursor\.execute|raw_sql|urlopen|httpx\.|fetch\(|os\.system|child_process)",
    re.IGNORECASE,
)


def load_or_synthesize_threat_model(repo_root: str | Path) -> ThreatModelSummary:
    """Read `.codna/SECURITY_REVIEW.md` / `.grok_build/SECURITY_REVIEW.md`, or synthesize via Tree-sitter."""
    root = Path(repo_root).resolve()
    for rel in THREAT_MODEL_PATHS:
        cand = root / rel
        if cand.is_file():
            text = cand.read_text(encoding="utf-8")
            entrypoints = tuple(
                m.group(1).strip()
                for m in re.finditer(r"-\s*`?([^`\n]+)`?\s*(?:\(entrypoint\))?", text)
                if "/" in m.group(1) or "." in m.group(1)
            )[:25]
            return ThreatModelSummary(
                source=rel,
                entrypoints=entrypoints,
                trust_boundaries=("external_http_input", "scm_webhook_payloads", "cli_arguments"),
                sensitive_sinks=("shell_execution", "sql_queries", "outbound_http", "deserialization"),
                markdown=text,
            )

    entrypoints_found: list[str] = []
    sinks_found: list[str] = []
    from .codeunits import extract_repo

    units, _stats = extract_repo(str(root), repo_id=root.name)
    for unit in units:
        label = f"{unit.path}:{unit.qualname}"
        if _ENTRYPOINT_HINT_RE.search(unit.text) and label not in entrypoints_found:
            entrypoints_found.append(label)
        if _SINK_HINT_RE.search(unit.text) and label not in sinks_found:
            sinks_found.append(label)

    ep_tuple = tuple(sorted(entrypoints_found)[:20])
    sink_tuple = tuple(sorted(sinks_found)[:20])
    boundaries = (
        "untrusted_network_requests -> request_handlers",
        "workspace_files_and_lockfiles -> parsers",
        "agent_tool_arguments -> subprocess_and_fs_sinks",
    )

    md_lines = [
        "# Auto-Synthesized Repository Threat Model",
        "",
        "## Trust Boundaries",
        *[f"- {b}" for b in boundaries],
        "",
        "## Discovered Entrypoints",
        *([f"- `{ep}`" for ep in ep_tuple] or ["- None detected"]),
        "",
        "## Sensitive Sinks",
        *([f"- `{sk}`" for sk in sink_tuple] or ["- None detected"]),
        "",
    ]
    return ThreatModelSummary(
        source="synthesized:tree-sitter",
        entrypoints=ep_tuple,
        trust_boundaries=boundaries,
        sensitive_sinks=sink_tuple,
        markdown="\n".join(md_lines),
    )


# -- 2. Deterministic + LLM-Assisted Code Security Review (OWASP 2021/2025 + CWE) ---------------


@dataclass(frozen=True)
class _DetectorRule:
    rule_id: str
    title: str
    severity: str
    cwe_id: str
    pattern: re.Pattern[str]
    description: str
    remediation: str
    file_exts: tuple[str, ...] = ()


_DETERMINISTIC_RULES: Final[tuple[_DetectorRule, ...]] = (
    _DetectorRule(
        rule_id="codna.sec.command-injection",
        title="Shell Command Execution Enabled (`shell=True` / `os.system` / `child_process.exec`)",
        severity="high",
        cwe_id="CWE-78",
        pattern=re.compile(r"(?:subprocess\.(?:run|Popen|call|check_output)\([^#\n]*shell\s*=\s*True|\bos\.system\s*\(|\bchild_process\.exec\s*\()"),
        description="Executing commands through a system shell allows shell metacharacter injection if untrusted input reaches the command string.",
        remediation="Pass argument lists (`[cmd, arg1, ...]`) with `shell=False` or `execFile` instead of invoking a shell.",
    ),
    _DetectorRule(
        rule_id="codna.sec.unsafe-deserialization",
        title="Unsafe Deserialization (`pickle.loads` / `yaml.load` without SafeLoader)",
        severity="critical",
        cwe_id="CWE-502",
        pattern=re.compile(r"(?:\bpickle\.loads?\s*\(|\bmarshal\.loads?\s*\(|\byaml\.unsafe_load\s*\(|\byaml\.load\s*\([^)\n]*(?!SafeLoader)[^)\n]*\))"),
        description="Deserializing untrusted payloads via `pickle` or unsafe `yaml.load` allows arbitrary code execution.",
        remediation="Use `json.loads`, `yaml.safe_load`, or schema-validated Pydantic models.",
        file_exts=(".py",),
    ),
    _DetectorRule(
        rule_id="codna.sec.code-eval",
        title="Dynamic Code Evaluation (`eval` / `new Function`)",
        severity="high",
        cwe_id="CWE-94",
        pattern=re.compile(r"(?:(?<![.\w])eval\s*\(|new\s+Function\s*\()"),
        description="Dynamic evaluation of strings as executable code enables arbitrary code execution when tainted strings reach the sink.",
        remediation="Replace dynamic evaluation with explicit lookup tables or AST-safe expression parsers.",
    ),
    _DetectorRule(
        rule_id="codna.sec.sql-string-interpolation",
        title="Formatted SQL Query String Interpolation",
        severity="high",
        cwe_id="CWE-89",
        pattern=re.compile(r"(?:\.execute\s*\(\s*f[\"']SELECT|\.execute\s*\(\s*f[\"']INSERT|\.execute\s*\(\s*f[\"']UPDATE|\.execute\s*\(\s*f[\"']DELETE|\bSELECT\s+.+\s+FROM\s+.+%s.*%\s*\()", re.IGNORECASE),
        description="Constructing SQL statements with f-strings or string formatting enables SQL injection.",
        remediation="Use parameterized queries (`cursor.execute('SELECT ... WHERE id = ?', (val,))`).",
    ),
    _DetectorRule(
        rule_id="codna.sec.dom-xss",
        title="Unescaped HTML Sink (`dangerouslySetInnerHTML` / `innerHTML =`)",
        severity="medium",
        cwe_id="CWE-79",
        pattern=re.compile(r"(?:dangerouslySetInnerHTML|\.innerHTML\s*=)"),
        description="Assigning raw strings to DOM HTML sinks introduces Cross-Site Scripting (XSS) if user-controlled text is unescaped.",
        remediation="Render text nodes safely or sanitize HTML with a strict allowlist sanitizer (e.g., DOMPurify).",
        file_exts=(".js", ".jsx", ".ts", ".tsx"),
    ),
    _DetectorRule(
        rule_id="codna.sec.weak-hash",
        title="Weak Cryptographic Digest (`md5` / `sha1`) Used in Security Context",
        severity="low",
        cwe_id="CWE-327",
        pattern=re.compile(r"(?:\bhashlib\.md5\s*\(|\bcrypto\.createHash\s*\(\s*['\"]md5['\"]\s*\))"),
        description="MD5 is collision-broken and unsuitable for cryptographic integrity or token hashing.",
        remediation="Use `SHA-256` (`hashlib.sha256` / `crypto.createHash('sha256')`) or HMAC-SHA256.",
    ),
    _DetectorRule(
        rule_id="codna.sec.hardcoded-secret",
        title="Hardcoded API Key or Private Credential Literal",
        severity="critical",
        cwe_id="CWE-798",
        pattern=re.compile(r"(?:AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|sk-live-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{36})"),
        description="Hardcoded cloud credentials or private keys in source code risk immediate credential compromise.",
        remediation="Load secrets at runtime from environment variables or isolated secret managers and rotate the exposed key.",
    ),
    _DetectorRule(
        rule_id="codna.sec.xxe-xml",
        title="Stdlib XML Parser Vulnerable to XXE (`xml.etree.ElementTree.fromstring`)",
        severity="medium",
        cwe_id="CWE-611",
        pattern=re.compile(r"\bxml\.etree\.ElementTree\.(?:parse|fromstring)\s*\("),
        description="Python's stdlib ElementTree does not block billion-laughs / entity expansion attacks out of the box.",
        remediation="Use `defusedxml.ElementTree` when parsing untrusted XML inputs.",
        file_exts=(".py",),
    ),
)

_SKIP_SCAN_DIRS: Final[frozenset[str]] = frozenset(
    {".git", "node_modules", ".venv", "venv", "dist", "build", "__pycache__", ".pytest_cache"}
)


def _owasp_for_cwe(cwe_id: str) -> tuple[str, str]:
    return OWASP_MAPPING.get(cwe_id, ("A04:2021-Insecure Design", "A06:2025-Insecure Design"))


def _compute_sla(severity: str, now: datetime) -> tuple[int, str]:
    days = SLA_DAYS_BY_SEVERITY.get(severity.lower(), 30)
    due = (now + timedelta(days=days)).date().isoformat()
    return days, due


def _is_test_path(rel_path: str) -> bool:
    low = rel_path.lower()
    return (
        "/tests/" in f"/{low}"
        or "/test/" in f"/{low}"
        or low.endswith((".test.ts", ".spec.ts", "_test.py"))
        or os.path.basename(low).startswith("test_")
    )


def scan_code_security(
    repo_root: str | Path,
    *,
    only_paths: Sequence[str] | None = None,
    threat_model: ThreatModelSummary | None = None,
    llm_reviewer: LlmSecurityReviewer | None = None,
    now: datetime | None = None,
) -> list[SecurityFindingRecord]:
    """Scan repository or diff-scoped files for OWASP Top 10 (2021/2025) & CWE security defects."""
    root = Path(repo_root).resolve()
    ref_now = now or datetime.now(timezone.utc)
    tm = threat_model or load_or_synthesize_threat_model(root)

    target_files: list[Path] = []
    if only_paths is not None:
        for rel in only_paths:
            cand = (root / rel.lstrip("/")).resolve()
            if cand.is_file() and cand.is_relative_to(root):
                target_files.append(cand)
    else:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in sorted(dirnames) if d not in _SKIP_SCAN_DIRS]
            for fn in sorted(filenames):
                if fn.endswith((".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".rb", ".php")):
                    target_files.append(Path(dirpath) / fn)

    findings: list[SecurityFindingRecord] = []
    seen_ids: set[str] = set()
    candidate_sources: dict[str, str] = {}

    for fpath in target_files:
        rel_path = fpath.relative_to(root).as_posix()
        if _is_test_path(rel_path):
            continue
        try:
            source = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        candidate_sources[rel_path] = source
        ext = fpath.suffix.lower()

        for line_no, raw_line in enumerate(source.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith(("#", "//", "*")):
                continue
            if "noqa" in stripped.lower() and "sec" in stripped.lower():
                continue

            for rule in _DETERMINISTIC_RULES:
                if rule.file_exts and ext not in rule.file_exts:
                    continue
                if rule.rule_id == "codna.sec.unsafe-deserialization" and "SafeLoader" in raw_line:
                    continue
                if rule.pattern.search(raw_line):
                    loc = Location(uri=rel_path, start_line=line_no)
                    canon_id = compute_canonical_id(rule.rule_id, FindingKind.TAINT, loc, [])
                    if canon_id in seen_ids:
                        continue
                    seen_ids.add(canon_id)
                    owasp21, owasp25 = _owasp_for_cwe(rule.cwe_id)
                    sla_days, sla_due = _compute_sla(rule.severity, ref_now)
                    reach = (
                        Classification.EXPLOITABLE
                        if any(ep.startswith(f"{rel_path}:") for ep in tm.entrypoints)
                        else Classification.PRODUCTION_REACHABLE
                    )
                    findings.append(
                        SecurityFindingRecord(
                            canonical_id=canon_id,
                            rule_id=rule.rule_id,
                            title=rule.title,
                            description=rule.description,
                            severity=rule.severity,
                            cwe_id=rule.cwe_id,
                            owasp_2021=owasp21,
                            owasp_2025=owasp25,
                            path=rel_path,
                            line=line_no,
                            reachability=reach,
                            sla_days=sla_days,
                            sla_due_iso=sla_due,
                            remediation=rule.remediation,
                            snippet=stripped[:240],
                        )
                    )

    if llm_reviewer is not None and candidate_sources:
        extra = llm_reviewer.review(threat_model=tm, candidate_files=candidate_sources)
        for item in extra:
            rel_path = str(item.get("path") or "").strip().lstrip("/")
            line_no = max(1, int(item.get("line") or 1))
            rule_id = str(item.get("rule_id") or "codna.sec.llm-finding")
            cwe_id = str(item.get("cwe_id") or "CWE-20")
            sev = str(item.get("severity") or "medium").lower()
            loc = Location(uri=rel_path, start_line=line_no)
            canon_id = compute_canonical_id(rule_id, FindingKind.TAINT, loc, [])
            if not rel_path or canon_id in seen_ids:
                continue
            seen_ids.add(canon_id)
            owasp21, owasp25 = _owasp_for_cwe(cwe_id)
            sla_days, sla_due = _compute_sla(sev, ref_now)
            findings.append(
                SecurityFindingRecord(
                    canonical_id=canon_id,
                    rule_id=rule_id,
                    title=str(item.get("title") or "LLM-Verified Security Finding"),
                    description=str(item.get("description") or ""),
                    severity=sev,
                    cwe_id=cwe_id,
                    owasp_2021=owasp21,
                    owasp_2025=owasp25,
                    path=rel_path,
                    line=line_no,
                    reachability=Classification.PRODUCTION_REACHABLE,
                    sla_days=sla_days,
                    sla_due_iso=sla_due,
                    remediation=str(item.get("remediation") or "Review and remediate the vulnerable flow."),
                )
            )

    sev_rank = {"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}
    findings.sort(key=lambda f: (-sev_rank.get(f.severity, 0), f.path, f.line))
    return findings


# -- 3. Multi-Ecosystem Lockfile Parsing & OSV.dev Batch Vulnerability Scanner ------------------


def _clean_pep508_pin(spec: str) -> tuple[str, str] | None:
    base = spec.split(";", 1)[0].split("#", 1)[0].strip()
    if not base or base.startswith(("-", "git+", "http:", "https:")):
        return None
    # Strip extras `pkg[extra]==1.2.3`
    base_no_extra = re.sub(r"\[[^\]]*\]", "", base)
    m = re.match(r"^([A-Za-z0-9_.-]+)\s*==\s*([A-Za-z0-9_.+-]+)", base_no_extra)
    if m:
        return m.group(1).lower().replace("_", "-"), m.group(2)
    return None


def parse_dependency_lockfiles(repo_root: str | Path) -> list[DependencyPackage]:
    """Parse npm, pnpm, PyPI (`pyproject.toml`/`uv.lock`/`requirements.txt`), Cargo, and Go lockfiles."""
    root = Path(repo_root).resolve()
    packages: list[DependencyPackage] = []
    seen: set[tuple[str, str, str, str]] = set()

    def _add(name: str, version: str, ecosystem: str, rel_manifest: str) -> None:
        n = name.strip()
        v = version.strip().lstrip("v") if ecosystem == "Go" else version.strip()
        if not n or not v:
            return
        key = (n, v, ecosystem, rel_manifest)
        if key not in seen:
            seen.add(key)
            packages.append(
                DependencyPackage(name=n, version=v, ecosystem=ecosystem, manifest_path=rel_manifest)
            )

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in _SKIP_SCAN_DIRS]
        cur = Path(dirpath)

        for fname in sorted(filenames):
            fpath = cur / fname
            rel = fpath.relative_to(root).as_posix()

            if fname == "package-lock.json":
                try:
                    data = json.loads(fpath.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(data, Mapping):
                    for pkg_key, meta in (data.get("packages") or {}).items():
                        if not pkg_key or not isinstance(meta, Mapping):
                            continue
                        ver = str(meta.get("version") or "")
                        # Extract package name after last `node_modules/`
                        pkg_name = pkg_key.split("node_modules/")[-1]
                        if pkg_name and ver:
                            _add(pkg_name, ver, "npm", rel)
                    for dep_name, meta in (data.get("dependencies") or {}).items():
                        if isinstance(meta, Mapping) and meta.get("version"):
                            _add(str(dep_name), str(meta["version"]), "npm", rel)

            elif fname == "pnpm-lock.yaml":
                text = fpath.read_text(encoding="utf-8", errors="replace")
                # pnpm v6/v9 package headers: `  /@scope/pkg@1.2.3:` or `  '@scope/pkg@1.2.3':` or `  lodash@4.17.20:`
                for m in re.finditer(
                    r"^\s{2,4}['\"]?/?(@?[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?)@([0-9][A-Za-z0-9_.+-]*)",
                    text,
                    re.MULTILINE,
                ):
                    _add(m.group(1), m.group(2), "npm", rel)

            elif fname == "requirements.txt" or (fname.startswith("requirements") and fname.endswith(".txt")):
                for line in fpath.read_text(encoding="utf-8", errors="replace").splitlines():
                    parsed = _clean_pep508_pin(line)
                    if parsed:
                        _add(parsed[0], parsed[1], "PyPI", rel)

            elif fname == "pyproject.toml":
                try:
                    tdata = tomllib.loads(fpath.read_text(encoding="utf-8"))
                except (OSError, tomllib.TOMLDecodeError):
                    continue
                proj = tdata.get("project") or {}
                for dep in proj.get("dependencies") or []:
                    parsed = _clean_pep508_pin(str(dep))
                    if parsed:
                        _add(parsed[0], parsed[1], "PyPI", rel)

            elif fname == "uv.lock":
                try:
                    udata = tomllib.loads(fpath.read_text(encoding="utf-8"))
                except (OSError, tomllib.TOMLDecodeError):
                    continue
                for pkg in udata.get("package") or []:
                    if isinstance(pkg, Mapping) and pkg.get("name") and pkg.get("version"):
                        _add(str(pkg["name"]).lower().replace("_", "-"), str(pkg["version"]), "PyPI", rel)

            elif fname == "Cargo.lock":
                try:
                    cdata = tomllib.loads(fpath.read_text(encoding="utf-8"))
                except (OSError, tomllib.TOMLDecodeError):
                    continue
                for pkg in cdata.get("package") or []:
                    if isinstance(pkg, Mapping) and pkg.get("name") and pkg.get("version"):
                        _add(str(pkg["name"]), str(pkg["version"]), "crates.io", rel)

            elif fname == "go.sum":
                for line in fpath.read_text(encoding="utf-8", errors="replace").splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        mod_name, raw_ver = parts[0], parts[1]
                        if raw_ver.endswith("/go.mod"):
                            raw_ver = raw_ver[: -len("/go.mod")]
                        raw_ver = raw_ver.split("+incompatible", 1)[0]
                        _add(mod_name, raw_ver.lstrip("v"), "Go", rel)

    return sorted(packages, key=lambda p: (p.ecosystem, p.name, p.version, p.manifest_path))


def analyze_package_reachability(
    repo_root: str | Path,
    package: DependencyPackage,
) -> tuple[Classification, tuple[str, ...]]:
    """Determine whether `package` is imported/referenced in non-test production source files."""
    root = Path(repo_root).resolve()
    candidates: set[str] = {package.name}
    if package.ecosystem == "PyPI":
        candidates.add(package.name.replace("-", "_"))
    elif package.ecosystem == "crates.io":
        candidates.add(package.name.replace("-", "_"))

    matched_files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in _SKIP_SCAN_DIRS]
        for fn in sorted(filenames):
            rel = (Path(dirpath) / fn).relative_to(root).as_posix()
            if _is_test_path(rel):
                continue
            if package.ecosystem == "PyPI" and fn.endswith(".py"):
                text = (Path(dirpath) / fn).read_text(encoding="utf-8", errors="replace")
                for mod in candidates:
                    if re.search(rf"^\s*(?:import|from)\s+{re.escape(mod)}\b", text, re.MULTILINE):
                        matched_files.append(rel)
                        break
            elif package.ecosystem == "npm" and fn.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")):
                text = (Path(dirpath) / fn).read_text(encoding="utf-8", errors="replace")
                for mod in candidates:
                    if re.search(rf"""(?:from\s+|require\s*\(\s*)['"]{re.escape(mod)}(?:['"/])""", text):
                        matched_files.append(rel)
                        break
            elif package.ecosystem == "crates.io" and fn.endswith(".rs"):
                text = (Path(dirpath) / fn).read_text(encoding="utf-8", errors="replace")
                for mod in candidates:
                    if re.search(rf"\buse\s+{re.escape(mod)}\b|\b{re.escape(mod)}::", text):
                        matched_files.append(rel)
                        break
            elif package.ecosystem == "Go" and fn.endswith(".go"):
                text = (Path(dirpath) / fn).read_text(encoding="utf-8", errors="replace")
                if f'"{package.name}' in text:
                    matched_files.append(rel)

    if matched_files:
        return Classification.PRODUCTION_REACHABLE, tuple(sorted(set(matched_files)))
    return Classification.UNREACHABLE, ()


def _extract_osv_severity(vuln: Mapping[str, Any]) -> str:
    db_spec = vuln.get("database_specific")
    if isinstance(db_spec, Mapping) and isinstance(db_spec.get("severity"), str):
        sev = db_spec["severity"].strip().lower()
        if sev == "moderate":
            return "medium"
        if sev in ("critical", "high", "medium", "low"):
            return sev
    return "high"


def _extract_osv_fixed_version(vuln: Mapping[str, Any], pkg_name: str) -> str:
    for aff in vuln.get("affected") or []:
        if not isinstance(aff, Mapping):
            continue
        aff_pkg = aff.get("package") or {}
        if isinstance(aff_pkg, Mapping) and aff_pkg.get("name") and str(aff_pkg["name"]).lower() != pkg_name.lower():
            continue
        for rng in aff.get("ranges") or []:
            if not isinstance(rng, Mapping):
                continue
            for ev in rng.get("events") or []:
                if isinstance(ev, Mapping) and ev.get("fixed"):
                    return str(ev["fixed"])
    return ""


def query_osv_vulnerabilities(
    repo_root: str | Path,
    packages: Sequence[DependencyPackage],
    *,
    offline_fixture_path: str | Path | None = None,
    osv_batch_url: str = OSV_BATCH_URL,
    timeout_s: float = 20.0,
    transport: Callable[[urllib.request.Request, float], tuple[int, bytes]] | None = None,
) -> list[OsvVulnerabilityHit]:
    """Query OSV.dev `/v1/querybatch` (or an airgapped offline fixture) and compute symbol reachability."""
    if not packages:
        return []
    root = Path(repo_root).resolve()

    if offline_fixture_path is not None:
        fixture_file = Path(offline_fixture_path)
        try:
            fixture_data = json.loads(fixture_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SecurityScannerError(
                f"failed to load OSV offline fixture {fixture_file}: {exc}",
                code="osv_fixture_invalid",
            ) from exc
        # Support either `{"results": [...]}` batch format or `{"ecosystem:name@version": [vulns...]}` map
        results_list: list[dict[str, Any]] = []
        if isinstance(fixture_data, Mapping) and "results" in fixture_data:
            results_list = list(fixture_data["results"])
        elif isinstance(fixture_data, Mapping):
            for pkg in packages:
                key = f"{pkg.ecosystem}:{pkg.name}@{pkg.version}"
                vulns = fixture_data.get(key) or fixture_data.get(f"{pkg.name}@{pkg.version}") or []
                results_list.append({"vulns": vulns})
    else:
        queries = [
            {"package": {"name": p.name, "ecosystem": p.ecosystem}, "version": p.version}
            for p in packages
        ]
        body = json.dumps({"queries": queries}, separators=(",", ":")).encode("utf-8")
        req = urllib.request.Request(
            osv_batch_url,
            data=body,
            headers={"Content-Type": "application/json", "User-Agent": "codna-security-scanner/1.0"},
            method="POST",
        )
        http_fn = transport or _default_osv_transport
        try:
            status, resp_bytes = http_fn(req, timeout_s)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SecurityScannerError(
                f"OSV.dev querybatch failed: {exc}",
                code="osv_transport_error",
            ) from exc
        if not (200 <= status < 300):
            raise SecurityScannerError(
                f"OSV.dev querybatch returned HTTP {status}",
                code="osv_http_error",
                details={"status": status},
            )
        parsed = json.loads(resp_bytes.decode("utf-8"))
        results_list = list(parsed.get("results") or []) if isinstance(parsed, Mapping) else []

    hits: list[OsvVulnerabilityHit] = []
    reach_cache: dict[tuple[str, str], tuple[Classification, tuple[str, ...]]] = {}

    for pkg, res_entry in zip(packages, results_list):
        if not isinstance(res_entry, Mapping):
            continue
        vulns = res_entry.get("vulns") or []
        if not vulns:
            continue

        cache_key = (pkg.ecosystem, pkg.name)
        if cache_key not in reach_cache:
            reach_cache[cache_key] = analyze_package_reachability(root, pkg)
        reachability, imported_in = reach_cache[cache_key]

        for v in vulns:
            if not isinstance(v, Mapping):
                continue
            vid = str(v.get("id") or "OSV-UNKNOWN")
            aliases = tuple(str(a) for a in (v.get("aliases") or ()) if a)
            summary = str(v.get("summary") or v.get("details") or f"Vulnerability {vid} in {pkg.name}")[:280]
            sev = _extract_osv_severity(v)
            fixed = _extract_osv_fixed_version(v, pkg.name)
            hits.append(
                OsvVulnerabilityHit(
                    vuln_id=vid,
                    aliases=aliases,
                    package=pkg,
                    severity=sev,
                    summary=summary,
                    fixed_version=fixed,
                    reachability=reachability,
                    imported_in_files=imported_in,
                )
            )

    return hits


def _default_osv_transport(request: urllib.request.Request, timeout_s: float) -> tuple[int, bytes]:
    with urllib.request.urlopen(request, timeout=timeout_s) as resp:  # noqa: S310 - validated HTTPS OSV URL
        return int(getattr(resp, "status", 200)), resp.read()


# -- 4. Two-Stage Exploit-Regression Test Plan & Report Exporters --------------------------------


def build_two_stage_exploit_plan(finding: SecurityFindingRecord) -> ExploitRegressionPlan:
    """Generate deterministic 2-stage exploit-reproduction -> post-patch regression test plan."""
    is_py = finding.path.endswith(".py")
    verify_cmd = f"pytest -q tests/security/test_reg_{finding.canonical_id[-8:]}.py" if is_py else "bun test"

    stage1 = (
        f"Stage 1 (Pre-Patch Exploit Proof): Construct adversarial payload targeting `{finding.path}:{finding.line}` "
        f"({finding.cwe_id} / {finding.rule_id}) and assert the unpatched sink triggers the expected security invariant violation."
    )
    stage2 = (
        f"Stage 2 (Post-Patch Closure & Non-Regression): Apply remediation ({finding.remediation}) and verify that "
        f"the adversarial payload is safely rejected/parameterized while benign functional inputs succeed."
    )
    return ExploitRegressionPlan(
        finding_canonical_id=finding.canonical_id,
        rule_id=finding.rule_id,
        target_path=finding.path,
        stage1_exploit_poc=stage1,
        stage2_regression_assertion=stage2,
        verification_command=verify_cmd,
    )


def run_full_security_scan(
    repo_root: str | Path,
    *,
    only_paths: Sequence[str] | None = None,
    offline_osv_fixture: str | Path | None = None,
    skip_osv_network: bool = False,
    llm_reviewer: LlmSecurityReviewer | None = None,
    now: datetime | None = None,
) -> SecurityScanReport:
    root = Path(repo_root).resolve()
    ref_now = now or datetime.now(timezone.utc)
    tm = load_or_synthesize_threat_model(root)
    code_findings = scan_code_security(
        root,
        only_paths=only_paths,
        threat_model=tm,
        llm_reviewer=llm_reviewer,
        now=ref_now,
    )
    pkgs = parse_dependency_lockfiles(root)
    osv_hits: list[OsvVulnerabilityHit] = []
    if pkgs and (offline_osv_fixture is not None or not skip_osv_network):
        osv_hits = query_osv_vulnerabilities(
            root,
            pkgs,
            offline_fixture_path=offline_osv_fixture,
        )

    plans = tuple(
        build_two_stage_exploit_plan(f)
        for f in code_findings
        if f.severity in ("critical", "high")
    )

    return SecurityScanReport(
        threat_model=tm,
        code_findings=tuple(code_findings),
        osv_hits=tuple(osv_hits),
        exploit_plans=plans,
        scanned_packages_count=len(pkgs),
        generated_at_iso=ref_now.isoformat(),
    )


def export_security_json(report: SecurityScanReport) -> str:
    payload = {
        "generated_at": report.generated_at_iso,
        "scanned_packages_count": report.scanned_packages_count,
        "threat_model": {
            "source": report.threat_model.source,
            "entrypoints": list(report.threat_model.entrypoints),
            "trust_boundaries": list(report.threat_model.trust_boundaries),
            "sensitive_sinks": list(report.threat_model.sensitive_sinks),
        },
        "code_findings": [
            {
                "canonical_id": f.canonical_id,
                "rule_id": f.rule_id,
                "title": f.title,
                "severity": f.severity,
                "cwe_id": f.cwe_id,
                "owasp_2021": f.owasp_2021,
                "owasp_2025": f.owasp_2025,
                "path": f.path,
                "line": f.line,
                "reachability": f.reachability.value,
                "sla_days": f.sla_days,
                "sla_due_iso": f.sla_due_iso,
                "remediation": f.remediation,
            }
            for f in report.code_findings
        ],
        "osv_vulnerabilities": [
            {
                "vuln_id": h.vuln_id,
                "aliases": list(h.aliases),
                "package": h.package.name,
                "version": h.package.version,
                "ecosystem": h.package.ecosystem,
                "manifest_path": h.package.manifest_path,
                "severity": h.severity,
                "fixed_version": h.fixed_version,
                "reachability": h.reachability.value,
                "imported_in_files": list(h.imported_in_files),
                "summary": h.summary,
            }
            for h in report.osv_hits
        ],
        "exploit_regression_plans": [
            {
                "finding_canonical_id": p.finding_canonical_id,
                "rule_id": p.rule_id,
                "target_path": p.target_path,
                "stage1_exploit_poc": p.stage1_exploit_poc,
                "stage2_regression_assertion": p.stage2_regression_assertion,
                "verification_command": p.verification_command,
            }
            for p in report.exploit_plans
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def export_security_csv(report: SecurityScanReport) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["type", "id", "severity", "cwe_or_cve", "owasp_2021", "owasp_2025", "location", "reachability", "sla_days", "sla_due_date", "remediation"])
    for f in report.code_findings:
        writer.writerow(["code", f.rule_id, f.severity, f.cwe_id, f.owasp_2021, f.owasp_2025, f"{f.path}:{f.line}", f.reachability.value, str(f.sla_days), f.sla_due_iso, f.remediation])
    ref_dt = datetime.fromisoformat(report.generated_at_iso)
    for h in report.osv_hits:
        owasp21, owasp25 = _owasp_for_cwe("CWE-1395")
        sla_days, sla_due = _compute_sla(h.severity, ref_dt)
        cve = h.aliases[0] if h.aliases else h.vuln_id
        rem = f"Upgrade {h.package.name} to >= {h.fixed_version}" if h.fixed_version else f"Audit {h.package.name}"
        writer.writerow(["sca", h.vuln_id, h.severity, cve, owasp21, owasp25, f"{h.package.manifest_path}:{h.package.name}@{h.package.version}", h.reachability.value, str(sla_days), sla_due, rem])
    return buf.getvalue()


def export_security_markdown(report: SecurityScanReport) -> str:
    lines = [
        "# Codna Security & OWASP Threat Assessment Report",
        "",
        f"- **Generated At:** `{report.generated_at_iso}`",
        f"- **Threat Model Source:** `{report.threat_model.source}`",
        f"- **Dependencies Scanned:** `{report.scanned_packages_count}`",
        f"- **Code Findings:** `{len(report.code_findings)}`",
        f"- **OSV Supply-Chain Hits:** `{len(report.osv_hits)}`",
        "",
    ]
    if report.code_findings:
        lines.extend(["## OWASP Top 10 (2021 / 2025) Code Findings", "", "| Severity | CWE | OWASP 2021 | OWASP 2025 | Location | Reachability | SLA Due |", "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |"])
        for f in report.code_findings:
            lines.append(f"| `{f.severity}` | `{f.cwe_id}` | {f.owasp_2021} | {f.owasp_2025} | `{f.path}:{f.line}` | `{f.reachability.value}` | `{f.sla_due_iso}` |")
        lines.append("")
    if report.osv_hits:
        lines.extend(["## Supply-Chain OSV Vulnerabilities", "", "| Advisory | Package | Ecosystem | Severity | Reachability | Fixed Version |", "| :--- | :--- | :--- | :--- | :--- | :--- |"])
        for h in report.osv_hits:
            lines.append(f"| `{h.vuln_id}` | `{h.package.name}@{h.package.version}` | `{h.package.ecosystem}` | `{h.severity}` | `{h.reachability.value}` | `{h.fixed_version or 'N/A'}` |")
        lines.append("")
    if report.exploit_plans:
        lines.extend(["## 2-Stage Exploit-Regression Test Plans", ""])
        for plan in report.exploit_plans:
            lines.extend([f"### `{plan.rule_id}` at `{plan.target_path}`", f"- {plan.stage1_exploit_poc}", f"- {plan.stage2_regression_assertion}", f"- **Verify:** `{plan.verification_command}`", ""])
    return "\n".join(lines).rstrip() + "\n"

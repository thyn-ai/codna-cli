"""Intelligent PR Reviewer Assignment (`CODEOWNERS` + `git log` History) & Risk-Tier Approval Routing.

Capabilities:
1. Parse GitHub/GitLab/Bitbucket `CODEOWNERS` (`.github/CODEOWNERS`, `CODEOWNERS`, `docs/CODEOWNERS`,
   `.gitlab/CODEOWNERS`) with standard last-matching-pattern wins semantics (`parse_codeowners`,
   `owners_for_path`).
2. Mine recent file commit authorship via `git log` (`git_history_reviewers`) excluding the PR author
   and bot accounts to surface domain experts when `CODEOWNERS` lists teams or has no rule.
3. Parse `APPROVAL_POLICY.md`, `.codna/APPROVAL_POLICY.md`, and `.cursor/approval-policies/ROUTING.md`
   (frontmatter YAML or markdown policy directives) defining path globs, risk tiers, required approver
   groups, and minimum approval counts.
4. Deterministically score PR risk tier (`low` / `medium` / `high` / `critical`) from changed paths,
   diff line volume, sensitive security/infra/migration patterns, and security findings, producing a
   complete `ApprovalRoutingPlan`.
"""
from __future__ import annotations

import fnmatch
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal, Mapping, Sequence

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

__all__ = [
    "APPROVAL_POLICY_PATHS",
    "CODEOWNERS_PATHS",
    "RISK_TIERS",
    "ApprovalPolicyConfig",
    "ApprovalRoutingError",
    "ApprovalRoutingPlan",
    "CodeOwnerRule",
    "PolicyPathRule",
    "RiskTier",
    "compute_approval_routing",
    "git_history_reviewers",
    "load_approval_policy",
    "load_codeowners",
    "owners_for_path",
    "parse_codeowners",
    "score_pr_risk_tier",
]

RiskTier = Literal["low", "medium", "high", "critical"]
RISK_TIERS: Final[tuple[RiskTier, ...]] = ("low", "medium", "high", "critical")
_RISK_RANK: Final[Mapping[str, int]] = {"low": 0, "medium": 1, "high": 2, "critical": 3}

CODEOWNERS_PATHS: Final[tuple[str, ...]] = (
    ".github/CODEOWNERS",
    "CODEOWNERS",
    "docs/CODEOWNERS",
    ".gitlab/CODEOWNERS",
)

APPROVAL_POLICY_PATHS: Final[tuple[str, ...]] = (
    ".codna/APPROVAL_POLICY.md",
    ".cursor/approval-policies/ROUTING.md",
    "APPROVAL_POLICY.md",
)

_CRITICAL_PATH_RE = re.compile(
    r"(?:^|/)(?:auth|security|crypto|iam|permissions|secrets|keystore|siem|sigv4|migrations?|terraform|k8s|helm|\.github/workflows)(?:/|$|\.)",
    re.IGNORECASE,
)
_HIGH_PATH_RE = re.compile(
    r"(?:^|/)(?:billing|payments?|database|schema|dockerfile|package\.json|pyproject\.toml|pnpm-lock\.yaml|cargo\.lock|go\.mod)(?:/|$)",
    re.IGNORECASE,
)
_DOC_OR_TEST_RE = re.compile(
    r"(?:^|/)(?:docs?|tests?|__tests__|spec)(?:/|$)|\.(?:md|mdx|txt|rst)$|(?:_test|\.test|\.spec)\.[A-Za-z0-9]+$",
    re.IGNORECASE,
)


class ApprovalRoutingError(ValueError):
    """Structured error raised when an approval policy document is malformed."""

    def __init__(self, message: str, *, code: str, source_path: str = "") -> None:
        super().__init__(f"{source_path}: {message}" if source_path else message)
        self.code = code
        self.source_path = source_path


@dataclass(frozen=True)
class CodeOwnerRule:
    pattern: str
    owners: tuple[str, ...]
    line_number: int


@dataclass(frozen=True)
class PolicyPathRule:
    pattern: str
    risk_tier: RiskTier
    required_approvers: tuple[str, ...] = ()
    min_approvals: int = 1


@dataclass(frozen=True)
class ApprovalPolicyConfig:
    rules: tuple[PolicyPathRule, ...] = ()
    tier_min_approvals: Mapping[RiskTier, int] = field(
        default_factory=lambda: {"low": 1, "medium": 1, "high": 2, "critical": 2}
    )
    tier_required_groups: Mapping[RiskTier, tuple[str, ...]] = field(default_factory=dict)
    max_auto_approve_tier: RiskTier | None = "low"
    source_path: str | None = None


@dataclass(frozen=True)
class ApprovalRoutingPlan:
    risk_tier: RiskTier
    risk_reasons: tuple[str, ...]
    min_approvals: int
    auto_approve_eligible: bool
    codeowners_reviewers: tuple[str, ...]
    history_reviewers: tuple[str, ...]
    policy_approvers: tuple[str, ...]
    recommended_reviewers: tuple[str, ...]
    matched_policy_patterns: tuple[str, ...] = ()


def _codeowner_pattern_matches(pattern: str, rel_path: str) -> bool:
    norm_path = rel_path.strip().lstrip("/")
    pat = pattern.strip()
    if not pat:
        return False

    # Directory trailing slash: e.g. `docs/` or `/apps/` matches anything inside that dir
    if pat.endswith("/"):
        prefix = pat.lstrip("/")
        if pat.startswith("/"):
            return norm_path.startswith(prefix)
        return norm_path.startswith(prefix) or f"/{prefix}" in f"/{norm_path}"

    anchored = pat.startswith("/")
    clean_pat = pat.lstrip("/")

    if "/" not in clean_pat:
        # Matches basename anywhere or full path
        basename = norm_path.rsplit("/", 1)[-1]
        if fnmatch.fnmatchcase(basename, clean_pat):
            return True
        return fnmatch.fnmatchcase(norm_path, clean_pat)

    if clean_pat.startswith("**/"):
        sub = clean_pat[3:]
        if fnmatch.fnmatchcase(norm_path, sub):
            return True

    if clean_pat.endswith("/**"):
        prefix = clean_pat[:-3].rstrip("/") + "/"
        if anchored:
            return norm_path.startswith(prefix)
        return norm_path.startswith(prefix) or f"/{prefix}" in f"/{norm_path}"

    if anchored:
        return fnmatch.fnmatchcase(norm_path, clean_pat) or norm_path.startswith(clean_pat.rstrip("/") + "/")

    if fnmatch.fnmatchcase(norm_path, clean_pat) or fnmatch.fnmatchcase(norm_path, f"*/{clean_pat}"):
        return True
    return norm_path.startswith(clean_pat.rstrip("/") + "/")


def parse_codeowners(text: str) -> list[CodeOwnerRule]:
    rules: list[CodeOwnerRule] = []
    for idx, raw_line in enumerate(text.splitlines(), start=1):
        # Strip unescaped inline comments
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("["):  # GitLab section headers `[Section]` tolerated
            continue
        parts = line.split()
        pattern = parts[0]
        owners = tuple(o.strip() for o in parts[1:] if o.strip())
        rules.append(CodeOwnerRule(pattern=pattern, owners=owners, line_number=idx))
    return rules


def load_codeowners(repo_root: str | Path) -> list[CodeOwnerRule]:
    root = Path(repo_root).resolve()
    for rel in CODEOWNERS_PATHS:
        cand = root / rel
        if cand.is_file():
            return parse_codeowners(cand.read_text(encoding="utf-8"))
    return []


def owners_for_path(rules: Sequence[CodeOwnerRule], rel_path: str) -> tuple[str, ...]:
    """Last matching rule in `CODEOWNERS` wins; an empty owners list clears ownership."""
    matched: tuple[str, ...] = ()
    for rule in rules:
        if _codeowner_pattern_matches(rule.pattern, rel_path):
            matched = rule.owners
    return matched


def git_history_reviewers(
    repo_root: str | Path,
    changed_paths: Sequence[str],
    *,
    exclude_authors: Sequence[str] = (),
    max_commits_per_file: int = 20,
    limit: int = 3,
) -> tuple[str, ...]:
    """Rank historical contributors across `changed_paths` via `git log` commit frequency."""
    if not changed_paths or limit <= 0:
        return ()
    root = Path(repo_root).resolve()
    if not (root / ".git").exists():
        return ()

    excluded_lower = {a.strip().lstrip("@").lower() for a in exclude_authors if a and a.strip()}
    counts: dict[str, int] = {}

    for rel_path in changed_paths[:30]:
        clean = rel_path.strip().lstrip("/")
        if not clean:
            continue
        proc = subprocess.run(
            [
                "git",
                "log",
                f"-n{max_commits_per_file}",
                "--format=%ae|%an",
                "--",
                clean,
            ],
            cwd=str(root),
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            continue
        for line in proc.stdout.splitlines():
            if "|" not in line:
                continue
            email, name = line.split("|", 1)
            email_clean = email.strip()
            name_clean = name.strip()
            local_part = email_clean.split("@", 1)[0] if "@" in email_clean else name_clean
            candidate = local_part or name_clean
            if not candidate:
                continue
            low = candidate.lower()
            if "[bot]" in low or low.endswith("-bot") or low in ("dependabot", "renovate", "github-actions"):
                continue
            if low in excluded_lower or email_clean.lower() in excluded_lower or name_clean.lower() in excluded_lower:
                continue
            counts[candidate] = counts.get(candidate, 0) + 1

    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return tuple(author for author, _cnt in ranked[:limit])


def _extract_frontmatter_or_yaml_fence(markdown_text: str) -> str | None:
    stripped = markdown_text.lstrip("\ufeff")
    if stripped.startswith("---\n") or stripped.startswith("---\r\n"):
        lines = stripped.splitlines()
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                return "\n".join(lines[1:idx])
    fence_match = re.search(r"```(?:yaml|yml|json)\s*\n([\s\S]*?)\n```", stripped, re.IGNORECASE)
    if fence_match:
        return fence_match.group(1)
    return None


def _parse_markdown_table_rules(markdown_text: str, *, source_path: str) -> list[PolicyPathRule]:
    """Support human-readable Markdown routing tables: `| Pattern | Tier | Approvers | Min Approvals |`."""
    rules: list[PolicyPathRule] = []
    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [c.strip().strip("`") for c in line.strip("|").split("|")]
        if len(cells) < 3:
            continue
        first_low = cells[0].lower()
        if first_low in ("pattern", "path", "glob") or set(cells[0]) <= {"-", ":", " "}:
            continue
        tier_raw = cells[1].lower()
        if tier_raw not in RISK_TIERS:
            raise ApprovalRoutingError(
                f"invalid risk tier {cells[1]!r} in routing table; expected one of {RISK_TIERS}",
                code="approval_policy_invalid_tier",
                source_path=source_path,
            )
        approvers = tuple(
            tok.strip()
            for tok in re.split(r"[,\s]+", cells[2])
            if tok.strip() and tok.strip() != "-"
        )
        min_app = 1
        if len(cells) >= 4 and cells[3].strip():
            try:
                min_app = max(1, int(cells[3].strip()))
            except ValueError as exc:
                raise ApprovalRoutingError(
                    f"invalid min_approvals integer {cells[3]!r}",
                    code="approval_policy_invalid",
                    source_path=source_path,
                ) from exc
        rules.append(
            PolicyPathRule(
                pattern=cells[0],
                risk_tier=tier_raw,  # type: ignore[arg-type]
                required_approvers=approvers,
                min_approvals=min_app,
            )
        )
    return rules


def load_approval_policy(
    repo_root: str | Path,
    explicit_path: str | Path | None = None,
) -> ApprovalPolicyConfig:
    """Load `APPROVAL_POLICY.md` or `.cursor/approval-policies/ROUTING.md`."""
    root = Path(repo_root).resolve()
    target: Path | None = None
    if explicit_path is not None:
        cand = Path(explicit_path)
        target = cand if cand.is_absolute() else (root / cand)
        if not target.is_file():
            raise ApprovalRoutingError(
                "explicit approval policy file not found.",
                code="approval_policy_missing",
                source_path=str(target),
            )
    else:
        for rel in APPROVAL_POLICY_PATHS:
            cand = root / rel
            if cand.is_file():
                target = cand
                break

    if target is None:
        return ApprovalPolicyConfig()

    rel_source = str(target.relative_to(root)) if target.is_relative_to(root) else str(target)
    text = target.read_text(encoding="utf-8")
    yaml_block = _extract_frontmatter_or_yaml_fence(text)

    rules: list[PolicyPathRule] = []
    tier_min: dict[RiskTier, int] = {"low": 1, "medium": 1, "high": 2, "critical": 2}
    tier_groups: dict[RiskTier, tuple[str, ...]] = {}
    max_auto: RiskTier | None = "low"

    if yaml_block is not None:
        if yaml is None:
            raise ApprovalRoutingError(
                "PyYAML is required to parse YAML approval policies.",
                code="approval_policy_yaml_unavailable",
                source_path=rel_source,
            )
        try:
            data = yaml.safe_load(yaml_block) or {}
        except Exception as exc:  # noqa: BLE001
            raise ApprovalRoutingError(
                f"malformed YAML in approval policy: {exc}",
                code="approval_policy_invalid",
                source_path=rel_source,
            ) from exc
        if not isinstance(data, Mapping):
            raise ApprovalRoutingError(
                "approval policy YAML block must be a mapping.",
                code="approval_policy_invalid",
                source_path=rel_source,
            )

        if "max_auto_approve_tier" in data:
            raw_auto = data["max_auto_approve_tier"]
            if raw_auto is None or str(raw_auto).lower() in ("none", "off", "false"):
                max_auto = None
            elif str(raw_auto).lower() in RISK_TIERS:
                max_auto = str(raw_auto).lower()  # type: ignore[assignment]
            else:
                raise ApprovalRoutingError(
                    f"invalid max_auto_approve_tier: {raw_auto!r}",
                    code="approval_policy_invalid_tier",
                    source_path=rel_source,
                )

        raw_tiers = data.get("tiers")
        if isinstance(raw_tiers, Mapping):
            for t_name, t_cfg in raw_tiers.items():
                t_low = str(t_name).lower()
                if t_low not in RISK_TIERS:
                    raise ApprovalRoutingError(
                        f"unknown risk tier {t_name!r}",
                        code="approval_policy_invalid_tier",
                        source_path=rel_source,
                    )
                tier_key: RiskTier = t_low  # type: ignore[assignment]
                if isinstance(t_cfg, Mapping):
                    if "min_approvals" in t_cfg:
                        tier_min[tier_key] = max(1, int(t_cfg["min_approvals"]))
                    req = t_cfg.get("required_approvers") or t_cfg.get("approvers") or ()
                    if isinstance(req, Sequence) and not isinstance(req, str):
                        tier_groups[tier_key] = tuple(str(x).strip() for x in req if str(x).strip())

        raw_rules = data.get("rules") or data.get("routes") or ()
        if not isinstance(raw_rules, Sequence) or isinstance(raw_rules, str):
            raise ApprovalRoutingError(
                "policy 'rules' must be a list.",
                code="approval_policy_invalid",
                source_path=rel_source,
            )
        for item in raw_rules:
            if not isinstance(item, Mapping):
                raise ApprovalRoutingError(
                    "each policy rule must be an object.",
                    code="approval_policy_invalid",
                    source_path=rel_source,
                )
            pat = str(item.get("pattern") or item.get("glob") or item.get("path") or "").strip()
            tier_val = str(item.get("risk_tier") or item.get("tier") or "medium").strip().lower()
            if not pat or tier_val not in RISK_TIERS:
                raise ApprovalRoutingError(
                    f"policy rule requires valid pattern and risk_tier ({RISK_TIERS}).",
                    code="approval_policy_invalid",
                    source_path=rel_source,
                )
            approvers_raw = item.get("required_approvers") or item.get("approvers") or ()
            if isinstance(approvers_raw, str):
                approvers = (approvers_raw.strip(),) if approvers_raw.strip() else ()
            else:
                approvers = tuple(str(a).strip() for a in approvers_raw if str(a).strip())
            min_a = max(1, int(item.get("min_approvals", tier_min[tier_val])))  # type: ignore[index]
            rules.append(
                PolicyPathRule(
                    pattern=pat,
                    risk_tier=tier_val,  # type: ignore[arg-type]
                    required_approvers=approvers,
                    min_approvals=min_a,
                )
            )

    table_rules = _parse_markdown_table_rules(text, source_path=rel_source)
    rules.extend(table_rules)

    return ApprovalPolicyConfig(
        rules=tuple(rules),
        tier_min_approvals=tier_min,
        tier_required_groups=tier_groups,
        max_auto_approve_tier=max_auto,
        source_path=rel_source,
    )


def score_pr_risk_tier(
    *,
    changed_paths: Sequence[str],
    diff_lines: int = 0,
    security_findings_severities: Sequence[str] = (),
    policy: ApprovalPolicyConfig | None = None,
) -> tuple[RiskTier, tuple[str, ...], tuple[PolicyPathRule, ...]]:
    """Deterministically compute `(risk_tier, reasons, matched_policy_rules)`."""
    highest: RiskTier = "low"
    reasons: list[str] = []
    matched_rules: list[PolicyPathRule] = []

    def _escalate(target: RiskTier, reason: str) -> None:
        nonlocal highest
        if _RISK_RANK[target] > _RISK_RANK[highest]:
            highest = target
        if reason not in reasons:
            reasons.append(reason)

    norm_paths = [p.strip().lstrip("/") for p in changed_paths if p and p.strip()]

    if norm_paths and all(_DOC_OR_TEST_RE.search(p) for p in norm_paths):
        reasons.append("docs_or_tests_only")
    elif norm_paths:
        _escalate("medium", "production_code_modified")

    for path in norm_paths:
        if _CRITICAL_PATH_RE.search(path):
            _escalate("critical", f"sensitive_security_or_infra_path:{path}")
        elif _HIGH_PATH_RE.search(path):
            _escalate("high", f"high_impact_manifest_or_schema_path:{path}")

    if diff_lines >= 800:
        _escalate("high", f"large_diff_volume:{diff_lines}_lines")
    elif diff_lines >= 250:
        _escalate("medium", f"moderate_diff_volume:{diff_lines}_lines")

    for sev in security_findings_severities:
        s = sev.strip().lower()
        if s == "critical":
            _escalate("critical", "critical_security_finding_present")
        elif s == "high":
            _escalate("high", "high_security_finding_present")
        elif s == "medium":
            _escalate("medium", "medium_security_finding_present")

    if policy is not None:
        for rule in policy.rules:
            if any(_codeowner_pattern_matches(rule.pattern, p) for p in norm_paths):
                matched_rules.append(rule)
                _escalate(rule.risk_tier, f"policy_rule:{rule.pattern}->{rule.risk_tier}")

    if not reasons:
        reasons.append("empty_or_low_risk_change")

    return highest, tuple(reasons), tuple(matched_rules)


def compute_approval_routing(
    repo_root: str | Path,
    *,
    changed_paths: Sequence[str],
    pr_author: str = "",
    diff_lines: int = 0,
    security_findings_severities: Sequence[str] = (),
    policy: ApprovalPolicyConfig | None = None,
    codeowners: Sequence[CodeOwnerRule] | None = None,
) -> ApprovalRoutingPlan:
    """Compute complete reviewer routing, required approver groups, and risk tier for a PR."""
    root = Path(repo_root).resolve()
    active_policy = policy if policy is not None else load_approval_policy(root)
    active_codeowners = list(codeowners) if codeowners is not None else load_codeowners(root)

    tier, reasons, matched_rules = score_pr_risk_tier(
        changed_paths=changed_paths,
        diff_lines=diff_lines,
        security_findings_severities=security_findings_severities,
        policy=active_policy,
    )

    author_norm = pr_author.strip().lstrip("@").lower()

    owner_set: list[str] = []
    for path in changed_paths:
        for owner in owners_for_path(active_codeowners, path):
            clean_owner = owner.strip()
            if clean_owner.lstrip("@").lower() == author_norm and author_norm:
                continue
            if clean_owner not in owner_set:
                owner_set.append(clean_owner)

    policy_approvers: list[str] = []
    min_approvals = active_policy.tier_min_approvals.get(tier, 1)

    for grp in active_policy.tier_required_groups.get(tier, ()):
        if grp not in policy_approvers:
            policy_approvers.append(grp)

    for rule in matched_rules:
        min_approvals = max(min_approvals, rule.min_approvals)
        for req in rule.required_approvers:
            if req.lstrip("@").lower() == author_norm and author_norm:
                continue
            if req not in policy_approvers:
                policy_approvers.append(req)

    history = git_history_reviewers(
        root,
        changed_paths,
        exclude_authors=(pr_author,) if pr_author else (),
        limit=3,
    )

    combined: list[str] = []
    for candidate in (*policy_approvers, *owner_set, *(f"@{h}" for h in history)):
        norm = candidate if candidate.startswith("@") or "/" in candidate else f"@{candidate}"
        if norm not in combined:
            combined.append(norm)

    auto_eligible = (
        active_policy.max_auto_approve_tier is not None
        and _RISK_RANK[tier] <= _RISK_RANK[active_policy.max_auto_approve_tier]
        and not security_findings_severities
    )

    return ApprovalRoutingPlan(
        risk_tier=tier,
        risk_reasons=reasons,
        min_approvals=min_approvals,
        auto_approve_eligible=auto_eligible,
        codeowners_reviewers=tuple(owner_set),
        history_reviewers=history,
        policy_approvers=tuple(policy_approvers),
        recommended_reviewers=tuple(combined),
        matched_policy_patterns=tuple(r.pattern for r in matched_rules),
    )

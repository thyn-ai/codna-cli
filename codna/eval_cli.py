"""User-Facing Agent Evals & Deterministic Hillclimbing Runner (`codna eval`).

Provides:
- `define_eval(...)` and declarative JSON/YAML/Python eval suite loading (`load_eval_suite`).
- Trajectory & workspace assertions:
  - `called_tool(name, args_match=...)`
  - `not_called_tool(name)`
  - `file_contains(path, pattern, regex=False)`
  - `exit_code_zero(cmd)`
  - `max_turns(n)`
  - `max_cost_usd(x)`
  - `output_matches(pattern, regex=True)`
  - `rubric_judge(rubric, threshold=0.8)` (supports deterministic keyword/criterion scorer or injected LLM judge)
- `run_eval_suite(...)`: Executes every case against a pluggable `EvalRunner` (or `codna.sdk.Agent`),
  collecting structured pass/fail assertion diagnostics, latency, turns, and USD cost.
- Hillclimbing mode (`hillclimb_eval_suite` / `--hillclimb --rounds N`):
  Splits cases deterministically into `train` and `holdout` partitions, iteratively proposes
  system prompt / rule refinements based on failed train trajectories, and strictly promotes a
  candidate ONLY when:
  1. Holdout pass rate strictly increases (or train increases while holdout stays equal at 100%/non-decreasing
     depending on strict policy — specifically: zero holdout regressions on any previously-passing holdout case
     AND strictly higher combined/holdout pass rate), and
  2. Zero previously-passing holdout cases regress!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence

__all__ = [
    "AssertionOutcome",
    "AssertionSpec",
    "EvalCase",
    "EvalCaseResult",
    "EvalError",
    "EvalRunner",
    "EvalSuite",
    "EvalSuiteReport",
    "HillclimbRoundRecord",
    "HillclimbSummary",
    "PromptProposerFn",
    "ToolCallTrace",
    "TrajectoryRecord",
    "called_tool",
    "define_eval",
    "evaluate_assertion",
    "exit_code_zero",
    "file_contains",
    "hillclimb_eval_suite",
    "load_eval_suite",
    "max_cost_usd",
    "max_turns",
    "not_called_tool",
    "output_matches",
    "rubric_judge",
    "run_eval_cli",
    "run_eval_suite",
]

AssertionKind = Literal[
    "called_tool",
    "not_called_tool",
    "file_contains",
    "exit_code_zero",
    "max_turns",
    "max_cost_usd",
    "output_matches",
    "rubric_judge",
]


class EvalError(ValueError):
    """Structured error raised on invalid eval suite specifications or execution failures."""

    def __init__(self, message: str, *, code: str, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details: dict[str, Any] = dict(details or {})


@dataclass(frozen=True)
class ToolCallTrace:
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    output: str = ""
    is_error: bool = False


@dataclass(frozen=True)
class TrajectoryRecord:
    output_text: str
    tool_calls: tuple[ToolCallTrace, ...] = ()
    turns: int = 1
    cost_usd: float = 0.0
    duration_ms: float = 0.0
    working_dir: str = "."
    virtual_files: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class AssertionSpec:
    kind: AssertionKind
    params: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, **dict(self.params)}


def called_tool(name: str, args_match: Mapping[str, Any] | None = None) -> AssertionSpec:
    if not name.strip():
        raise EvalError("called_tool requires non-empty tool name", code="eval_assertion_invalid")
    params: dict[str, Any] = {"name": name.strip()}
    if args_match is not None:
        params["args_match"] = dict(args_match)
    return AssertionSpec(kind="called_tool", params=params)


def not_called_tool(name: str) -> AssertionSpec:
    if not name.strip():
        raise EvalError("not_called_tool requires non-empty tool name", code="eval_assertion_invalid")
    return AssertionSpec(kind="not_called_tool", params={"name": name.strip()})


def file_contains(path: str, pattern: str, *, regex: bool = False) -> AssertionSpec:
    if not path.strip():
        raise EvalError("file_contains requires non-empty path", code="eval_assertion_invalid")
    return AssertionSpec(
        kind="file_contains",
        params={"path": path.strip(), "pattern": pattern, "regex": regex},
    )


def exit_code_zero(cmd: str | Sequence[str], *, timeout_s: float = 30.0) -> AssertionSpec:
    if isinstance(cmd, str) and not cmd.strip():
        raise EvalError("exit_code_zero requires non-empty command", code="eval_assertion_invalid")
    return AssertionSpec(
        kind="exit_code_zero",
        params={"cmd": cmd if isinstance(cmd, str) else list(cmd), "timeout_s": float(timeout_s)},
    )


def max_turns(n: int) -> AssertionSpec:
    if n < 1:
        raise EvalError("max_turns requires n >= 1", code="eval_assertion_invalid")
    return AssertionSpec(kind="max_turns", params={"limit": int(n)})


def max_cost_usd(limit_usd: float) -> AssertionSpec:
    if limit_usd < 0.0:
        raise EvalError("max_cost_usd requires limit_usd >= 0", code="eval_assertion_invalid")
    return AssertionSpec(kind="max_cost_usd", params={"limit_usd": float(limit_usd)})


def output_matches(pattern: str, *, regex: bool = True) -> AssertionSpec:
    return AssertionSpec(kind="output_matches", params={"pattern": pattern, "regex": regex})


def rubric_judge(
    rubric: str,
    *,
    required_keywords: Sequence[str] = (),
    threshold: float = 0.8,
) -> AssertionSpec:
    return AssertionSpec(
        kind="rubric_judge",
        params={
            "rubric": rubric,
            "required_keywords": list(required_keywords),
            "threshold": float(threshold),
        },
    )


@dataclass(frozen=True)
class AssertionOutcome:
    kind: AssertionKind
    passed: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "passed": self.passed, "message": self.message}


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    prompt: str
    assertions: tuple[AssertionSpec, ...]
    split: Literal["train", "holdout", "auto"] = "auto"
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalSuite:
    name: str
    cases: tuple[EvalCase, ...]
    system_prompt: str = ""
    model: str = ""


def define_eval(
    name: str,
    cases: Sequence[EvalCase | Mapping[str, Any]],
    *,
    system_prompt: str = "",
    model: str = "",
) -> EvalSuite:
    """Declarative constructor for an `EvalSuite`."""
    if not name.strip():
        raise EvalError("eval suite name must be non-empty", code="eval_suite_name_empty")
    parsed_cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(cases):
        case = raw if isinstance(raw, EvalCase) else _parse_case_dict(raw, idx)
        if case.case_id in seen_ids:
            raise EvalError(f"duplicate eval case_id {case.case_id!r}", code="eval_duplicate_case_id")
        seen_ids.add(case.case_id)
        parsed_cases.append(case)
    if not parsed_cases:
        raise EvalError("eval suite must contain at least 1 case", code="eval_suite_empty")
    return EvalSuite(
        name=name.strip(),
        cases=tuple(parsed_cases),
        system_prompt=system_prompt,
        model=model,
    )


JudgeScorerFn = Callable[[str, TrajectoryRecord], tuple[float, str]]


def _args_subset_match(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    for key, exp_val in expected.items():
        if key not in actual:
            return False
        act_val = actual[key]
        if isinstance(exp_val, str) and isinstance(act_val, str):
            if exp_val not in act_val and act_val != exp_val:
                return False
        elif act_val != exp_val:
            return False
    return True


def evaluate_assertion(
    spec: AssertionSpec,
    trajectory: TrajectoryRecord,
    *,
    judge_fn: JudgeScorerFn | None = None,
) -> AssertionOutcome:
    """Evaluate a single `AssertionSpec` deterministically against a `TrajectoryRecord`."""
    p = spec.params
    kind = spec.kind

    if kind == "called_tool":
        target = str(p["name"])
        args_match = p.get("args_match")
        matching_calls = [tc for tc in trajectory.tool_calls if tc.name == target]
        if not matching_calls:
            return AssertionOutcome(kind, False, f"expected tool {target!r} to be called, saw {[t.name for t in trajectory.tool_calls]}")
        if isinstance(args_match, Mapping):
            if not any(_args_subset_match(tc.arguments, args_match) for tc in matching_calls):
                return AssertionOutcome(kind, False, f"tool {target!r} was called, but no call matched args {dict(args_match)}")
        return AssertionOutcome(kind, True, f"tool {target!r} called as expected")

    if kind == "not_called_tool":
        target = str(p["name"])
        if any(tc.name == target for tc in trajectory.tool_calls):
            return AssertionOutcome(kind, False, f"forbidden tool {target!r} was called")
        return AssertionOutcome(kind, True, f"tool {target!r} was not called")

    if kind == "file_contains":
        rel_path = str(p["path"])
        pattern = str(p.get("pattern") or "")
        is_regex = bool(p.get("regex", False))
        content: str | None = trajectory.virtual_files.get(rel_path)
        if content is None:
            disk_path = Path(trajectory.working_dir) / rel_path
            if disk_path.is_file():
                content = disk_path.read_text(encoding="utf-8", errors="replace")
        if content is None:
            return AssertionOutcome(kind, False, f"file {rel_path!r} does not exist")
        matched = bool(re.search(pattern, content)) if is_regex else (pattern in content)
        if not matched:
            return AssertionOutcome(kind, False, f"file {rel_path!r} did not contain {pattern!r}")
        return AssertionOutcome(kind, True, f"file {rel_path!r} matched {pattern!r}")

    if kind == "exit_code_zero":
        cmd = p["cmd"]
        timeout_s = float(p.get("timeout_s", 30.0))
        use_shell = isinstance(cmd, str)
        try:
            proc = subprocess.run(
                cmd,
                cwd=trajectory.working_dir,
                shell=use_shell,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return AssertionOutcome(kind, False, f"command timed out after {timeout_s}s: {cmd!r}")
        if proc.returncode != 0:
            snippet = (proc.stderr or proc.stdout).strip()[:200]
            return AssertionOutcome(kind, False, f"command exited with {proc.returncode}: {snippet}")
        return AssertionOutcome(kind, True, "command exited with 0")

    if kind == "max_turns":
        limit = int(p["limit"])
        if trajectory.turns > limit:
            return AssertionOutcome(kind, False, f"turns {trajectory.turns} exceeded max_turns {limit}")
        return AssertionOutcome(kind, True, f"turns {trajectory.turns} <= {limit}")

    if kind == "max_cost_usd":
        limit_usd = float(p["limit_usd"])
        if trajectory.cost_usd > limit_usd + 1e-9:
            return AssertionOutcome(kind, False, f"cost ${trajectory.cost_usd:.4f} exceeded ${limit_usd:.4f}")
        return AssertionOutcome(kind, True, f"cost ${trajectory.cost_usd:.4f} <= ${limit_usd:.4f}")

    if kind == "output_matches":
        pattern = str(p.get("pattern") or "")
        is_regex = bool(p.get("regex", True))
        ok = bool(re.search(pattern, trajectory.output_text, re.IGNORECASE)) if is_regex else (pattern in trajectory.output_text)
        if not ok:
            return AssertionOutcome(kind, False, f"output did not match {pattern!r}")
        return AssertionOutcome(kind, True, f"output matched {pattern!r}")

    if kind == "rubric_judge":
        rubric = str(p.get("rubric") or "")
        threshold = float(p.get("threshold", 0.8))
        if judge_fn is not None:
            score, rationale = judge_fn(rubric, trajectory)
        else:
            keywords = [str(k).lower() for k in (p.get("required_keywords") or ()) if str(k).strip()]
            if not keywords:
                # Extract significant words >=5 chars from rubric for deterministic rubric check
                keywords = [w.lower() for w in re.findall(r"[A-Za-z0-9_-]{5,}", rubric)]
            if not keywords:
                score, rationale = (1.0 if trajectory.output_text.strip() else 0.0), "non-empty output check"
            else:
                haystack = trajectory.output_text.lower()
                hits = sum(1 for kw in keywords if kw in haystack)
                score = hits / len(keywords)
                rationale = f"matched {hits}/{len(keywords)} rubric terms"
        passed = score >= threshold - 1e-9
        return AssertionOutcome(kind, passed, f"rubric score {score:.2f} (threshold {threshold:.2f}): {rationale}")

    raise EvalError(f"unsupported assertion kind: {kind!r}", code="eval_assertion_unknown")


class EvalRunner(Protocol):
    """Protocol implemented by SDK agents or test harnesses to run a single eval prompt."""

    def __call__(self, case: EvalCase, *, system_prompt: str, model: str) -> TrajectoryRecord: ...


@dataclass(frozen=True)
class EvalCaseResult:
    case_id: str
    passed: bool
    outcomes: tuple[AssertionOutcome, ...]
    turns: int
    cost_usd: float
    duration_ms: float
    output_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "turns": self.turns,
            "cost_usd": round(self.cost_usd, 6),
            "duration_ms": round(self.duration_ms, 2),
            "outcomes": [o.to_dict() for o in self.outcomes],
            "output_text": self.output_text,
        }


@dataclass(frozen=True)
class EvalSuiteReport:
    suite_name: str
    system_prompt: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    total_cost_usd: float
    results: tuple[EvalCaseResult, ...]

    @property
    def passed_count(self) -> int:
        return self.passed_cases

    @property
    def failed_count(self) -> int:
        return self.total_cases - self.passed_cases

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "system_prompt": self.system_prompt,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "pass_rate": round(self.pass_rate, 4),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "results": [r.to_dict() for r in self.results],
        }


def run_eval_suite(
    suite: EvalSuite,
    runner: EvalRunner,
    *,
    system_prompt_override: str | None = None,
    judge_fn: JudgeScorerFn | None = None,
    cases_subset: Sequence[EvalCase] | None = None,
) -> EvalSuiteReport:
    """Execute `suite` (or `cases_subset`) against `runner` and compute pass rate & diagnostics."""
    effective_prompt = suite.system_prompt if system_prompt_override is None else system_prompt_override
    active_cases = tuple(cases_subset) if cases_subset is not None else suite.cases

    case_results: list[EvalCaseResult] = []
    passed_cnt = 0
    total_cost = 0.0

    for case in active_cases:
        t0 = time.monotonic()
        traj = runner(case, system_prompt=effective_prompt, model=suite.model)
        elapsed_ms = traj.duration_ms if traj.duration_ms > 0 else (time.monotonic() - t0) * 1000.0
        outcomes = tuple(evaluate_assertion(spec, traj, judge_fn=judge_fn) for spec in case.assertions)
        case_passed = all(o.passed for o in outcomes)
        if case_passed:
            passed_cnt += 1
        total_cost += traj.cost_usd
        case_results.append(
            EvalCaseResult(
                case_id=case.case_id,
                passed=case_passed,
                outcomes=outcomes,
                turns=traj.turns,
                cost_usd=traj.cost_usd,
                duration_ms=elapsed_ms,
                output_text=traj.output_text,
            )
        )

    n = len(active_cases)
    rate = (passed_cnt / n) if n > 0 else 0.0
    return EvalSuiteReport(
        suite_name=suite.name,
        system_prompt=effective_prompt,
        total_cases=n,
        passed_cases=passed_cnt,
        pass_rate=rate,
        total_cost_usd=total_cost,
        results=tuple(case_results),
    )


PromptProposerFn = Callable[[str, Sequence[EvalCaseResult], int], str]


def _default_prompt_proposer(
    current_prompt: str,
    failed_train_results: Sequence[EvalCaseResult],
    round_index: int,
) -> str:
    """Deterministic failure-driven rule synthesizer when no external LLM proposer is injected."""
    directives: list[str] = []
    for fail in failed_train_results:
        for outcome in fail.outcomes:
            if outcome.passed:
                continue
            if outcome.kind == "not_called_tool":
                directives.append(f"- Constraint: {outcome.message.replace('was called', 'MUST NOT be called')}.")
            elif outcome.kind == "called_tool":
                directives.append(f"- Requirement: Ensure required tool invocation ({outcome.message}).")
            elif outcome.kind == "max_turns":
                directives.append("- Efficiency: Complete tasks concisely within turn budget.")
            else:
                directives.append(f"- Verification ({fail.case_id}): Address failure '{outcome.message}'.")
    deduped = list(dict.fromkeys(directives))[:6]
    suffix = "\n".join([f"[Refinement Round {round_index}]", *deduped])
    return f"{current_prompt.rstrip()}\n\n{suffix}".strip()


def _partition_train_holdout(cases: Sequence[EvalCase]) -> tuple[list[EvalCase], list[EvalCase]]:
    explicit_train = [c for c in cases if c.split == "train"]
    explicit_holdout = [c for c in cases if c.split == "holdout"]
    auto_cases = [c for c in cases if c.split == "auto"]

    # Deterministic hash sort for auto split (~60% train, ~40% holdout, min 1 each when len>=2)
    ordered_auto = sorted(
        auto_cases,
        key=lambda c: hashlib.sha256(c.case_id.encode("utf-8")).hexdigest(),
    )
    train = list(explicit_train)
    holdout = list(explicit_holdout)

    for idx, c in enumerate(ordered_auto):
        if idx % 5 in (3, 4):
            holdout.append(c)
        else:
            train.append(c)

    if not holdout and len(train) >= 2:
        holdout.append(train.pop())
    if not train and len(holdout) >= 2:
        train.append(holdout.pop(0))

    return train, holdout


@dataclass(frozen=True)
class HillclimbRoundRecord:
    round_index: int
    candidate_prompt: str
    train_pass_rate: float
    holdout_pass_rate: float
    promoted: bool
    rejection_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "candidate_prompt": self.candidate_prompt,
            "train_pass_rate": round(self.train_pass_rate, 4),
            "holdout_pass_rate": round(self.holdout_pass_rate, 4),
            "promoted": self.promoted,
            "rejection_reason": self.rejection_reason,
        }


@dataclass(frozen=True)
class HillclimbSummary:
    initial_prompt: str
    best_prompt: str
    baseline_train_pass_rate: float
    baseline_holdout_pass_rate: float
    final_train_pass_rate: float
    final_holdout_pass_rate: float
    rounds: tuple[HillclimbRoundRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_prompt": self.initial_prompt,
            "best_prompt": self.best_prompt,
            "baseline_train_pass_rate": round(self.baseline_train_pass_rate, 4),
            "baseline_holdout_pass_rate": round(self.baseline_holdout_pass_rate, 4),
            "final_train_pass_rate": round(self.final_train_pass_rate, 4),
            "final_holdout_pass_rate": round(self.final_holdout_pass_rate, 4),
            "rounds": [r.to_dict() for r in self.rounds],
        }


def hillclimb_eval_suite(
    suite: EvalSuite,
    runner: EvalRunner,
    *,
    rounds: int = 3,
    proposer_fn: PromptProposerFn | None = None,
    judge_fn: JudgeScorerFn | None = None,
) -> HillclimbSummary:
    """Iteratively propose prompt refinements and promote ONLY candidates that strictly improve holdout without regressions."""
    if rounds < 1:
        raise EvalError("hillclimb rounds must be >= 1", code="eval_hillclimb_invalid_rounds")
    if len(suite.cases) < 2:
        raise EvalError(
            "hillclimb requires at least 2 cases for disjoint train/holdout split",
            code="eval_hillclimb_insufficient_cases",
        )

    train_cases, holdout_cases = _partition_train_holdout(suite.cases)
    propose = proposer_fn or _default_prompt_proposer

    best_prompt = suite.system_prompt
    best_train = run_eval_suite(suite, runner, system_prompt_override=best_prompt, judge_fn=judge_fn, cases_subset=train_cases)
    best_holdout = run_eval_suite(suite, runner, system_prompt_override=best_prompt, judge_fn=judge_fn, cases_subset=holdout_cases)

    baseline_train_rate = best_train.pass_rate
    baseline_holdout_rate = best_holdout.pass_rate
    best_passing_holdout_ids = {r.case_id for r in best_holdout.results if r.passed}

    history: list[HillclimbRoundRecord] = []

    for r_idx in range(1, rounds + 1):
        failed_train = [r for r in best_train.results if not r.passed]
        if not failed_train and best_holdout.pass_rate >= 1.0 - 1e-9:
            break

        candidate_prompt = propose(best_prompt, failed_train or list(best_train.results), r_idx)
        if candidate_prompt.strip() == best_prompt.strip():
            history.append(
                HillclimbRoundRecord(
                    round_index=r_idx,
                    candidate_prompt=candidate_prompt,
                    train_pass_rate=best_train.pass_rate,
                    holdout_pass_rate=best_holdout.pass_rate,
                    promoted=False,
                    rejection_reason="proposer returned unchanged prompt",
                )
            )
            continue

        cand_train = run_eval_suite(suite, runner, system_prompt_override=candidate_prompt, judge_fn=judge_fn, cases_subset=train_cases)
        cand_holdout = run_eval_suite(suite, runner, system_prompt_override=candidate_prompt, judge_fn=judge_fn, cases_subset=holdout_cases)
        cand_passing_holdout_ids = {r.case_id for r in cand_holdout.results if r.passed}

        regressed_ids = sorted(best_passing_holdout_ids - cand_passing_holdout_ids)
        if regressed_ids:
            history.append(
                HillclimbRoundRecord(
                    round_index=r_idx,
                    candidate_prompt=candidate_prompt,
                    train_pass_rate=cand_train.pass_rate,
                    holdout_pass_rate=cand_holdout.pass_rate,
                    promoted=False,
                    rejection_reason=f"regression on holdout cases: {regressed_ids}",
                )
            )
            continue

        if cand_holdout.pass_rate <= best_holdout.pass_rate + 1e-9:
            history.append(
                HillclimbRoundRecord(
                    round_index=r_idx,
                    candidate_prompt=candidate_prompt,
                    train_pass_rate=cand_train.pass_rate,
                    holdout_pass_rate=cand_holdout.pass_rate,
                    promoted=False,
                    rejection_reason=(
                        f"holdout pass rate {cand_holdout.pass_rate:.2%} did not strictly improve "
                        f"over {best_holdout.pass_rate:.2%}"
                    ),
                )
            )
            continue

        best_prompt = candidate_prompt
        best_train = cand_train
        best_holdout = cand_holdout
        best_passing_holdout_ids = cand_passing_holdout_ids
        history.append(
            HillclimbRoundRecord(
                round_index=r_idx,
                candidate_prompt=candidate_prompt,
                train_pass_rate=cand_train.pass_rate,
                holdout_pass_rate=cand_holdout.pass_rate,
                promoted=True,
            )
        )

    return HillclimbSummary(
        initial_prompt=suite.system_prompt,
        best_prompt=best_prompt,
        baseline_train_pass_rate=baseline_train_rate,
        baseline_holdout_pass_rate=baseline_holdout_rate,
        final_train_pass_rate=best_train.pass_rate,
        final_holdout_pass_rate=best_holdout.pass_rate,
        rounds=tuple(history),
    )


def _parse_assertion_dict(raw: Mapping[str, Any]) -> AssertionSpec:
    kind = str(raw.get("kind") or raw.get("type") or "").strip()
    if kind == "called_tool":
        return called_tool(str(raw["name"]), raw.get("args_match"))
    if kind == "not_called_tool":
        return not_called_tool(str(raw["name"]))
    if kind == "file_contains":
        return file_contains(str(raw["path"]), str(raw.get("pattern") or ""), regex=bool(raw.get("regex", False)))
    if kind == "exit_code_zero":
        return exit_code_zero(raw["cmd"], timeout_s=float(raw.get("timeout_s", 30.0)))
    if kind == "max_turns":
        return max_turns(int(raw.get("limit") or raw.get("n") or 1))
    if kind == "max_cost_usd":
        return max_cost_usd(float(raw.get("limit_usd") if "limit_usd" in raw else raw["x"]))
    if kind == "output_matches":
        return output_matches(str(raw.get("pattern") or ""), regex=bool(raw.get("regex", True)))
    if kind == "rubric_judge":
        return rubric_judge(
            str(raw.get("rubric") or ""),
            required_keywords=tuple(raw.get("required_keywords") or ()),
            threshold=float(raw.get("threshold", 0.8)),
        )
    raise EvalError(f"unknown assertion kind in spec: {kind!r}", code="eval_assertion_unknown")


def _parse_case_dict(raw: Mapping[str, Any], index: int) -> EvalCase:
    case_id = str(raw.get("id") or raw.get("case_id") or f"case_{index + 1}").strip()
    prompt = str(raw.get("prompt") or "").strip()
    if not prompt:
        raise EvalError(f"case {case_id!r} missing non-empty prompt", code="eval_case_prompt_empty")
    raw_assertions = raw.get("assertions") or ()
    assertions = tuple(
        a if isinstance(a, AssertionSpec) else _parse_assertion_dict(a)
        for a in raw_assertions
    )
    split_raw = str(raw.get("split") or "auto").strip().lower()
    if split_raw not in ("train", "holdout", "auto"):
        raise EvalError(f"invalid split {split_raw!r} on case {case_id!r}", code="eval_case_split_invalid")
    split_lit: Literal["train", "holdout", "auto"] = (
        "train" if split_raw == "train" else ("holdout" if split_raw == "holdout" else "auto")
    )
    return EvalCase(
        case_id=case_id,
        prompt=prompt,
        assertions=assertions,
        split=split_lit,
        metadata=dict(raw.get("metadata") or {}),
    )


def load_eval_suite(spec_path: str | Path) -> EvalSuite:
    """Load an `EvalSuite` from a `.json` or `.yaml`/`.yml` file."""
    path = Path(spec_path).resolve()
    if not path.is_file():
        raise EvalError(f"eval spec file not found: {path}", code="eval_spec_not_found")
    raw_text = path.read_text(encoding="utf-8")
    try:
        if path.suffix.lower() == ".json":
            data = json.loads(raw_text)
        else:
            try:
                import yaml
            except ModuleNotFoundError as exc:
                raise EvalError(
                    "PyYAML is required to load .yaml/.yml eval specs (or use .json).",
                    code="eval_yaml_unavailable",
                ) from exc
            try:
                data = yaml.safe_load(raw_text)
            except yaml.YAMLError as exc:
                raise EvalError(f"invalid eval spec syntax in {path}: {exc}", code="eval_spec_parse_error") from exc
    except json.JSONDecodeError as exc:
        raise EvalError(f"invalid eval spec syntax in {path}: {exc}", code="eval_spec_parse_error") from exc

    if not isinstance(data, Mapping):
        raise EvalError("eval spec root must be an object/mapping", code="eval_spec_invalid_root")

    return define_eval(
        name=str(data.get("name") or path.stem),
        cases=list(data.get("cases") or ()),
        system_prompt=str(data.get("system_prompt") or ""),
        model=str(data.get("model") or ""),
    )


def run_eval_cli(
    argv: Sequence[str],
    *,
    runner: EvalRunner,
    proposer_fn: PromptProposerFn | None = None,
) -> dict[str, Any]:
    """CLI handler ready to mount as `codna eval <spec_file> [--hillclimb] [--rounds N]`."""
    parser = argparse.ArgumentParser(prog="codna eval", add_help=False)
    parser.add_argument("spec_path")
    parser.add_argument("--hillclimb", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    ns = parser.parse_args(list(argv))

    suite = load_eval_suite(ns.spec_path)
    if ns.hillclimb:
        summary = hillclimb_eval_suite(
            suite,
            runner,
            rounds=ns.rounds,
            proposer_fn=proposer_fn,
        )
        return {"mode": "hillclimb", "summary": summary.to_dict()}

    report = run_eval_suite(suite, runner)
    return {"mode": "eval", "report": report.to_dict()}

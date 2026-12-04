"""Multi-SCM Code Review REST Adapters (GitLab, Bitbucket Cloud, Azure DevOps, and GitHub).

Provides clean, typed, stdlib-`urllib` REST clients with explicit timeouts, bounded exponential
backoff retries, no-redirect credential protection, and structured `ScmAdapterError` payloads:

1. **GitLab Merge Requests** (`GitLabMergeRequestClient`):
   - Inline diff discussions & summary notes via `POST /api/v4/projects/:id/merge_requests/:iid/discussions`
   - Commit pipeline check statuses via `POST /api/v4/projects/:id/statuses/:sha`
2. **Bitbucket Cloud Pull Requests** (`BitbucketPullRequestClient`):
   - Inline file/line comments & summary comments via `POST /2.0/repositories/:ws/:slug/pullrequests/:id/comments`
   - Commit build statuses via `POST /2.0/repositories/:ws/:slug/commit/:sha/statuses/build`
3. **Azure DevOps Pull Requests** (`AzureDevOpsPullRequestClient`):
   - Review comment threads (`rightFileStart`/`rightFileEnd`) via
     `POST /{org}/{project}/_apis/git/repositories/{repo}/pullRequests/{id}/threads?api-version=7.1`
   - PR status checks via
     `POST /{org}/{project}/_apis/git/repositories/{repo}/pullRequests/{id}/statuses?api-version=7.1`
4. **GitHub Pull Requests** (`GitHubPullRequestClient`):
   - Unified review batch (`POST /repos/:owner/:repo/pulls/:number/reviews`) and commit status
     (`POST /repos/:owner/:repo/statuses/:sha`) implementing the same `ScmReviewAdapter` protocol.
"""
from __future__ import annotations

import base64
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Final, Literal, Mapping, Protocol, Sequence

__all__ = [
    "AzureDevOpsPullRequestClient",
    "BitbucketPullRequestClient",
    "CheckRunState",
    "GitHubPullRequestClient",
    "GitLabMergeRequestClient",
    "InlineReviewComment",
    "PostedCheckStatus",
    "PostedReviewSummary",
    "ScmAdapterError",
    "ScmProvider",
    "ScmReviewAdapter",
    "build_azure_devops_thread_payload",
    "build_bitbucket_comment_payload",
    "build_gitlab_discussion_payload",
    "comment_fingerprint",
    "embed_fingerprint_marker",
    "extract_fingerprint_markers",
]

ScmProvider = Literal["github", "gitlab", "bitbucket", "azure_devops"]
CheckRunState = Literal["pending", "running", "success", "failed"]

DEFAULT_TIMEOUT_S: Final = 20.0
DEFAULT_MAX_RETRIES: Final = 2
DEFAULT_BACKOFF_S: Final = 0.25
ADO_API_VERSION: Final = "7.1"


class ScmAdapterError(RuntimeError):
    """Structured error raised on invalid inputs or SCM REST failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        provider: str,
        status: int | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.provider = provider
        self.status = status
        self.details: dict[str, Any] = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": str(self),
                "details": {
                    "provider": self.provider,
                    **({"status": self.status} if self.status is not None else {}),
                    **self.details,
                },
            }
        }


@dataclass(frozen=True)
class InlineReviewComment:
    path: str
    line: int
    body: str
    severity: Literal["high", "medium", "low"] = "medium"
    old_line: int | None = None
    side: Literal["RIGHT", "LEFT"] = "RIGHT"
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if not self.path or not self.path.strip():
            raise ValueError("InlineReviewComment.path must not be empty")
        if self.line < 1:
            raise ValueError("InlineReviewComment.line must be >= 1")
        if not self.body or not self.body.strip():
            raise ValueError("InlineReviewComment.body must not be empty")

    def effective_fingerprint(self) -> str:
        return self.fingerprint or comment_fingerprint(self.path, self.line, self.body)


@dataclass(frozen=True)
class PostedReviewSummary:
    provider: ScmProvider
    posted_inline: int
    skipped_duplicates: int
    summary_id: str
    inline_ids: tuple[str, ...] = ()
    raw_responses: tuple[dict[str, Any], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PostedCheckStatus:
    provider: ScmProvider
    state: CheckRunState
    status_id: str
    target_url: str = ""


class ScmReviewAdapter(Protocol):
    provider: ScmProvider

    def post_review(
        self,
        *,
        summary_markdown: str,
        comments: Sequence[InlineReviewComment],
        base_sha: str,
        head_sha: str,
        start_sha: str | None = None,
    ) -> PostedReviewSummary: ...

    def post_commit_status(
        self,
        *,
        sha: str,
        state: CheckRunState,
        name: str = "codna/review",
        description: str = "",
        target_url: str = "",
    ) -> PostedCheckStatus: ...


def comment_fingerprint(path: str, line: int, body: str) -> str:
    norm_path = path.strip().lstrip("/")
    norm_body = " ".join(body.strip().split())
    digest = hashlib.sha256(f"{norm_path}:{line}:{norm_body}".encode("utf-8")).hexdigest()
    return digest[:16]


def embed_fingerprint_marker(body: str, fp: str) -> str:
    marker = f"<!-- codna:review:fp={fp} -->"
    if marker in body:
        return body
    return f"{body.rstrip()}\n\n{marker}"


def extract_fingerprint_markers(texts: Sequence[str]) -> set[str]:
    found: set[str] = set()
    prefix = "<!-- codna:review:fp="
    for text in texts:
        idx = 0
        while True:
            pos = text.find(prefix, idx)
            if pos < 0:
                break
            start = pos + len(prefix)
            end = text.find("-->", start)
            if end < 0:
                break
            token = text[start:end].strip()
            if token:
                found.add(token)
            idx = end + 3
    return found


def _validate_api_base(base_url: str, *, provider: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("https", "http") or not host:
        raise ScmAdapterError(
            f"invalid {provider} API base URL: {base_url!r}",
            code="scm_base_url_invalid",
            provider=provider,
        )
    if scheme == "http" and host not in ("127.0.0.1", "localhost", "::1"):
        raise ScmAdapterError(
            f"{provider} API base URL must use HTTPS for non-loopback hosts: {base_url!r}",
            code="scm_tls_required",
            provider=provider,
        )
    if parsed.username or parsed.password:
        raise ScmAdapterError(
            f"{provider} API base URL must not contain embedded credentials.",
            code="scm_embedded_credentials_forbidden",
            provider=provider,
        )
    return cleaned


class _NoRedirectOpener(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ARG002
        raise urllib.error.HTTPError(req.full_url, code, f"SCM redirect refused: {msg}", headers, fp)


HttpTransport = Callable[[urllib.request.Request, float], tuple[int, bytes]]


def _default_scm_transport(request: urllib.request.Request, timeout_s: float) -> tuple[int, bytes]:
    opener = urllib.request.build_opener(_NoRedirectOpener())
    with opener.open(request, timeout=timeout_s) as resp:
        return int(getattr(resp, "status", 200)), resp.read()


class _BaseJsonRestClient:
    provider: ScmProvider

    def __init__(
        self,
        *,
        base_url: str,
        auth_headers: Mapping[str, str],
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_s: float = DEFAULT_BACKOFF_S,
        sleeper: Callable[[float], None] = time.sleep,
        transport: HttpTransport | None = None,
    ) -> None:
        self._base_url = _validate_api_base(base_url, provider=self.provider)
        self._auth_headers = dict(auth_headers)
        self._timeout_s = float(timeout_s)
        self._max_retries = max(0, int(max_retries))
        self._backoff_s = max(0.0, float(backoff_s))
        self._sleeper = sleeper
        self._transport = transport or _default_scm_transport

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        query: Mapping[str, str] | None = None,
    ) -> Any:
        url = f"{self._base_url}{path}"
        if query:
            qs = urllib.parse.urlencode(sorted(query.items()))
            url = f"{url}{'&' if '?' in url else '?'}{qs}"

        body_bytes = (
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            if payload is not None
            else None
        )
        headers: dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": "codna-scm-adapter/1.0",
            **self._auth_headers,
        }
        if body_bytes is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"

        last_status: int | None = None
        last_message = ""
        total_attempts = self._max_retries + 1

        for attempt in range(total_attempts):
            req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method.upper())
            try:
                status, resp_bytes = self._transport(req, self._timeout_s)
                if 200 <= status < 300:
                    if not resp_bytes:
                        return {}
                    try:
                        return json.loads(resp_bytes.decode("utf-8"))
                    except json.JSONDecodeError as exc:
                        raise ScmAdapterError(
                            f"{self.provider} returned malformed JSON (HTTP {status})",
                            code="scm_response_invalid_json",
                            provider=self.provider,
                            status=status,
                        ) from exc
                last_status = status
                last_message = resp_bytes.decode("utf-8", errors="replace")[:300]
                retryable = status in (408, 429) or status >= 500
            except urllib.error.HTTPError as exc:
                last_status = exc.code
                try:
                    raw_err = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:  # noqa: BLE001
                    raw_err = str(exc)
                last_message = raw_err
                retryable = exc.code in (408, 429) or exc.code >= 500
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_status = None
                last_message = str(exc)
                retryable = True

            if not retryable or attempt + 1 >= total_attempts:
                break
            delay = self._backoff_s * (2**attempt)
            if delay > 0:
                self._sleeper(delay)

        raise ScmAdapterError(
            f"{self.provider} API {method.upper()} {path} failed: {last_message}".strip(),
            code="scm_http_error" if last_status is not None else "scm_transport_error",
            provider=self.provider,
            status=last_status,
            details={"method": method.upper(), "path": path},
        )


# -- 1. GitLab Merge Requests (`/api/v4/projects/:id/merge_requests/:iid/discussions`) ----------


def build_gitlab_discussion_payload(
    comment: InlineReviewComment,
    *,
    base_sha: str,
    head_sha: str,
    start_sha: str | None = None,
) -> dict[str, Any]:
    fp = comment.effective_fingerprint()
    norm_path = comment.path.lstrip("/")
    position: dict[str, Any] = {
        "position_type": "text",
        "base_sha": base_sha,
        "start_sha": start_sha or base_sha,
        "head_sha": head_sha,
        "old_path": norm_path,
        "new_path": norm_path,
    }
    if comment.side == "LEFT":
        position["old_line"] = comment.old_line or comment.line
    else:
        position["new_line"] = comment.line
        if comment.old_line is not None:
            position["old_line"] = comment.old_line
    return {
        "body": embed_fingerprint_marker(comment.body, fp),
        "position": position,
    }


class GitLabMergeRequestClient(_BaseJsonRestClient):
    provider: ScmProvider = "gitlab"

    def __init__(
        self,
        *,
        project_id: str | int,
        mr_iid: int,
        token: str,
        base_url: str = "https://gitlab.com/api/v4",
        use_bearer: bool = False,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_s: float = DEFAULT_BACKOFF_S,
        sleeper: Callable[[float], None] = time.sleep,
        transport: HttpTransport | None = None,
    ) -> None:
        if not token or not token.strip():
            raise ScmAdapterError("GitLab token is required.", code="scm_token_missing", provider="gitlab")
        if mr_iid < 1:
            raise ScmAdapterError("GitLab mr_iid must be >= 1.", code="scm_mr_invalid", provider="gitlab")
        auth = (
            {"Authorization": f"Bearer {token.strip()}"}
            if use_bearer
            else {"PRIVATE-TOKEN": token.strip()}
        )
        super().__init__(
            base_url=base_url,
            auth_headers=auth,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_s=backoff_s,
            sleeper=sleeper,
            transport=transport,
        )
        self._encoded_project = urllib.parse.quote(str(project_id), safe="")
        self._mr_iid = int(mr_iid)

    def list_existing_fingerprints(self) -> set[str]:
        path = f"/projects/{self._encoded_project}/merge_requests/{self._mr_iid}/discussions"
        data = self._request_json("GET", path, query={"per_page": "100"})
        bodies: list[str] = []
        if isinstance(data, list):
            for disc in data:
                if isinstance(disc, Mapping):
                    for note in disc.get("notes") or []:
                        if isinstance(note, Mapping) and isinstance(note.get("body"), str):
                            bodies.append(note["body"])
        return extract_fingerprint_markers(bodies)

    def post_review(
        self,
        *,
        summary_markdown: str,
        comments: Sequence[InlineReviewComment],
        base_sha: str,
        head_sha: str,
        start_sha: str | None = None,
    ) -> PostedReviewSummary:
        existing = self.list_existing_fingerprints()
        disc_path = f"/projects/{self._encoded_project}/merge_requests/{self._mr_iid}/discussions"
        notes_path = f"/projects/{self._encoded_project}/merge_requests/{self._mr_iid}/notes"

        inline_ids: list[str] = []
        raw_resps: list[dict[str, Any]] = []
        skipped = 0

        for comment in comments:
            fp = comment.effective_fingerprint()
            if fp in existing:
                skipped += 1
                continue
            payload = build_gitlab_discussion_payload(
                comment,
                base_sha=base_sha,
                head_sha=head_sha,
                start_sha=start_sha,
            )
            resp = self._request_json("POST", disc_path, payload=payload)
            if isinstance(resp, dict):
                raw_resps.append(resp)
                inline_ids.append(str(resp.get("id") or ""))
            existing.add(fp)

        summary_resp = self._request_json("POST", notes_path, payload={"body": summary_markdown})
        summary_id = str(summary_resp.get("id") or "") if isinstance(summary_resp, Mapping) else ""
        if isinstance(summary_resp, dict):
            raw_resps.append(summary_resp)

        return PostedReviewSummary(
            provider="gitlab",
            posted_inline=len(inline_ids),
            skipped_duplicates=skipped,
            summary_id=summary_id,
            inline_ids=tuple(inline_ids),
            raw_responses=tuple(raw_resps),
        )

    def post_commit_status(
        self,
        *,
        sha: str,
        state: CheckRunState,
        name: str = "codna/review",
        description: str = "",
        target_url: str = "",
    ) -> PostedCheckStatus:
        state_map: dict[CheckRunState, str] = {
            "pending": "pending",
            "running": "running",
            "success": "success",
            "failed": "failed",
        }
        gl_state = state_map[state]
        payload: dict[str, Any] = {
            "state": gl_state,
            "name": name,
        }
        if description:
            payload["description"] = description[:255]
        if target_url:
            payload["target_url"] = target_url

        encoded_sha = urllib.parse.quote(sha.strip(), safe="")
        resp = self._request_json(
            "POST",
            f"/projects/{self._encoded_project}/statuses/{encoded_sha}",
            payload=payload,
        )
        status_id = str(resp.get("id") or "") if isinstance(resp, Mapping) else ""
        return PostedCheckStatus(
            provider="gitlab",
            state=state,
            status_id=status_id,
            target_url=target_url,
        )


# -- 2. Bitbucket Cloud Pull Requests (`/2.0/repositories/:ws/:slug/pullrequests/:id/comments`) -


def build_bitbucket_comment_payload(comment: InlineReviewComment) -> dict[str, Any]:
    fp = comment.effective_fingerprint()
    inline: dict[str, Any] = {"path": comment.path.lstrip("/")}
    if comment.side == "LEFT":
        inline["from"] = comment.old_line or comment.line
    else:
        inline["to"] = comment.line
    return {
        "content": {"raw": embed_fingerprint_marker(comment.body, fp)},
        "inline": inline,
    }


class BitbucketPullRequestClient(_BaseJsonRestClient):
    provider: ScmProvider = "bitbucket"

    def __init__(
        self,
        *,
        workspace: str,
        repo_slug: str,
        pr_id: int,
        token: str,
        username: str | None = None,
        base_url: str = "https://api.bitbucket.org/2.0",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_s: float = DEFAULT_BACKOFF_S,
        sleeper: Callable[[float], None] = time.sleep,
        transport: HttpTransport | None = None,
    ) -> None:
        if not token or not token.strip():
            raise ScmAdapterError(
                "Bitbucket token/app-password is required.",
                code="scm_token_missing",
                provider="bitbucket",
            )
        if pr_id < 1:
            raise ScmAdapterError("Bitbucket pr_id must be >= 1.", code="scm_pr_invalid", provider="bitbucket")
        if username:
            basic = base64.b64encode(f"{username}:{token.strip()}".encode("utf-8")).decode("ascii")
            auth = {"Authorization": f"Basic {basic}"}
        else:
            auth = {"Authorization": f"Bearer {token.strip()}"}

        super().__init__(
            base_url=base_url,
            auth_headers=auth,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_s=backoff_s,
            sleeper=sleeper,
            transport=transport,
        )
        self._ws = urllib.parse.quote(workspace.strip(), safe="")
        self._slug = urllib.parse.quote(repo_slug.strip(), safe="")
        self._pr_id = int(pr_id)

    def list_existing_fingerprints(self) -> set[str]:
        path = f"/repositories/{self._ws}/{self._slug}/pullrequests/{self._pr_id}/comments"
        data = self._request_json("GET", path, query={"pagelen": "100"})
        bodies: list[str] = []
        if isinstance(data, Mapping):
            for item in data.get("values") or []:
                if isinstance(item, Mapping):
                    content = item.get("content")
                    if isinstance(content, Mapping) and isinstance(content.get("raw"), str):
                        bodies.append(content["raw"])
        return extract_fingerprint_markers(bodies)

    def post_review(
        self,
        *,
        summary_markdown: str,
        comments: Sequence[InlineReviewComment],
        base_sha: str,  # noqa: ARG002 - Bitbucket anchors PR comments automatically on PR diff
        head_sha: str,  # noqa: ARG002
        start_sha: str | None = None,  # noqa: ARG002
    ) -> PostedReviewSummary:
        existing = self.list_existing_fingerprints()
        comments_path = f"/repositories/{self._ws}/{self._slug}/pullrequests/{self._pr_id}/comments"
        inline_ids: list[str] = []
        raw_resps: list[dict[str, Any]] = []
        skipped = 0

        for comment in comments:
            fp = comment.effective_fingerprint()
            if fp in existing:
                skipped += 1
                continue
            payload = build_bitbucket_comment_payload(comment)
            resp = self._request_json("POST", comments_path, payload=payload)
            if isinstance(resp, dict):
                raw_resps.append(resp)
                inline_ids.append(str(resp.get("id") or ""))
            existing.add(fp)

        summary_resp = self._request_json(
            "POST",
            comments_path,
            payload={"content": {"raw": summary_markdown}},
        )
        summary_id = str(summary_resp.get("id") or "") if isinstance(summary_resp, Mapping) else ""
        if isinstance(summary_resp, dict):
            raw_resps.append(summary_resp)

        return PostedReviewSummary(
            provider="bitbucket",
            posted_inline=len(inline_ids),
            skipped_duplicates=skipped,
            summary_id=summary_id,
            inline_ids=tuple(inline_ids),
            raw_responses=tuple(raw_resps),
        )

    def post_commit_status(
        self,
        *,
        sha: str,
        state: CheckRunState,
        name: str = "codna/review",
        description: str = "",
        target_url: str = "https://codna.ai",
    ) -> PostedCheckStatus:
        state_map: dict[CheckRunState, str] = {
            "pending": "INPROGRESS",
            "running": "INPROGRESS",
            "success": "SUCCESSFUL",
            "failed": "FAILED",
        }
        key = name.upper().replace("/", "-")[:40]
        payload: dict[str, Any] = {
            "key": key,
            "name": name,
            "state": state_map[state],
            "url": target_url or "https://codna.ai",
        }
        if description:
            payload["description"] = description[:255]

        encoded_sha = urllib.parse.quote(sha.strip(), safe="")
        resp = self._request_json(
            "POST",
            f"/repositories/{self._ws}/{self._slug}/commit/{encoded_sha}/statuses/build",
            payload=payload,
        )
        status_id = str(resp.get("uuid") or resp.get("key") or key) if isinstance(resp, Mapping) else key
        return PostedCheckStatus(
            provider="bitbucket",
            state=state,
            status_id=status_id,
            target_url=payload["url"],
        )


# -- 3. Azure DevOps Pull Requests (`/_apis/git/repositories/:repo/pullRequests/:id/threads`) ---


def build_azure_devops_thread_payload(comment: InlineReviewComment) -> dict[str, Any]:
    fp = comment.effective_fingerprint()
    ado_path = "/" + comment.path.lstrip("/")
    thread_context: dict[str, Any] = {"filePath": ado_path}
    if comment.side == "LEFT":
        ln = comment.old_line or comment.line
        thread_context["leftFileStart"] = {"line": ln, "offset": 1}
        thread_context["leftFileEnd"] = {"line": ln, "offset": 1}
    else:
        thread_context["rightFileStart"] = {"line": comment.line, "offset": 1}
        thread_context["rightFileEnd"] = {"line": comment.line, "offset": 1}

    return {
        "comments": [
            {
                "parentCommentId": 0,
                "content": embed_fingerprint_marker(comment.body, fp),
                "commentType": 1,
            }
        ],
        "status": 1,  # active
        "threadContext": thread_context,
    }


class AzureDevOpsPullRequestClient(_BaseJsonRestClient):
    provider: ScmProvider = "azure_devops"

    def __init__(
        self,
        *,
        organization: str,
        project: str,
        repository: str,
        pr_id: int,
        pat_or_bearer: str,
        use_bearer: bool = False,
        base_url: str = "https://dev.azure.com",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_s: float = DEFAULT_BACKOFF_S,
        sleeper: Callable[[float], None] = time.sleep,
        transport: HttpTransport | None = None,
    ) -> None:
        if not pat_or_bearer or not pat_or_bearer.strip():
            raise ScmAdapterError(
                "Azure DevOps token/PAT is required.",
                code="scm_token_missing",
                provider="azure_devops",
            )
        if pr_id < 1:
            raise ScmAdapterError(
                "Azure DevOps pr_id must be >= 1.",
                code="scm_pr_invalid",
                provider="azure_devops",
            )
        if use_bearer:
            auth = {"Authorization": f"Bearer {pat_or_bearer.strip()}"}
        else:
            basic = base64.b64encode(f":{pat_or_bearer.strip()}".encode("utf-8")).decode("ascii")
            auth = {"Authorization": f"Basic {basic}"}

        super().__init__(
            base_url=base_url,
            auth_headers=auth,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_s=backoff_s,
            sleeper=sleeper,
            transport=transport,
        )
        self._org = urllib.parse.quote(organization.strip(), safe="")
        self._proj = urllib.parse.quote(project.strip(), safe="")
        self._repo = urllib.parse.quote(repository.strip(), safe="")
        self._pr_id = int(pr_id)

    def _pr_base_path(self) -> str:
        return f"/{self._org}/{self._proj}/_apis/git/repositories/{self._repo}/pullRequests/{self._pr_id}"

    def list_existing_fingerprints(self) -> set[str]:
        data = self._request_json(
            "GET",
            f"{self._pr_base_path()}/threads",
            query={"api-version": ADO_API_VERSION},
        )
        bodies: list[str] = []
        if isinstance(data, Mapping):
            for thread in data.get("value") or []:
                if isinstance(thread, Mapping):
                    for cm in thread.get("comments") or []:
                        if isinstance(cm, Mapping) and isinstance(cm.get("content"), str):
                            bodies.append(cm["content"])
        return extract_fingerprint_markers(bodies)

    def post_review(
        self,
        *,
        summary_markdown: str,
        comments: Sequence[InlineReviewComment],
        base_sha: str,  # noqa: ARG002
        head_sha: str,  # noqa: ARG002
        start_sha: str | None = None,  # noqa: ARG002
    ) -> PostedReviewSummary:
        existing = self.list_existing_fingerprints()
        threads_path = f"{self._pr_base_path()}/threads"
        inline_ids: list[str] = []
        raw_resps: list[dict[str, Any]] = []
        skipped = 0

        for comment in comments:
            fp = comment.effective_fingerprint()
            if fp in existing:
                skipped += 1
                continue
            payload = build_azure_devops_thread_payload(comment)
            resp = self._request_json(
                "POST",
                threads_path,
                payload=payload,
                query={"api-version": ADO_API_VERSION},
            )
            if isinstance(resp, dict):
                raw_resps.append(resp)
                inline_ids.append(str(resp.get("id") or ""))
            existing.add(fp)

        summary_payload = {
            "comments": [
                {
                    "parentCommentId": 0,
                    "content": summary_markdown,
                    "commentType": 1,
                }
            ],
            "status": 1,
        }
        summary_resp = self._request_json(
            "POST",
            threads_path,
            payload=summary_payload,
            query={"api-version": ADO_API_VERSION},
        )
        summary_id = str(summary_resp.get("id") or "") if isinstance(summary_resp, Mapping) else ""
        if isinstance(summary_resp, dict):
            raw_resps.append(summary_resp)

        return PostedReviewSummary(
            provider="azure_devops",
            posted_inline=len(inline_ids),
            skipped_duplicates=skipped,
            summary_id=summary_id,
            inline_ids=tuple(inline_ids),
            raw_responses=tuple(raw_resps),
        )

    def post_commit_status(
        self,
        *,
        sha: str,  # noqa: ARG002 - ADO PR statuses attach directly to the PR resource
        state: CheckRunState,
        name: str = "codna/review",
        description: str = "",
        target_url: str = "",
    ) -> PostedCheckStatus:
        state_map: dict[CheckRunState, str] = {
            "pending": "pending",
            "running": "pending",
            "success": "succeeded",
            "failed": "failed",
        }
        genre, status_name = ("codna", name)
        if "/" in name:
            genre, status_name = name.split("/", 1)
        payload: dict[str, Any] = {
            "state": state_map[state],
            "description": (description or f"Codna review: {state}")[:400],
            "context": {
                "genre": genre,
                "name": status_name,
            },
        }
        if target_url:
            payload["targetUrl"] = target_url

        resp = self._request_json(
            "POST",
            f"{self._pr_base_path()}/statuses",
            payload=payload,
            query={"api-version": ADO_API_VERSION},
        )
        status_id = str(resp.get("id") or "") if isinstance(resp, Mapping) else ""
        return PostedCheckStatus(
            provider="azure_devops",
            state=state,
            status_id=status_id,
            target_url=target_url,
        )


# -- 4. GitHub Pull Requests (`ScmReviewAdapter` companion) -------------------------------------


class GitHubPullRequestClient(_BaseJsonRestClient):
    provider: ScmProvider = "github"

    def __init__(
        self,
        *,
        owner: str,
        repo: str,
        pr_number: int,
        token: str,
        base_url: str = "https://api.github.com",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_s: float = DEFAULT_BACKOFF_S,
        sleeper: Callable[[float], None] = time.sleep,
        transport: HttpTransport | None = None,
    ) -> None:
        if not token or not token.strip():
            raise ScmAdapterError("GitHub token is required.", code="scm_token_missing", provider="github")
        if pr_number < 1:
            raise ScmAdapterError("GitHub pr_number must be >= 1.", code="scm_pr_invalid", provider="github")
        super().__init__(
            base_url=base_url,
            auth_headers={
                "Authorization": f"Bearer {token.strip()}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_s=backoff_s,
            sleeper=sleeper,
            transport=transport,
        )
        self._owner = urllib.parse.quote(owner.strip(), safe="")
        self._repo = urllib.parse.quote(repo.strip(), safe="")
        self._pr_number = int(pr_number)

    def list_existing_fingerprints(self) -> set[str]:
        path = f"/repos/{self._owner}/{self._repo}/pulls/{self._pr_number}/comments"
        data = self._request_json("GET", path, query={"per_page": "100"})
        bodies = [
            item["body"]
            for item in (data if isinstance(data, list) else [])
            if isinstance(item, Mapping) and isinstance(item.get("body"), str)
        ]
        return extract_fingerprint_markers(bodies)

    def post_review(
        self,
        *,
        summary_markdown: str,
        comments: Sequence[InlineReviewComment],
        base_sha: str,  # noqa: ARG002
        head_sha: str,
        start_sha: str | None = None,  # noqa: ARG002
    ) -> PostedReviewSummary:
        existing = self.list_existing_fingerprints()
        gh_comments: list[dict[str, Any]] = []
        skipped = 0
        for cm in comments:
            fp = cm.effective_fingerprint()
            if fp in existing:
                skipped += 1
                continue
            gh_comments.append(
                {
                    "path": cm.path.lstrip("/"),
                    "line": cm.line,
                    "side": cm.side,
                    "body": embed_fingerprint_marker(cm.body, fp),
                }
            )
            existing.add(fp)

        has_blocking = any(cm.severity in ("high", "medium") for cm in comments)
        event = "COMMENT" if has_blocking else "APPROVE"
        payload = {"commit_id": head_sha, "body": summary_markdown, "event": event, "comments": gh_comments}
        resp = self._request_json("POST", f"/repos/{self._owner}/{self._repo}/pulls/{self._pr_number}/reviews", payload=payload)
        review_id = str(resp.get("id") or "") if isinstance(resp, Mapping) else ""
        return PostedReviewSummary(
            provider="github",
            posted_inline=len(gh_comments),
            skipped_duplicates=skipped,
            summary_id=review_id,
            inline_ids=tuple(f"{review_id}:{i}" for i in range(len(gh_comments))),
            raw_responses=(resp,) if isinstance(resp, dict) else (),
        )

    def post_commit_status(
        self, *, sha: str, state: CheckRunState, name: str = "codna/review", description: str = "", target_url: str = ""
    ) -> PostedCheckStatus:
        state_map: dict[CheckRunState, str] = {"pending": "pending", "running": "pending", "success": "success", "failed": "failure"}
        payload: dict[str, Any] = {"state": state_map[state], "context": name}
        if description:
            payload["description"] = description[:140]
        if target_url:
            payload["target_url"] = target_url
        encoded_sha = urllib.parse.quote(sha.strip(), safe="")
        resp = self._request_json("POST", f"/repos/{self._owner}/{self._repo}/statuses/{encoded_sha}", payload=payload)
        status_id = str(resp.get("id") or "") if isinstance(resp, Mapping) else ""
        return PostedCheckStatus(provider="github", state=state, status_id=status_id, target_url=target_url)

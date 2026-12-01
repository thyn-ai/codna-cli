"""Contracts over the repository's own GitHub Actions configuration.

Every expectation is derived from the files under .github/ (job lists, workflow names), never
from a hardcoded count, so adding a workflow cannot silently escape a rule.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
WORKFLOW_FILES = sorted(WORKFLOWS.glob("*.yml")) + sorted(WORKFLOWS.glob("*.yaml"))


def _jobs(path: Path) -> dict:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(doc, dict), path
    return doc["jobs"]


def test_workflows_are_present():
    assert WORKFLOW_FILES, "no workflow files found under .github/workflows"


@pytest.mark.parametrize("path", WORKFLOW_FILES, ids=lambda p: p.name)
def test_no_workflow_reads_the_retired_fleet_variable(path):
    # `fromJSON(vars.RUNNER_LABELS)` fails at workflow PARSE time (zero jobs, no logs) once the
    # org variable is gone; every job runs on GitHub-hosted runners now.
    assert "fromJSON(vars.RUNNER_LABELS)" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("path", WORKFLOW_FILES, ids=lambda p: p.name)
def test_every_job_declares_a_timeout(path):
    # GitHub's default is 360 minutes per job, billed on hosted runners. A job that calls a
    # reusable workflow (`uses:`) may not set timeout-minutes itself; the callee's jobs carry it.
    missing = [
        job for job, spec in _jobs(path).items()
        if "timeout-minutes" not in spec and "uses" not in spec
    ]
    assert missing == [], f"{path.name}: jobs without timeout-minutes: {missing}"


def test_security_workflow_pins_the_toolchain_by_sha_with_a_version_comment():
    text = (WORKFLOWS / "security.yml").read_text(encoding="utf-8")
    uses = [line.strip() for line in text.splitlines() if line.strip().startswith("uses: thyn-ai/security-toolchain/")]
    assert len(uses) == 1, uses
    assert re.fullmatch(
        r"uses: thyn-ai/security-toolchain/\.github/workflows/security-full\.yml@[0-9a-f]{40} # v\d+\.\d+\.\d+",
        uses[0],
    ), uses[0]


def test_dependabot_leaves_the_toolchain_pin_to_propagate():
    doc = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    actions = [
        u
        for u in doc["updates"]
        if u["package-ecosystem"] == "github-actions" and u.get("directory") == "/"
    ]
    assert actions, "no github-actions block covers .github/workflows"
    ignored = [entry["dependency-name"] for block in actions for entry in block.get("ignore", [])]
    # Dependabot names a reusable workflow by its full path, so only a wildcard can match it.
    assert any(name.startswith("thyn-ai/security-toolchain") and name.endswith("*") for name in ignored), ignored


# --- package-ide.yml: a tag is a release and must always schedule the macOS leg -------------------------

PACKAGE_IDE = WORKFLOWS / "package-ide.yml"
_MATRIX_EXPR = re.compile(r"^\$\{\{(.*)\}\}$", re.S)


def _matrix_expression() -> str:
    doc = yaml.safe_load(PACKAGE_IDE.read_text(encoding="utf-8"))
    raw = doc["jobs"]["package"]["strategy"]["matrix"]["include"]
    assert isinstance(raw, str), f"matrix.include must be a single expression, got {type(raw).__name__}"
    match = _MATRIX_EXPR.match(raw.strip())
    assert match, raw
    return match.group(1).strip()


def _evaluate_matrix(ref_type: str, run_mac):
    """Evaluate the matrix expression for one trigger, using a translation of the exact subset of the
    GitHub expression language the line uses (`&&`, `||`, `==`, `fromJSON`). Nothing is retyped: the
    expression comes from the workflow, so editing the workflow edits what this asserts.

    `run_mac` is None when `github.event.inputs` is null — which is the entire defect: on a tag push
    the field is absent, so an expression keyed only on it fell through to the ubuntu-only branch.
    """
    import json

    source = _matrix_expression()
    python = source.replace("github.event.inputs.run_mac", "RUN_MAC").replace("github.ref_type", "REF_TYPE")
    python = python.replace("fromJSON(", "_from_json(").replace("&&", " and ").replace("||", " or ")
    scope = {"_from_json": json.loads, "REF_TYPE": ref_type, "RUN_MAC": run_mac}
    legs = eval(python, {"__builtins__": {}}, scope)  # noqa: S307 -- fixed translation of a tracked literal
    return [leg["os"] for leg in legs]


BOTH_LEGS = ["ubuntu-latest", "macos-latest"]


def test_package_ide_a_tag_push_always_schedules_the_macos_leg():
    # Measured defect: a `ide-v*` tag produced an ubuntu-only matrix, so every `if: matrix.os ==
    # 'macos-latest'` step (signing, notarization, verify-signing, the .dmg build) was skipped and the
    # release emitted no macOS artifact under ANY credential configuration.
    assert _evaluate_matrix("tag", None) == BOTH_LEGS


def test_package_ide_macos_leg_cases_are_the_three_documented_ones():
    assert _evaluate_matrix("tag", "true") == BOTH_LEGS             # dispatch targeted at a tag
    assert _evaluate_matrix("branch", "true") == BOTH_LEGS          # dispatch asking for mac
    assert _evaluate_matrix("branch", "false") == ["ubuntu-latest"]  # dispatch declining mac
    assert _evaluate_matrix("branch", None) == ["ubuntu-latest"]     # dispatch with no inputs object


def test_package_ide_matrix_does_not_gate_the_mac_leg_on_dispatch_inputs_alone():
    # The shape of the regression, independent of evaluation: the mac gate must consult the REF.
    expression = _matrix_expression()
    gate = expression.split("&&", 1)[0]
    assert "github.ref_type == 'tag'" in gate, gate
    assert gate.strip().startswith("(") and gate.strip().endswith(")"), \
        f"the tag/dispatch condition must stay one explicit parenthesized group: {gate!r}"


# --- package-ide.yml: the E2E scenario suite runs on a dispatch, and a tag is unaffected -----------------

def _evaluate_step_if(if_expression: str, *, os_name: str, ref_type: str, event_name: str, run_e2e):
    """Evaluate the subset of the expression language a step's `if:` uses (`||`, `&&`, `==`, `inputs.*`).

    `run_e2e` is None on a tag push, which is the whole point: `github.event.inputs` is null there, so the switch
    must read false and the macOS leg must still run the suite.
    """
    source = if_expression.replace("matrix.os", "OS").replace("github.ref_type", "REF_TYPE")
    source = source.replace("github.event_name", "EVENT").replace("inputs.run_e2e", "RUN_E2E")
    source = source.replace("&&", " and ").replace("||", " or ")
    scope = {"OS": os_name, "REF_TYPE": ref_type, "EVENT": event_name, "RUN_E2E": run_e2e}
    return bool(eval(source, {"__builtins__": {}}, scope))  # noqa: S307 -- fixed translation of a tracked literal


def test_package_ide_e2e_suite_skips_an_ordinary_dispatch_and_runs_when_asked():
    # Measured defect: the step's only condition was `matrix.os == 'macos-latest'`, so a dispatch with `run_mac:
    # false` scheduled no leg that could run it and the green run reported it `skipped`.
    step = _package_ide_step("E2E scenario suite")
    condition = step["if"]
    assert "inputs.run_e2e" in condition, condition
    assert _evaluate_step_if(condition, os_name="ubuntu-latest", ref_type="branch",
                             event_name="workflow_dispatch", run_e2e=True) is True
    assert _evaluate_step_if(condition, os_name="ubuntu-latest", ref_type="branch",
                             event_name="workflow_dispatch", run_e2e=False) is False
    assert _evaluate_step_if(condition, os_name="ubuntu-latest", ref_type="branch",
                             event_name="workflow_dispatch", run_e2e=None) is False


def test_package_ide_e2e_suite_still_runs_on_a_tag_and_on_the_mac_leg():
    # A tag push must not depend on the dispatch switch: `github.event.inputs` is null there, so a condition keyed
    # on it alone would skip the suite on every release.
    condition = _package_ide_step("E2E scenario suite")["if"]
    assert _evaluate_step_if(condition, os_name="macos-latest", ref_type="tag",
                             event_name="push", run_e2e=None) is True
    assert _evaluate_step_if(condition, os_name="macos-latest", ref_type="branch",
                             event_name="workflow_dispatch", run_e2e=False) is True


def test_package_ide_e2e_suite_follows_the_libraries_the_packaged_app_needs():
    # On Linux the packaged app dies before a window exists without them, so a step that launches it cannot precede
    # the install. This is ordering, asserted by position rather than by a comment.
    names = [str(s.get("name", "")) for s in _package_ide_steps()]
    e2e = names.index(_package_ide_step("E2E scenario suite")["name"])
    libraries = names.index(_package_ide_step("Electron runtime libraries for the boot smoke")["name"])
    assert libraries < e2e, names


# --- package-ide.yml: `yarn package` runs `bundle:telys`, so the job must supply a runtime -----------

def _package_ide_steps() -> list[dict]:
    doc = yaml.safe_load(PACKAGE_IDE.read_text(encoding="utf-8"))
    return doc["jobs"]["package"]["steps"]


def _package_ide_step(named: str) -> dict:
    hits = [s for s in _package_ide_steps() if named in str(s.get("name", ""))]
    assert len(hits) == 1, (named, [s.get("name") for s in hits])
    return hits[0]


def test_package_ide_provisions_python_312_by_pinned_sha():
    # `package` is `… && bundle:telys && …`, and bundle-telys.js resolves a CPython by EXACT minor
    # (`REQUIRED_PYTHON_MINOR`), first trying `python3.12` on PATH. Nothing provided one, so the step
    # depended on whichever interpreter the runner image happened to carry — the same fragility
    # ide-test.yml answers by provisioning the minor rather than assuming it.
    step = _package_ide_step("Python 3.12 (the minor `bundle-telys.js` probes the payload closure under)")
    assert step["uses"] == "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", step["uses"]
    assert step["with"]["python-version"] == "3.12", step["with"]
    # The comment is not YAML, so it survives only in the file's text — the same check security.yml's
    # toolchain pin gets.
    assert re.search(
        r"uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0 # v\d+\.\d+\.\d+",
        PACKAGE_IDE.read_text(encoding="utf-8"),
    ), "the pin must carry a version comment"


def test_package_ide_references_the_telys_bundle_credential_and_url():
    # The measured defect: `package` has run `bundle:telys` since it entered the script, and this
    # workflow contained no TELYS reference at all, so every leg would have died with
    # `runtime_source_missing`. Both the credential and the URL use the names the bundler and
    # download_telys_runtime_bundle.py already read — not new ones.
    text = PACKAGE_IDE.read_text(encoding="utf-8")
    assert "${{ secrets.CODNA_TELYS_OEM_DOWNLOAD_TOKEN }}" in text
    assert "${{ vars.CODNA_TELYS_RUNTIME_MACOS_ARM64_BUNDLE_URL }}" in text
    guard = _package_ide_step("Telys runtime source")["run"]
    assert "CODNA_TELYS_OEM_DOWNLOAD_TOKEN" in guard
    assert "CODNA_TELYS_RUNTIME_BUNDLE_URL" in guard      # what bundle-telys.js reads to download
    assert "runtime_source_missing" in guard              # the failure being prevented is named


def test_package_ide_default_bundle_urls_are_the_published_shape():
    # The default is not invented: it is the `packages.telys.ai/runtime/latest/<platform>.bundle`
    # shape publish-cli.yml and ci.yml already use, for the platform tags
    # `stage_codna_telys_runtime.py` names (NOT electron-builder's `darwin-arm64`).
    guard = _package_ide_step("Telys runtime source")["run"]
    for platform in ("macos-arm64", "linux-x86_64"):
        assert f"https://packages.telys.ai/runtime/latest/{platform}.bundle" in guard, platform
    assert "darwin-arm64.bundle" not in guard


def test_package_ide_a_tag_without_the_credential_fails_loudly(tmp_path):
    """The guard step, run for real: a tag exits 1 with an actionable ::error, a branch dispatch
    proceeds but MARKS the artifact, and a credential-bearing run needs no marking."""
    import os
    import subprocess

    guard = _package_ide_step("Telys runtime source")
    names = {"CODNA_TELYS_OEM_DOWNLOAD_TOKEN", "CODNA_TELYS_RUNTIME_BUNDLE_URL", "MACOS_ARM64_BUNDLE_URL",
             "LINUX_X86_64_BUNDLE_URL", "IS_TAG", "MATRIX_OS", "MATRIX_ARCH"}

    def run(matrix_os: str, **env) -> tuple[int, str, str]:
        env_file = tmp_path / f"env-{matrix_os}-{len(env)}.txt"
        env_file.write_text("")
        scope = {k: v for k, v in os.environ.items() if k not in names}
        scope.update(env, GITHUB_ENV=str(env_file), GITHUB_STEP_SUMMARY=str(tmp_path / "summary.md"),
                     MATRIX_OS=matrix_os, MATRIX_ARCH="arm64" if matrix_os == "macos-latest" else "x64")
        proc = subprocess.run(["bash", "-c", guard["run"]], env=scope, capture_output=True, text=True, check=False)
        return proc.returncode, proc.stdout + proc.stderr, env_file.read_text()

    for os_name in ("macos-latest", "ubuntu-latest"):
        rc, out, env_text = run(os_name, IS_TAG="1")
        assert rc != 0, (os_name, out)
        assert "::error title=No Telys runtime bundle credential::" in out
        assert "CODNA_TELYS_OEM_DOWNLOAD_TOKEN is not set" in out
        assert env_text == "", "a failed tag must not export a runtime source it does not have"

        # NOT A TAG: allowed to proceed, but ONLY as a declared, marked artifact.
        rc, out, env_text = run(os_name)
        assert rc == 0, (os_name, out)
        assert "::warning title=Packaging WITHOUT Telys::" in out
        exported = dict(line.split("=", 1) for line in env_text.splitlines() if "=" in line)
        assert exported["CODNA_TELYS_ARTIFACT_VARIANT"] == "lacking-runtime", exported
        assert exported["CODNA_TELYS_ARTIFACT_SUFFIX"] == "-no-telys", exported
        assert "CODNA_TELYS_RUNTIME_BUNDLE_URL" not in exported, "no URL without a credential to fetch it"

        # WITH THE CREDENTIAL: the URL is exported for `bundle:telys` and nothing is marked.
        rc, out, env_text = run(os_name, CODNA_TELYS_OEM_DOWNLOAD_TOKEN="token-value")
        assert rc == 0, (os_name, out)
        exported = dict(line.split("=", 1) for line in env_text.splitlines() if "=" in line)
        platform = "macos-arm64" if os_name == "macos-latest" else "linux-x86_64"
        assert exported["CODNA_TELYS_RUNTIME_BUNDLE_URL"] == \
            f"https://packages.telys.ai/runtime/latest/{platform}.bundle", exported
        assert "CODNA_TELYS_ARTIFACT_VARIANT" not in exported, exported
        assert "token-value" not in out, "the guard must never echo the credential"


# --- package-ide.yml: an ABSENT certificate must not abort the pack -----------------------------------

def _unsigned_mac_pack_env(tmp_path, **env):
    """Run the `Package` step's preamble and report the certificate variables electron-builder would inherit.

    Only the preamble is executed (everything above the package chain it then runs), because the question is
    which variables REACH the packer, not what the packer then does. An unset variable is reported as `<unset>`
    so "removed" and "exported empty" cannot be confused.
    """
    import os
    import subprocess

    run = _package_ide_step("Package (electron-builder")["run"]
    preamble = run.split("# THE NORMAL PATH IS THE CANONICAL SCRIPT", 1)[0]
    names = ("CSC_LINK", "CSC_KEY_PASSWORD", "WIN_CSC_LINK", "WIN_CSC_KEY_PASSWORD")
    marker = tmp_path / "env.txt"
    probe = [
        # `set -u` is what the step opens with, so each probe uses the `${x-<unset>}` form: an UNSET variable is
        # the outcome under test and must not abort the probe.
        "set -euo pipefail",
        preamble.replace("set -euo pipefail", "", 1),
        *(f'printf "%s\\n" "${{{name}-<unset>}}" >> "{marker}"' for name in names),
    ]
    scope = {k: v for k, v in os.environ.items() if k not in names}
    scope.update(env)
    subprocess.run(["bash", "-c", "\n".join(probe)], env=scope, capture_output=True, text=True, check=True)
    return dict(zip(names, marker.read_text().splitlines()))


def test_package_ide_unsets_an_empty_certificate_before_packing(tmp_path):
    """An EMPTY `CSC_LINK` is a PATH to electron-builder, not "no certificate".

    Measured on run 43983496200 — the first dispatch that ever scheduled the macOS leg. `MAC_CSC_LINK` was unset,
    so GitHub defined `CSC_LINK=""`; `MacPackager.codeSigningInfo` saw a non-null link, `resolveCscLinkPath("")`
    resolved it to the project directory, and the pack died in `importCertificate` with

        ⨯ /…/ide/applications/electron not a file

    before any signing decision, so the unsigned build never got the chance to produce a `.dmg`. The step must
    therefore UNSET an empty variable rather than export an empty one.
    """
    exported = _unsigned_mac_pack_env(tmp_path, CSC_LINK="", CSC_KEY_PASSWORD="", WIN_CSC_LINK="",
                                      WIN_CSC_KEY_PASSWORD="")
    assert exported == {"CSC_LINK": "<unset>", "CSC_KEY_PASSWORD": "<unset>",
                        "WIN_CSC_LINK": "<unset>", "WIN_CSC_KEY_PASSWORD": "<unset>"}, exported


def test_package_ide_passes_a_supplied_certificate_through_untouched(tmp_path):
    # The signed path is NOT weakened by the unset: a value that is present reaches electron-builder verbatim,
    # so a release still signs with the identity it was given (and still fails closed in `scripts/notarize.js`
    # when `CODNA_REQUIRE_NOTARIZATION=1` has no Apple credentials).
    exported = _unsigned_mac_pack_env(tmp_path, CSC_LINK="base64-cert", CSC_KEY_PASSWORD="pw",
                                      WIN_CSC_LINK="win-cert", WIN_CSC_KEY_PASSWORD="")
    assert exported["CSC_LINK"] == "base64-cert", exported
    assert exported["CSC_KEY_PASSWORD"] == "pw", exported
    assert exported["WIN_CSC_LINK"] == "win-cert", exported
    assert exported["WIN_CSC_KEY_PASSWORD"] == "<unset>", "only the empty variable is removed"


def test_package_ide_marked_dispatch_runs_the_chain_minus_bundle_telys():
    # Each stage of `scripts.package` runs ONCE as an explicit CI step (never running `rebuild:native`, `build:prod`,
    # `bundle:sidecar`, or `check:packaged-app` twice via `yarn package`), and a marked non-tag dispatch skips ONLY
    # the `bundle:telys` step while verifying `package.json`'s `scripts.package` has not drifted.
    import json

    pkg = json.loads((ROOT / "ide" / "applications" / "electron" / "package.json").read_text(encoding="utf-8"))
    expected = (
        "yarn rebuild:native && yarn build:prod && yarn bundle:sidecar && "
        "yarn bundle:telys && yarn pack:installer && yarn check:packaged-app"
    )
    assert pkg["scripts"]["package"] == expected

    steps = _package_ide_steps()
    rebuild = _package_ide_step("Rebuild native modules for Electron")
    build = _package_ide_step("Build (compile @codna")
    sidecar = _package_ide_step("Bundle the sanitized sidecar")
    telys = _package_ide_step("Bundle the Telys runtime")
    pack = _package_ide_step("Package (electron-builder")
    gate = _package_ide_step("Verify the packaged app contains the Codna extensions")

    assert rebuild["run"].strip() == "yarn rebuild:native"
    assert build["run"].strip() == "yarn build:prod"
    assert sidecar["run"].strip() == "yarn bundle:sidecar"
    assert telys["run"].strip() == "yarn bundle:telys"
    assert telys["if"] == "env.TELYS_RUNTIME_SOURCE == 'download'"
    assert "exec yarn pack:installer" in pack["run"]
    assert "exec yarn package" not in pack["run"], "must not re-run rebuild:native + build:prod + bundle:sidecar twice"
    assert 'require("./package.json").scripts.package' in pack["run"]
    assert expected in pack["run"]
    assert "check:packaged-app" in gate["run"]

    ordered = [steps.index(s) for s in (rebuild, build, sidecar, telys, pack, gate)]
    assert ordered == sorted(ordered), f"packaging steps out of order: {ordered}"


def test_package_ide_publish_release_job_contract():
    doc = yaml.safe_load(PACKAGE_IDE.read_text(encoding="utf-8"))
    upload = _package_ide_step("Upload installers")
    upload_paths = upload["with"]["path"]
    assert "latest*.yml" in upload_paths and "*.blockmap" in upload_paths, upload_paths
    assert upload["with"]["if-no-files-found"] == "error"

    assert doc["concurrency"]["cancel-in-progress"] == "${{ !startsWith(github.ref, 'refs/tags/ide-v') }}"
    publish = doc["jobs"]["publish-release"]
    assert publish["if"] == "startsWith(github.ref, 'refs/tags/ide-v')"
    assert publish["needs"] == "package"
    assert publish["concurrency"]["cancel-in-progress"] is False
    assert publish["permissions"] == {"contents": "write"}
    assert publish["timeout-minutes"] <= 30

    names = [s.get("name", "") for s in publish["steps"]]
    assert any("Verify release artifacts" in n for n in names), names
    assert any("Publish GitHub Release" in n for n in names), names


def test_package_ide_publish_release_verifies_manifests_and_publishes_via_gh(tmp_path):
    """Execute the `publish-release` verification + `gh release` steps against real files and a stub `gh`."""
    import base64
    import hashlib
    import os
    import stat
    import subprocess

    doc = yaml.safe_load(PACKAGE_IDE.read_text(encoding="utf-8"))
    steps = doc["jobs"]["publish-release"]["steps"]
    [verify_step] = [s for s in steps if s.get("id") == "verify"]
    [publish_step] = [s for s in steps if s.get("id") == "publish"]

    def populate_valid_assets(root: Path, version: str = "0.2.114") -> None:
        mac = root / "release-assets" / "installers" / "codna-ide-macos-latest-arm64"
        lin = root / "release-assets" / "installers" / "codna-ide-ubuntu-latest-x64"
        sbom_mac = root / "release-assets" / "sboms" / "sbom-macos-latest-arm64"
        sbom_lin = root / "release-assets" / "sboms" / "sbom-ubuntu-latest-x64"
        for d in (mac, lin, sbom_mac, sbom_lin):
            d.mkdir(parents=True, exist_ok=True)

        dmg_bytes = b"mac-dmg-payload"
        zip_bytes = b"mac-zip-payload"
        appimage_bytes = b"linux-appimage-payload"
        deb_bytes = b"linux-deb-payload"

        (mac / f"Codna-{version}-arm64.dmg").write_bytes(dmg_bytes)
        (mac / f"Codna-{version}-arm64.dmg.blockmap").write_bytes(b"bm-dmg")
        (mac / f"Codna-{version}-arm64.zip").write_bytes(zip_bytes)
        (mac / f"Codna-{version}-arm64.zip.blockmap").write_bytes(b"bm-zip")
        (mac / "latest-mac.yml").write_text(
            yaml.safe_dump({
                "version": version,
                "path": f"Codna-{version}-arm64.zip",
                "files": [
                    {
                        "url": f"Codna-{version}-arm64.zip",
                        "size": len(zip_bytes),
                        "sha512": base64.b64encode(hashlib.sha512(zip_bytes).digest()).decode("ascii"),
                    },
                    {
                        "url": f"Codna-{version}-arm64.dmg",
                        "size": len(dmg_bytes),
                        "sha512": base64.b64encode(hashlib.sha512(dmg_bytes).digest()).decode("ascii"),
                    },
                ],
            }),
            encoding="utf-8",
        )

        (lin / f"Codna-{version}-x86_64.AppImage").write_bytes(appimage_bytes)
        (lin / f"Codna-{version}-amd64.deb").write_bytes(deb_bytes)
        (lin / "latest-linux.yml").write_text(
            yaml.safe_dump({
                "version": version,
                "path": f"Codna-{version}-x86_64.AppImage",
                "files": [
                    {
                        "url": f"Codna-{version}-x86_64.AppImage",
                        "size": len(appimage_bytes),
                        "sha512": base64.b64encode(hashlib.sha512(appimage_bytes).digest()).decode("ascii"),
                    },
                ],
            }),
            encoding="utf-8",
        )

        (sbom_mac / "macos-dmg.cyclonedx-json.json").write_text('{"bomFormat":"CycloneDX"}', encoding="utf-8")
        (sbom_lin / "linux-appimage.cyclonedx-json.json").write_text('{"bomFormat":"CycloneDX"}', encoding="utf-8")

    # 1. Missing `latest-mac.yml` fails closed before any release call (invoke the script directly so tests stay offline).
    broken = tmp_path / "broken"
    populate_valid_assets(broken)
    (broken / "release-assets" / "installers" / "codna-ide-macos-latest-arm64" / "latest-mac.yml").unlink()
    assert "stage_ide_release_assets.py" in verify_step["run"]
    rc_missing = subprocess.run(
        [sys_python := os.environ.get("PYTHON", "python3"), str(ROOT / "scripts" / "stage_ide_release_assets.py"), "--tag", "ide-v0.2.114"],
        cwd=broken,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rc_missing.returncode != 0
    assert "latest-mac.yml" in (rc_missing.stdout + rc_missing.stderr)

    # 1b. Corrupted `sha512` in `latest-mac.yml` also fails closed.
    tampered = tmp_path / "tampered"
    populate_valid_assets(tampered)
    (tampered / "release-assets" / "installers" / "codna-ide-macos-latest-arm64" / "Codna-0.2.114-arm64.zip").write_bytes(b"corrupted-bytes")
    rc_tampered = subprocess.run(
        [sys_python, str(ROOT / "scripts" / "stage_ide_release_assets.py"), "--tag", "ide-v0.2.114"],
        cwd=tampered,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rc_tampered.returncode != 0
    assert "latest-mac.yml" in (rc_tampered.stdout + rc_tampered.stderr)

    # 1c. A marked `-no-telys` artifact directory is explicitly rejected before staging.
    marked = tmp_path / "marked"
    populate_valid_assets(marked)
    (marked / "release-assets" / "installers" / "codna-ide-macos-latest-arm64-no-telys").mkdir(parents=True)
    rc_marked = subprocess.run(
        [sys_python, str(ROOT / "scripts" / "stage_ide_release_assets.py"), "--tag", "ide-v0.2.114"],
        cwd=marked,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rc_marked.returncode != 0
    assert "-no-telys" in (rc_marked.stdout + rc_marked.stderr)

    # 2. Complete valid bundle stages all + public directories and invokes `gh release create` on both repos.
    valid = tmp_path / "valid"
    populate_valid_assets(valid)
    rc_ok = subprocess.run(
        [sys_python, str(ROOT / "scripts" / "stage_ide_release_assets.py"), "--tag", "ide-v0.2.114"],
        cwd=valid,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rc_ok.returncode == 0, rc_ok.stdout + rc_ok.stderr
    assert (valid / "release-staging" / "public" / "latest-mac.yml").is_file()
    assert (valid / "release-staging" / "public" / "latest-linux.yml").is_file()
    assert (valid / "release-staging" / "all" / "SHA256SUMS.txt").is_file()

    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    gh_log = tmp_path / "gh.log"
    gh_stub = stub_bin / "gh"
    gh_stub.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$*\" >> \"$GH_STUB_LOG\"\n"
        "if [ \"$1\" = release ] && [ \"$2\" = view ]; then exit 1; fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    gh_stub.chmod(gh_stub.stat().st_mode | stat.S_IEXEC)

    summary = tmp_path / "summary.md"
    summary.write_text("", encoding="utf-8")
    pub = subprocess.run(
        ["bash", "-c", publish_step["run"]],
        cwd=valid,
        env={
            **os.environ,
            "PATH": f"{stub_bin}:{os.environ['PATH']}",
            "GH_STUB_LOG": str(gh_log),
            "GH_TOKEN": "ghs_source_token",
            "PUBLIC_RELEASE_TOKEN": "ghp_public_token",
            "CODNA_PUBLIC_RELEASE_REPO": "",
            "CODNA_UPDATE_FEED_URL": "",
            "RELEASE_TAG": "ide-v0.2.114",
            "SOURCE_REPO": "thyn-ai/codna",
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert pub.returncode == 0, pub.stdout + pub.stderr
    assert "ghp_public_token" not in (pub.stdout + pub.stderr)
    assert "ghs_source_token" not in (pub.stdout + pub.stderr)
    gh_log_text = gh_log.read_text(encoding="utf-8")
    assert "ghp_public_token" not in gh_log_text, "tokens must ride in GH_TOKEN env, never CLI flags"
    assert "ghs_source_token" not in gh_log_text, "tokens must ride in GH_TOKEN env, never CLI flags"
    calls = gh_log_text.splitlines()
    assert any("release create ide-v0.2.114" in c and "--repo thyn-ai/codna" in c for c in calls), calls
    assert any("release create ide-v0.2.114" in c and "--repo thyn-ai/codna-cli" in c and "--latest" in c for c in calls), calls

    # 3. Re-run idempotency: when `gh release create` reports `already exists`, falls back to `upload --clobber`
    #    (and `edit --latest` on the public mirror); when `gh release create` fails transiently, fails closed.
    gh_log.write_text("", encoding="utf-8")
    gh_stub.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$*\" >> \"$GH_STUB_LOG\"\n"
        "if [ \"$1\" = release ] && [ \"$2\" = create ]; then echo 'HTTP 422: Validation Failed (already_exists)' >&2; exit 1; fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    pub_rerun = subprocess.run(
        ["bash", "-c", publish_step["run"]],
        cwd=valid,
        env={
            **os.environ,
            "PATH": f"{stub_bin}:{os.environ['PATH']}",
            "GH_STUB_LOG": str(gh_log),
            "GH_TOKEN": "ghs_source_token",
            "PUBLIC_RELEASE_TOKEN": "ghp_public_token",
            "CODNA_PUBLIC_RELEASE_REPO": "",
            "CODNA_UPDATE_FEED_URL": "",
            "RELEASE_TAG": "ide-v0.2.114",
            "SOURCE_REPO": "thyn-ai/codna",
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert pub_rerun.returncode == 0, pub_rerun.stdout + pub_rerun.stderr
    rerun_calls = gh_log.read_text(encoding="utf-8").splitlines()
    assert any("release upload ide-v0.2.114" in c and "--repo thyn-ai/codna" in c and "--clobber" in c for c in rerun_calls), rerun_calls
    assert any("release upload ide-v0.2.114" in c and "--repo thyn-ai/codna-cli" in c and "--clobber" in c for c in rerun_calls), rerun_calls
    assert any("release edit ide-v0.2.114" in c and "--repo thyn-ai/codna-cli" in c and "--latest" in c for c in rerun_calls), rerun_calls

    gh_stub.write_text(
        "#!/usr/bin/env bash\n"
        "if [ \"$1\" = release ] && [ \"$2\" = create ]; then echo 'HTTP 502: Bad Gateway' >&2; exit 1; fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    pub_err = subprocess.run(
        ["bash", "-c", publish_step["run"]],
        cwd=valid,
        env={
            **os.environ,
            "PATH": f"{stub_bin}:{os.environ['PATH']}",
            "GH_STUB_LOG": str(gh_log),
            "GH_TOKEN": "ghs_source_token",
            "PUBLIC_RELEASE_TOKEN": "ghp_public_token",
            "CODNA_PUBLIC_RELEASE_REPO": "",
            "CODNA_UPDATE_FEED_URL": "",
            "RELEASE_TAG": "ide-v0.2.114",
            "SOURCE_REPO": "thyn-ai/codna",
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert pub_err.returncode != 0
    assert "HTTP 502: Bad Gateway" in (pub_err.stdout + pub_err.stderr)


# --- webhook-ops.yml: the rollout's operator surface --------------------------------------------------

WEBHOOK_OPS = WORKFLOWS / "webhook-ops.yml"
ACTION_LITERAL = re.compile(r"inputs\.action\s*==\s*'([a-z-]+)'")
# A rollout flag is a switch, never a credential: none of these words may appear in an allowed name.
CREDENTIAL_MARKERS = ("TOKEN", "SECRET", "KEY", "PASSWORD", "DATABASE_URL", "PRIVATE", "CREDENTIAL")


def _webhook_ops() -> dict:
    doc = yaml.safe_load(WEBHOOK_OPS.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    return doc


def _ops_steps() -> list[dict]:
    return _webhook_ops()["jobs"]["run"]["steps"]


def _ops_step(action: str) -> dict:
    hits = [s for s in _ops_steps() if action in ACTION_LITERAL.findall(str(s.get("if", ""))) and "run" in s]
    assert len(hits) == 1, (action, [s.get("name") for s in hits])
    return hits[0]


def test_webhook_ops_action_choices_and_steps_agree():
    doc = _webhook_ops()
    trigger = doc.get("on", doc.get(True))  # PyYAML reads the bare key `on` as the boolean True
    choices = trigger["workflow_dispatch"]["inputs"]["action"]["options"]
    assert len(set(choices)) == len(choices), "duplicate action choice"
    referenced = set(ACTION_LITERAL.findall(WEBHOOK_OPS.read_text(encoding="utf-8")))
    assert set(choices) == referenced, {"choice without a step": set(choices) - referenced,
                                        "step without a choice": referenced - set(choices)}


def test_webhook_ops_flag_allow_list_names_only_switches_the_service_reads():
    names = _webhook_ops()["jobs"]["run"]["env"]["FLAG_ALLOW_LIST"].split()
    assert names and len(set(names)) == len(names)
    assert [n for n in names if any(m in n for m in CREDENTIAL_MARKERS)] == []
    codna = ROOT / "cli" / "codna"
    source = "".join(p.read_text(encoding="utf-8") for p in sorted(codna.glob("*.py")))
    unread = [n for n in names if f'"{n}"' not in source and f"'{n}'" not in source]
    assert unread == [], f"allow-listed flags nothing in cli/codna reads: {unread}"
    # the step validates against THAT list, not a copy of it
    run = _ops_step("set-flags")["run"]
    assert "$FLAG_ALLOW_LIST" in run
    assert not any(n in run.split("case \"$name\" in")[0].split("allowed=")[0] for n in names), \
        "the allow-list must not be duplicated inside the step"


def test_webhook_ops_set_flags_validates_every_pair_before_it_writes():
    run = _ops_step("set-flags")["run"]
    for needle in ("is not an allow-listed rollout flag", "is not NAME=VALUE", "the value must match"):
        assert needle in run
    assert run.index("the value must match") < run.index("flyctl secrets set"), "validation precedes the write"
    assert run.index("flyctl secrets set") < run.index("GITHUB_STEP_SUMMARY")
    assert "redeploys every machine" in run, "the run summary must say Fly redeploys on a secrets change"
    # every value pattern is anchored and closed: nothing can smuggle a second NAME=VALUE through
    for pattern in re.findall(r"pattern='([^']+)'", run):
        assert pattern.startswith("^") and pattern.endswith("$"), pattern


def test_webhook_ops_secret_minting_steps_mask_first_and_never_echo_a_value():
    text = WEBHOOK_OPS.read_text(encoding="utf-8")
    assert "set -x" not in text
    for action in ("rotate-ops-token", "worker-token", "worker-secrets"):
        run = _ops_step(action)["run"]
        assert "::add-mask::" in run, action
        assert run.index("::add-mask::") < run.index("flyctl secrets set"), f"{action}: mask before use"
        secret_var = r"\$\{?(token|value|b64|out|line)\b"
        for line in run.splitlines():
            if "::add-mask::" in line or not re.search(secret_var, line):
                continue
            # an echo whose ARGUMENT names one of these variables would print a secret
            assert not re.search(r"\becho\b[^;|&]*" + secret_var, line), f"{action}: echoes a secret-bearing variable: {line.strip()}"
            if re.search(r"\bprintf\b[^;|&]*" + secret_var, line):
                assert "|" in line, f"{action}: printf of a secret-bearing variable must feed a pipe, not the log: {line.strip()}"


def test_webhook_ops_worker_secrets_refuses_a_partial_set_and_copies_exactly_the_runbook_names():
    run = _ops_step("worker-secrets")["run"]
    runbook = (ROOT / "infra" / "README-webhook-deploy.md").read_text(encoding="utf-8")
    names = re.search(r'names="([^"]+)"', run).group(1).split()
    assert set(names) == {"GITHUB_APP_ID", "GITHUB_APP_PRIVATE_KEY", "CODNA_ENGINE_URL", "CODNA_WEBHOOK_INTERNAL_SECRET"}
    assert all(f"`{n}`" in runbook for n in names)
    for forbidden in ("CODNA_WEBHOOK_FLY_TOKEN", "FLY_API_TOKEN", "CODNA_GITHUB_WEBHOOK_SECRET", "CODNA_WEBHOOK_OPS_TOKEN"):
        assert forbidden not in names
    assert "refusing to configure" in run and run.index("refusing to configure") < run.index("flyctl secrets set")


def test_webhook_ops_worker_token_sets_the_name_the_scaler_reads_first():
    from codna.webhook_scaler import FLY_TOKEN_ENVS

    run = _ops_step("worker-token")["run"]
    assert FLY_TOKEN_ENVS[0] == "CODNA_WEBHOOK_FLY_TOKEN"
    assert 'flyctl secrets set -a "$APP" "CODNA_WEBHOOK_FLY_TOKEN=$token"' in run
    assert "FLY_API_TOKEN=$token" not in run                    # the flyctl login name is only a fallback the service reads
    runbook = (ROOT / "infra" / "README-webhook-deploy.md").read_text(encoding="utf-8")
    assert "CODNA_WEBHOOK_FLY_TOKEN=$(fly tokens create deploy -a codna-webhook-worker)" in runbook


def test_webhook_ops_mpg_steps_redact_the_connection_string_flyctl_prints():
    for action in ("mpg-create", "mpg-attach"):
        run = _ops_step(action)["run"].replace("\\\n", " ")  # join shell continuation lines
        redact = [line for line in run.splitlines() if re.match(r"\s*flyctl mpg (create|attach)\b", line)]
        assert redact and all("redacted" in line for line in redact), (action, redact)
        assert "--yes" not in run, f"{action}: flyctl mpg create/attach have no --yes flag (cobra rejects unknown flags)"


def test_webhook_ops_actions_that_read_repo_files_check_the_repository_out_first():
    steps = _ops_steps()
    [checkout] = [s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@")]
    assert checkout["with"]["persist-credentials"] is False
    covered = set(ACTION_LITERAL.findall(str(checkout["if"])))
    needs_repo = {
        action
        for s in steps if "run" in s
        for action in ACTION_LITERAL.findall(str(s.get("if", "")))
        if "infra/" in str(s.get("env", "")) or "infra/" in s["run"]
    }
    assert needs_repo and needs_repo <= covered, {"needs checkout": needs_repo, "checked out": covered}


def test_webhook_ops_worker_pool_takes_its_environment_from_the_worker_toml():
    run = _ops_step("worker-pool-reconcile")["run"]
    assert "machine create" in run and "--skip-launch" not in run, "create = created stopped; run has no --skip-launch"
    assert 'tomllib.load(fh)["env"]' in run and '"${envflags[@]}"' in run
    assert "CODNA_WEBHOOK_ROLE=worker" not in run, "no hand-copied env: the toml is the single source"
    # volumes are attached by id, an unattached one in the region is reused before any is created, and
    # the machine create retries the registry's post-push "failed to get manifest" window
    assert '--volume "$vol:/data"' in run and "codna_webhook_scratch:/data" not in run

    def before(first: str, second: str) -> None:
        assert first in run and second in run, (first, second)
        assert run.index(first) < run.index(second), f"{first!r} must come before {second!r}"

    before("reusing unattached volume", "flyctl volumes create")
    before("for attempt in 1 2 3", "flyctl machine create")
    # volumes handed out earlier in the same run are excluded from reuse; a create whose exit status
    # was lost is recognised by machine NAME before any retry
    assert 'used_vols="$used_vols$vol "' in run and "--arg used" in run
    before("flyctl machine create", 'exists "worker-$i"')
    before('exists "worker-$i"', "retrying in 20 s")


def test_webhook_ops_keeps_the_default_token_read_only():
    doc = _webhook_ops()
    assert doc["permissions"] == {}
    # exactly what actions/checkout needs on a private repository, and nothing that can write
    assert doc["jobs"]["run"]["permissions"] == {"contents": "read"}
    # only the release PAT is ever handed to a step, and only to the one that writes a repo secret
    for step in _ops_steps():
        for value in (step.get("env") or {}).values():
            if "secrets." in str(value):
                assert "RELEASE_PLEASE_TOKEN" in str(value) and "rotate-ops-token" in str(step.get("if")), step["name"]


# --- webhook-slo.yml: an absent gauge is 0, not an alert ------------------------------------------------

def _slo_decide_script() -> str:
    doc = yaml.safe_load((WORKFLOWS / "webhook-slo.yml").read_text(encoding="utf-8"))
    [step] = [s for s in doc["jobs"]["evaluate"]["steps"] if s.get("id") == "decide"]
    return step["run"]


def _run_decide(tmp_path, **env):
    import os
    import subprocess

    out = tmp_path / "out.txt"
    out.write_text("")
    base = dict(VERDICT="not_measured", P95="", SAMPLES="0", BACKEND="sqlite", PG_UP="0", OLDEST="",
                DEAD="", CEILING="", SCALER_ERRORS="", SPOOL="")
    base.update(env)
    proc = subprocess.run(["bash", "-c", _slo_decide_script()], env={**os.environ, **base, "GITHUB_OUTPUT": str(out)},
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    return out.read_text()


def test_webhook_slo_absent_gauges_do_not_alert(tmp_path):
    # On the sqlite backend dead_total / scaler_errors_total are not rendered at all: the gauge
    # reader yields "" and that must read as 0 (it alerted as "dead-lettered job(s)" on 2026-09-20).
    assert "alert=false" in _run_decide(tmp_path)


def test_webhook_slo_present_conditions_still_alert(tmp_path):
    body = _run_decide(tmp_path, DEAD="2", SCALER_ERRORS="1")
    assert "alert=true" in body and "2 dead-lettered job(s)" in body and "scaler errors: 1" in body
    body = _run_decide(tmp_path, BACKEND="postgres", PG_UP="0", SPOOL="3")
    assert "alert=true" in body and "pg_up 0" in body and "spooling 3" in body


def test_webhook_slo_oldest_runnable_alerts_only_where_postgres_rows_are_claimed(tmp_path):
    # On shadow every Postgres row is a twin nobody claims (SQLite runs the job): its age climbs
    # forever and is not a backlog. Measured 2026-09-20: 800 s and rising during a healthy shadow.
    assert "alert=false" in _run_decide(tmp_path, BACKEND="shadow", PG_UP="1", OLDEST="900")
    body = _run_decide(tmp_path, BACKEND="postgres", PG_UP="1", OLDEST="900")
    assert "alert=true" in body and "has waited 900s" in body


def test_webhook_slo_gauge_reader_parses_every_metric_shape(tmp_path):
    """The Read step's `gauge` helper, run for real against a /metrics body: a bare gauge, a labelled
    one (max over its series), and an absent one. Its ERE carried a bare `{` -- a repetition operator
    -- so grep failed on every read and pg_up came back "" (read as 0) five evaluations in a row on
    2026-09-20 against a healthy database."""
    import subprocess

    doc = yaml.safe_load((WORKFLOWS / "webhook-slo.yml").read_text(encoding="utf-8"))
    [read] = [s for s in doc["jobs"]["evaluate"]["steps"] if s.get("id") == "read"]
    [gauge_def] = [line.strip() for line in read["run"].splitlines() if line.strip().startswith("gauge()")]
    (tmp_path / "metrics.txt").write_text(
        "# TYPE codna_webhook_pg_up gauge\ncodna_webhook_pg_up 1\n"
        "codna_webhook_queue_depth{kind=\"review\",installation=\"1\"} 3\n"
        "codna_webhook_queue_depth{kind=\"fix\",installation=\"2\"} 7\n"
        "codna_webhook_dead_total 0\n"
        "codna_webhook_oldest_runnable_age_seconds{kind=\"review\"} 622.6\n", encoding="utf-8")
    script = gauge_def + "\nfor g in pg_up queue_depth dead_total oldest_runnable_age_seconds scaler_at_ceiling; do printf '%s=%s\\n' \"$g\" \"$(gauge $g)\"; done"
    proc = subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and proc.stderr == "", proc.stderr
    assert proc.stdout.splitlines() == ["pg_up=1", "queue_depth=7", "dead_total=0",
                                        "oldest_runnable_age_seconds=622.6", "scaler_at_ceiling="]


# --- webhook-ops.yml `ops`: the input validation, run for real against a stub flyctl -----------------

def _run_ops_step(tmp_path, **env):
    """Run the `ops` step's script with a stub flyctl that records its argv; returns (rc, argv, stderr)."""
    import os
    import stat
    import subprocess

    stub_dir = tmp_path / "bin"
    stub_dir.mkdir(exist_ok=True)
    record = tmp_path / "flyctl.argv"
    record.unlink(missing_ok=True)  # one run's argv must never leak into the next assertion
    stub = stub_dir / "flyctl"
    stub.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > \"$FLYCTL_RECORD\"\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    base = dict(APP="codna-webhook", GITHUB_ACTOR="octocat", VERB="metrics", ARGS="")
    base.update(env)
    proc = subprocess.run(["bash", "-c", _ops_step("ops")["run"]],
                          env={**os.environ, **base, "PATH": f"{stub_dir}:{os.environ['PATH']}", "FLYCTL_RECORD": str(record)},
                          capture_output=True, text=True, check=False)
    argv = record.read_text().splitlines() if record.exists() else []
    return proc.returncode, argv, proc.stdout + proc.stderr


def test_webhook_ops_verb_without_args_reaches_the_machine(tmp_path):
    # `ops metrics` and `ops slo` take no flags: an empty args input must pass the validation
    # (it did not on 2026-09-20 -- printf '%s' of "" gives grep no line to match).
    rc, argv, out = _run_ops_step(tmp_path)
    assert rc == 0, out
    assert argv == ["ssh", "console", "-a", "codna-webhook", "-C", "codna webhook ops metrics --actor github-actions:octocat"]


def test_webhook_ops_args_are_flag_value_pairs_from_the_option_list_only(tmp_path):
    rc, argv, _ = _run_ops_step(tmp_path, VERB="jobs", ARGS="--status dead --limit 5")
    assert rc == 0 and argv[-1] == "codna webhook ops jobs --actor github-actions:octocat --status dead --limit 5"
    for bad in ("--status dead; id", "--id 5 --unknown x", "metrics", "--id", "$(id)",
                # a newline anywhere: a line-wise check would pass these on the line that matches
                "\n$(id)", "--id 5\n$(id)", "$(id)\n--id 5", "--id 5\n"):
        rc, argv, out = _run_ops_step(tmp_path, VERB="jobs", ARGS=bad)
        assert rc != 0 and argv == [] and "args must be --<flag> <value> pairs" in out, repr(bad)
    for bad in ("Jobs;", "jobs\n$(id)", "\njobs", "jobs "):
        rc, argv, out = _run_ops_step(tmp_path, VERB=bad)
        assert rc != 0 and argv == [] and "unsafe verb" in out, repr(bad)
    rc, argv, out = _run_ops_step(tmp_path, GITHUB_ACTOR="octo\ncat")
    assert rc != 0 and argv == [] and "unsafe characters in GITHUB_ACTOR" in out


def test_webhook_ops_reconcile_volume_picker_runs_against_real_volume_shapes(tmp_path):
    """The jq program that picks a reusable scratch volume, executed with jq against fly's volume JSON:
    an unattached volume in the region is picked by id; an attached one, one in another region, and
    one handed out earlier in the same run are skipped; nothing matching yields no output. Run
    35503475440 died inside this program (`Cannot index string with string "id"`: `$used |
    contains(...)` rebinds `.` to the string)."""
    import json
    import shutil
    import subprocess

    if shutil.which("jq") is None:
        pytest.skip("jq is not installed")
    run = _ops_step("worker-pool-reconcile")["run"]
    # `[^']*` already spans newlines: no alternation with `\n` (CodeQL py/redos, alert #187)
    m = re.search(r"jq -r --arg r \"\$region\" --arg used \"\$used_vols\" \\\n\s*'([^']*)'\)", run)
    assert m, "the volume picker jq program was not found"
    program = m.group(1)
    volumes = [
        {"id": "vol_attached", "name": "codna_webhook_scratch", "region": "iad", "attached_machine_id": "3287e0"},
        {"id": "vol_other_region", "name": "codna_webhook_scratch", "region": "ord", "attached_machine_id": None},
        {"id": "vol_used_this_run", "name": "codna_webhook_scratch", "region": "iad", "attached_machine_id": None},
        {"id": "vol_other_name", "name": "codna_webhook_data", "region": "iad", "attached_machine_id": None},
        {"id": "vol_free", "name": "codna_webhook_scratch", "region": "iad", "attached_machine_id": None},
    ]

    def pick(region: str, used: str) -> str:
        proc = subprocess.run(["jq", "-r", "--arg", "r", region, "--arg", "used", used, program],
                              input=json.dumps(volumes), capture_output=True, text=True, check=False)
        assert proc.returncode == 0 and proc.stderr == "", proc.stderr
        return proc.stdout.strip()

    assert pick("iad", " vol_used_this_run ") == "vol_free"
    assert pick("iad", " ") == "vol_used_this_run"          # first unattached in the region, by listing order
    assert pick("ord", " ") == "vol_other_region"
    assert pick("iad", " vol_used_this_run vol_free ") == ""  # everything in the region is spoken for
    assert pick("ams", " ") == ""


def _run_worker_secrets_step(tmp_path, remote_lines: str):
    """Run the worker-secrets step against a stub flyctl: `ssh console` prints `remote_lines` (what the
    in-machine script would print), `secrets set` records its argv. Returns (rc, argv, output)."""
    import os
    import stat
    import subprocess

    stub_dir = tmp_path / "bin"
    stub_dir.mkdir(exist_ok=True)
    record = tmp_path / "secrets.argv"
    record.unlink(missing_ok=True)
    (tmp_path / "remote.txt").write_text(remote_lines)
    stub = stub_dir / "flyctl"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        "case \"$1\" in\n"
        "  ssh) cat \"$FLY_STUB_REMOTE\" ;;\n"
        "  secrets) shift; printf '%s\\n' \"$@\" > \"$FLY_STUB_RECORD\" ;;\n"
        "esac\n"
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    proc = subprocess.run(
        ["bash", "-c", _ops_step("worker-secrets")["run"]],
        env={**os.environ, "APP": "codna-webhook", "WORKER_APP": "codna-webhook-worker",
             "PATH": f"{stub_dir}:{os.environ['PATH']}", "FLY_STUB_REMOTE": str(tmp_path / "remote.txt"),
             "FLY_STUB_RECORD": str(record)},
        capture_output=True, text=True, check=False)
    argv = record.read_text().split("\n") if record.exists() else []
    return proc.returncode, argv, proc.stdout + proc.stderr


def test_webhook_ops_worker_secrets_copies_every_value_masked_including_a_multiline_key(tmp_path):
    import base64

    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu\n-----END RSA PRIVATE KEY-----"
    values = {"GITHUB_APP_ID": "123456", "GITHUB_APP_PRIVATE_KEY": pem,
              "CODNA_ENGINE_URL": "https://engine.example", "CODNA_WEBHOOK_INTERNAL_SECRET": "s3cr3t-internal"}
    remote = "".join(f"SECRET {k} {base64.b64encode(v.encode()).decode()}\n" for k, v in values.items())
    rc, argv, out = _run_worker_secrets_step(tmp_path, remote)
    assert rc == 0, out
    # staged: the pool has no release to redeploy; each machine reads staged secrets at its next start
    assert argv[:4] == ["set", "-a", "codna-webhook-worker", "--stage"]
    assert "\n".join(argv[4:]).strip("\n") == "\n".join(f"{k}={v}" for k, v in values.items())  # multi-line value intact
    masked = [line.removeprefix("::add-mask::") for line in out.splitlines() if line.startswith("::add-mask::")]
    for v in ("123456", "https://engine.example", "s3cr3t-internal", *pem.splitlines()):
        assert v in masked, f"{v!r} was not masked before use"
    assert not any(v in line for v in values.values() for line in out.splitlines() if not line.startswith("::add-mask::"))


def test_webhook_ops_worker_secrets_refuses_a_partial_set_without_writing(tmp_path):
    import base64

    remote = ("SECRET GITHUB_APP_ID " + base64.b64encode(b"123456").decode() + "\n"
              "MISSING GITHUB_APP_PRIVATE_KEY\n"
              "SECRET CODNA_ENGINE_URL " + base64.b64encode(b"https://e").decode() + "\n"
              "SECRET CODNA_WEBHOOK_INTERNAL_SECRET " + base64.b64encode(b"x").decode() + "\n")
    rc, argv, out = _run_worker_secrets_step(tmp_path, remote)
    assert rc != 0 and argv == [] and "GITHUB_APP_PRIVATE_KEY is not set on codna-webhook" in out


def test_webhook_ops_flags_on_the_worker_pool_are_staged_and_on_the_ingress_deployed(tmp_path):
    """The pool's machines come from `fly machine create`, so the app has no release for `fly secrets
    set` to redeploy (run 35504691632). Flags for the worker app are staged; the ingress redeploys."""
    import os
    import stat
    import subprocess

    stub_dir = tmp_path / "bin"
    stub_dir.mkdir(exist_ok=True)
    record = tmp_path / "flyctl.argv"
    stub = stub_dir / "flyctl"
    stub.write_text("#!/usr/bin/env bash\n[ \"$1\" = secrets ] && printf '%s\\n' \"$@\" >> \"$FLYCTL_RECORD\"\nexit 0\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    allow = _webhook_ops()["jobs"]["run"]["env"]["FLAG_ALLOW_LIST"]

    def run(target: str, mode: str, flags: str) -> list[str]:
        record.unlink(missing_ok=True)
        summary = tmp_path / "summary.md"
        summary.write_text("")
        proc = subprocess.run(["bash", "-c", _ops_step("set-flags")["run"]],
                              env={**os.environ, "APP": "codna-webhook", "WORKER_APP": "codna-webhook-worker",
                                   "FLAG_ALLOW_LIST": allow, "TARGET": target, "MODE": mode, "FLAGS": flags,
                                   "PATH": f"{stub_dir}:{os.environ['PATH']}", "FLYCTL_RECORD": str(record),
                                   "GITHUB_STEP_SUMMARY": str(summary)},
                              capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return record.read_text().splitlines()

    assert run("codna-webhook-worker", "set", "CODNA_WEBHOOK_DRAIN_S=290") == ["secrets", "set", "-a", "codna-webhook-worker", "--stage", "CODNA_WEBHOOK_DRAIN_S=290"]
    assert run("codna-webhook-worker", "unset", "CODNA_WEBHOOK_DRAIN_S") == ["secrets", "unset", "-a", "codna-webhook-worker", "--stage", "CODNA_WEBHOOK_DRAIN_S"]
    assert run("codna-webhook", "set", "CODNA_WEBHOOK_QUEUE_BACKEND=postgres CODNA_WEBHOOK_ROLE=ingress") == \
        ["secrets", "set", "-a", "codna-webhook", "CODNA_WEBHOOK_QUEUE_BACKEND=postgres", "CODNA_WEBHOOK_ROLE=ingress"]


def _modern_bash() -> str:
    """The step uses `mapfile` (bash 4+, the runner's bash 5). macOS ships bash 3.2, so prefer a newer
    bash when one is installed and skip otherwise -- CI is the meaningful run."""
    import shutil
    import subprocess

    for candidate in ("/opt/homebrew/bin/bash", "/usr/local/bin/bash", shutil.which("bash") or "bash"):
        try:
            major = subprocess.run([candidate, "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True, check=False).stdout.strip()
        except OSError:
            continue
        if major.isdigit() and int(major) >= 4:
            return candidate
    pytest.skip("no bash >= 4 available for mapfile (the ubuntu runner has bash 5)")


def _run_worker_start_stop_step(tmp_path, mode: str, count: str, machines: list[dict], fail_start: str = ""):
    """Run the worker-start/worker-stop step against a stub flyctl: `machine list --json` returns the
    fixture, every other `machine ...` call is recorded. Returns (rc, recorded argv lines, output)."""
    import json
    import os
    import stat
    import subprocess

    stub_dir = tmp_path / "bin"
    stub_dir.mkdir(exist_ok=True)
    record = tmp_path / "machine.argv"
    record.unlink(missing_ok=True)
    (tmp_path / "machines.json").write_text(json.dumps(machines))
    stub = stub_dir / "flyctl"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        "if [ \"$1\" = machine ] && [ \"$2\" = list ]; then case \" $* \" in *\" --json \"*) cat \"$FLY_STUB_MACHINES\" ;; *) echo MACHINE-LIST-TABLE ;; esac; exit 0; fi\n"
        "printf '%s\\n' \"$*\" >> \"$FLY_STUB_RECORD\"\n"
        "[ \"$1 $2 $3\" = \"machine start ${FLY_STUB_FAIL_START:-}\" ] && { echo \"stub: $3 refused to start\" >&2; exit 1; }\n"
        "exit 0\n"
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    proc = subprocess.run([_modern_bash(), "-c", _ops_step("worker-start")["run"]],
                          env={**os.environ, "APP": "codna-webhook", "WORKER_APP": "codna-webhook-worker", "COUNT": count,
                               "MODE": mode, "PATH": f"{stub_dir}:{os.environ['PATH']}",
                               "FLY_STUB_MACHINES": str(tmp_path / "machines.json"), "FLY_STUB_RECORD": str(record),
                               "FLY_STUB_FAIL_START": fail_start},
                          capture_output=True, text=True, check=False)
    return proc.returncode, (record.read_text().splitlines() if record.exists() else []), proc.stdout + proc.stderr


_POOL = [
    {"id": "m2", "name": "worker-2", "state": "stopped", "region": "iad"},
    {"id": "m0", "name": "worker-0", "state": "stopped", "region": "iad"},
    {"id": "m3", "name": "worker-3", "state": "created", "region": "ord"},
    {"id": "m1", "name": "worker-1", "state": "stopped", "region": "ord"},
]


def test_webhook_ops_worker_start_updates_machines_so_staged_secrets_apply(tmp_path):
    # `machine update` pins the machine to the app's current secrets version and starts it; a plain
    # `machine start` reused the old (empty) secrets and both floor machines exited (run 35505335304)
    rc, argv, out = _run_worker_start_stop_step(tmp_path, "start", "2", _POOL)
    assert rc == 0, out
    # update (secrets version) THEN start: Fly leaves a non-started machine stopped after an update
    assert argv == ["machine update m0 -a codna-webhook-worker --yes", "machine start m0 -a codna-webhook-worker",
                    "machine update m1 -a codna-webhook-worker --yes", "machine start m1 -a codna-webhook-worker"]
    assert "MACHINE-LIST-TABLE" in out


def test_webhook_ops_worker_start_tries_every_machine_lists_the_pool_and_still_fails_when_one_refuses(tmp_path):
    # m0's start fails: m1 is still updated and started, the final listing is printed, the step fails
    # naming worker-0 -- no partially started pool left undiagnosed (set -e would have stopped at m0)
    rc, argv, out = _run_worker_start_stop_step(tmp_path, "start", "2", _POOL, fail_start="m0")
    assert rc != 0
    assert argv == ["machine update m0 -a codna-webhook-worker --yes", "machine start m0 -a codna-webhook-worker",
                    "machine update m1 -a codna-webhook-worker --yes", "machine start m1 -a codna-webhook-worker"]
    assert "MACHINE-LIST-TABLE" in out
    assert "::warning::worker-0 (m0, iad) did not start" in out and "::error::machines that did not start: worker-0" in out


def test_webhook_ops_worker_stop_takes_the_highest_names_first_and_keeps_the_floor(tmp_path):
    running = [dict(m, state="started") for m in _POOL]
    rc, argv, out = _run_worker_start_stop_step(tmp_path, "stop", "2", running)
    assert rc == 0, out
    assert argv == ["machine stop m3 -a codna-webhook-worker", "machine stop m2 -a codna-webhook-worker"]
    rc, argv, out = _run_worker_start_stop_step(tmp_path, "stop", "4", running)
    assert rc == 0 and argv == [] and "nothing to stop" in out


def test_webhook_ops_logs_action_reads_either_app():
    run = _ops_step("logs")["run"]
    assert 'flyctl logs -a "$TARGET"' in run and "codna-webhook|codna-webhook-worker" in run

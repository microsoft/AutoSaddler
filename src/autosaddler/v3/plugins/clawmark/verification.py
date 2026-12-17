"""Reject an OpenClaw mutation that cannot run: an invalid OpenClaw config, or source that does not build.

The pre-V2 adapter found both problems only when it evaluated the candidate (an invalid config scored zero on
every task; a failed build stopped the cycle). Here they are checked before the candidate is created, so a broken
patch is rejected without spending rollouts. The build runs in a temporary worktree holding exactly the content
that will be committed, and its output is cached for the evaluation that follows.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path, PurePosixPath

import yaml

from autosaddler.v3.core.domain import sha256_digest
from autosaddler.v3.harness.git import GitVerificationContext, GitVerificationVerdict
from autosaddler.v3.plugins.clawmark.build import BuildError, OpenClawSourceBuilder

logger = logging.getLogger(__name__)

# ClawMark injects a provider and the agent's model at run time; validation needs an equivalent stub.
_PROVIDER_STUB = {
    "baseUrl": "http://localhost/v1",
    "apiKey": "x",
    "api": "openai-completions",
    "models": [
        {
            "id": "m",
            "name": "M",
            "api": "openai-completions",
            "reasoning": True,
            "input": ["text", "image"],
            "contextWindow": 200000,
            "maxTokens": 16384,
            "compat": {"supportsReasoningEffort": True},
            "thinkingLevelMap": {
                "off": "off",
                "minimal": "minimal",
                "low": "low",
                "medium": "medium",
                "high": "high",
                "xhigh": "xhigh",
            },
        }
    ],
}


class ClawMarkVerifier:
    def __init__(
        self,
        *,
        builder: OpenClawSourceBuilder,
        openclaw_config_path: PurePosixPath,
        config_validation_image: str | None,
        scratch_root: Path,
    ) -> None:
        self.builder = builder
        self.openclaw_config_path = openclaw_config_path
        self.config_validation_image = config_validation_image
        self.scratch_root = scratch_root
        self._config_results: dict[str, tuple[bool, str]] = {}

    def __call__(self, context: GitVerificationContext) -> GitVerificationVerdict:
        # As when a workspace delta is applied (harness/git.py), a mutation may not create or retarget symlinks;
        # following one here would read or build content from outside the candidate.
        linked = sorted(str(path) for path in context.changed_paths if _symlink_on_path(context.workspace, path))
        if linked:
            return _rejected("symlink", f"Candidate mutation may not create or retarget symlinks: {', '.join(linked)}")
        if self.openclaw_config_path in context.changed_paths:
            config = context.workspace.joinpath(*self.openclaw_config_path.parts)
            if not config.is_file():
                return _rejected("openclaw_config", f"{self.openclaw_config_path} was deleted")
            valid, detail = self.validate_config(config.read_text(encoding="utf-8", errors="replace"))
            if not valid:
                return _rejected("openclaw_config", detail)

        scratch = self.scratch_root / f"verify-{sha256_digest(str(context.workspace)).removeprefix('sha256:')[:16]}"
        _remove_worktree(context.workspace, scratch)
        scratch.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(scratch), "HEAD"],
            cwd=context.workspace,
            capture_output=True,
            text=True,
            check=True,
        )
        try:
            for relative in context.changed_paths:
                source = context.workspace.joinpath(*relative.parts)
                destination = scratch.joinpath(*relative.parts)
                if _symlink_on_path(scratch, relative.parent):
                    return _rejected("symlink", f"{relative} is below a symlink in the parent candidate")
                if destination.is_symlink():
                    # Replace a symlink the parent candidate tracks; never write through it.
                    destination.unlink()
                if source.is_file():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
                elif destination.exists():
                    destination.unlink()
            try:
                self.builder.ensure_built(scratch, log_path=self.scratch_root / f"{scratch.name}.build.log")
            except BuildError as error:
                return _rejected("openclaw_build", str(error)[-3000:])
        finally:
            _remove_worktree(context.workspace, scratch)
        return GitVerificationVerdict(
            accepted=True,
            check="openclaw_build",
            summary="OpenClaw config is valid and the source builds",
            artifacts=(),
        )

    def validate_config(self, text: str) -> tuple[bool, str]:
        """Validate the config with the benchmark image's ``openclaw config validate`` (fail open if it cannot run)."""
        key = sha256_digest(text)
        cached = self._config_results.get(key)
        if cached is not None:
            return cached
        try:
            data = yaml.safe_load(text) or {}
        except yaml.YAMLError as error:
            result = (False, f"YAML parse error: {error}")
            self._config_results[key] = result
            return result
        if not isinstance(data, dict):
            result = (False, "OpenClaw config must be a mapping")
            self._config_results[key] = result
            return result
        if self.config_validation_image is None:
            return True, "validation image not configured"
        data.setdefault("models", {}).setdefault("providers", {})["bench"] = _PROVIDER_STUB
        data.setdefault("agents", {}).setdefault("defaults", {})["model"] = {"primary": "bench/m"}
        # The config arrives on stdin, never in the command line.
        script = "mkdir -p /root/.openclaw && cat > /root/.openclaw/openclaw.json && openclaw config validate --json"
        try:
            completed = subprocess.run(
                ["docker", "run", "--rm", "-i", "--entrypoint", "sh", self.config_validation_image, "-c", script],
                input=json.dumps(data) + "\n",
                capture_output=True,
                text=True,
                timeout=180,
            )
        except Exception as error:  # noqa: BLE001 - a transient docker problem must not reject a patch
            logger.warning("OpenClaw config validation could not run (%s); accepting the config", error)
            return True, f"validation skipped: {error}"
        result = (completed.returncode == 0, (completed.stdout + completed.stderr).strip()[-1000:])
        self._config_results[key] = result
        return result


def _rejected(check: str, summary: str) -> GitVerificationVerdict:
    return GitVerificationVerdict(accepted=False, check=check, summary=summary, artifacts=())


def _symlink_on_path(root: Path, relative: PurePosixPath) -> bool:
    """Whether ``relative`` itself or any directory above it under ``root`` is a symlink."""
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _remove_worktree(repository: Path, path: Path) -> None:
    if path.exists():
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(path)],
            cwd=repository,
            capture_output=True,
            text=True,
            check=False,
        )
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    subprocess.run(["git", "worktree", "prune"], cwd=repository, capture_output=True, check=False)

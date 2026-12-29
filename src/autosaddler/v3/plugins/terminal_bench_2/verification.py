"""Reject a harness mutation whose agent cannot load: a Python file that does not compile, or an ``AgentHarness`` that
does not import as a Terminus-2 subclass.

The pre-V3 adapter ran the same checks before it committed a patch (it compiled every changed Python file and
imported the configured ``AgentHarness``). Here they run with Harbor's own Python on the exact content that will be
committed, so a broken patch is rejected without spending rollouts. Nothing is written into the workspace.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from autosaddler.v3.harness.git import GitVerificationContext, GitVerificationVerdict
from autosaddler.v3.plugins.terminal_bench_2.evaluator import resolve_agent_import_path
from autosaddler.v3.plugins.terminal_bench_2.harbor import scrubbed_environment

_COMPILE = """
import sys
failures = []
for path in sys.argv[1:]:
    try:
        with open(path, "rb") as handle:
            compile(handle.read(), path, "exec")
    except SyntaxError as error:
        failures.append(f"{path}:{error.lineno}: {error.msg}")
if failures:
    sys.exit("\\n".join(failures))
"""
_IMPORT = """
import importlib, sys
module_name, _, symbol = sys.argv[1].partition(":")
agent = getattr(importlib.import_module(module_name), symbol)
from harbor.agents.terminus_2 import Terminus2
if not (isinstance(agent, type) and issubclass(agent, Terminus2)):
    sys.exit(f"{sys.argv[1]} is not a subclass of harbor.agents.terminus_2.Terminus2")
"""


class TerminalBench2Verifier:
    def __init__(
        self,
        *,
        python_executable: Path,
        project_subdir: PurePosixPath,
        agent_import_paths: Sequence[str],
        timeout_seconds: int = 300,
    ) -> None:
        self.python_executable = python_executable
        self.project_subdir = project_subdir
        self.agent_import_paths = tuple(agent_import_paths)
        self.timeout_seconds = timeout_seconds

    def __call__(self, context: GitVerificationContext) -> GitVerificationVerdict:
        project_dir = context.workspace.joinpath(*self.project_subdir.parts)
        python_files = [
            str(context.workspace.joinpath(*path.parts))
            for path in context.changed_paths
            if path.suffix == ".py" and context.workspace.joinpath(*path.parts).is_file()
        ]
        if python_files:
            ok, detail = self._python(project_dir, _COMPILE, *python_files)
            if not ok:
                return _rejected("python_compile", detail)
        try:
            import_path = resolve_agent_import_path(project_dir, self.agent_import_paths)
        except FileNotFoundError as error:
            return _rejected("agent_import", str(error))
        ok, detail = self._python(project_dir, _IMPORT, import_path)
        if not ok:
            return _rejected("agent_import", detail)
        return GitVerificationVerdict(
            accepted=True,
            check="agent_import",
            summary=f"Changed Python compiles and {import_path} imports as a Terminus-2 agent",
            artifacts=(),
        )

    def _python(self, project_dir: Path, script: str, *arguments: str) -> tuple[bool, str]:
        environment = {**scrubbed_environment(), "PYTHONPATH": str(project_dir), "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            completed = subprocess.run(
                [str(self.python_executable), "-B", "-c", script, *arguments],
                cwd=project_dir,
                env=environment,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"Check did not finish within {self.timeout_seconds}s"
        return completed.returncode == 0, (completed.stdout + completed.stderr).strip()[-3000:]


def _rejected(check: str, summary: str) -> GitVerificationVerdict:
    return GitVerificationVerdict(accepted=False, check=check, summary=summary, artifacts=())

"""Training evidence for the diagnosis session: per-task outcome and the paths of the raw Harbor records.

As in the pre-V3 adapter, the coding agent reads Harbor's trial directory directly (episode prompts and responses,
``trajectory.json``, the tmux pane, verifier output); it is referenced by absolute path rather than copied into the
workspace. Like the adapter, which copied the current batch's task oracles (tests and reference solution) into
``task-oracles/`` and linked training tasks' Harbor definitions under ``task_cache/``, the evidence copies each batch
task's oracle into the evidence directory and its Harbor definition into the run's ``task_cache/``. The shared oracle
and Harbor cache directories also hold development and test tasks, so the session never gets their paths.
Only training evaluations are allowed, so development and test tasks never appear.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path

from autosaddler.v3.core.domain import ArtifactRef, Evaluation, JsonValue, sha256_digest, to_json_value
from autosaddler.v3.storage.local import LocalRunStore

logger = logging.getLogger(__name__)

EVIDENCE_SCHEMA_VERSION = "autosaddler-terminal-bench-2-evidence/v1"


class TerminalBench2EvidenceBuilder:
    def __init__(
        self,
        *,
        store: LocalRunStore,
        task_oracle_source: Path | None,
        harbor_task_cache: Path | None,
    ) -> None:
        self.store = store
        self.task_oracle_source = task_oracle_source
        self.harbor_task_cache = harbor_task_cache

    def build(self, evaluation: Evaluation) -> ArtifactRef:
        if evaluation.split != "train":
            raise ValueError("Terminal-Bench 2 optimization evidence may use training evaluations only")
        evidence_id = sha256_digest(evaluation.evaluation_id)
        evidence_dir = f"evidence/{evidence_id.removeprefix('sha256:')}"
        case_records = []
        for case_id in evaluation.requested_case_ids:
            observations = sorted(
                (item for item in evaluation.observations if item.case_id == case_id),
                key=lambda item: item.repetition,
            )
            if not observations:
                raise ValueError(f"Terminal-Bench 2 evaluation has no observations for requested case: {case_id}")
            runs = []
            instruction = None
            for observation in observations:
                trace = self._trace(observation.trace)
                files = trace.get("files", {})
                if not isinstance(files, Mapping):
                    raise TypeError("Terminal-Bench 2 observation files must be an object")
                if instruction is None and trace.get("instruction"):
                    instruction = trace.get("instruction")
                record: dict[str, JsonValue] = {
                    "repetition": observation.repetition,
                    "disposition": observation.disposition,
                    "status": trace.get("status"),
                    "score": observation.score,
                    "reward": trace.get("reward"),
                    "attempts": observation.attempts,
                    "exception_type": trace.get("exception_type"),
                    "exception_message": trace.get("exception_message"),
                    "episodes": trace.get("episodes"),
                    "infrastructure_failure": trace.get("infrastructure_failure"),
                    "verifier_output_tail": trace.get("verifier_output_tail"),
                    "usage": trace.get("usage", {}),
                    "files": {name: self._absolute(path) for name, path in files.items()},
                }
                value = to_json_value(record)
                assert isinstance(value, dict)
                runs.append(value)
            case_records.append(
                {
                    "case_id": case_id,
                    "status": _status(observations),
                    "instruction": instruction,
                    "task_oracle": self._oracle(case_id, self.store.run_dir / evidence_dir / "task-oracles"),
                    "task_definition": self._definition(case_id),
                    "runs": runs,
                }
            )
        return self.store.write_json(
            f"{evidence_dir}/evidence.json",
            {
                "schema_version": EVIDENCE_SCHEMA_VERSION,
                "evaluation_id": evaluation.evaluation_id,
                "candidate_id": evaluation.candidate_id,
                "split": "train",
                "purpose": evaluation.purpose,
                "scoring": (
                    "binary: score 1 when the task's verifier reward is greater than 0, else 0; a trial exception "
                    "(agent or verifier timeout, tmux error) is a failed task; a task is passed when every run passes"
                ),
                "case_records": case_records,
            },
            kind="terminal-bench-2-training-evidence",
        )

    def _oracle(self, case_id: str, oracle_root: Path) -> str | None:
        """A private copy of the task's oracle, so the session never learns the shared oracle directory."""
        if self.task_oracle_source is None:
            return None
        source = self.task_oracle_source / case_id
        if not source.is_dir():
            return None
        return _private_copy(source, oracle_root, case_id)

    def _definition(self, case_id: str) -> str | None:
        """A run-local copy of the task's Harbor definition; the Harbor cache also holds non-training tasks."""
        if self.harbor_task_cache is None or not self.harbor_task_cache.is_dir():
            return None
        matches = sorted(path for path in self.harbor_task_cache.glob(f"*/{case_id}") if path.is_dir())
        if len(matches) != 1:
            return None
        return _private_copy(matches[0], self.store.run_dir / "task_cache", case_id)

    def _trace(self, artifact: ArtifactRef | None) -> Mapping[str, object]:
        if artifact is None:
            return {}
        path = self.store.run_dir / artifact.uri
        payload = path.read_bytes()
        if artifact.sha256 is None or sha256_digest(payload) != artifact.sha256:
            raise ValueError(f"Terminal-Bench 2 observation artifact digest drift: {artifact.uri}")
        value = self.store.read_json(artifact.uri)
        if not isinstance(value, Mapping):
            raise TypeError("Terminal-Bench 2 observation artifact must contain an object")
        return value

    def _absolute(self, path: object) -> str | None:
        if not isinstance(path, str):
            return None
        return path if path.startswith("/") else str(self.store.run_dir / path)


def _private_copy(source: Path, root: Path, case_id: str) -> str:
    """Copy ``source`` to ``root/case_id`` once, atomically; a link would reveal the shared directory."""
    destination = root / case_id
    if destination.is_symlink():
        # Runs before private copies linked the shared directory.
        destination.unlink()
    if not destination.is_dir():
        root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{case_id}.", dir=root))
        try:
            shutil.copytree(source, staging / case_id, symlinks=True, ignore=_links_leaving(source))
            (staging / case_id).rename(destination)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    return str(destination)


def _links_leaving(source: Path):
    """A ``copytree`` filter that leaves out symlinks that are absolute or resolve outside ``source``.

    The copy keeps symlinks as links; one that leaves the task directory would point the session at the shared
    directory (or anywhere else on the host), so it is not copied.
    """
    root = source.resolve()

    def ignore(directory: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        for name in names:
            path = Path(directory) / name
            if not path.is_symlink():
                continue
            target = os.readlink(path)
            resolved = (path.parent.resolve() / target).resolve()
            if os.path.isabs(target) or not resolved.is_relative_to(root):
                ignored.add(name)
        for name in sorted(ignored):
            logger.warning("Not copying %s: the symlink leaves the task directory", Path(directory) / name)
        return ignored

    return ignore


def _status(observations) -> str:
    passed = [item.disposition == "success" for item in observations]
    if all(passed):
        return "passed"
    return "partial" if any(passed) else "failed"

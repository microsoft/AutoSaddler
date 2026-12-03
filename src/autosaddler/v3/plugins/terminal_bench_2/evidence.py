"""Training evidence for the diagnosis session: per-task outcome and the paths of the raw Harbor records.

As in the pre-V3 adapter, the coding agent reads Harbor's trial directory directly (episode prompts and responses,
``trajectory.json``, the tmux pane, verifier output); it is referenced by absolute path rather than copied into the
workspace. The adapter also exposed, for the current training batch only, each task's oracle (tests and reference
solution) and its Harbor task definition; here those are referenced by path in the same way. Only training
evaluations are allowed, so development and test tasks never appear.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from autosaddler.v3.core.domain import ArtifactRef, Evaluation, JsonValue, sha256_digest, to_json_value
from autosaddler.v3.storage.local import LocalRunStore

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
                    "task_oracle": self._oracle(case_id),
                    "task_definition": self._definition(case_id),
                    "runs": runs,
                }
            )
        evidence_id = sha256_digest(evaluation.evaluation_id)
        return self.store.write_json(
            f"evidence/{evidence_id.removeprefix('sha256:')}/evidence.json",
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

    def _oracle(self, case_id: str) -> str | None:
        if self.task_oracle_source is None:
            return None
        path = self.task_oracle_source / case_id
        return str(path) if path.is_dir() else None

    def _definition(self, case_id: str) -> str | None:
        if self.harbor_task_cache is None or not self.harbor_task_cache.is_dir():
            return None
        matches = sorted(path for path in self.harbor_task_cache.glob(f"*/{case_id}") if path.is_dir())
        return str(matches[0]) if len(matches) == 1 else None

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


def _status(observations) -> str:
    passed = [item.disposition == "success" for item in observations]
    if all(passed):
        return "passed"
    return "partial" if any(passed) else "failed"

"""Training evidence for the diagnosis session: per-task score, rubric outcome and the paths of the raw traces.

As in the pre-V2 adapter, the coding agent reads ``result.json``, ``messages.jsonl``, the task log and the capture
proxy trace and bodies directly; they are referenced by absolute path rather than copied into the workspace.
Only training evaluations are allowed.
"""

from __future__ import annotations

from collections.abc import Mapping

from autosaddler.v3.core.domain import ArtifactRef, Evaluation, JsonValue, sha256_digest, to_json_value
from autosaddler.v3.storage.local import LocalRunStore

EVIDENCE_SCHEMA_VERSION = "autosaddler-clawmark-evidence/v1"


class ClawMarkEvidenceBuilder:
    def __init__(self, *, store: LocalRunStore) -> None:
        self.store = store

    def build(self, evaluation: Evaluation) -> ArtifactRef:
        if evaluation.split != "train":
            raise ValueError("ClawMark optimization evidence may use training evaluations only")
        case_records = []
        for case_id in evaluation.requested_case_ids:
            observations = sorted(
                (item for item in evaluation.observations if item.case_id == case_id),
                key=lambda item: item.repetition,
            )
            if not observations:
                raise ValueError(f"ClawMark evaluation has no observations for requested case: {case_id}")
            runs = []
            for observation in observations:
                trace = self._trace(observation.trace)
                files = trace.get("files", {})
                if not isinstance(files, Mapping):
                    raise TypeError("ClawMark observation files must be an object")
                record: dict[str, JsonValue] = {
                    "repetition": observation.repetition,
                    "disposition": observation.disposition,
                    "status": trace.get("status"),
                    "score": observation.score,
                    "attempts": observation.attempts,
                    "timed_out": trace.get("timed_out"),
                    "execution_time": trace.get("execution_time"),
                    "infrastructure_failure": trace.get("infrastructure_failure"),
                    "rubric": trace.get("rubric", []),
                    "stages": trace.get("stages", []),
                    "usage": trace.get("usage", {}),
                    "files": {name: self._absolute(path) for name, path in files.items()},
                }
                value = to_json_value(record)
                assert isinstance(value, dict)
                runs.append(value)
            case_records.append(
                {
                    "case_id": case_id,
                    "task_path": f"{_task_root(case_id)}",
                    "status": _status(observations),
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
                    "score = weighted pass rate of the task's rule-based rubric checkers, in [0, 1]; "
                    "a run passes only at 1.0; a task is passed when every run passes, partial when some do"
                ),
                "case_records": case_records,
            },
            kind="clawmark-training-evidence",
        )

    def _trace(self, artifact: ArtifactRef | None) -> Mapping[str, object]:
        if artifact is None:
            return {}
        path = self.store.run_dir / artifact.uri
        payload = path.read_bytes()
        if artifact.sha256 is None or sha256_digest(payload) != artifact.sha256:
            raise ValueError(f"ClawMark observation artifact digest drift: {artifact.uri}")
        value = self.store.read_json(artifact.uri)
        if not isinstance(value, Mapping):
            raise TypeError("ClawMark observation artifact must contain an object")
        return value

    def _absolute(self, path: object) -> str | None:
        if not isinstance(path, str):
            return None
        return path if path.startswith("/") else str(self.store.run_dir / path)


def _task_root(case_id: str) -> str:
    domain, _, number = case_id.rpartition("_task")
    return f"tasks/{domain}/task{number}"


def _status(observations) -> str:
    passed = [item.disposition == "success" for item in observations]
    if all(passed):
        return "passed"
    return "partial" if any(passed) else "failed"

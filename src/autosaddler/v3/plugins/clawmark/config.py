"""Settings for the ClawMark benchmark with the OpenClaw agent.

Ported from the pre-V2 ``autosaddler-exp`` OpenClaw adapter (``adapters/openclaw_adapter``), whose accuracy lanes
ran ClawMark tasks against compiled OpenClaw source candidates through a ClawOpt capture proxy and a local model
sidecar.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from autosaddler.v3.core.domain import Case, JsonValue, canonical_json, sha256_digest

PATCH_PHASE_MODES = ("mixed", "full_coverage")
DEFAULT_FORBIDDEN_PATHS = ("tasks", "node_modules", "dist")
DEFAULT_BUILD_SOURCE_PATHS = (
    "src",
    "openclaw.mjs",
    "package.json",
    "pnpm-lock.yaml",
    "pnpm-workspace.yaml",
    "extensions",
    "scripts",
    "skills",
)
_FULL_COMMIT = re.compile(r"[0-9a-fA-F]{40}")
_TASK_ID = re.compile(r"[A-Za-z0-9_]+_task[0-9]+")

_REQUIRED_KEYS = {
    "source_repo",
    "base_revision",
    "clawmark_repo",
    "compose_file",
    "train_manifest",
    "development_manifest",
    "test_manifest",
    "build_command",
    "model",
    "api_format",
}
_DEFAULTS: dict[str, JsonValue] = {
    "clawmark_command": "uv run clawmark",
    "writable_paths": ["."],
    "forbidden_paths": list(DEFAULT_FORBIDDEN_PATHS),
    "openclaw_config_path": "config/clawopt-harness.yaml",
    "openclaw_install_path": "/usr/lib/node_modules/openclaw",
    "build_source_paths": list(DEFAULT_BUILD_SOURCE_PATHS),
    "build_timeout_seconds": 3600,
    "config_validation_image": "clawmark-main:latest",
    "model_inputs": ["text", "image"],
    "max_stages": 1,
    "scenario_timeout_seconds": 1800,
    "timeout_is_task_failure": True,
    "infrastructure_retries": 2,
    "rate_limit_backoff_seconds": 20.0,
    "rate_limit_backoff_jitter_seconds": 10.0,
    "train_max_concurrent": 3,
    "development_max_concurrent": 3,
    "repetitions": 1,
    "patch_phase_mode": "mixed",
    "capability_phase_max_iterations": 0,
    "routing": None,
}
_ROUTING_REQUIRED = {"clawopt_repo", "proxy_config", "proxy_port", "served_model_id"}
_ROUTING_DEFAULTS: dict[str, JsonValue] = {
    "start_sidecar": False,
    "sidecar_port": 9040,
    "sidecar_script": None,
    "sidecar_port_variable": None,
    "uv_run": "uv run",
    "api_base": "http://host.docker.internal:{proxy_port}/v1",
    "api_key": "EMPTY",
    "startup_timeout_seconds": 60,
    "environment": {},
}


@dataclass(frozen=True, slots=True)
class RoutingSettings:
    """The ClawOpt capture proxy (one per worker) and the optional model sidecar the proxies forward to."""

    clawopt_repo: Path
    proxy_config: Path
    proxy_port: int
    served_model_id: str
    start_sidecar: bool
    sidecar_port: int
    sidecar_script: Path | None
    sidecar_port_variable: str | None
    uv_run: str
    api_base: str
    api_key: str
    startup_timeout_seconds: int
    environment: Mapping[str, str]

    def describe(self) -> dict[str, JsonValue]:
        return {
            "clawopt_repo": str(self.clawopt_repo),
            "proxy_config": str(self.proxy_config),
            "proxy_port": self.proxy_port,
            "served_model_id": self.served_model_id,
            "start_sidecar": self.start_sidecar,
            "sidecar_port": self.sidecar_port,
            "sidecar_script": None if self.sidecar_script is None else str(self.sidecar_script),
            "sidecar_port_variable": self.sidecar_port_variable,
            "api_base": self.api_base,
            "environment_keys": sorted(self.environment),
        }


@dataclass(frozen=True, slots=True)
class ClawMarkSettings:
    source_repo: Path
    base_revision: str
    clawmark_repo: Path
    clawmark_command: str
    compose_file: Path
    train_manifest: Path
    development_manifest: Path
    test_manifest: Path
    test_case_count: int
    writable_paths: tuple[PurePosixPath, ...]
    forbidden_paths: tuple[PurePosixPath, ...]
    openclaw_config_path: PurePosixPath
    openclaw_install_path: str
    build_command: str
    build_source_paths: tuple[str, ...]
    build_timeout_seconds: int
    config_validation_image: str | None
    model: str
    api_format: str
    model_inputs: tuple[str, ...]
    max_stages: int | None
    scenario_timeout_seconds: int
    timeout_is_task_failure: bool
    infrastructure_retries: int
    rate_limit_backoff_seconds: float
    rate_limit_backoff_jitter_seconds: float
    train_max_concurrent: int
    development_max_concurrent: int
    repetitions: int
    patch_phase_mode: str
    capability_phase_max_iterations: int
    routing: RoutingSettings | None

    @classmethod
    def from_mapping(cls, value: Mapping[str, JsonValue], *, base_dir: Path) -> "ClawMarkSettings":
        missing = sorted(_REQUIRED_KEYS - value.keys())
        extra = sorted(value.keys() - _REQUIRED_KEYS - _DEFAULTS.keys())
        if missing or extra:
            raise ValueError(f"Invalid ClawMark settings keys: missing={missing}, unexpected={extra}")
        merged = {**_DEFAULTS, **value}

        source_repo = _directory(merged["source_repo"], base_dir, "source_repo")
        base_revision = _string(merged["base_revision"], "base_revision")
        if not _FULL_COMMIT.fullmatch(base_revision):
            raise ValueError("ClawMark base_revision must be a full 40-character commit")
        _require_git_commit(source_repo, base_revision)
        clawmark_repo = _directory(merged["clawmark_repo"], base_dir, "clawmark_repo")
        compose_file = _file(merged["compose_file"], base_dir, "compose_file")
        train_manifest = _file(merged["train_manifest"], base_dir, "train_manifest")
        development_manifest = _file(merged["development_manifest"], base_dir, "development_manifest")
        test_manifest = _file(merged["test_manifest"], base_dir, "test_manifest")
        train_ids = manifest_case_ids(train_manifest)
        development_ids = manifest_case_ids(development_manifest)
        test_ids = manifest_case_ids(test_manifest)
        _reject_split_overlap(train_ids, development_ids, test_ids)
        for case_id in (*train_ids, *development_ids):
            task_dir = clawmark_repo / task_path(case_id)
            if not (task_dir / "task.py").is_file():
                raise ValueError(f"ClawMark task {case_id!r} has no task.py at {task_dir}")

        writable_paths = _relative_paths(merged["writable_paths"], "writable_paths", allow_root=True)
        forbidden_paths = _relative_paths(merged["forbidden_paths"], "forbidden_paths")
        openclaw_config_path = _relative_paths([merged["openclaw_config_path"]], "openclaw_config_path")[0]
        if not _git_path_exists(source_repo, base_revision, openclaw_config_path):
            raise ValueError(f"ClawMark seed revision {base_revision} has no OpenClaw config at {openclaw_config_path}")

        patch_phase_mode = _string(merged["patch_phase_mode"], "patch_phase_mode")
        if patch_phase_mode not in PATCH_PHASE_MODES:
            raise ValueError(f"ClawMark patch_phase_mode must be one of {list(PATCH_PHASE_MODES)}")
        max_stages = merged["max_stages"]
        if max_stages is not None:
            max_stages = _positive_int(max_stages, "max_stages")
        validation_image = merged["config_validation_image"]
        if validation_image is not None:
            validation_image = _string(validation_image, "config_validation_image")

        return cls(
            source_repo=source_repo,
            base_revision=base_revision.lower(),
            clawmark_repo=clawmark_repo,
            clawmark_command=_string(merged["clawmark_command"], "clawmark_command"),
            compose_file=compose_file,
            train_manifest=train_manifest,
            development_manifest=development_manifest,
            test_manifest=test_manifest,
            test_case_count=len(test_ids),
            writable_paths=writable_paths,
            forbidden_paths=forbidden_paths,
            openclaw_config_path=openclaw_config_path,
            openclaw_install_path=_string(merged["openclaw_install_path"], "openclaw_install_path").rstrip("/"),
            build_command=_string(merged["build_command"], "build_command"),
            build_source_paths=_strings(merged["build_source_paths"], "build_source_paths"),
            build_timeout_seconds=_positive_int(merged["build_timeout_seconds"], "build_timeout_seconds"),
            config_validation_image=validation_image,
            model=_string(merged["model"], "model"),
            api_format=_string(merged["api_format"], "api_format"),
            model_inputs=_strings(merged["model_inputs"], "model_inputs"),
            max_stages=max_stages,
            scenario_timeout_seconds=_positive_int(merged["scenario_timeout_seconds"], "scenario_timeout_seconds"),
            timeout_is_task_failure=_bool(merged["timeout_is_task_failure"], "timeout_is_task_failure"),
            infrastructure_retries=_nonnegative_int(merged["infrastructure_retries"], "infrastructure_retries"),
            rate_limit_backoff_seconds=_nonnegative_float(
                merged["rate_limit_backoff_seconds"], "rate_limit_backoff_seconds"
            ),
            rate_limit_backoff_jitter_seconds=_nonnegative_float(
                merged["rate_limit_backoff_jitter_seconds"], "rate_limit_backoff_jitter_seconds"
            ),
            train_max_concurrent=_positive_int(merged["train_max_concurrent"], "train_max_concurrent"),
            development_max_concurrent=_positive_int(
                merged["development_max_concurrent"], "development_max_concurrent"
            ),
            repetitions=_positive_int(merged["repetitions"], "repetitions"),
            patch_phase_mode=patch_phase_mode,
            capability_phase_max_iterations=_nonnegative_int(
                merged["capability_phase_max_iterations"], "capability_phase_max_iterations"
            ),
            routing=_routing(merged["routing"], base_dir),
        )

    @property
    def max_workers(self) -> int:
        return max(self.train_max_concurrent, self.development_max_concurrent)

    def load_cases(self) -> tuple[tuple[Case, ...], tuple[Case, ...]]:
        return (
            self._cases(manifest_case_ids(self.train_manifest), "train"),
            self._cases(manifest_case_ids(self.development_manifest), "development"),
        )

    def _cases(self, case_ids: Sequence[str], split: str) -> tuple[Case, ...]:
        cases = []
        for case_id in case_ids:
            task_file = self.clawmark_repo / task_path(case_id) / "task.py"
            payload = task_file.read_bytes()
            cases.append(
                Case(
                    case_id=case_id,
                    split=split,  # type: ignore[arg-type]
                    payload={
                        "task_path": task_path(case_id),
                        "task_sha256": sha256_digest(payload),
                    },
                )
            )
        return tuple(cases)

    @property
    def execution_fingerprint(self) -> str:
        return sha256_digest(
            canonical_json(
                {
                    "clawmark_revision": _git_head(self.clawmark_repo),
                    "clawmark_command": self.clawmark_command,
                    "compose_sha256": sha256_digest(self.compose_file.read_bytes()),
                    "model": self.model,
                    "api_format": self.api_format,
                    "model_inputs": list(self.model_inputs),
                    "max_stages": self.max_stages,
                    "scenario_timeout_seconds": self.scenario_timeout_seconds,
                    "timeout_is_task_failure": self.timeout_is_task_failure,
                    "openclaw_install_path": self.openclaw_install_path,
                    "build_command": self.build_command,
                    "served_model_id": self.routing.served_model_id if self.routing is not None else None,
                }
            )
        )


def task_path(case_id: str) -> str:
    """``ecommerce_task7`` -> ``tasks/ecommerce/task7`` (the ClawMark task layout)."""
    if not _TASK_ID.fullmatch(case_id):
        raise ValueError(f"ClawMark case IDs look like <domain>_task<N>: {case_id!r}")
    domain, _, number = case_id.rpartition("_task")
    return f"tasks/{domain}/task{number}"


def manifest_case_ids(path: Path) -> tuple[str, ...]:
    """Case IDs in manifest order; a manifest is a list or an object of lists (e.g. ``{"train": [...]}``)."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        raw_ids = value
    elif isinstance(value, dict):
        raw_ids = []
        for group, entries in value.items():
            if not isinstance(group, str) or not isinstance(entries, list):
                raise TypeError(f"ClawMark split manifest groups must contain lists: {path}")
            raw_ids.extend(entries)
    else:
        raise TypeError(f"ClawMark split manifest must be a list or an object: {path}")
    if not raw_ids or any(not isinstance(case_id, str) or not case_id for case_id in raw_ids):
        raise ValueError(f"ClawMark split manifest must contain non-empty case IDs: {path}")
    case_ids = tuple(raw_ids)
    if len(set(case_ids)) != len(case_ids):
        raise ValueError(f"ClawMark split manifest contains duplicate case IDs: {path}")
    for case_id in case_ids:
        task_path(case_id)
    return case_ids


def _reject_split_overlap(*splits: Sequence[str]) -> None:
    seen: dict[str, int] = {}
    overlap = set()
    for index, split in enumerate(splits):
        for case_id in split:
            if case_id in seen and seen[case_id] != index:
                overlap.add(case_id)
            seen[case_id] = index
    if overlap:
        raise ValueError(f"ClawMark train, development, and test splits must be disjoint; overlap={sorted(overlap)}")


def _routing(value: JsonValue, base_dir: Path) -> RoutingSettings | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("ClawMark routing must be a mapping or null")
    missing = sorted(_ROUTING_REQUIRED - value.keys())
    extra = sorted(value.keys() - _ROUTING_REQUIRED - _ROUTING_DEFAULTS.keys())
    if missing or extra:
        raise ValueError(f"Invalid ClawMark routing keys: missing={missing}, unexpected={extra}")
    merged = {**_ROUTING_DEFAULTS, **value}
    clawopt_repo = _directory(merged["clawopt_repo"], base_dir, "routing.clawopt_repo")
    environment = merged["environment"]
    if not isinstance(environment, Mapping) or any(
        not isinstance(key, str) or not isinstance(item, str) for key, item in environment.items()
    ):
        raise TypeError("ClawMark routing.environment must map strings to strings")
    start_sidecar = _bool(merged["start_sidecar"], "routing.start_sidecar")
    sidecar_script = None
    if merged["sidecar_script"] is not None:
        sidecar_script = Path(_string(merged["sidecar_script"], "routing.sidecar_script"))
        if not sidecar_script.is_absolute():
            sidecar_script = clawopt_repo / sidecar_script
    sidecar_port_variable = merged["sidecar_port_variable"]
    if sidecar_port_variable is not None:
        sidecar_port_variable = _string(sidecar_port_variable, "routing.sidecar_port_variable")
    if start_sidecar:
        if sidecar_script is None or sidecar_port_variable is None:
            raise ValueError(
                "ClawMark routing.start_sidecar needs routing.sidecar_script and routing.sidecar_port_variable"
            )
        if not sidecar_script.is_file():
            raise FileNotFoundError(f"ClawMark routing sidecar script not found: {sidecar_script}")
    api_base = _string(merged["api_base"], "routing.api_base")
    if "{proxy_port}" not in api_base:
        raise ValueError("ClawMark routing.api_base must contain {proxy_port}")
    return RoutingSettings(
        clawopt_repo=clawopt_repo,
        proxy_config=_file(merged["proxy_config"], base_dir, "routing.proxy_config"),
        proxy_port=_positive_int(merged["proxy_port"], "routing.proxy_port"),
        served_model_id=_string(merged["served_model_id"], "routing.served_model_id"),
        start_sidecar=start_sidecar,
        sidecar_port=_positive_int(merged["sidecar_port"], "routing.sidecar_port"),
        sidecar_script=sidecar_script,
        sidecar_port_variable=sidecar_port_variable,
        uv_run=_string(merged["uv_run"], "routing.uv_run"),
        api_base=api_base,
        api_key=_string(merged["api_key"], "routing.api_key"),
        startup_timeout_seconds=_positive_int(merged["startup_timeout_seconds"], "routing.startup_timeout_seconds"),
        environment=dict(environment),
    )


def _relative_paths(value: JsonValue, label: str, *, allow_root: bool = False) -> tuple[PurePosixPath, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise TypeError(f"ClawMark {label} must be a list of non-empty strings")
    paths = []
    for item in value:
        path = PurePosixPath(item.rstrip("/") or ".")
        if path.is_absolute() or ".." in path.parts or (str(path) == "." and not allow_root):
            raise ValueError(f"ClawMark {label} entries must be repository-relative: {item!r}")
        paths.append(path)
    if len(set(paths)) != len(paths):
        raise ValueError(f"ClawMark {label} contains duplicates")
    return tuple(paths)


def _resolve(value: JsonValue, base_dir: Path, label: str) -> Path:
    path = Path(_string(value, label)).expanduser()
    return (path if path.is_absolute() else base_dir / path).resolve()


def _directory(value: JsonValue, base_dir: Path, label: str) -> Path:
    path = _resolve(value, base_dir, label)
    if not path.is_dir():
        raise FileNotFoundError(f"ClawMark {label} directory not found: {path}")
    return path


def _file(value: JsonValue, base_dir: Path, label: str) -> Path:
    path = _resolve(value, base_dir, label)
    if not path.is_file():
        raise FileNotFoundError(f"ClawMark {label} file not found: {path}")
    return path


def _string(value: JsonValue, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"ClawMark {label} must be a non-empty string")
    return value


def _strings(value: JsonValue, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item for item in value):
        raise TypeError(f"ClawMark {label} must be a non-empty list of strings")
    return tuple(value)


def _bool(value: JsonValue, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"ClawMark {label} must be a boolean")
    return value


def _positive_int(value: JsonValue, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"ClawMark {label} must be a positive integer")
    return value


def _nonnegative_int(value: JsonValue, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"ClawMark {label} must be a nonnegative integer")
    return value


def _nonnegative_float(value: JsonValue, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"ClawMark {label} must be a nonnegative number")
    return float(value)


def _require_git_commit(repo: Path, revision: str) -> None:
    completed = subprocess.run(
        ["git", "cat-file", "-e", f"{revision}^{{commit}}"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise ValueError(f"ClawMark base_revision {revision} is not a commit in {repo}")


def _git_path_exists(repo: Path, revision: str, path: PurePosixPath) -> bool:
    listed = subprocess.run(
        ["git", "ls-tree", "-z", "--name-only", revision, "--", path.as_posix()],
        cwd=repo,
        capture_output=True,
        check=True,
    ).stdout
    return listed == path.as_posix().encode("utf-8") + b"\0"


def _git_head(repo: Path) -> str | None:
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    return completed.stdout.strip() if completed.returncode == 0 else None

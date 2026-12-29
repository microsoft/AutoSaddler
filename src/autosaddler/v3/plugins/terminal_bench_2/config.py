"""Settings for Terminal-Bench 2.0 with a Terminus-2 agent harness.

Ported from the pre-V3 AutoSaddler Terminal-Bench 2 adapter (``adapters/terminal_bench_2_adapter``), which evolved
the ``reference_examples/terminal_bench_2`` project of a meta-harness repository (``agents/`` and
``prompt-templates/``) and scored each candidate with Harbor's ``terminal-bench@2.0`` dataset.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from autosaddler.v3.core.domain import Case, JsonValue, canonical_json, sha256_digest
from autosaddler.v3.plugins.terminal_bench_2.harbor import agent_wrapper_sha256

PATCH_PHASE_MODES = ("mixed", "full_coverage")
AUTH_MODES = ("azure_cli_helper", "api_key")
DEFAULT_AGENT_IMPORT_PATHS = ("agents.gepa_terminus2:AgentHarness", "agents.baseline_terminus2:AgentHarness")
_FULL_COMMIT = re.compile(r"[0-9a-fA-F]{40}")
_TASK_ID = re.compile(r"[a-z0-9][a-z0-9._-]*")
_IMPORT_PATH = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*")

_REQUIRED_KEYS = {
    "source_repo",
    "base_revision",
    "runtime_project_dir",
    "train_manifest",
    "development_manifest",
    "test_manifest",
    "model",
    "api_base",
}
_DEFAULTS: dict[str, JsonValue] = {
    "project_subdir": "reference_examples/terminal_bench_2",
    "writable_paths": ["agents", "prompt-templates"],
    "agent_import_paths": list(DEFAULT_AGENT_IMPORT_PATHS),
    "dataset": "terminal-bench@2.0",
    "task_oracle_source": None,
    "harbor_task_cache": "~/.cache/harbor/tasks",
    "api_version": "2025-04-01-preview",
    "auth_mode": "azure_cli_helper",
    "api_key": "EMPTY",
    "azure_config_dir": None,
    "azure_resource": None,
    "token_helper_ttl_ms": 2_700_000,
    "agent_kwargs": {"reasoning_effort": "xhigh"},
    "agent_setup_timeout_multiplier": 10.0,
    "delete_environment": False,
    "task_timeout_seconds": 10_800,
    "infrastructure_retries": 2,
    "rate_limit_backoff_seconds": 20.0,
    "rate_limit_backoff_jitter_seconds": 10.0,
    "train_max_concurrent": 3,
    "development_max_concurrent": 3,
    "repetitions": 1,
    "patch_phase_mode": "full_coverage",
    "capability_phase_max_iterations": 0,
}


@dataclass(frozen=True, slots=True)
class TerminalBench2Settings:
    source_repo: Path
    base_revision: str
    project_subdir: PurePosixPath
    runtime_project_dir: Path
    train_manifest: Path
    development_manifest: Path
    test_manifest: Path
    test_case_count: int
    writable_paths: tuple[PurePosixPath, ...]
    agent_import_paths: tuple[str, ...]
    dataset: str
    task_oracle_source: Path | None
    harbor_task_cache: Path
    model: str
    api_base: str
    api_version: str
    auth_mode: str
    api_key: str
    azure_config_dir: Path | None
    azure_resource: str | None
    token_helper_ttl_ms: int
    agent_kwargs: Mapping[str, str]
    agent_setup_timeout_multiplier: float
    delete_environment: bool
    task_timeout_seconds: int
    infrastructure_retries: int
    rate_limit_backoff_seconds: float
    rate_limit_backoff_jitter_seconds: float
    train_max_concurrent: int
    development_max_concurrent: int
    repetitions: int
    patch_phase_mode: str
    capability_phase_max_iterations: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, JsonValue], *, base_dir: Path) -> "TerminalBench2Settings":
        missing = sorted(_REQUIRED_KEYS - value.keys())
        extra = sorted(value.keys() - _REQUIRED_KEYS - _DEFAULTS.keys())
        if missing or extra:
            raise ValueError(f"Invalid Terminal-Bench 2 settings keys: missing={missing}, unexpected={extra}")
        merged = {**_DEFAULTS, **value}

        source_repo = _directory(merged["source_repo"], base_dir, "source_repo")
        base_revision = _string(merged["base_revision"], "base_revision")
        if not _FULL_COMMIT.fullmatch(base_revision):
            raise ValueError("Terminal-Bench 2 base_revision must be a full 40-character commit")
        _require_git_commit(source_repo, base_revision)
        project_subdir = _relative_paths([merged["project_subdir"]], "project_subdir", allow_root=True)[0]
        project_relative = _relative_paths(merged["writable_paths"], "writable_paths")
        writable_paths = tuple(_join(project_subdir, path) for path in project_relative)
        agent_import_paths = _strings(merged["agent_import_paths"], "agent_import_paths")
        for import_path in agent_import_paths:
            if not _IMPORT_PATH.fullmatch(import_path):
                raise ValueError(f"Terminal-Bench 2 agent import path must be module.path:Name: {import_path!r}")
        if not any(
            _git_path_exists(source_repo, base_revision, _join(project_subdir, agent_module_path(path)))
            for path in agent_import_paths
        ):
            raise ValueError(
                f"Terminal-Bench 2 seed revision {base_revision} has none of the agent modules {list(agent_import_paths)}"
            )
        ignored = _ignored_paths(source_repo, base_revision, writable_paths)
        if ignored:
            # Candidates are Git trees: a new file under an ignored writable path would never reach the candidate.
            raise ValueError(
                f"Terminal-Bench 2 writable paths are ignored by .gitignore at {base_revision}: {ignored}; "
                "new agent files there would be dropped from every candidate"
            )

        runtime_project_dir = _directory(merged["runtime_project_dir"], base_dir, "runtime_project_dir")
        if not (runtime_project_dir / ".venv/bin/harbor").is_file():
            raise FileNotFoundError(f"Terminal-Bench 2 runtime has no Harbor executable: {runtime_project_dir}")

        train_manifest = _file(merged["train_manifest"], base_dir, "train_manifest")
        development_manifest = _file(merged["development_manifest"], base_dir, "development_manifest")
        test_manifest = _file(merged["test_manifest"], base_dir, "test_manifest")
        train_ids = manifest_case_ids(train_manifest)
        development_ids = manifest_case_ids(development_manifest)
        test_ids = manifest_case_ids(test_manifest)
        _reject_split_overlap(train_ids, development_ids, test_ids)

        oracle_source = merged["task_oracle_source"]
        task_oracle_source = None
        if oracle_source is not None:
            task_oracle_source = _directory(oracle_source, base_dir, "task_oracle_source")
            missing_oracles = [case_id for case_id in train_ids if not (task_oracle_source / case_id).is_dir()]
            if missing_oracles:
                raise ValueError(f"Terminal-Bench 2 training task oracles are missing: {missing_oracles[:5]}")

        auth_mode = _string(merged["auth_mode"], "auth_mode")
        if auth_mode not in AUTH_MODES:
            raise ValueError(f"Terminal-Bench 2 auth_mode must be one of {list(AUTH_MODES)}")
        model = _string(merged["model"], "model")
        azure_config_dir = None
        azure_resource = None
        if auth_mode == "azure_cli_helper":
            if not model.startswith("azure/"):
                raise ValueError("Terminal-Bench 2 azure_cli_helper requires a model with the azure/ prefix")
            if merged["azure_config_dir"] is None:
                raise ValueError("Terminal-Bench 2 azure_cli_helper requires azure_config_dir")
            azure_config_dir = _directory(merged["azure_config_dir"], base_dir, "azure_config_dir")
            # The token audience of the model endpoint; deployment-specific, so it has no default.
            if merged["azure_resource"] is None:
                raise ValueError("Terminal-Bench 2 azure_cli_helper requires azure_resource")
            azure_resource = _string(merged["azure_resource"], "azure_resource")
        agent_kwargs = merged["agent_kwargs"]
        if not isinstance(agent_kwargs, Mapping) or any(
            not isinstance(key, str) or not key or not isinstance(item, str) for key, item in agent_kwargs.items()
        ):
            raise TypeError("Terminal-Bench 2 agent_kwargs must map strings to strings")
        if "api_base" in agent_kwargs:
            raise ValueError("Terminal-Bench 2 agent_kwargs may not override api_base; set api_base instead")

        patch_phase_mode = _string(merged["patch_phase_mode"], "patch_phase_mode")
        if patch_phase_mode not in PATCH_PHASE_MODES:
            raise ValueError(f"Terminal-Bench 2 patch_phase_mode must be one of {list(PATCH_PHASE_MODES)}")

        return cls(
            source_repo=source_repo,
            base_revision=base_revision.lower(),
            project_subdir=project_subdir,
            runtime_project_dir=runtime_project_dir,
            train_manifest=train_manifest,
            development_manifest=development_manifest,
            test_manifest=test_manifest,
            test_case_count=len(test_ids),
            writable_paths=writable_paths,
            agent_import_paths=agent_import_paths,
            dataset=_string(merged["dataset"], "dataset"),
            task_oracle_source=task_oracle_source,
            harbor_task_cache=_resolve(merged["harbor_task_cache"], base_dir, "harbor_task_cache"),
            model=model,
            api_base=_string(merged["api_base"], "api_base"),
            api_version=_string(merged["api_version"], "api_version"),
            auth_mode=auth_mode,
            api_key=_string(merged["api_key"], "api_key"),
            azure_config_dir=azure_config_dir,
            azure_resource=azure_resource,
            token_helper_ttl_ms=_positive_int(merged["token_helper_ttl_ms"], "token_helper_ttl_ms"),
            agent_kwargs=dict(agent_kwargs),
            agent_setup_timeout_multiplier=_positive_float(
                merged["agent_setup_timeout_multiplier"], "agent_setup_timeout_multiplier"
            ),
            delete_environment=_bool(merged["delete_environment"], "delete_environment"),
            task_timeout_seconds=_positive_int(merged["task_timeout_seconds"], "task_timeout_seconds"),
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
        )

    @property
    def harbor_executable(self) -> Path:
        return self.runtime_project_dir / ".venv/bin/harbor"

    @property
    def python_executable(self) -> Path:
        return self.runtime_project_dir / ".venv/bin/python"

    @property
    def terminus2_source(self) -> Path | None:
        """The installed Terminus-2 package, which candidates read to find overridable methods."""
        matches = sorted(self.runtime_project_dir.glob(".venv/lib/python*/site-packages/harbor/agents/terminus_2"))
        return matches[0] if matches else None

    def load_cases(self) -> tuple[tuple[Case, ...], tuple[Case, ...]]:
        return (
            self._cases(self.train_manifest, "train"),
            self._cases(self.development_manifest, "development"),
        )

    def _cases(self, manifest: Path, split: str) -> tuple[Case, ...]:
        return tuple(
            Case(case_id=case_id, split=split, payload={"category": category})  # type: ignore[arg-type]
            for case_id, category in manifest_categories(manifest)
        )

    @property
    def execution_fingerprint(self) -> str:
        return sha256_digest(
            canonical_json(
                {
                    "dataset": self.dataset,
                    "harbor_version": harbor_version(self.runtime_project_dir),
                    "model": self.model,
                    "api_base": self.api_base,
                    "api_version": self.api_version,
                    "auth_mode": self.auth_mode,
                    "azure_resource": self.azure_resource if self.auth_mode == "azure_cli_helper" else None,
                    "agent_kwargs": dict(sorted(self.agent_kwargs.items())),
                    "agent_setup_timeout_multiplier": self.agent_setup_timeout_multiplier,
                    "task_timeout_seconds": self.task_timeout_seconds,
                    "project_subdir": self.project_subdir.as_posix(),
                    "agent_import_paths": list(self.agent_import_paths),
                    "agent_wrapper_sha256": agent_wrapper_sha256() if self.auth_mode == "azure_cli_helper" else None,
                    "scoring": "binary_reward_gt_zero_v1",
                }
            )
        )


def agent_module_path(import_path: str) -> PurePosixPath:
    """``agents.gepa_terminus2:AgentHarness`` -> ``agents/gepa_terminus2.py``."""
    module = import_path.partition(":")[0]
    return PurePosixPath(*module.split(".")).with_suffix(".py")


def manifest_categories(path: Path) -> tuple[tuple[str, str | None], ...]:
    """``(task_id, category)`` in manifest order; a manifest is a list or an object of lists keyed by category."""
    value = json.loads(path.read_text(encoding="utf-8"))
    entries: list[tuple[str, str | None]] = []
    if isinstance(value, list):
        entries = [(item, None) for item in value]
    elif isinstance(value, dict):
        for group, items in value.items():
            if not isinstance(group, str) or not isinstance(items, list):
                raise TypeError(f"Terminal-Bench 2 split manifest groups must contain lists: {path}")
            entries.extend((item, group) for item in items)
    else:
        raise TypeError(f"Terminal-Bench 2 split manifest must be a list or an object: {path}")
    if not entries or any(not isinstance(case_id, str) or not _TASK_ID.fullmatch(case_id) for case_id, _ in entries):
        raise ValueError(f"Terminal-Bench 2 split manifest must contain task names: {path}")
    case_ids = [case_id for case_id, _ in entries]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError(f"Terminal-Bench 2 split manifest contains duplicate task IDs: {path}")
    return tuple(entries)


def manifest_case_ids(path: Path) -> tuple[str, ...]:
    return tuple(case_id for case_id, _ in manifest_categories(path))


def harbor_version(runtime_project_dir: Path) -> str | None:
    for metadata in sorted(runtime_project_dir.glob(".venv/lib/python*/site-packages/harbor-*.dist-info/METADATA")):
        for line in metadata.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Version:"):
                return line.partition(":")[2].strip()
    return None


def _join(root: PurePosixPath, path: PurePosixPath) -> PurePosixPath:
    return path if str(root) == "." else root / path


def _reject_split_overlap(*splits: Sequence[str]) -> None:
    seen: dict[str, int] = {}
    overlap = set()
    for index, split in enumerate(splits):
        for case_id in split:
            if case_id in seen and seen[case_id] != index:
                overlap.add(case_id)
            seen[case_id] = index
    if overlap:
        raise ValueError(
            f"Terminal-Bench 2 train, development, and test splits must be disjoint; overlap={sorted(overlap)}"
        )


def _relative_paths(value: JsonValue, label: str, *, allow_root: bool = False) -> tuple[PurePosixPath, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise TypeError(f"Terminal-Bench 2 {label} must be a list of non-empty strings")
    paths = []
    for item in value:
        path = PurePosixPath(item.rstrip("/") or ".")
        if path.is_absolute() or ".." in path.parts or (str(path) == "." and not allow_root):
            raise ValueError(f"Terminal-Bench 2 {label} entries must be relative: {item!r}")
        paths.append(path)
    if len(set(paths)) != len(paths):
        raise ValueError(f"Terminal-Bench 2 {label} contains duplicates")
    return tuple(paths)


def _resolve(value: JsonValue, base_dir: Path, label: str) -> Path:
    path = Path(_string(value, label)).expanduser()
    return (path if path.is_absolute() else base_dir / path).resolve()


def _directory(value: JsonValue, base_dir: Path, label: str) -> Path:
    path = _resolve(value, base_dir, label)
    if not path.is_dir():
        raise FileNotFoundError(f"Terminal-Bench 2 {label} directory not found: {path}")
    return path


def _file(value: JsonValue, base_dir: Path, label: str) -> Path:
    path = _resolve(value, base_dir, label)
    if not path.is_file():
        raise FileNotFoundError(f"Terminal-Bench 2 {label} file not found: {path}")
    return path


def _string(value: JsonValue, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"Terminal-Bench 2 {label} must be a non-empty string")
    return value


def _strings(value: JsonValue, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item for item in value):
        raise TypeError(f"Terminal-Bench 2 {label} must be a non-empty list of strings")
    if len(set(value)) != len(value):
        raise ValueError(f"Terminal-Bench 2 {label} contains duplicates")
    return tuple(value)


def _bool(value: JsonValue, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"Terminal-Bench 2 {label} must be a boolean")
    return value


def _positive_int(value: JsonValue, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"Terminal-Bench 2 {label} must be a positive integer")
    return value


def _nonnegative_int(value: JsonValue, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Terminal-Bench 2 {label} must be a nonnegative integer")
    return value


def _positive_float(value: JsonValue, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"Terminal-Bench 2 {label} must be a positive number")
    return float(value)


def _nonnegative_float(value: JsonValue, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"Terminal-Bench 2 {label} must be a nonnegative number")
    return float(value)


def _require_git_commit(repo: Path, revision: str) -> None:
    completed = subprocess.run(
        ["git", "cat-file", "-e", f"{revision}^{{commit}}"],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise ValueError(f"Terminal-Bench 2 base_revision {revision} is not a commit in {repo}")


def _git_path_exists(repo: Path, revision: str, path: PurePosixPath) -> bool:
    listed = subprocess.run(
        ["git", "ls-tree", "-z", "--name-only", revision, "--", path.as_posix()],
        cwd=repo,
        capture_output=True,
        check=True,
    ).stdout
    return listed == path.as_posix().encode("utf-8") + b"\0"


def _ignored_paths(repo: Path, revision: str, paths: Sequence[PurePosixPath]) -> list[str]:
    """Paths whose new files Git would ignore, judged by the ``.gitignore`` files at ``revision`` (and the
    repository's own excludes), with a probe file name that no bytecode rule matches."""
    listed = subprocess.run(
        ["git", "ls-tree", "-r", "-z", "--name-only", revision], cwd=repo, capture_output=True, check=True
    ).stdout
    ignore_files = [item for item in listed.decode("utf-8").split("\0") if item.rsplit("/", 1)[-1] == ".gitignore"]
    git_dir = subprocess.run(
        ["git", "rev-parse", "--absolute-git-dir"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="autosaddler-tb2-ignore-") as work_tree:
        for item in ignore_files:
            target = Path(work_tree, *PurePosixPath(item).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(
                subprocess.run(["git", "show", f"{revision}:{item}"], cwd=repo, capture_output=True, check=True).stdout
            )
        probes = [f"{path.as_posix()}/autosaddler_probe.py" for path in paths]
        completed = subprocess.run(
            ["git", f"--git-dir={git_dir}", f"--work-tree={work_tree}", "check-ignore", "--no-index", "--", *probes],
            cwd=work_tree,
            capture_output=True,
            text=True,
            check=False,
        )
    if completed.returncode not in (0, 1):
        raise RuntimeError(f"git check-ignore failed: {completed.stderr.strip()}")
    ignored = set(completed.stdout.splitlines())
    return [path.as_posix() for path, probe in zip(paths, probes, strict=True) if probe in ignored]

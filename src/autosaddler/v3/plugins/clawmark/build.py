"""Build an OpenClaw candidate's source and run it inside the ClawMark container.

Ported from ``autosaddler-exp`` (``adapters/openclaw_adapter/openclaw_build.py``). A candidate may edit any OpenClaw
source, so its ``dist/`` must be compiled. Builds are cached by a content hash of the build inputs, so candidates
that share source (for example config-only changes) reuse one build. The cached ``dist/``, the top-level
``skills/`` and ``openclaw.mjs`` are bind-mounted read-only over the OpenClaw installed in the ``clawmark-main``
image.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path

import yaml

_HASH_SKIP_DIRS = frozenset({".git", "node_modules", "dist", ".turbo", ".cache", ".autosaddler"})
_RUNTIME_ASSET_PATHS = ("skills",)


class BuildError(RuntimeError):
    """The OpenClaw source build failed or produced no ``dist/``."""


class OpenClawSourceBuilder:
    def __init__(
        self,
        *,
        cache_dir: Path,
        build_command: str,
        source_paths: Sequence[str],
        install_path: str,
        build_timeout_seconds: int,
    ) -> None:
        self.cache_dir = cache_dir
        self.build_command = build_command
        self.source_paths = tuple(dict.fromkeys((*source_paths, *_RUNTIME_ASSET_PATHS)))
        self.install_path = install_path.rstrip("/")
        self.build_timeout_seconds = build_timeout_seconds
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def source_hash(self, worktree: Path) -> str:
        """A deterministic hash of every file under the build source paths (missing paths count by name)."""
        entries: list[tuple[str, Path | None]] = []
        found_any = False
        for relative in sorted(self.source_paths):
            path = worktree / relative
            if path.is_dir():
                found_any = True
                for item in sorted(path.rglob("*")):
                    if item.is_file() and not any(part in _HASH_SKIP_DIRS for part in item.relative_to(worktree).parts):
                        entries.append((item.relative_to(worktree).as_posix(), item))
            elif path.is_file():
                found_any = True
                entries.append((relative, path))
            else:
                entries.append((relative, None))
        if not found_any:
            raise BuildError(f"None of the build source paths exist in {worktree}: {list(self.source_paths)}")
        digest = hashlib.sha256()
        for relative, item in sorted(entries, key=lambda entry: entry[0]):
            digest.update(relative.encode("utf-8") + b"\0")
            if item is not None:
                digest.update(item.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()[:16]

    def cached(self, worktree: Path) -> Path | None:
        slot = self.cache_dir / self.source_hash(worktree)
        return slot / "dist" if (slot / "dist").is_dir() and (slot / "skills").is_dir() else None

    def ensure_built(self, worktree: Path, *, log_path: Path | None = None) -> Path:
        """Return the cached ``dist/`` for this source, building it on a miss (fail loud)."""
        source_hash = self.source_hash(worktree)
        with self._lock(source_hash):
            slot = self.cache_dir / source_hash
            if (slot / "dist").is_dir() and (slot / "skills").is_dir():
                return slot / "dist"
            try:
                self._run_build(worktree, log_path)
                if not (worktree / "dist").is_dir():
                    raise BuildError(f"Build command produced no dist/ in {worktree}")
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                temporary = self.cache_dir / f".{source_hash}.tmp"
                if temporary.exists():
                    shutil.rmtree(temporary)
                temporary.mkdir()
                shutil.copytree(worktree / "dist", temporary / "dist", symlinks=True)
                if (worktree / "skills").is_dir():
                    shutil.copytree(worktree / "skills", temporary / "skills", symlinks=True)
                else:
                    # Always publish skills/, so the mount masks the image's bundled skills.
                    (temporary / "skills").mkdir()
                if slot.exists():
                    shutil.rmtree(slot)
                temporary.rename(slot)
            finally:
                for name in ("node_modules", "dist"):
                    if (worktree / name).exists():
                        shutil.rmtree(worktree / name, ignore_errors=True)
            return slot / "dist"

    def compose_mounts(self, built_dist: Path, worktree: Path) -> list[str]:
        built_dist = built_dist.resolve()
        built_skills = built_dist.parent / "skills"
        if not built_skills.is_dir():
            raise BuildError(f"Build cache slot has no skills directory: {built_skills}")
        mounts = [
            f"{built_dist}:{self.install_path}/dist:ro",
            f"{built_skills}:{self.install_path}/skills:ro",
        ]
        bootstrap = worktree.resolve() / "openclaw.mjs"
        if bootstrap.is_file():
            mounts.append(f"{bootstrap}:{self.install_path}/openclaw.mjs:ro")
        return mounts

    def _lock(self, source_hash: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(source_hash, threading.Lock())

    def _run_build(self, worktree: Path, log_path: Path | None) -> None:
        try:
            completed = subprocess.run(
                self.build_command,
                shell=True,
                executable="/bin/bash",
                cwd=worktree,
                capture_output=True,
                text=True,
                timeout=self.build_timeout_seconds,
            )
        except subprocess.TimeoutExpired as error:
            raise BuildError(f"OpenClaw build timed out after {self.build_timeout_seconds}s in {worktree}") from error
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text((completed.stdout or "") + "\n" + (completed.stderr or ""), encoding="utf-8")
        if completed.returncode != 0:
            tail = (completed.stdout or "")[-2000:] + "\n" + (completed.stderr or "")[-2000:]
            raise BuildError(f"OpenClaw build failed (exit {completed.returncode})\n--- output tail ---\n{tail}")


def write_compose_with_mounts(base_compose: Path, mounts: Sequence[str], destination: Path) -> Path:
    """Copy ``base_compose`` with ``mounts`` added to the ``main`` service (the OpenClaw sandbox)."""
    data = yaml.safe_load(base_compose.read_text(encoding="utf-8")) or {}
    services = data.get("services")
    if not isinstance(services, dict) or "main" not in services:
        raise BuildError(f"Compose file {base_compose} has no 'main' service")
    service = services["main"]
    volumes = list(service.get("volumes") or [])
    volumes.extend(mount for mount in mounts if mount not in volumes)
    service["volumes"] = volumes
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return destination

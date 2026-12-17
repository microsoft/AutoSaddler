"""Route the OpenClaw agent's model calls through ClawOpt capture proxies and an optional model sidecar.

Ported from ``autosaddler-exp`` (``adapters/openclaw_adapter/clawopt_routing.py``). Each evaluation worker gets its
own capture proxy on ``proxy_port + worker``, so the per-task trace (token usage, request and response bodies)
belongs to exactly one task. The proxies can forward to a local sidecar that authenticates the calls to the model
endpoint; the same sidecar can serve the optimizer's Copilot sessions.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

from autosaddler.v3.plugins.clawmark.config import RoutingSettings

logger = logging.getLogger(__name__)


class ClawOptRouter:
    def __init__(self, settings: RoutingSettings, *, workers: int, root: Path) -> None:
        if workers < 1:
            raise ValueError("ClawOpt router needs at least one worker")
        self.settings = settings
        self.workers = workers
        self.root = root
        self._sidecar: subprocess.Popen[bytes] | None = None
        self._proxies: list[subprocess.Popen[bytes] | None] = [None] * workers
        self._offsets: list[dict[str, int]] = [{} for _ in range(workers)]
        # Reentrant: stop() also runs from the SIGTERM/SIGHUP handler, which may interrupt this thread inside the lock.
        self._lock = threading.RLock()
        # Processes restarted by ensure_worker_ready whose readiness is still awaited (outside the lock).
        self._restarting: dict[str, subprocess.Popen[bytes]] = {}
        self._started = False

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            ports = [self.settings.proxy_port + worker for worker in range(self.workers)]
            if self.settings.start_sidecar:
                ports.insert(0, self.settings.sidecar_port)
            busy = [port for port in ports if not port_is_free(port)]
            if busy:
                raise RuntimeError(
                    "ClawOpt router ports already in use: "
                    + ", ".join(f":{port}" for port in busy)
                    + ". Another run or a stale router holds them; stop it or configure other ports."
                )
            try:
                if self.settings.start_sidecar:
                    self._start_sidecar()
                    self._wait_ready(self.settings.sidecar_port, self._sidecar, "sidecar")
                for worker in range(self.workers):
                    self._start_proxy(worker)
                    self._wait_ready(self.settings.proxy_port + worker, self._proxies[worker], f"proxy_w{worker}")
            except Exception:
                self._stop_locked()
                raise
            self._started = True

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def runner_environment(self, worker: int) -> dict[str, str]:
        """The variables ClawMark reads to reach this worker's proxy."""
        port = self.settings.proxy_port + worker
        return {
            "MODEL": self.settings.served_model_id,
            "ANTHROPIC_API_BASE": self.settings.api_base.format(proxy_port=port),
            "ANTHROPIC_API_KEY": self.settings.api_key,
        }

    def ensure_worker_ready(self, worker: int) -> None:
        """Restart a sidecar or proxy that exited since the last task."""
        if self.settings.start_sidecar:
            self._ensure_ready(
                "sidecar",
                "Model sidecar",
                self.settings.sidecar_port,
                lambda: self._sidecar,
                self._start_sidecar,
            )
        self._ensure_ready(
            f"proxy_w{worker}",
            f"ClawOpt proxy for worker {worker}",
            self.settings.proxy_port + worker,
            lambda: self._proxies[worker],
            lambda: self._start_proxy(worker),
        )

    def _ensure_ready(
        self,
        name: str,
        description: str,
        port: int,
        current: Callable[[], subprocess.Popen[bytes] | None],
        restart: Callable[[], None],
    ) -> None:
        # The restart happens under the lock, so concurrent callers start the process once; the wait for it to
        # become ready happens outside, so stop() (and other workers) are not blocked for the startup timeout.
        with self._lock:
            process = current()
            if process is None or self._restarting.get(name) is not process:
                if self._is_ready(port, process):
                    return
                logger.warning("%s is unavailable; restarting it", description)
                _terminate(process)
                restart()
                process = current()
                if process is not None:
                    self._restarting[name] = process
        try:
            self._wait_ready(port, process, name)
        finally:
            with self._lock:
                if self._restarting.get(name) is process:
                    del self._restarting[name]

    def snapshot_trace(self, worker: int, destination: Path) -> Path | None:
        """Move this worker's trace rows since the last snapshot to ``destination`` (and its bodies alongside)."""
        trace_dir = self._trace_dir(worker)
        if not trace_dir.is_dir():
            return None
        rows: list[str] = []
        bodies: list[str] = []
        for trace in sorted(path for path in trace_dir.glob("*.jsonl") if not path.name.endswith("_bodies.jsonl")):
            lines = trace.read_text(encoding="utf-8").splitlines(keepends=True)
            offset = self._offsets[worker].get(trace.name, 0)
            rows.extend(lines[offset if offset <= len(lines) else 0 :])
            trace.write_text("", encoding="utf-8")
            self._offsets[worker][trace.name] = 0
            body_file = trace.with_name(f"{trace.stem}_bodies.jsonl")
            if body_file.is_file():
                bodies.extend(body_file.read_text(encoding="utf-8").splitlines(keepends=True))
                body_file.write_text("", encoding="utf-8")
        if not rows:
            return None
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("".join(rows), encoding="utf-8")
        if bodies:
            destination.with_name(f"{destination.stem}_bodies.jsonl").write_text("".join(bodies), encoding="utf-8")
        return destination

    def discard_trace(self, worker: int) -> None:
        """Drop rows left by an interrupted earlier task on this worker."""
        trace_dir = self._trace_dir(worker)
        if trace_dir.is_dir():
            for trace in trace_dir.glob("*.jsonl"):
                trace.write_text("", encoding="utf-8")
        self._offsets[worker].clear()

    def _trace_dir(self, worker: int) -> Path:
        return self.root / "proxy_traces" / f"w{worker}"

    def _start_sidecar(self) -> None:
        assert self.settings.sidecar_script is not None and self.settings.sidecar_port_variable is not None
        environment = {
            **os.environ,
            **self.settings.environment,
            self.settings.sidecar_port_variable: str(self.settings.sidecar_port),
        }
        command = f"{self.settings.uv_run} python {shlex.quote(str(self.settings.sidecar_script))}"
        with self._log("sidecar") as log:
            # The child keeps its own copy of the log descriptor; the parent's is closed on leaving the block.
            self._sidecar = subprocess.Popen(
                supervised_command(command, parent_pid=os.getpid()),
                shell=True,
                executable="/bin/bash",
                cwd=self.settings.clawopt_repo,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def _start_proxy(self, worker: int) -> None:
        config = self._render_proxy_config(worker)
        port = self.settings.proxy_port + worker
        with self._log(f"proxy_w{worker}") as log:
            self._proxies[worker] = subprocess.Popen(
                supervised_command(
                    f"{self.settings.uv_run} clawopt-proxy --config {shlex.quote(str(config))} --port {port}",
                    parent_pid=os.getpid(),
                ),
                shell=True,
                executable="/bin/bash",
                cwd=self.settings.clawopt_repo,
                env={**os.environ, **self.settings.environment},
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def _render_proxy_config(self, worker: int) -> Path:
        """Point the proxy's cumulative trace at this worker's own directory (the source config is not changed)."""
        trace_dir = self._trace_dir(worker)
        trace_dir.mkdir(parents=True, exist_ok=True)
        text, count = re.subn(
            r"^trace_dir:\s*\S+\s*$",
            f"trace_dir: {trace_dir}",
            self.settings.proxy_config.read_text(encoding="utf-8"),
            count=1,
            flags=re.MULTILINE,
        )
        if count != 1:
            raise ValueError(f"Proxy config needs exactly one 'trace_dir:' line: {self.settings.proxy_config}")
        rendered = self.root / f"proxy.w{worker}.yaml"
        rendered.write_text(text, encoding="utf-8")
        return rendered

    def _log(self, name: str) -> BinaryIO:
        self.root.mkdir(parents=True, exist_ok=True)
        return (self.root / f"{name}.log").open("ab")

    def _is_ready(self, port: int, process: subprocess.Popen[bytes] | None) -> bool:
        if process is None or process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
                return response.status < 500
        except Exception:
            return False

    def _wait_ready(self, port: int, process: subprocess.Popen[bytes] | None, name: str) -> None:
        deadline = time.monotonic() + self.settings.startup_timeout_seconds
        while time.monotonic() < deadline:
            if process is not None and process.poll() is not None:
                raise RuntimeError(f"ClawOpt {name} exited during startup ({process.returncode}); see {self.root}")
            if self._is_ready(port, process):
                return
            time.sleep(0.5)
        raise TimeoutError(f"ClawOpt {name} not ready on :{port} after {self.settings.startup_timeout_seconds}s")

    def _stop_locked(self) -> None:
        for process in (*self._proxies, self._sidecar):
            _terminate(process)
        self._proxies = [None] * self.workers
        self._sidecar = None
        self._restarting.clear()
        self._started = False


def supervised_command(command: str, *, parent_pid: int, poll_seconds: float = 2.0) -> str:
    """Run ``command`` so that its whole process group is stopped once ``parent_pid`` is gone.

    The router's processes run in their own sessions, so they outlive the run when it dies without running its
    cleanup (for example on SIGKILL or an out-of-memory kill). A small bash loop watches the run and, once the run
    has exited, terminates its own process group (the caller starts it with ``start_new_session``). When the command
    exits by itself the loop ends with the command's status, so readiness checks still see the real state.
    """
    return (
        f"{{ {command}; }} & child=$!; "
        f"while kill -0 {parent_pid} 2>/dev/null && kill -0 $child 2>/dev/null; do sleep {poll_seconds}; done; "
        "if kill -0 $child 2>/dev/null; then kill -TERM 0; fi; "
        "wait $child"
    )


def port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", port))
        except OSError:
            return False
    return True


def _terminate(process: subprocess.Popen[bytes] | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)
    except (ProcessLookupError, PermissionError):
        return
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()

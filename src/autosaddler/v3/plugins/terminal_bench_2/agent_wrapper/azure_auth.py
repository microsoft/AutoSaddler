"""Refreshable Azure CLI bearer tokens for TerminalBench rollouts.

Ported unchanged from the pre-V3 AutoSaddler Terminal-Bench 2 adapter. This module runs inside Harbor's
Python environment (it is copied next to each task run), not inside AutoSaddler.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path


def _redact_cli_error(value: str) -> str:
    text = str(value)
    text = re.sub(
        r"(?i)(authorization\s*[:=]\s*)(?:bearer\s+)?[^\s,;]+",
        r"\1<redacted>",
        text,
    )
    text = re.sub(
        r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}",
        "Bearer <redacted>",
        text,
    )
    text = re.sub(
        r"\beyJ[A-Za-z0-9_-]{20,}(?:\.[A-Za-z0-9_-]+){1,2}\b",
        "<redacted-jwt>",
        text,
    )
    return text[-500:]


class AzureCliTokenProvider:
    """Return a cached bearer token from an isolated Azure CLI profile."""

    def __init__(
        self,
        azure_config_dir: str,
        azure_resource: str,
        token_helper_ttl_ms: int = 2_700_000,
        *,
        runner: Callable = subprocess.run,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        refresh_skew_s: float = 300.0,
    ) -> None:
        if not azure_config_dir:
            raise ValueError("azure_config_dir is required")
        if not azure_resource:
            raise ValueError("azure_resource is required")
        if token_helper_ttl_ms <= 0:
            raise ValueError("token_helper_ttl_ms must be positive")

        self.azure_config_dir = str(Path(azure_config_dir).expanduser().resolve())
        self.azure_resource = str(azure_resource)
        self.token_helper_ttl_s = token_helper_ttl_ms / 1000
        self._runner = runner
        self._clock = clock
        self._wall_clock = wall_clock
        self._refresh_skew_s = refresh_skew_s
        self._token: str | None = None
        self._expires_at = 0.0
        self._lock = threading.Lock()

    def __call__(self) -> str:
        with self._lock:
            now = self._clock()
            if self._token and now < self._expires_at:
                return self._token

            env = os.environ.copy()
            env["AZURE_CONFIG_DIR"] = self.azure_config_dir
            result = self._runner(
                [
                    "az",
                    "account",
                    "get-access-token",
                    "--resource",
                    self.azure_resource,
                    "--output",
                    "json",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            token = ""
            cache_ttl_s = self.token_helper_ttl_s
            if result.returncode == 0:
                raw_output = result.stdout.strip()
                try:
                    payload = json.loads(raw_output)
                    token = payload.get("accessToken", "")
                    if not isinstance(token, str):
                        raise TypeError("Azure CLI access token is not a string")
                    expires_at = _parse_expiry(payload)
                    remaining_s = expires_at - self._wall_clock() - self._refresh_skew_s
                    cache_ttl_s = max(
                        0.0,
                        min(self.token_helper_ttl_s, remaining_s),
                    )
                except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
                    token = ""
            if not token:
                detail = _redact_cli_error((result.stderr or "Azure CLI returned an invalid token response").strip())
                raise RuntimeError(
                    "TerminalBench Azure token acquisition failed for "
                    f"AZURE_CONFIG_DIR={self.azure_config_dir}: {detail[:500]}"
                )

            self._token = token
            self._expires_at = now + cache_ttl_s
            return token

    def clear(self) -> None:
        with self._lock:
            self._token = None
            self._expires_at = 0.0


def _parse_expiry(payload: dict) -> float:
    raw_expiry = payload.get("expires_on") or payload.get("expiresOn")
    if raw_expiry is None:
        raise ValueError("Azure CLI token response has no expiry")
    if isinstance(raw_expiry, int | float) or str(raw_expiry).isdigit():
        return float(raw_expiry)
    return datetime.fromisoformat(str(raw_expiry)).timestamp()

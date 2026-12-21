"""Inject a refreshable Azure CLI token into a TB2 candidate agent.

Ported from the pre-V3 AutoSaddler Terminal-Bench 2 adapter, plus ``run`` re-delivering a swallowed agent timeout
(see ``cancellation``). Unlike the adapter, the wrapper has no built-in endpoint: the endpoint and token resource come
from the environment that HarborRunner sets from the scenario settings. This module runs inside Harbor's Python
environment (it is copied next to each task run), not inside AutoSaddler.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path

from openai import AsyncAzureOpenAI

from .azure_auth import AzureCliTokenProvider
from .cancellation import run_cancellable

DEFAULT_API_VERSION = "2025-04-01-preview"


def _first_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _load_candidate() -> type:
    import_path = os.environ.get(
        "TBENCH_CANDIDATE_IMPORT_PATH",
        "agents.baseline_terminus2:AgentHarness",
    )
    module_name, separator, symbol = import_path.partition(":")
    if not separator or not module_name or not symbol:
        raise ValueError("TBENCH_CANDIDATE_IMPORT_PATH must use module.path:ClassName syntax")
    if module_name == __name__:
        raise ValueError("TerminalBench Azure token wrapper cannot wrap itself")
    return getattr(importlib.import_module(module_name), symbol)


_TOKEN_PROVIDER = AzureCliTokenProvider(
    _first_env(
        "TB2_AGENT_AZURE_CONFIG_DIR",
        "AGENT_AZURE_CONFIG_DIR",
        "AZURE_CONFIG_DIR",
        "TBENCH_AGENT_AZURE_CONFIG_DIR",
    )
    or "",
    _first_env("TB2_AGENT_AZURE_RESOURCE", "TBENCH_AGENT_AZURE_RESOURCE") or "",
    int(os.environ.get("TBENCH_AGENT_TOKEN_HELPER_TTL_MS", "2700000")),
)
_API_VERSION = os.environ.get("AZURE_API_VERSION", DEFAULT_API_VERSION)
CandidateAgentHarness = _load_candidate()


class AgentHarness(CandidateAgentHarness):
    """Candidate harness with a refreshable Azure AD token provider."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *args,
        **kwargs,
    ):
        provider = _first_env(
            "TB2_AGENT_MODEL_PROVIDER",
            "AGENT_MODEL_PROVIDER",
            "TBENCH_AGENT_PROVIDER",
        )
        if provider is None and model_name and "/" in model_name:
            provider = model_name.split("/", 1)[0]
        if provider != "azure":
            raise ValueError("TerminalBench Azure token wrapper requires provider=azure")

        configured_model = _first_env(
            "TB2_AGENT_MODEL",
            "AGENT_MODEL",
            "TBENCH_AGENT_MODEL",
        )
        if not configured_model and model_name:
            configured_model = model_name.split("/", 1)[-1]
        if not configured_model:
            raise ValueError("AGENT_MODEL is required for Azure TB2 evaluation")
        effective_model = configured_model if configured_model.startswith("azure/") else f"azure/{configured_model}"
        endpoint = _first_env(
            "TB2_AGENT_MODEL_ENDPOINT",
            "AGENT_MODEL_ENDPOINT",
            "MODEL_ENDPOINT",
            "TBENCH_AGENT_BASE_URL",
        )
        if not endpoint:
            raise ValueError("TB2_AGENT_MODEL_ENDPOINT is required for Azure TB2 evaluation")
        requested_reasoning_effort = kwargs.pop("reasoning_effort", None)
        reasoning_effort = (
            _first_env(
                "TB2_AGENT_REASONING_EFFORT",
                "AGENT_REASONING_EFFORT",
                "TBENCH_AGENT_REASONING_EFFORT",
            )
            or requested_reasoning_effort
            or "xhigh"
        )

        _TOKEN_PROVIDER()
        client = AsyncAzureOpenAI(
            base_url=endpoint,
            api_version=_API_VERSION,
            azure_ad_token_provider=_TOKEN_PROVIDER,
        )
        llm_kwargs = dict(kwargs.pop("llm_kwargs", None) or {})
        llm_kwargs.update(
            {
                "azure_ad_token_provider": _TOKEN_PROVIDER,
                "api_version": _API_VERSION,
                "client": client,
            }
        )
        kwargs.pop("api_base", None)
        kwargs.pop("model_info", None)
        model_info = {
            "litellm_provider": "azure",
            "mode": "chat",
            "max_input_tokens": 922000,
            "max_output_tokens": 128000,
            "supports_reasoning": True,
            "supports_tool_choice": True,
            "supports_function_calling": True,
            "supports_parallel_function_calling": True,
        }
        super().__init__(
            *args,
            logs_dir=logs_dir,
            model_name=effective_model,
            api_base=endpoint,
            reasoning_effort=reasoning_effort,
            model_info=model_info,
            llm_kwargs=llm_kwargs,
            **kwargs,
        )
        self._llm_kwargs = {
            "api_version": _API_VERSION,
            "authentication": "azure_cli_token_provider",
            "client": "preconfigured_async_azure_openai",
        }

    async def run(self, *args, **kwargs):
        return await run_cancellable(super().run(*args, **kwargs))

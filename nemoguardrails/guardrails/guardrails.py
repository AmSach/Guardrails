# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Top-level Guardrails interface module.

This module provides a simplified, user-friendly interface for interacting with
NeMo Guardrails. The Guardrails class wraps either IORails or LLMRails (chosen
automatically based on config) and provides a streamlined API for generating
LLM responses with programmable guardrails.
"""

import logging
from typing import AsyncIterator, Optional, Tuple, Union, cast, overload

from nemoguardrails.guardrails import configure_logging
from nemoguardrails.guardrails.guardrails_types import LLMMessages
from nemoguardrails.guardrails.iorails import IORails
from nemoguardrails.logging.explain import ExplainInfo
from nemoguardrails.rails.llm.config import RailsConfig, _get_flow_name
from nemoguardrails.rails.llm.llmrails import LLMRails
from nemoguardrails.rails.llm.options import GenerationResponse
from nemoguardrails.types import LLMModel

log = logging.getLogger(__name__)


# Set with flows supported by the IORailsEngine
IORAILS_RAILS = {"input", "output", "config"}
IORAILS_INPUT_FLOWS = {"content safety check input", "topic safety check input", "jailbreak detection model"}
IORAILS_OUTPUT_FLOWS = {"content safety check output"}


class Guardrails:
    """Top-level interface for NeMo Guardrails functionality."""

    config: RailsConfig

    def __init__(
        self,
        config: RailsConfig,
        llm: Optional[LLMModel] = None,
        verbose: bool = False,
        *,
        use_iorails: bool = True,  # False -> fall back to LLMRails instead
        require_iorails: bool = False,
    ):
        """Initialize a Guardrails instance.

        When ``use_iorails`` is True, the wrapper attempts to use the IORails engine.
        If the config or arguments are incompatible (an ``llm`` is provided, or the
        config contains flows IORails does not support), the wrapper falls back to
        LLMRails and logs a warning. Set ``require_iorails=True`` to raise a
        ``ValueError`` instead — use this when IORails-only features such as
        OpenTelemetry metrics are required.
        """

        self.config = config
        self.verbose = verbose

        if verbose:
            configure_logging(logging.DEBUG)
        else:
            configure_logging(logging.INFO)

        if use_iorails:
            fallback_reason = self._iorails_fallback_reason(llm)
            if fallback_reason is None:
                self._rails_engine = IORails(config)
            else:
                message = (
                    f"use_iorails=True was requested but IORails cannot be used: {fallback_reason}. "
                    "Falling back to LLMRails; IORails-only features (such as OpenTelemetry "
                    "metrics) will not be available."
                )
                if require_iorails:
                    raise ValueError(message)
                log.warning(message)
                self._rails_engine = LLMRails(config, llm, verbose)
        else:
            self._rails_engine = LLMRails(config, llm, verbose)

        # Track whether startup() has been called (supports lazy initialization)
        self._started = False

    @property
    def rails_engine(self) -> IORails | LLMRails:
        """Get immutable LLMRails object"""
        return self._rails_engine

    @staticmethod
    def _convert_to_messages(prompt: str | None = None, messages: LLMMessages | None = None) -> LLMMessages:
        """Return messages in standard format, converting a prompt string if needed.

        If messages is provided, returns it as-is.
        If prompt is provided, wraps it as [{"role": "user", "content": prompt}].
        """

        # Priority: messages first, then prompt
        if messages:
            return messages

        if prompt:
            # Convert string prompt to standard format
            return [{"role": "user", "content": prompt}]

        raise ValueError("Neither prompt nor messages provided for generation")

    async def _ensure_started(self) -> None:
        """Lazy initialization: call startup() on first use if not already started."""
        if not self._started:
            await self.startup()

    def generate(
        self, prompt: str | None = None, messages: LLMMessages | None = None, **kwargs
    ) -> Union[str, dict, GenerationResponse, Tuple[dict, dict]]:
        """Generate an LLM response synchronously with guardrails applied.
        Supported in both IORails and LLMRails
        """

        generate_messages = self._convert_to_messages(prompt, messages)
        return self.rails_engine.generate(messages=generate_messages, **kwargs)

    def _has_only_iorails_flows(self) -> bool:
        """Return True if every flow in the config can be handled by IORails."""
        return self._iorails_fallback_reason(llm=None) is None

    def _iorails_fallback_reason(self, llm: Optional[LLMModel]) -> Optional[str]:
        """Return None if IORails can handle this setup, else a human-readable reason."""
        if llm is not None:
            return "an `llm` argument was provided; IORails does not accept a custom LLM"

        unsupported_rails = sorted(self.config.rails.model_fields_set - IORAILS_RAILS)
        if unsupported_rails:
            return f"config has rails outside the IORails-supported set: {unsupported_rails}"

        unsupported_input = set()
        for flow in self.config.rails.input.flows:
            name = _get_flow_name(flow)
            if name and name not in IORAILS_INPUT_FLOWS:
                unsupported_input.add(name)
        if unsupported_input:
            return f"config has unsupported input flows: {sorted(unsupported_input)}"

        unsupported_output = set()
        for flow in self.config.rails.output.flows:
            name = _get_flow_name(flow)
            if name and name not in IORAILS_OUTPUT_FLOWS:
                unsupported_output.add(name)
        if unsupported_output:
            return f"config has unsupported output flows: {sorted(unsupported_output)}"

        return None

    @overload
    async def generate_async(self, prompt: str | None = None, messages: LLMMessages | None = None, **kwargs) -> str: ...

    @overload
    async def generate_async(
        self, prompt: str | None = None, messages: LLMMessages | None = None, **kwargs
    ) -> dict: ...

    @overload
    async def generate_async(
        self, prompt: str | None = None, messages: LLMMessages | None = None, **kwargs
    ) -> GenerationResponse: ...

    @overload
    async def generate_async(
        self, prompt: str | None = None, messages: LLMMessages | None = None, **kwargs
    ) -> tuple[dict, dict]: ...

    async def generate_async(
        self, prompt: str | None = None, messages: LLMMessages | None = None, **kwargs
    ) -> str | dict | GenerationResponse | tuple[dict, dict]:
        """Generate an LLM response asynchronously with guardrails applied.
        Supported by both LLMRails and IORails
        """
        await self._ensure_started()

        generate_messages = self._convert_to_messages(prompt, messages)
        return await self.rails_engine.generate_async(messages=generate_messages, **kwargs)

    def stream_async(
        self, prompt: str | None = None, messages: LLMMessages | None = None, **kwargs
    ) -> AsyncIterator[str | dict]:
        """Generate an LLM response asynchronously with streaming support."""

        stream_messages = self._convert_to_messages(prompt, messages)

        async def _with_startup(iterator: AsyncIterator[str | dict]) -> AsyncIterator[str | dict]:
            await self._ensure_started()
            async for chunk in iterator:
                yield chunk

        if isinstance(self.rails_engine, IORails):
            # IORails.stream_async() only accepts messages, options, include_metadata
            unsupported = set(kwargs) - {"options", "include_metadata"}
            if unsupported:
                log.warning("IORails stream_async: ignoring unsupported kwargs: %s", unsupported)
            return _with_startup(
                self.rails_engine.stream_async(
                    messages=stream_messages,
                    options=kwargs.get("options"),
                    include_metadata=kwargs.get("include_metadata", False),
                )
            )

        llmrails = cast(LLMRails, self.rails_engine)
        return _with_startup(llmrails.stream_async(messages=stream_messages, **kwargs))

    def explain(self) -> ExplainInfo:
        """Get the latest ExplainInfo object for debugging.
        Only supported for LLMRails
        """

        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support explain()")

        # self.rails_engine must be LLMRails since we raise above if we're using IORails
        llmrails = cast(LLMRails, self.rails_engine)
        return llmrails.explain()

    def update_llm(self, llm: LLMModel) -> None:
        """Replace the main LLM with a new one.
        Only supported for LLMRails, since IORails doesn't take LLM as argument
        """
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support update_llm()")

        # self.rails_engine must be LLMRails since we raise above if we're using IORails
        llmrails = cast(LLMRails, self.rails_engine)
        llmrails.update_llm(llm)

    async def startup(self) -> None:
        """Lifecycle method to start the rails engine.

        Idempotent: safe to call multiple times.  Also called automatically
        on first ``generate_async()`` if not called explicitly, so callers
        are not required to manage the lifecycle.

        The non-streaming admission queue is owned by ``IORails`` and is
        started/stopped as part of ``IORails.start()`` / ``stop()``.
        """
        if self._started:
            return
        if isinstance(self.rails_engine, IORails):
            await self.rails_engine.start()
        self._started = True

    async def shutdown(self) -> None:
        """Lifecycle method to stop the rails engine.

        Idempotent: safe to call multiple times.
        """
        if not self._started:
            return
        if isinstance(self.rails_engine, IORails):
            await self.rails_engine.stop()
        self._started = False

    async def __aenter__(self):
        """Async context manager entry."""
        await self.startup()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.shutdown()

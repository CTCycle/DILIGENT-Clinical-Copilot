# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from services.llm.client_runtime import ensure_runtime_client
from services.llm.provider_factory import select_llm_provider
from services.llm.runtime_config import LLMRuntimeConfig


###############################################################################
class ParserHost:
    client: Any | None
    model: str
    client_lock: asyncio.Lock
    client_loop_id: int | None
    client_provider: str | None
    runtime_revision: int
    forced_provider: str | None
    forced_model: str | None
    timeout_s: float

    # -------------------------------------------------------------------------
    async def ensure_client(self) -> None:
        revision = LLMRuntimeConfig.get_revision()
        resolved_provider, resolved_model = LLMRuntimeConfig.resolve_provider_and_model(
            "parser"
        )
        await ensure_runtime_client(
            self,
            provider=self.forced_provider or resolved_provider,
            model=self.forced_model or resolved_model,
            revision=revision,
            client_factory=lambda selected_provider, selected_model: (
                select_llm_provider(
                    provider=selected_provider,
                    default_model=selected_model,
                    timeout_s=self.timeout_s,
                    max_retries=0,
                )
            ),
        )

    # -------------------------------------------------------------------------
    @staticmethod
    def emit_progress(
        progress_callback: Callable[[float], None] | None,
        fraction: float,
    ) -> None:
        if progress_callback is None:
            return
        progress_callback(min(1.0, max(0.0, float(fraction))))

    # -------------------------------------------------------------------------
    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)

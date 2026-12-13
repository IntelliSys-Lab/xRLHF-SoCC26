"""LLM client that routes through the xRLHF router and survives migration.

Each request asks the router for its actor (the router may hold it until that actor has the
step's weights), generates there, and reports back what happened. When the router cuts an
actor, the aborted request comes back with the tokens generated so far; the client asks the
router again and continues from prompt + generated tokens on the new actor, the same
resume path as VERL's ``FullyAsyncLLMServerClient`` but without its fixed one-second wait.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional
from uuid import uuid4

import numpy as np
from verl.utils import normalize_token_ids
from verl.workers.rollout.llm_server import LLMServerClient
from verl.workers.rollout.replica import TokenOutput

from xrlhf.runtime.context import current_request

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_ABORTED = ("aborted", "abort")


def _merge(final: TokenOutput, output: TokenOutput) -> None:
    final.token_ids.extend(output.token_ids)
    if output.log_probs is not None:
        final.log_probs.extend(output.log_probs)
    if output.routed_experts is not None and len(output.token_ids) > 0:
        if final.routed_experts is None:
            final.routed_experts = output.routed_experts
        else:
            final.routed_experts = np.concatenate([final.routed_experts, output.routed_experts[-len(output.token_ids) :]])
    if output.num_preempted is not None:
        final.num_preempted = (final.num_preempted or 0) + output.num_preempted
    for key in ("response_topk_ids", "response_topk_log_probs"):
        if key in output.extra_fields:
            previous = final.extra_fields.get(key)
            final.extra_fields[key] = (
                output.extra_fields[key] if previous is None else np.concatenate([previous, output.extra_fields[key]])
            )
    final.stop_reason = output.stop_reason


class XRLHFClient(LLMServerClient):
    """Client for the ``XRLHFRouter`` actor (passed as ``load_balancer_handle``)."""

    def _response_budget(self) -> Optional[int]:
        rollout = getattr(getattr(self.config, "actor_rollout_ref", None), "rollout", None)
        value = getattr(rollout, "response_length", None)
        return value if isinstance(value, int) and value > 0 else None

    async def generate(
        self,
        request_id,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput:
        ctx = current_request()
        uid = ctx.uid if ctx is not None else None
        route_id = ctx.route_id if ctx is not None else str(request_id)
        prompt_ids = normalize_token_ids(prompt_ids)
        kwargs.pop("mm_processor_output", None)
        priority = kwargs.pop("priority", 0)
        extra: dict[str, Any] = {}
        if audio_data is not None:
            extra["audio_data"] = audio_data
        if mm_processor_kwargs:
            extra["mm_processor_kwargs"] = mm_processor_kwargs
        if priority:
            extra["priority"] = priority

        sampling_params = dict(sampling_params)
        limit_key = "max_tokens" if "max_tokens" in sampling_params else ("max_new_tokens" if "max_new_tokens" in sampling_params else None)
        budget = sampling_params.get(limit_key) if limit_key else None
        if budget is None:
            budget = self._response_budget()
            if budget is not None:
                limit_key = "max_tokens"
                sampling_params[limit_key] = budget

        final = TokenOutput(token_ids=[], log_probs=[], num_preempted=0)
        num_cached_tokens = None
        min_steps = max_steps = steps = None
        while True:
            server_id, server = await self._load_balancer.acquire.remote(route_id, uid=uid)
            output = None
            retry = False
            try:
                output = await server.generate.remote(
                    request_id=uuid4().hex,
                    prompt_ids=prompt_ids + final.token_ids,
                    sampling_params=sampling_params,
                    image_data=image_data,
                    video_data=video_data,
                    session_id=route_id,
                    **extra,
                )
                generated = len(final.token_ids) + len(output.token_ids)
                retry = output.stop_reason in _ABORTED and (budget is None or generated < budget)
            finally:
                # fire-and-forget: the router updates its bookkeeping and may cut or release actors
                self._load_balancer.release.remote(
                    server_id,
                    route_id,
                    uid,
                    aborted=retry,
                    response_len=len(final.token_ids) + (len(output.token_ids) if output is not None else 0),
                    failed=output is None,
                )
            _merge(final, output)
            if num_cached_tokens is None:
                num_cached_tokens = output.extra_fields.get("num_cached_tokens")
            steps = output.extra_fields.get("global_steps")
            min_steps = steps if min_steps is None else min_steps
            max_steps = steps
            if budget is not None:
                sampling_params[limit_key] = budget - len(final.token_ids)
                if len(final.token_ids) >= budget:
                    final.stop_reason = "length"
                    break
            if not retry:
                break

        final.extra_fields["global_steps"] = steps
        final.extra_fields["min_global_steps"] = min_steps
        final.extra_fields["max_global_steps"] = max_steps
        final.extra_fields["num_cached_tokens"] = num_cached_tokens
        return final

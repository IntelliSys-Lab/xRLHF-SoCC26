"""Single-turn agent loop that tells the LLM client which prompt a request belongs to.

Registered through ``rollout.agent.agent_loop_config_path`` (see
``xrlhf/config/agent_loop.yaml``) under the name ``xrlhf_single_turn``; the behaviour is
VERL's ``SingleTurnAgentLoop`` unchanged.
"""

from __future__ import annotations

from typing import Any

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop

from xrlhf.runtime.context import RequestContext, reset_request, set_request


class XRLHFSingleTurnAgentLoop(SingleTurnAgentLoop):
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        uid = kwargs.get("uid")
        ctx = RequestContext(uid=str(uid), session_id=int(kwargs.get("session_id", 0))) if uid is not None else None
        token = set_request(ctx)
        try:
            return await super().run(sampling_params, **kwargs)
        finally:
            reset_request(token)

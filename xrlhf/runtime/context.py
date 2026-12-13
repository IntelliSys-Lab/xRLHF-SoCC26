"""Per-request context shared by the agent loop and the LLM client.

VERL's agent loop knows each request's prompt uid and its sample index (``session_id``) but
does not pass them to ``LLMServerClient.generate``. The xRLHF agent loop stores them in a
context variable for the duration of ``run``; the client, called inside the same asyncio
task, reads them back. Nothing in VERL has to change.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class RequestContext:
    uid: str
    session_id: int

    @property
    def route_id(self) -> str:
        """Stable id of one response across resumes (prompt uid + sample index)."""
        return f"{self.uid}:{self.session_id}"


_CURRENT: ContextVar[RequestContext | None] = ContextVar("xrlhf_request", default=None)


def current_request() -> RequestContext | None:
    return _CURRENT.get()


def set_request(ctx: RequestContext | None):
    return _CURRENT.set(ctx)


def reset_request(token) -> None:
    _CURRENT.reset(token)

"""Phase 3 Local Interactive Visual Inspector & Human-in-the-Loop Garment Editor."""

from typing import TYPE_CHECKING, Any

from .session_store import (
    BatchJobManager,
    PanelNotFoundError,
    SeamNotFoundError,
    SessionNotFoundError,
    SessionStore,
    WorkbenchSession,
)

if TYPE_CHECKING:
    from .server import WorkbenchHTTPServer, create_server


def __getattr__(name: str) -> Any:
    if name in ("create_server", "WorkbenchHTTPServer"):
        from . import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BatchJobManager",
    "PanelNotFoundError",
    "SeamNotFoundError",
    "SessionNotFoundError",
    "SessionStore",
    "WorkbenchHTTPServer",
    "WorkbenchSession",
    "create_server",
]

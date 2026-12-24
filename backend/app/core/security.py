"""Access control: an API key when configured, otherwise this machine only."""

import hmac
from ipaddress import ip_address
from typing import Optional

from fastapi import HTTPException, WebSocketException, status
from starlette.requests import HTTPConnection

from .config import settings

KEY_HEADER = "x-api-key"
KEY_QUERY = "api_key"  # <img>, <video> and WebSocket cannot send headers


def _is_loopback(host: Optional[str]) -> bool:
    try:
        return ip_address(host or "").is_loopback
    except ValueError:
        return False


def _denial(connection: HTTPConnection) -> Optional[tuple[int, str]]:
    if settings.API_KEY:
        supplied = connection.headers.get(KEY_HEADER) or connection.query_params.get(KEY_QUERY) or ""
        if hmac.compare_digest(supplied.encode(), settings.API_KEY.encode()):
            return None
        return status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key"
    if not _is_loopback(connection.client.host if connection.client else None):
        return status.HTTP_403_FORBIDDEN, "Set API_KEY to allow access from other machines"
    # Without a key, a page on another site could still drive this API through the user's browser.
    origin = connection.headers.get("origin")
    if origin and origin not in settings.CORS_ORIGINS:
        return status.HTTP_403_FORBIDDEN, "Origin not allowed"
    return None


async def require_access(connection: HTTPConnection) -> None:
    """Router dependency for HTTP and WebSocket routes."""
    denial = _denial(connection)
    if denial is None:
        return
    if connection.scope["type"] == "websocket":
        raise WebSocketException(code=status.WS_1008_POLICY_VIOLATION, reason=denial[1])
    raise HTTPException(status_code=denial[0], detail=denial[1])

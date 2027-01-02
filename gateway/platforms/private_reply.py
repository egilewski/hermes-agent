"""Private system-reply routing shared by the gateway adapter delivery paths."""

from __future__ import annotations

import logging
from typing import Any, Optional

from agent.i18n import t

logger = logging.getLogger(__name__)


class EphemeralReply(str):
    """System notice that may be deleted after ``ttl_seconds`` by a capable adapter."""

    ttl_seconds: Optional[int]

    def __new__(cls, text: str, ttl_seconds: Optional[int] = None):
        instance = super().__new__(cls, text)
        instance.ttl_seconds = ttl_seconds
        return instance

    @property
    def text(self) -> str:
        return str.__str__(self)


class PrivateReply(EphemeralReply):
    """System reply whose full text must not default to a shared origin chat."""

    public_fallback: Optional[str]

    def __new__(
        cls,
        text: str,
        ttl_seconds: Optional[int] = None,
        public_fallback: Optional[str] = None,
    ):
        instance = super().__new__(cls, text, ttl_seconds=ttl_seconds)
        instance.public_fallback = public_fallback
        return instance


def supports_private_notice_delivery(adapter: Any, source: Any = None) -> bool:
    """Return whether an adapter overrides the base public-send implementation."""
    platform = str(getattr(getattr(source, "platform", None), "value", "")).lower()
    from gateway.session_identity import BROADCAST_DM_PLATFORMS
    if platform in BROADCAST_DM_PLATFORMS:
        return False
    from gateway.platforms.base import BasePlatformAdapter
    method = getattr(type(adapter), "send_private_notice", None)
    if method is not None and method is not BasePlatformAdapter.send_private_notice:
        return True
    return "send_private_notice" in getattr(adapter, "__dict__", {})


async def send_private_reply_or_fallback(
    adapter: Any,
    event: Any,
    reply: PrivateReply,
    *,
    reply_to: Optional[str] = None,
    metadata: Optional[dict[str, Any]] = None,
):
    """Deliver a marked reply privately, or only a neutral localized fallback."""
    from gateway.session import is_shared_audience

    source = getattr(event, "source", None)
    if source is None:
        from gateway.platforms.base import SendResult
        logger.warning("[%s] Dropping private reply: event has no source", adapter.name)
        return SendResult(success=False, error="missing message source")
    if not is_shared_audience(source):
        return await adapter._send_with_retry(
            chat_id=source.chat_id, content=reply.text, reply_to=reply_to, metadata=metadata)

    if supports_private_notice_delivery(adapter, source) and source.user_id:
        try:
            result = await adapter.send_private_notice(
                chat_id=source.chat_id, user_id=source.user_id, content=reply.text,
                reply_to=reply_to, metadata=metadata)
            if getattr(result, "success", False):
                return result
            logger.warning(
                "[%s] send_private_notice failed for private reply; using public fallback: %s",
                adapter.name, getattr(result, "error", "send returned success=False"),
            )
        except Exception:
            logger.warning(
                "[%s] send_private_notice raised for private reply; using public fallback",
                adapter.name, exc_info=True,
            )

    return await adapter._send_with_retry(
        chat_id=source.chat_id,
        content=reply.public_fallback or t("gateway.restart.command_received"),
        reply_to=reply_to,
        metadata=metadata,
    )

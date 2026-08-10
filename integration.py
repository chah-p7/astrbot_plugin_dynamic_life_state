from __future__ import annotations

import inspect
import logging
import sys
from typing import Any


INTERFACE_NAME = "dynamic_life_current_state"
CURRENT_STATE_API_VERSION = 4
_provider: Any | None = None
_logger = logging.getLogger(__name__)


def _matching_modules() -> list[Any]:
    current = sys.modules.get(__name__)
    return [
        module
        for name, module in list(sys.modules.items())
        if module is not None
        and (
            name == "astrbot_plugin_dynamic_life_state.integration"
            or name.endswith(".astrbot_plugin_dynamic_life_state.integration")
        )
        and module is not current
    ]


def _active_provider() -> Any | None:
    if _provider is not None:
        return _provider
    for module in _matching_modules():
        provider = getattr(module, "_provider", None)
        if provider is not None:
            return provider
    return None


def register_provider(provider: Any) -> None:
    global _provider
    _provider = provider
    for module in _matching_modules():
        setattr(module, "_provider", provider)


def unregister_provider(provider: Any) -> None:
    global _provider
    if _provider is provider:
        _provider = None
    for module in _matching_modules():
        if getattr(module, "_provider", None) is provider:
            setattr(module, "_provider", None)


async def get_current_state(
    *,
    umo: str = "",
    bot_id: str = "",
    logical_group_id: str = "",
    event: Any | None = None,
    at_time: int | None = None,
) -> list[dict[str, Any]]:
    provider = _active_provider()
    method = getattr(provider, "current_state_payload", None) if provider is not None else None
    if not callable(method):
        return []
    try:
        result = method(
            umo=umo,
            bot_id=bot_id,
            logical_group_id=logical_group_id,
            event=event,
            at_time=at_time,
        )
        if inspect.isawaitable(result):
            result = await result
    except Exception as exc:
        _logger.warning("DLS Current State provider failed: %s", exc, exc_info=True)
        return []
    return [dict(item) for item in result if isinstance(item, dict)] if isinstance(result, list) else []


def get_admin_state_snapshot(
    *,
    worldline_id: str = "",
    limit: int = 500,
) -> list[dict[str, Any]]:
    """Synchronously read DLS state versions for an in-process admin page."""
    provider = _active_provider()
    method = (
        getattr(provider, "admin_state_snapshot_payload", None)
        if provider is not None
        else None
    )
    if not callable(method):
        return []
    try:
        result = method(worldline_id=worldline_id, limit=limit)
        if inspect.isawaitable(result):
            close = getattr(result, "close", None)
            if callable(close):
                close()
            _logger.warning("DLS admin state snapshot provider must be synchronous")
            return []
    except Exception as exc:
        _logger.warning("DLS admin state snapshot failed: %s", exc, exc_info=True)
        return []
    return (
        [dict(item) for item in result if isinstance(item, dict)]
        if isinstance(result, list)
        else []
    )


def get_admin_state_schema() -> dict[str, Any]:
    provider = _active_provider()
    method = (
        getattr(provider, "admin_state_schema_payload", None)
        if provider is not None
        else None
    )
    if not callable(method):
        return {}
    try:
        result = method()
        if inspect.isawaitable(result):
            close = getattr(result, "close", None)
            if callable(close):
                close()
            return {}
    except Exception as exc:
        _logger.warning("DLS admin state schema failed: %s", exc, exc_info=True)
        return {}
    return dict(result) if isinstance(result, dict) else {}


async def revise_current_state(
    *,
    action: str,
    state_id: int,
    expected_current_id: int,
    expected_version: int,
    value: Any,
    value_format: str = "string",
    visibility: str = "",
    evidence_kind: str = "",
    confidence: float = 1.0,
    expiry_mode: str = "preserve",
    expires_at: int = 0,
    reason: str,
    idempotency_key: str,
    actor_id: str = "",
) -> dict[str, Any]:
    """Append an audited state correction or restoration.

    Identity and scope fields are intentionally absent: the provider resolves
    them from ``state_id`` and verifies the expected current version inside the
    same write transaction.
    """

    provider = _active_provider()
    method = (
        getattr(provider, "revise_current_state_payload", None)
        if provider is not None
        else None
    )
    if not callable(method):
        return {"success": False, "error": "provider_unavailable"}
    try:
        result = method(
            action=action,
            state_id=state_id,
            expected_current_id=expected_current_id,
            expected_version=expected_version,
            value=value,
            value_format=value_format,
            visibility=visibility,
            evidence_kind=evidence_kind,
            confidence=confidence,
            expiry_mode=expiry_mode,
            expires_at=expires_at,
            reason=reason,
            idempotency_key=idempotency_key,
            actor_id=actor_id,
        )
        if inspect.isawaitable(result):
            result = await result
    except Exception as exc:
        _logger.warning("DLS state revision failed: %s", exc, exc_info=True)
        return {"success": False, "error": "integration_failure"}
    return dict(result) if isinstance(result, dict) else {
        "success": False,
        "error": "invalid_provider_response",
    }


async def grant_state_knowledge(
    *,
    state_id: int,
    knower_ids: list[str],
    worldline_id: str,
    source_event_id: str,
    knowledge_kind: str = "direct_witness",
    confidence: float = 1.0,
    can_reshare: bool = False,
) -> dict[str, Any]:
    provider = _active_provider()
    method = (
        getattr(provider, "grant_state_knowledge_payload", None)
        if provider is not None
        else None
    )
    if not callable(method):
        return {"success": False, "error": "provider_unavailable", "granted": []}
    try:
        result = method(
            state_id=state_id,
            knower_ids=knower_ids,
            worldline_id=worldline_id,
            source_event_id=source_event_id,
            knowledge_kind=knowledge_kind,
            confidence=confidence,
            can_reshare=can_reshare,
        )
        if inspect.isawaitable(result):
            result = await result
    except Exception as exc:
        _logger.warning("DLS state knowledge grant failed: %s", exc, exc_info=True)
        return {"success": False, "error": "integration_failure", "granted": []}
    return dict(result) if isinstance(result, dict) else {
        "success": False,
        "error": "invalid_provider_response",
        "granted": [],
    }


def api_status() -> dict[str, Any]:
    provider = _active_provider()
    return {
        "name": INTERFACE_NAME,
        "version": CURRENT_STATE_API_VERSION,
        "available": provider is not None,
        "capabilities": {
            "get_current_state": bool(
                provider is not None
                and callable(getattr(provider, "current_state_payload", None))
            ),
            "get_admin_state_snapshot": bool(
                provider is not None
                and callable(
                    getattr(provider, "admin_state_snapshot_payload", None)
                )
            ),
            "get_admin_state_schema": bool(
                provider is not None
                and callable(getattr(provider, "admin_state_schema_payload", None))
            ),
            "grant_state_knowledge": bool(
                provider is not None
                and callable(getattr(provider, "grant_state_knowledge_payload", None))
            ),
            "revise_current_state": bool(
                provider is not None
                and callable(getattr(provider, "revise_current_state_payload", None))
            ),
        },
    }


sys.modules.setdefault(
    "astrbot_plugin_dynamic_life_state.integration", sys.modules[__name__]
)

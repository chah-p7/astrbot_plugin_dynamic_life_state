from __future__ import annotations

from collections.abc import Iterable


def session_scope_aliases(
    *,
    unified_msg_origin: str = "",
    logical_group_id: str = "",
    raw_group_id: str = "",
) -> set[str]:
    """Build stable and legacy aliases for one conversation scope."""
    umo = str(unified_msg_origin or "").strip()
    logical = str(logical_group_id or "").strip()
    raw = str(raw_group_id or "").strip()
    aliases = {umo} if umo else set()
    if logical:
        aliases.add(f"group:{logical}")
    if raw:
        aliases.add(f"raw_group:{raw}")
    return aliases


def is_session_enabled(
    *,
    mode: str,
    configured_scopes: Iterable[str],
    unified_msg_origin: str = "",
    logical_group_id: str = "",
    raw_group_id: str = "",
) -> bool:
    normalized_mode = str(mode or "none").strip().lower()
    configured = {
        str(item or "").strip() for item in configured_scopes if str(item or "").strip()
    }
    aliases = session_scope_aliases(
        unified_msg_origin=unified_msg_origin,
        logical_group_id=logical_group_id,
        raw_group_id=raw_group_id,
    )
    matched = bool(configured.intersection(aliases))
    if normalized_mode == "whitelist":
        return matched
    if normalized_mode == "blacklist":
        return not matched
    return True

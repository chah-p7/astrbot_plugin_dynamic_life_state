from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass, field
from typing import Any

from astrbot.api import logger


@dataclass(frozen=True, slots=True)
class BotMeshLifeSubject:
    bot_id: str
    display_name: str
    persona_prompt: str
    persona_scope: str = ""
    persona_fingerprint: str = ""
    provider_id: str = ""
    identity: dict[str, Any] = field(default_factory=dict)
    relations: tuple[dict[str, Any], ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class BotMeshLifeContext:
    active: bool
    current_bot_id: str = ""
    logical_group_id: str = ""
    raw_group_id: str = ""
    subjects: tuple[BotMeshLifeSubject, ...] = field(default_factory=tuple)
    error: str = ""

    @property
    def group_scope(self) -> str:
        return self.logical_group_id or self.raw_group_id


class BotMeshLifeBridge:
    """Small optional bridge; the life-state plugin still works without BotMesh."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self._module: Any | None = None

    def set_module_for_testing(self, module: Any | None) -> None:
        self._module = module

    @staticmethod
    def _loaded_integration_modules() -> list[Any]:
        result: list[Any] = []
        for name, module in list(sys.modules.items()):
            if module is None:
                continue
            module_path = str(getattr(module, "__file__", "") or "")
            fingerprint = f"{name} {module_path}".replace("-", "_").casefold()
            if "astrbot_plugin_botmesh" not in fingerprint:
                continue
            if any(
                callable(getattr(module, method_name, None))
                for method_name in (
                    "get_dynamic_life_state_context",
                    "get_proactive_topics_context",
                )
            ):
                result.append(module)
        return result

    def installed_module(self) -> Any | None:
        if not self.enabled:
            return None
        if self._module is not None:
            return self._module
        loaded = self._loaded_integration_modules()
        active = next(
            (module for module in loaded if getattr(module, "_provider", None) is not None),
            None,
        )
        if active is not None:
            return active
        try:
            imported = importlib.import_module("astrbot_plugin_botmesh.integration")
        except (ImportError, ModuleNotFoundError):
            return loaded[0] if loaded else None
        return imported

    async def resolve(self, *, umo: str, event: Any | None) -> BotMeshLifeContext:
        module = self.installed_module()
        if module is None:
            return BotMeshLifeContext(active=False, error="provider_unavailable")

        method = getattr(module, "get_dynamic_life_state_context", None)
        if callable(method):
            try:
                result = await method(umo=umo, event=event)
            except Exception as exc:
                logger.warning("[DynamicLifeState] BotMesh 生活状态接口失败: %s", exc)
                return BotMeshLifeContext(active=False, error="integration_failure")
            context = dict(result) if isinstance(result, dict) else {}
            if context.get("enabled"):
                try:
                    version = int(
                        context.get("dynamic_life_state_contract_version", 0)
                    )
                except (TypeError, ValueError):
                    version = 0
                if version >= 1:
                    subjects = self._subjects(context.get("subjects"))
                    current_bot_id = str(context.get("current_bot_id", "") or "").strip()
                    if current_bot_id and any(
                        item.bot_id == current_bot_id for item in subjects
                    ):
                        return BotMeshLifeContext(
                            active=True,
                            current_bot_id=current_bot_id,
                            logical_group_id=str(
                                context.get("logical_group_id", "") or ""
                            ).strip(),
                            raw_group_id=str(
                                context.get("raw_group_id", "") or ""
                            ).strip(),
                            subjects=subjects,
                        )
                    return BotMeshLifeContext(
                        active=False,
                        error="current_subject_unresolved",
                    )
            api_error = str(context.get("error", "api_unavailable") or "api_unavailable")
        else:
            api_error = "api_unavailable"

        # Compatibility with BotMesh versions that only expose proactive contract v2.
        fallback = getattr(module, "get_proactive_topics_context", None)
        if not callable(fallback):
            return BotMeshLifeContext(active=False, error=api_error)
        try:
            result = await fallback(umo=umo, event=event)
        except Exception:
            return BotMeshLifeContext(active=False, error=api_error)
        context = dict(result) if isinstance(result, dict) else {}
        if not context.get("enabled"):
            return BotMeshLifeContext(
                active=False,
                error=str(context.get("error", api_error) or api_error),
            )
        bot_id = str(context.get("bot_id", "") or "").strip()
        persona = str(context.get("persona_prompt", "") or "").strip()
        if not bot_id or not persona:
            return BotMeshLifeContext(active=False, error="legacy_context_incomplete")
        subject = BotMeshLifeSubject(
            bot_id=bot_id,
            display_name=bot_id,
            persona_prompt=persona,
            persona_scope=str(context.get("persona_scope", "") or "").strip(),
            persona_fingerprint=str(
                context.get("persona_fingerprint", "") or ""
            ).strip(),
        )
        return BotMeshLifeContext(
            active=True,
            current_bot_id=bot_id,
            logical_group_id=str(context.get("logical_group_id", "") or "").strip(),
            raw_group_id=str(context.get("raw_group_id", "") or "").strip(),
            subjects=(subject,),
        )

    @staticmethod
    def _subjects(raw: Any) -> tuple[BotMeshLifeSubject, ...]:
        if not isinstance(raw, list):
            return ()
        result: list[BotMeshLifeSubject] = []
        seen: set[str] = set()
        for item in raw:
            if not isinstance(item, dict):
                continue
            bot_id = str(item.get("bot_id", "") or "").strip()
            persona = str(item.get("persona_prompt", "") or "").strip()
            if not bot_id or not persona or bot_id in seen:
                continue
            relations_raw = item.get("relations", [])
            relations = tuple(
                dict(row)
                for row in relations_raw
                if isinstance(row, dict)
            ) if isinstance(relations_raw, list) else ()
            result.append(
                BotMeshLifeSubject(
                    bot_id=bot_id,
                    display_name=str(item.get("display_name", "") or bot_id).strip(),
                    persona_prompt=persona,
                    persona_scope=str(item.get("persona_scope", "") or "").strip(),
                    persona_fingerprint=str(
                        item.get("persona_fingerprint", "") or ""
                    ).strip(),
                    provider_id=str(item.get("provider_id", "") or "").strip(),
                    identity=(
                        dict(item.get("identity"))
                        if isinstance(item.get("identity"), dict)
                        else {}
                    ),
                    relations=relations,
                )
            )
            seen.add(bot_id)
        return tuple(result)

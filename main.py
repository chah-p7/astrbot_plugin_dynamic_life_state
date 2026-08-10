import datetime
import hashlib
import importlib
import inspect
import json
import re
import sqlite3
import time
import uuid
import zoneinfo
from dataclasses import dataclass
from typing import Any

from apscheduler.executors.asyncio import AsyncIOExecutor
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from astrbot.api import logger
from astrbot.api.all import Context, Star
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.core.agent.message import TextPart
from astrbot.core.config.astrbot_config import AstrBotConfig
from astrbot.core.provider.entities import ProviderRequest
from astrbot.core.star.star_tools import StarTools

from .core.generator import Generator
from .core.current_state import (
    DEFAULT_STATE_EVIDENCE_KIND,
    DEFAULT_STATE_TTLS,
    DEFAULT_STATE_VISIBILITY,
    ExtendedCurrentStateStore,
    STATE_LABELS,
    STATE_KEY_ALIASES,
    StateConflictError,
    VALID_STATE_EVIDENCE_KINDS,
    VALID_STATE_VISIBILITIES,
    format_current_state_block,
)
from .core.session_scope import is_session_enabled
from .core.botmesh_bridge import BotMeshLifeBridge, BotMeshLifeContext
from .core.group_generator import GroupGenerator, GroupScheduleSubject
from .core.injector import (
    build_fake_tool_call,
    build_injection_text,
    remove_fake_tool_call_from_context,
)
from .integration import register_provider, unregister_provider
from .core.state import (
    DEFAULT_GENERATE_TIME,
    NATURAL_SLOT_NAMES,
    BusinessCycle,
    DataManager,
    LifeState,
    SlotMatch,
    TemporaryScheduleOverride,
    build_business_cycle,
    find_slot_by_name,
    format_cycle,
    format_datetime,
    format_interval,
    parse_generate_time,
    resolve_business_cycle,
    resolve_entry_intervals,
    resolve_time_in_cycle,
    select_effective_slot,
    select_temporary_override,
)


def _extract_args_after(message_str: str, command: str) -> str | None:
    """从消息中提取指定命令之后的整段剩余文本。

    避免 AstrBot 命令解析按空格截断参数。
    """
    text = message_str.lstrip("/").strip()
    text = re.sub(r"\s+", " ", text)  # 归一化空白，对齐 AstrBot 命令匹配
    prefix = f"{command} "
    idx = text.find(prefix)
    if idx == -1:
        return None
    remainder = text[idx + len(prefix) :].strip()
    return remainder or None


@dataclass(slots=True)
class ScopeRuntime:
    scope_id: str
    source: str
    data_mgr: DataManager
    generator: Generator
    group_scope: str = ""
    logical_group_id: str = ""
    raw_group_id: str = ""
    bot_id: str = ""
    display_name: str = ""
    persona_prompt: str = ""
    persona_scope: str = ""
    persona_fingerprint: str = ""
    identity: dict[str, Any] | None = None
    relations: tuple[dict, ...] = ()


class DynamicLifeStatePlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        self.data_dir = StarTools.get_data_dir()
        self.extended_current_state_enabled = bool(
            self.config.get("extended_current_state_enabled", False)
        )
        self.current_state_store = (
            ExtendedCurrentStateStore(self.data_dir / "current_state.sqlite3")
            if self.extended_current_state_enabled
            else None
        )
        self.state_file = self.data_dir / "life_state.json"
        self._scope_runtimes: dict[str, ScopeRuntime] = {}
        self._group_members: dict[str, list[ScopeRuntime]] = {}
        self._session_rejections_logged: set[str] = set()
        register_provider(self)

    async def initialize(self):
        self.timezone = self._resolve_timezone()
        self.generate_time = self._resolve_generate_time()
        legacy_data_mgr = DataManager(self.state_file, self._cycle_for_date)
        self._legacy_runtime = ScopeRuntime(
            scope_id="astrbot:global",
            source="astrbot",
            data_mgr=legacy_data_mgr,
            generator=Generator(self.context, self.config, legacy_data_mgr),
        )
        # 保留旧属性，兼容其他插件或调试脚本的只读访问。
        self.data_mgr = legacy_data_mgr
        self.generator = self._legacy_runtime.generator
        self.botmesh = BotMeshLifeBridge(
            enabled=str(self.config.get("persona_source", "botmesh_auto"))
            != "astrbot"
        )
        self.group_generator = GroupGenerator(
            self.context,
            self.config,
            self.data_dir,
        )
        self._start_scheduler()

    async def terminate(self):
        self._stop_scheduler()
        unregister_provider(self)

    async def current_state_payload(
        self,
        *,
        umo: str = "",
        bot_id: str = "",
        logical_group_id: str = "",
        event: AstrMessageEvent | None = None,
        at_time: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return the requester-visible state snapshot for one worldline."""
        store = self.current_state_store
        if store is None:
            return []
        runtime: ScopeRuntime | None = None
        if event is not None:
            try:
                event_runtime, event_runtimes, _ = await self._runtime_bundle_for_event(event)
                runtime = event_runtime
                candidates = event_runtimes
            except Exception as exc:
                logger.warning(
                    "[DynamicLifeState] Current State 无法解析 BotMesh 运行域: %s",
                    exc,
                )
                runtime = None
                candidates = list(self._scope_runtimes.values())
        else:
            candidates = list(self._scope_runtimes.values())
        if runtime is None:
            for candidate in candidates:
                group_matches = not logical_group_id or logical_group_id in {
                    candidate.logical_group_id,
                    candidate.group_scope,
                }
                bot_matches = not bot_id or candidate.bot_id == bot_id
                if group_matches and bot_matches:
                    runtime = candidate
                    break
        if runtime is None:
            logger.warning(
                "[DynamicLifeState] current_state session_enabled=unknown runtime_found=false "
                "snapshot_count=0 injected_chars=0 umo=%s bot=%s logical_group=%s",
                umo,
                bot_id,
                logical_group_id,
            )
            return []
        if bot_id and runtime.bot_id and runtime.bot_id != bot_id:
            runtime = next(
                (
                    candidate
                    for candidate in candidates
                    if candidate.bot_id == bot_id
                    and (
                        not logical_group_id
                        or logical_group_id
                        in {candidate.logical_group_id, candidate.group_scope}
                    )
                ),
                None,
            )
        if runtime is None:
            logger.warning(
                "[DynamicLifeState] current_state session_enabled=unknown runtime_found=false "
                "snapshot_count=0 injected_chars=0 umo=%s bot=%s logical_group=%s",
                umo,
                bot_id,
                logical_group_id,
            )
            return []
        if not self._is_session_enabled(
            umo,
            logical_group_id=runtime.logical_group_id or logical_group_id,
            raw_group_id=runtime.raw_group_id,
        ):
            return []
        worldline_id = (
            runtime.logical_group_id
            or runtime.group_scope
            or logical_group_id
            or runtime.scope_id
            or "default"
        )
        subject_id = runtime.bot_id or bot_id or runtime.scope_id
        self._ensure_initial_states(candidates or [runtime], self._now())
        snapshot = store.visible_snapshot(
            worldline_id=worldline_id,
            requester_id=subject_id,
            at_time=at_time,
        )
        display_names = self._display_names_for_runtimes(candidates or [runtime])
        rows: list[dict[str, Any]] = []
        for record in snapshot:
            row = record.to_dict()
            row["subject_display_name"] = display_names.get(
                record.subject_id, record.subject_id
            )
            rows.append(row)
        logger.info(
            "[DynamicLifeState] current_state session_enabled=true runtime_found=true "
            "snapshot_count=%d injected_chars=0 delivery=provider scope=%s worldline=%s",
            len(rows),
            runtime.scope_id,
            worldline_id,
        )
        return rows

    def admin_state_snapshot_payload(
        self,
        *,
        worldline_id: str = "",
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Read-only state inventory for an in-process administrator page."""
        store = self.current_state_store
        if store is None:
            return []
        return store.admin_snapshot(worldline_id=worldline_id, limit=limit)

    def admin_state_schema_payload(self) -> dict[str, Any]:
        return {
            "states": {
                key: {
                    "key": key,
                    "label": STATE_LABELS.get(key, key),
                    "default_ttl_seconds": int(DEFAULT_STATE_TTLS[key]),
                    "default_visibility": DEFAULT_STATE_VISIBILITY[key],
                    "default_evidence_kind": DEFAULT_STATE_EVIDENCE_KIND[key],
                }
                for key in DEFAULT_STATE_TTLS
            },
            "visibilities": sorted(VALID_STATE_VISIBILITIES),
            "evidence_kinds": sorted(VALID_STATE_EVIDENCE_KINDS),
            "aliases": dict(STATE_KEY_ALIASES),
        }

    async def revise_current_state_payload(
        self,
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
        """Append an administrator correction without mutating old versions."""

        store = self.current_state_store
        if store is None:
            return {"success": False, "error": "state_store_disabled"}
        action = str(action or "").strip().casefold()
        if action not in {"correct", "restore"}:
            return {"success": False, "error": "invalid_action"}
        try:
            target_id = int(state_id)
            current_id = int(expected_current_id)
            current_version = int(expected_version)
        except (TypeError, ValueError):
            return {"success": False, "error": "invalid_revision"}
        reason = str(reason or "").strip()[:500]
        if not reason:
            return {"success": False, "error": "reason_required"}
        idempotency_key = str(idempotency_key or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9:._-]{7,127}", idempotency_key):
            return {"success": False, "error": "invalid_idempotency_key"}

        target = store.state_by_id(target_id)
        current = store.state_by_id(current_id)
        if target is None or current is None:
            return {"success": False, "error": "state_not_found"}
        identity = (
            target.worldline_id,
            target.scope_id,
            target.subject_id,
            target.state_key,
        )
        current_identity = (
            current.worldline_id,
            current.scope_id,
            current.subject_id,
            current.state_key,
        )
        if identity != current_identity:
            return {"success": False, "error": "state_scope_mismatch"}
        if action == "correct" and target.id != current.id:
            return {"success": False, "error": "current_state_required"}

        value_format = str(value_format or "string").strip().casefold()
        if value_format not in {"string", "json"}:
            return {"success": False, "error": "invalid_value_format"}
        if value_format == "string":
            normalized_value: Any = str(value or "").strip()
            if not normalized_value:
                return {"success": False, "error": "value_required"}
        else:
            normalized_value = value
        try:
            encoded_value = json.dumps(
                normalized_value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except (TypeError, ValueError):
            return {"success": False, "error": "invalid_json_value"}
        if len(encoded_value) > 20000:
            return {"success": False, "error": "value_too_large"}

        selected_visibility = str(visibility or current.visibility).strip().casefold()
        if selected_visibility not in VALID_STATE_VISIBILITIES:
            return {"success": False, "error": "invalid_visibility"}
        selected_evidence = str(
            evidence_kind or current.evidence_kind
        ).strip().casefold()
        if selected_evidence not in VALID_STATE_EVIDENCE_KINDS:
            return {"success": False, "error": "invalid_evidence_kind"}
        try:
            selected_confidence = float(confidence)
        except (TypeError, ValueError):
            return {"success": False, "error": "invalid_confidence"}
        if not 0 <= selected_confidence <= 1:
            return {"success": False, "error": "invalid_confidence"}

        now = int(time.time())
        effective_from = max(now, int(current.effective_from))
        expiry_mode = str(expiry_mode or "preserve").strip().casefold()
        selected_expires_at: int | None
        ttl_seconds: int | None = None
        if expiry_mode == "preserve":
            selected_expires_at = int(current.expires_at)
            if selected_expires_at and selected_expires_at <= effective_from:
                return {"success": False, "error": "preserved_expiry_is_past"}
        elif expiry_mode == "default":
            selected_expires_at = None
        elif expiry_mode == "never":
            selected_expires_at = 0
        elif expiry_mode == "custom":
            try:
                selected_expires_at = int(expires_at)
            except (TypeError, ValueError):
                return {"success": False, "error": "invalid_expiry"}
            if selected_expires_at <= effective_from:
                return {"success": False, "error": "invalid_expiry"}
        else:
            return {"success": False, "error": "invalid_expiry_mode"}

        transition_event_id = f"admin-state:{idempotency_key}"
        source_type = (
            "admin_state_correction"
            if action == "correct"
            else "admin_state_restore"
        )
        try:
            record = store.set_state(
                worldline_id=current.worldline_id,
                scope_id=current.scope_id,
                subject_id=current.subject_id,
                state_key=current.state_key,
                value=normalized_value,
                # This timestamp is assigned by the store, not supplied by the
                # administrator.  Keeping it unspecified makes a delayed retry
                # with the same idempotency key compare the same request.
                effective_from=None,
                expires_at=selected_expires_at,
                ttl_seconds=ttl_seconds,
                source_type=source_type,
                source_id=str(actor_id or "botmesh_memory_page").strip()[:160],
                confidence=selected_confidence,
                transition_event_id=transition_event_id,
                reason=reason,
                persona_fingerprint=current.persona_fingerprint,
                visibility=selected_visibility,
                owner_id=current.owner_id,
                evidence_kind=selected_evidence,
                expected_current_id=current_id,
                expected_current_version=current_version,
                force_new_version=True,
                base_state_id=target.id,
                inherit_knowledge_from_id=current.id,
            )
        except StateConflictError as exc:
            return {
                "success": False,
                "error": "state_conflict",
                "current_id": exc.current_id,
                "current_version": exc.current_version,
            }
        except ValueError as exc:
            return {
                "success": False,
                "error": "invalid_state_revision",
                "message": str(exc)[:300],
            }
        return {"success": True, "state": record.to_dict()}

    async def grant_state_knowledge_payload(
        self,
        *,
        state_id: int,
        knower_ids: list[str],
        worldline_id: str,
        source_event_id: str,
        knowledge_kind: str = "direct_witness",
        confidence: float = 1.0,
        can_reshare: bool = False,
    ) -> dict[str, Any]:
        """Grant knowledge without turning a private state into worldline-public data."""
        store = self.current_state_store
        worldline_id = str(worldline_id or "").strip()
        source_event_id = str(source_event_id or "").strip()
        if store is None or not worldline_id or not source_event_id:
            return {"success": False, "error": "invalid_request", "granted": []}
        record = store.state_by_id(int(state_id))
        if record is None or record.worldline_id != worldline_id:
            return {"success": False, "error": "state_scope_mismatch", "granted": []}
        allowed_knowers = {
            runtime.bot_id
            for runtime in self._scope_runtimes.values()
            if runtime.bot_id and self._worldline_id(runtime) == worldline_id
        }
        requested = {
            str(knower_id or "").strip()
            for knower_id in knower_ids
            if str(knower_id or "").strip()
        }
        rejected = sorted(requested - allowed_knowers)
        granted: list[str] = []
        for knower_id in sorted(requested.intersection(allowed_knowers)):
            store.grant_knowledge(
                state_id=record.id,
                knower_id=knower_id,
                worldline_id=worldline_id,
                knowledge_kind=knowledge_kind,
                source_event_id=source_event_id,
                confidence=confidence,
                can_reshare=can_reshare,
            )
            granted.append(knower_id)
        return {
            "success": bool(granted),
            "state_id": record.id,
            "worldline_id": worldline_id,
            "granted": granted,
            "rejected": rejected,
        }

    # =========================
    # 调度器
    # =========================

    def _resolve_timezone(self) -> zoneinfo.ZoneInfo:
        tz_setting = str(self.context.get_config().get("timezone") or "Asia/Shanghai")
        try:
            return zoneinfo.ZoneInfo(tz_setting)
        except (ValueError, zoneinfo.ZoneInfoNotFoundError):
            logger.error(
                f"[DynamicLifeState] 无效时区 {tz_setting!r}，回退为 Asia/Shanghai"
            )
            return zoneinfo.ZoneInfo("Asia/Shanghai")

    def _resolve_generate_time(self) -> str:
        configured = str(
            self.config.get("generate_time", DEFAULT_GENERATE_TIME)
        ).strip()
        try:
            parsed = parse_generate_time(configured)
        except ValueError as exc:
            logger.error(
                f"[DynamicLifeState] 无效 generate_time {configured!r}: {exc}; "
                f"回退为 {DEFAULT_GENERATE_TIME}"
            )
            return DEFAULT_GENERATE_TIME
        return parsed.strftime("%H:%M")

    def _now(self) -> datetime.datetime:
        return datetime.datetime.now(self.timezone)

    def _current_cycle(
        self,
        now: datetime.datetime | None = None,
    ) -> BusinessCycle:
        return resolve_business_cycle(
            self.generate_time,
            self.timezone,
            now or self._now(),
        )

    def _cycle_for_date(self, business_date: str) -> BusinessCycle:
        return build_business_cycle(
            business_date,
            self.generate_time,
            self.timezone,
        )

    def _get_or_create_scope_runtime(
        self,
        *,
        scope_id: str,
        group_scope: str,
        logical_group_id: str,
        raw_group_id: str,
        bot_id: str,
        display_name: str,
        persona_prompt: str,
        persona_scope: str,
        persona_fingerprint: str,
        identity: dict[str, Any],
        relations: tuple[dict, ...],
    ) -> ScopeRuntime:
        runtime = self._scope_runtimes.get(scope_id)
        if runtime is None:
            directory = hashlib.sha256(scope_id.encode("utf-8")).hexdigest()[:24]
            state_file = self.data_dir / "scopes" / directory / "life_state.json"
            data_mgr = DataManager(state_file, self._cycle_for_date)
            runtime = ScopeRuntime(
                scope_id=scope_id,
                source="botmesh",
                data_mgr=data_mgr,
                generator=Generator(self.context, self.config, data_mgr),
            )
            self._scope_runtimes[scope_id] = runtime
        runtime.group_scope = group_scope
        runtime.logical_group_id = logical_group_id
        runtime.raw_group_id = raw_group_id
        runtime.bot_id = bot_id
        runtime.display_name = display_name
        runtime.persona_prompt = persona_prompt
        runtime.persona_scope = persona_scope
        runtime.persona_fingerprint = persona_fingerprint
        runtime.identity = dict(identity)
        runtime.relations = relations
        self._save_scope_metadata(runtime)
        return runtime

    def _save_scope_metadata(self, runtime: ScopeRuntime) -> None:
        path = runtime.data_mgr.path.parent / "scope.json"
        payload = {
            "version": 1,
            "scope_id": runtime.scope_id,
            "source": runtime.source,
            "group_scope": runtime.group_scope,
            "logical_group_id": runtime.logical_group_id,
            "raw_group_id": runtime.raw_group_id,
            "bot_id": runtime.bot_id,
            "display_name": runtime.display_name,
            "persona_scope": runtime.persona_scope,
            "persona_fingerprint": runtime.persona_fingerprint,
            "updated_at": self._now().isoformat(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(path)

    async def _runtime_bundle_for_event(
        self,
        event: AstrMessageEvent,
    ) -> tuple[ScopeRuntime, list[ScopeRuntime], str]:
        umo = str(event.unified_msg_origin or "")
        context: BotMeshLifeContext | None = None
        if self.botmesh.enabled:
            context = await self.botmesh.resolve(umo=umo, event=event)
        if context is None or not context.active:
            return self._legacy_runtime, [self._legacy_runtime], "astrbot:global"

        group_identity = context.group_scope or umo
        group_scope = f"botmesh:{group_identity}"
        runtimes: list[ScopeRuntime] = []
        current: ScopeRuntime | None = None
        for subject in context.subjects:
            scope_id = f"botmesh:{subject.bot_id}:{group_identity}"
            runtime = self._get_or_create_scope_runtime(
                scope_id=scope_id,
                group_scope=group_scope,
                logical_group_id=context.logical_group_id,
                raw_group_id=context.raw_group_id,
                bot_id=subject.bot_id,
                display_name=subject.display_name,
                persona_prompt=subject.persona_prompt,
                persona_scope=subject.persona_scope,
                persona_fingerprint=subject.persona_fingerprint,
                identity=subject.identity,
                relations=subject.relations,
            )
            runtimes.append(runtime)
            if subject.bot_id == context.current_bot_id:
                current = runtime
        if current is None:
            logger.warning(
                "[DynamicLifeState] BotMesh 未返回当前 Bot %s 的 Persona，回退原生 Persona",
                context.current_bot_id,
            )
            return self._legacy_runtime, [self._legacy_runtime], "astrbot:global"
        self._group_members[group_scope] = runtimes
        return current, runtimes, group_scope

    @staticmethod
    def _group_subjects(runtimes: list[ScopeRuntime]) -> list[GroupScheduleSubject]:
        return [
            GroupScheduleSubject(
                bot_id=runtime.bot_id,
                display_name=runtime.display_name,
                persona_prompt=runtime.persona_prompt,
                persona_scope=runtime.persona_scope,
                persona_fingerprint=runtime.persona_fingerprint,
                relations=runtime.relations,
                scope_id=runtime.scope_id,
                data_mgr=runtime.data_mgr,
            )
            for runtime in runtimes
        ]

    @staticmethod
    def _display_names_for_runtimes(
        runtimes: list[ScopeRuntime],
    ) -> dict[str, str]:
        return {
            item.bot_id: item.display_name
            for item in runtimes
            if item.bot_id
        }

    def _is_generating(self, runtime: ScopeRuntime, group_scope: str) -> bool:
        if runtime.source == "botmesh" and len(self._group_members.get(group_scope, [])) > 1:
            return self.group_generator.is_generating(group_scope)
        return runtime.generator.is_generating

    @staticmethod
    def _bundle_is_complete(
        runtimes: list[ScopeRuntime],
        cycle: BusinessCycle,
    ) -> bool:
        for runtime in runtimes:
            state = runtime.data_mgr.get_by_cycle(cycle)
            if state is None or state.status != "ok":
                return False
            if (
                runtime.source == "botmesh"
                and state.persona_fingerprint != runtime.persona_fingerprint
            ):
                return False
        return True

    async def _generate_bundle(
        self,
        runtime: ScopeRuntime,
        runtimes: list[ScopeRuntime],
        group_scope: str,
        cycle: BusinessCycle,
        *,
        force: bool = False,
        extra: str | None = None,
    ) -> LifeState:
        if runtime.source != "botmesh":
            return await runtime.generator.generate(
                cycle,
                force=force,
                extra=extra,
                scope_id=runtime.scope_id,
            )
        if len(runtimes) == 1:
            state = await runtime.generator.generate(
                cycle,
                force=force,
                extra=extra,
                persona_override=runtime.persona_prompt,
                scope_id=runtime.scope_id,
                persona_source="botmesh",
                persona_fingerprint=runtime.persona_fingerprint,
            )
            await self._record_schedule_to_memory(runtime, state, cycle)
            return state
        try:
            states = await self.group_generator.generate(
                cycle,
                group_scope,
                self._group_subjects(runtimes),
                force=force,
                extra=extra,
            )
            runtime_by_bot = {item.bot_id: item for item in runtimes}
            for bot_id, state in states.items():
                target_runtime = runtime_by_bot.get(bot_id)
                if target_runtime is not None:
                    await self._record_schedule_to_memory(
                        target_runtime,
                        state,
                        cycle,
                        display_names={
                            item.bot_id: item.display_name
                            for item in runtimes
                            if item.bot_id
                        },
                    )
            return states[runtime.bot_id]
        except Exception as exc:
            logger.exception(
                "[DynamicLifeState] BotMesh 群联合日程生成失败 group=%s: %s",
                group_scope,
                exc,
            )
            return LifeState.from_cycle(
                cycle,
                status="failed",
                generated_at=self._now().isoformat(),
                scope_id=runtime.scope_id,
                persona_source="botmesh",
                persona_fingerprint=runtime.persona_fingerprint,
            )

    async def _record_schedule_to_memory(
        self,
        runtime: ScopeRuntime,
        state: LifeState,
        cycle: BusinessCycle,
        display_names: dict[str, str] | None = None,
    ) -> None:
        """把生成的日程写入 BotMesh 结构化记忆（按角色与业务日期去重）。"""
        if runtime.source != "botmesh" or state.status != "ok":
            return
        business_date = str(state.business_date or "").strip()
        if not business_date:
            return
        safe_scope = re.sub(r"[^0-9A-Za-z_.-]", "_", runtime.scope_id)
        marker = (
            self.data_dir
            / "memory_recorded"
            / f"{safe_scope}__{business_date}.json"
        )
        if marker.exists():
            return
        schedule_text = self._format_memory_schedule(
            runtime,
            state,
            cycle,
            display_names=display_names,
        )
        try:
            integration = importlib.import_module(
                "astrbot_plugin_botmesh_memory.integration"
            )
            method = getattr(integration, "record_exchange", None)
            if not callable(method):
                raise RuntimeError("BotMesh Memory 不支持 record_exchange")
            result = method(
                umo="",
                bot_id=runtime.bot_id,
                logical_group_id=runtime.logical_group_id,
                user_message="",
                assistant_message=schedule_text,
                source_kind="dynamic_life_state",
                event=None,
                extract=False,
                summarize=False,
            )
            if inspect.isawaitable(result):
                result = await result
            if not isinstance(result, dict) or not result.get("success"):
                error = (
                    result.get("error", "write_not_acknowledged")
                    if isinstance(result, dict)
                    else "write_not_acknowledged"
                )
                raise RuntimeError(str(error))
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(
                json.dumps(
                    {
                        "scope_id": runtime.scope_id,
                        "bot_id": runtime.bot_id,
                        "business_date": business_date,
                        "recorded_at": self._now().isoformat(),
                        "kind": "daily_schedule",
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            logger.info(
                "[DynamicLifeState] 日程已写入 BotMesh 记忆 scope=%s date=%s",
                runtime.scope_id,
                business_date,
            )
        except Exception as exc:
            logger.warning(
                "[DynamicLifeState] 写入 BotMesh 记忆失败 scope=%s: %s",
                runtime.scope_id,
                exc,
            )

    def _format_memory_schedule(
        self,
        runtime: ScopeRuntime,
        state: LifeState,
        cycle: BusinessCycle,
        display_names: dict[str, str] | None = None,
    ) -> str:
        names = dict(display_names or {})
        if runtime.bot_id:
            names.setdefault(runtime.bot_id, runtime.display_name)
        return self._format_full_state(
            state,
            cycle,
            display_names=names,
        )

    def _find_active_state(
        self,
        runtime: ScopeRuntime,
        now: datetime.datetime,
    ) -> tuple[LifeState, BusinessCycle] | None:
        state = runtime.data_mgr.find_active(now)
        if state is None:
            return None
        if (
            runtime.source == "botmesh"
            and state.persona_fingerprint != runtime.persona_fingerprint
        ):
            return None
        return state, state.to_cycle()

    def _select_current_state(
        self,
        runtime: ScopeRuntime,
        now: datetime.datetime,
    ) -> tuple[LifeState | None, BusinessCycle]:
        """选择起点最新的已存周期，或返回需要生成的配置周期。"""
        configured_cycle = self._current_cycle(now)
        active = self._find_active_state(runtime, now)
        if active is None:
            return None, configured_cycle
        state, frozen_cycle = active
        if frozen_cycle.start < configured_cycle.start:
            return None, configured_cycle
        return state, frozen_cycle

    def _start_scheduler(self):
        try:
            boundary_time = parse_generate_time(self.generate_time)

            self._scheduler = AsyncIOScheduler(
                timezone=self.timezone,
                executors={"default": AsyncIOExecutor()},
                job_defaults={
                    "coalesce": True,
                    "max_instances": 1,
                    "misfire_grace_time": 120,
                },
            )
            self._scheduler.add_job(
                self._daily_generate,
                "cron",
                hour=boundary_time.hour,
                minute=boundary_time.minute,
                id="dynamic_life_state_daily",
            )
            self._scheduler.start()
            logger.info(
                f"[DynamicLifeState] 调度器已启动，每日 {self.generate_time} 生成"
            )
        except Exception as e:
            logger.error(f"[DynamicLifeState] 调度器启动失败: {e}")

    def _stop_scheduler(self):
        try:
            if hasattr(self, "_scheduler") and self._scheduler.running:
                self._scheduler.shutdown()
        except Exception:
            pass

    async def _daily_generate(self):
        """每日定时生成任务。"""
        now = self._now()
        targets: list[tuple[ScopeRuntime, list[ScopeRuntime], str]] = [
            (self._legacy_runtime, [self._legacy_runtime], "astrbot:global")
        ]
        targets.extend(
            (members[0], members, group_scope)
            for group_scope, members in self._group_members.items()
            if members
        )
        for runtime, runtimes, group_scope in targets:
            if runtime.source == "botmesh" and len(runtimes) > 1:
                await self._generate_bundle(
                    runtime,
                    runtimes,
                    group_scope,
                    self._current_cycle(now),
                )
                continue
            data, cycle = self._select_current_state(runtime, now)
            if data:
                logger.info(
                    "[DynamicLifeState] scope=%s 已有最新周期 %s，跳过生成",
                    runtime.scope_id,
                    format_cycle(cycle),
                )
                continue
            await self._generate_bundle(runtime, runtimes, group_scope, cycle)

    # =========================
    # LLM 请求钩子
    # =========================

    @staticmethod
    def _worldline_id(runtime: ScopeRuntime) -> str:
        return (
            runtime.logical_group_id
            or runtime.group_scope
            or runtime.scope_id
            or "default"
        )

    def _ensure_initial_states(
        self,
        runtimes: list[ScopeRuntime],
        now: datetime.datetime,
    ) -> None:
        """Seed identity and initial relation state without overwriting transitions."""
        store = self.current_state_store
        if store is None:
            return
        started_at = int(now.timestamp())
        group_bot_ids = {item.bot_id for item in runtimes if item.bot_id}
        for runtime in runtimes:
            subject_id = runtime.bot_id or runtime.scope_id
            identity = runtime.identity or {}
            identity_values = {
                "soul_identity": str(
                    identity.get("soul_identity")
                    or identity.get("self_identity")
                    or ""
                ).strip(),
                "body_identity": str(identity.get("body_identity") or "").strip(),
            }
            for state_key, value in identity_values.items():
                if not value:
                    continue
                transition_event_id = hashlib.sha256(
                    json.dumps(
                        {
                            "kind": "initial_identity",
                            "worldline_id": self._worldline_id(runtime),
                            "scope_id": runtime.scope_id,
                            "subject_id": subject_id,
                            "state_key": state_key,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest()
                try:
                    store.ensure_initial_state(
                        worldline_id=self._worldline_id(runtime),
                        scope_id=runtime.scope_id,
                        subject_id=subject_id,
                        state_key=state_key,
                        value=value,
                        effective_from=started_at,
                        expires_at=0,
                        source_type="botmesh_persona_initial",
                        source_id=runtime.persona_fingerprint,
                        confidence=1.0,
                        transition_event_id=transition_event_id,
                        persona_fingerprint=runtime.persona_fingerprint,
                        reason="seed_identity_once",
                        visibility="public",
                        owner_id=subject_id,
                        evidence_kind="configured",
                    )
                except StateConflictError as exc:
                    logger.info(
                        "[DynamicLifeState] 初始身份状态已被更新版本覆盖，跳过迟到写入: "
                        "scope=%s key=%s current=%s/v%s",
                        runtime.scope_id,
                        state_key,
                        exc.current_id,
                        exc.current_version,
                    )
                except (OSError, sqlite3.Error, ValueError):
                    logger.exception(
                        "[DynamicLifeState] 初始身份状态写入失败: scope=%s key=%s",
                        runtime.scope_id,
                        state_key,
                    )

            relationship_stage = {
                str(item.get("target_id", "") or ""): str(
                    item.get("relationship_stage")
                    or item.get("relation_type")
                    or ""
                )
                for item in runtime.relations
                if str(item.get("target_id", "") or "").strip()
                and str(
                    item.get("relationship_stage")
                    or item.get("relation_type")
                    or ""
                ).strip()
            }
            if not relationship_stage:
                continue
            relationship_versions = {
                target_id: {
                    "version": int(item.get("relationship_state_version", 0) or 0),
                    "updated_at": int(
                        item.get("relationship_state_updated_at", 0) or 0
                    ),
                }
                for item in runtime.relations
                for target_id in (str(item.get("target_id", "") or ""),)
                if target_id in relationship_stage
            }
            known_by = tuple(
                target_id
                for target_id in relationship_stage
                if target_id in group_bot_ids and target_id != subject_id
            )
            transition_event_id = hashlib.sha256(
                json.dumps(
                    {
                        "kind": "relationship_stage_sync",
                        "worldline_id": self._worldline_id(runtime),
                        "scope_id": runtime.scope_id,
                        "subject_id": subject_id,
                        "relationship_stage": relationship_stage,
                        "relationship_versions": relationship_versions,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            try:
                store.set_state(
                    worldline_id=self._worldline_id(runtime),
                    scope_id=runtime.scope_id,
                    subject_id=subject_id,
                    state_key="relationship_stage",
                    value=relationship_stage,
                    effective_from=started_at,
                    expires_at=0,
                    source_type="botmesh_relationship_state",
                    source_id=runtime.persona_fingerprint,
                    confidence=1.0,
                    transition_event_id=transition_event_id,
                    persona_fingerprint=runtime.persona_fingerprint,
                    reason="sync_structured_relationship_stage",
                    visibility="shared",
                    owner_id=subject_id,
                    evidence_kind="configured",
                    known_by=known_by,
                    knowledge_kind="relation_participant",
                )
            except StateConflictError as exc:
                logger.info(
                    "[DynamicLifeState] 初始关系状态已被更新版本覆盖，跳过迟到写入: "
                    "scope=%s current=%s/v%s",
                    runtime.scope_id,
                    exc.current_id,
                    exc.current_version,
                )
            except (OSError, sqlite3.Error, ValueError):
                logger.exception(
                    "[DynamicLifeState] 初始关系状态写入失败: scope=%s",
                    runtime.scope_id,
                )

    def _visible_current_state_block(
        self,
        runtime: ScopeRuntime,
        runtimes: list[ScopeRuntime],
        now: datetime.datetime,
    ) -> tuple[str, int]:
        store = self.current_state_store
        if store is None:
            return "", 0
        requester_id = runtime.bot_id or runtime.scope_id
        records = store.visible_snapshot(
            worldline_id=self._worldline_id(runtime),
            requester_id=requester_id,
            at_time=int(now.timestamp()),
        )
        if not records:
            return "", 0
        return (
            format_current_state_block(
                records,
                max_chars=max(
                    600,
                    min(6000, int(self.config.get("current_state_max_chars", 2400))),
                ),
                subject_labels=self._display_names_for_runtimes(runtimes),
            ),
            len(records),
        )

    def _mirror_extended_current_state(
        self,
        runtime: ScopeRuntime,
        cycle: BusinessCycle,
        current_match: SlotMatch | None,
        now: datetime.datetime,
        participant_labels: dict[str, str],
    ) -> str:
        store = self.current_state_store
        if store is None:
            return ""
        worldline_id = self._worldline_id(runtime)
        subject_id = runtime.bot_id or runtime.scope_id
        start = int(
            (
                current_match.active_interval.start
                if current_match and current_match.active_interval
                else now
            ).timestamp()
        )
        slot_end = int(
            (
                current_match.active_interval.end
                if current_match and current_match.active_interval
                else cycle.end
            ).timestamp()
        )
        values: list[tuple[str, Any, int, str, str, str, float]] = []
        if current_match is not None:
            entry = current_match.entry
            source_id = (
                current_match.event_id
                or f"{runtime.scope_id}:{cycle.start.isoformat()}:{entry.time}"
            )
            values.extend(
                (
                    (
                        "current_activity",
                        entry.schedule,
                        slot_end,
                        "dls_schedule",
                        source_id,
                        "scheduled_external",
                        0.9,
                    ),
                    (
                        "schedule",
                        entry.schedule,
                        slot_end,
                        "dls_schedule",
                        source_id,
                        "scheduled_external",
                        0.9,
                    ),
                    (
                        "outfit",
                        entry.outfit,
                        slot_end,
                        "dls_schedule",
                        source_id,
                        "scheduled_external",
                        0.9,
                    ),
                    (
                        "current_location",
                        entry.location,
                        slot_end,
                        "dls_schedule",
                        source_id,
                        "scheduled_external",
                        0.9,
                    ),
                    (
                        "emotion",
                        entry.mood,
                        slot_end,
                        "dls_schedule",
                        source_id,
                        "inferred_internal",
                        0.55,
                    ),
                    (
                        "current_goal",
                        entry.goal,
                        slot_end,
                        "dls_schedule",
                        source_id,
                        "inferred_internal",
                        0.55,
                    ),
                    (
                        "physical_state",
                        entry.physical_state,
                        slot_end,
                        "dls_schedule",
                        source_id,
                        "inferred_internal",
                        0.55,
                    ),
                    (
                        "participants",
                        [
                            participant_labels.get(item, item)
                            for item in current_match.participant_bot_ids
                            if participant_labels.get(item, item)
                        ],
                        slot_end,
                        "dls_schedule",
                        source_id,
                        "scheduled_external",
                        0.9,
                    ),
                )
            )

        for (
            state_key,
            value,
            expires_at,
            source_type,
            source_id,
            evidence_kind,
            evidence_confidence,
        ) in values:
            if value in ("", None, [], {}):
                continue
            state_start = start
            fingerprint = hashlib.sha256(
                json.dumps(
                    {
                        "worldline_id": worldline_id,
                        "scope_id": runtime.scope_id,
                        "subject_id": subject_id,
                        "state_key": state_key,
                        "value": value,
                        "effective_from": state_start,
                        "expires_at": expires_at,
                        "source_type": source_type,
                        "source_id": source_id,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            try:
                store.set_state(
                    worldline_id=worldline_id,
                    scope_id=runtime.scope_id,
                    subject_id=subject_id,
                    state_key=state_key,
                    value=value,
                    effective_from=state_start,
                    expires_at=expires_at,
                    source_type=source_type,
                    source_id=source_id,
                    confidence=evidence_confidence,
                    transition_event_id=fingerprint,
                    persona_fingerprint=runtime.persona_fingerprint,
                    reason="mirror_effective_dls_state",
                    owner_id=subject_id,
                    evidence_kind=evidence_kind,
                )
            except StateConflictError as exc:
                logger.info(
                    "[DynamicLifeState] 扩展状态迟到或版本冲突，保留当前修正版: "
                    "scope=%s key=%s current=%s/v%s",
                    runtime.scope_id,
                    state_key,
                    exc.current_id,
                    exc.current_version,
                )
            except (OSError, sqlite3.Error, ValueError):
                logger.exception(
                    "[DynamicLifeState] 扩展 Current State 写入失败: scope=%s key=%s",
                    runtime.scope_id,
                    state_key,
                )
        snapshot = store.snapshot(
            worldline_id=worldline_id,
            scope_id=runtime.scope_id,
            subject_id=subject_id,
            at_time=int(now.timestamp()),
        )
        return format_current_state_block(snapshot.values(), max_chars=900)

    @filter.on_llm_request()
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest):
        """在每次 LLM 请求前注入当前时段的生活状态。"""

        runtime, runtimes, group_scope = await self._runtime_bundle_for_event(event)
        if not self._is_session_enabled(
            event.unified_msg_origin,
            logical_group_id=runtime.logical_group_id,
            raw_group_id=runtime.raw_group_id,
        ):
            return
        now = self._now()
        data, cycle = self._select_current_state(runtime, now)
        if data is None or (
            runtime.source == "botmesh"
            and len(runtimes) > 1
            and not self._bundle_is_complete(runtimes, cycle)
        ):
            if self._is_generating(runtime, group_scope):
                return  # 已有生成任务在跑，本轮跳过
            data = await self._generate_bundle(
                runtime,
                runtimes,
                group_scope,
                cycle,
            )

        if not data or data.status == "failed":
            return

        business_date = data.business_date
        participant_labels = self._display_names_for_runtimes(runtimes)
        if data.status == "ok":
            await self._record_schedule_to_memory(
                runtime,
                data,
                cycle,
                display_names=participant_labels,
            )

        # 选择当前时段
        current_match = select_effective_slot(data, cycle, now)
        self._ensure_initial_states(runtimes, now)
        for member in runtimes:
            if member.scope_id == runtime.scope_id:
                member_cycle = cycle
                member_match = current_match
            else:
                _member_data, member_cycle = self._select_current_state(member, now)
                member_match = (
                    select_effective_slot(_member_data, member_cycle, now)
                    if _member_data and _member_data.status == "ok"
                    else None
                )
            self._mirror_extended_current_state(
                member,
                member_cycle,
                member_match,
                now,
                participant_labels,
            )
        current_state_block, snapshot_count = self._visible_current_state_block(
            runtime, runtimes, now
        )

        # 解析注入方式
        injection_method = str(
            self.config.get("injection_mode", "extra_user_content_parts")
        )
        injection_method = self._resolve_injection_method(req, injection_method)

        # 清理上次注入残留
        self._cleanup_previous_injection(req)
        state_already_attached = bool(
            re.search(r"<current_state\b", self._request_context_text(req), re.I)
        )
        injected_chars = 0
        state_injected_chars = 0

        # 执行注入
        if injection_method == "extra_user_content_parts":
            inject_text = build_injection_text(
                data,
                cycle,
                current_match,
                now,
                participant_labels=participant_labels,
            )
            if current_state_block and not state_already_attached:
                inject_text = f"{inject_text}\n\n{current_state_block}"
                state_injected_chars = len(current_state_block)
            if req.extra_user_content_parts is None:
                req.extra_user_content_parts = []
            req.extra_user_content_parts.append(
                TextPart(text=inject_text).mark_as_temp()
            )
            injected_chars = len(inject_text)
            if self.config.get("debug_mode", False):
                logger.debug(f"[DynamicLifeState] 注入内容:\n{inject_text}")

        elif injection_method == "fake_tool_call":
            fake_messages = build_fake_tool_call(
                data,
                cycle,
                current_match,
                now,
                participant_labels=participant_labels,
            )
            req.contexts.extend(fake_messages)
            injected_chars = sum(
                len(str(item.get("content", "") or ""))
                for item in fake_messages
                if isinstance(item, dict)
            )
            if current_state_block and not state_already_attached:
                if req.extra_user_content_parts is None:
                    req.extra_user_content_parts = []
                req.extra_user_content_parts.append(
                    TextPart(text=current_state_block).mark_as_temp()
                )
                state_injected_chars = len(current_state_block)
                injected_chars += state_injected_chars
            if self.config.get("debug_mode", False):
                logger.debug(
                    f"[DynamicLifeState] 注入内容(fake_tool_call):\n"
                    f"{fake_messages[1]['content']}"
                )

        logger.info(
            "[DynamicLifeState] injection session_enabled=true runtime_found=true "
            "snapshot_count=%d injected_chars=%d state_injected_chars=%d "
            "state_already_attached=%s method=%s business_date=%s scope=%s slot=%s",
            snapshot_count,
            injected_chars,
            state_injected_chars,
            state_already_attached,
            injection_method,
            business_date,
            runtime.scope_id,
            current_match.entry.time if current_match else "N/A",
        )

    # =========================
    # 会话过滤
    # =========================

    def _is_session_enabled(
        self,
        unified_msg_origin: str,
        *,
        logical_group_id: str = "",
        raw_group_id: str = "",
    ) -> bool:
        mode = str(self.config.get("session_list_mode", "none")).strip()
        session_list: list[str] = list(self.config.get("session_list", []) or [])
        enabled = is_session_enabled(
            mode=mode,
            configured_scopes=session_list,
            unified_msg_origin=unified_msg_origin,
            logical_group_id=logical_group_id,
            raw_group_id=raw_group_id,
        )
        if not enabled:
            rejection_key = "\0".join(
                (unified_msg_origin, logical_group_id, raw_group_id, mode)
            )
            if rejection_key not in self._session_rejections_logged:
                self._session_rejections_logged.add(rejection_key)
                logger.warning(
                    "[DynamicLifeState] 会话未通过%s：umo=%s logical_group=%s raw_group=%s；请优先配置 group:<逻辑群名>",
                    mode,
                    unified_msg_origin,
                    logical_group_id,
                    raw_group_id,
                )
        return enabled

    @staticmethod
    def _request_context_text(req: ProviderRequest) -> str:
        chunks = [
            str(getattr(req, "system_prompt", "") or ""),
            str(getattr(req, "prompt", "") or ""),
        ]
        for part in getattr(req, "extra_user_content_parts", None) or []:
            chunks.append(str(getattr(part, "text", "") or ""))
        for item in getattr(req, "contexts", None) or []:
            if isinstance(item, dict):
                chunks.append(str(item.get("content", "") or ""))
            else:
                chunks.append(str(getattr(item, "content", item) or ""))
        return "\n".join(chunk for chunk in chunks if chunk)

    # =========================
    # 注入方式降级
    # =========================

    def _resolve_injection_method(self, req: ProviderRequest, configured: str) -> str:
        """对不兼容的 Provider 做降级。Gemini 不支持 fake_tool_call。"""
        if configured != "fake_tool_call":
            return configured
        try:
            provider = self.context.get_using_provider(req.session_id)
            provider_config = getattr(provider, "provider_config", {})
            provider_type = (
                str(provider_config.get("type", ""))
                if isinstance(provider_config, dict)
                else ""
            )
            model = provider.get_model() if hasattr(provider, "get_model") else ""
            if "googlegenai" in provider_type or "gemini" in str(model).lower():
                logger.info(
                    "[DynamicLifeState] Gemini 不支持 fake_tool_call，降级为 extra_user_content_parts"
                )
                return "extra_user_content_parts"
        except Exception:
            pass
        return configured

    # =========================
    # 注入残留清理
    # =========================

    def _cleanup_previous_injection(self, req: ProviderRequest):
        remove_fake_tool_call_from_context(req.contexts)

    # =========================
    # LLM Tool：按需查询完整状态
    # =========================

    @filter.llm_tool(name="get_full_dynamic_life_state")
    async def get_full_dynamic_life_state(
        self, event: AstrMessageEvent, date: str = ""
    ):
        """获取 Bot 当前或指定业务日期的完整生活状态。

        date 参数为可选，格式 YYYY-MM-DD，含义为业务日期。
        不传则返回当前业务周期状态。
        仅在用户明确询问"今天一整天在做什么""全天状态""完整日程""其他时间段的安排""回顾某天的状态"或类似问题时调用。
        普通日常对话中不要调用此工具，LLM 请求时已有的当前时段状态已足够回答问题。
        """
        runtime, runtimes, group_scope = await self._runtime_bundle_for_event(event)
        if not self._is_session_enabled(
            event.unified_msg_origin,
            logical_group_id=runtime.logical_group_id,
            raw_group_id=runtime.raw_group_id,
        ):
            return "当前会话未启用动态生活状态功能。"
        if self._is_generating(runtime, group_scope):
            return "生活状态正在生成中，请稍后再试。"

        now = self._now()
        if date:
            date = date.strip()
            try:
                datetime.date.fromisoformat(date)
            except ValueError:
                return "日期格式错误，请使用 YYYY-MM-DD 格式，例如 2026-07-01。"
            target_str = date
            data = runtime.data_mgr.get_latest_for_business_date(target_str)
        else:
            data, cycle = self._select_current_state(runtime, now)
            if data is None:
                return "当前时间没有已生成的生活状态。"
            target_str = data.business_date

        if not data:
            return f"{target_str} 的生活状态尚未生成。"
        if data.status == "failed":
            return f"{target_str} 的生活状态生成失败。"
        if date:
            cycle = data.to_cycle()

        display_names = self._display_names_for_runtimes(runtimes)
        return self._format_full_state(
            data,
            cycle,
            display_names=display_names,
        )

    @filter.llm_tool(name="update_dynamic_life_schedule")
    async def update_dynamic_life_schedule(
        self,
        event: AstrMessageEvent,
        schedule: str,
        duration_minutes: int = 60,
        outfit: str = "",
        participant_bot_ids: str = "",
        reason: str = "",
    ):
        """临时修改当前 Bot 接下来一段时间的真实日程状态。

        仅当角色在对话中已经明确决定立刻改变自己的行动计划时调用；不要在询问、假设、
        角色扮演举例或仅仅复述用户建议时调用。schedule 是已经决定执行的活动，
        duration_minutes 是持续分钟数。普通个人活动不要填写 participant_bot_ids。
        只有已确认的共同活动才填写参与 Bot 的精确 bot_id，多个 ID 用英文逗号分隔；
        插件会把同一客观活动同步到所有参与 Bot，但不会统一它们的主观想法。
        """
        if not bool(self.config.get("allow_bot_schedule_updates", True)):
            return "Bot 临时修改日程功能已关闭。"
        if not self._is_session_enabled(event.unified_msg_origin):
            return "当前会话未启用动态生活状态功能。"
        schedule = str(schedule or "").strip()
        if not schedule:
            return "修改失败：schedule 不能为空。"
        schedule = schedule[:500]
        outfit = str(outfit or "").strip()[:200]
        reason = str(reason or "").strip()[:500]
        try:
            duration = int(duration_minutes)
        except (TypeError, ValueError):
            return "修改失败：duration_minutes 必须是整数。"
        try:
            max_duration = int(
                self.config.get("bot_schedule_update_max_minutes", 360)
            )
        except (TypeError, ValueError):
            max_duration = 360
        max_duration = max(5, min(max_duration, 720))
        if duration < 5 or duration > max_duration:
            return f"修改失败：持续时间必须在 5–{max_duration} 分钟之间。"

        runtime, runtimes, group_scope = await self._runtime_bundle_for_event(event)
        if self._is_generating(runtime, group_scope):
            return "生活状态正在生成中，本次没有修改，请稍后再试。"
        now = self._now().replace(second=0, microsecond=0)
        data, cycle = self._select_current_state(runtime, now)
        if data is None or (
            runtime.source == "botmesh"
            and len(runtimes) > 1
            and not self._bundle_is_complete(runtimes, cycle)
        ):
            data = await self._generate_bundle(
                runtime,
                runtimes,
                group_scope,
                cycle,
            )
        if not data or data.status != "ok":
            return "当前生活状态不可用，本次没有修改。"

        requested_ids = [
            token
            for token in re.split(r"[,，、\s]+", str(participant_bot_ids or ""))
            if token
        ]
        runtime_by_bot = {
            item.bot_id: item for item in runtimes if item.bot_id
        }
        if requested_ids and runtime.source != "botmesh":
            return "当前不是 BotMesh 作用域，不能创建多 Bot 共同日程。"
        invalid = sorted(set(requested_ids) - set(runtime_by_bot))
        if invalid:
            return "修改失败：未知或不属于本群的 bot_id：" + "、".join(invalid)

        participant_ids = list(
            dict.fromkeys([runtime.bot_id, *requested_ids])
        ) if runtime.bot_id else []
        target_runtimes = (
            [runtime_by_bot[bot_id] for bot_id in participant_ids]
            if participant_ids
            else [runtime]
        )
        end = min(now + datetime.timedelta(minutes=duration), cycle.end)
        if end <= now:
            return "当前业务周期即将结束，本次没有修改。"
        event_id = f"dls-{uuid.uuid4().hex[:16]}"

        for target_runtime in target_runtimes:
            target_state = target_runtime.data_mgr.get_by_cycle(cycle)
            if target_state is None or target_state.status != "ok":
                return (
                    f"参与角色 {target_runtime.display_name or target_runtime.bot_id} "
                    "的状态不可用，本次没有修改。"
                )

        for target_runtime in target_runtimes:
            target_state = target_runtime.data_mgr.get_by_cycle(cycle)
            assert target_state is not None
            current_match = select_effective_slot(target_state, cycle, now)
            target_outfit = outfit if target_runtime is runtime and outfit else (
                current_match.entry.outfit if current_match else ""
            )
            target_state.temporary_overrides = [
                item
                for item in target_state.temporary_overrides
                if datetime.datetime.fromisoformat(item.end) > now
            ]
            target_state.temporary_overrides.append(
                TemporaryScheduleOverride(
                    start=now.isoformat(),
                    end=end.isoformat(),
                    schedule=schedule,
                    outfit=target_outfit,
                    reason=reason,
                    created_at=self._now().isoformat(),
                    source=runtime.bot_id or "astrbot",
                    event_id=event_id,
                    participant_bot_ids=participant_ids,
                )
            )
            target_runtime.data_mgr.set(target_state)

        participants_label = "、".join(
            runtime_by_bot[bot_id].display_name or bot_id
            for bot_id in participant_ids
        ) if participant_ids else "当前 Bot"
        return (
            f"临时日程已生效：{format_datetime(now)} 至 {format_datetime(end)}；"
            f"活动：{schedule}；参与：{participants_label}；事件 ID：{event_id}。"
        )

    @filter.llm_tool(name="clear_temporary_dynamic_life_schedule")
    async def clear_temporary_dynamic_life_schedule(self, event: AstrMessageEvent):
        """撤销当前正在生效的临时日程。

        仅当角色明确取消或结束刚才的临时安排时调用。共同日程会按事件 ID 从所有参与 Bot
        的客观状态中一起撤销，避免一边取消、另一边仍认为活动在进行。
        """
        if not bool(self.config.get("allow_bot_schedule_updates", True)):
            return "Bot 临时修改日程功能已关闭。"
        if not self._is_session_enabled(event.unified_msg_origin):
            return "当前会话未启用动态生活状态功能。"
        runtime, runtimes, _group_scope = await self._runtime_bundle_for_event(event)
        now = self._now()
        data, cycle = self._select_current_state(runtime, now)
        if data is None:
            return "当前没有可撤销的临时日程。"
        active = select_temporary_override(data.temporary_overrides, cycle, now)
        if active is None or not active.event_id:
            return "当前没有正在生效的临时日程。"
        changed = 0
        for target_runtime in runtimes:
            target_state = target_runtime.data_mgr.get_by_cycle(cycle)
            if target_state is None:
                continue
            previous = len(target_state.temporary_overrides)
            target_state.temporary_overrides = [
                item
                for item in target_state.temporary_overrides
                if item.event_id != active.event_id
            ]
            if len(target_state.temporary_overrides) != previous:
                target_runtime.data_mgr.set(target_state)
                changed += 1
        return f"已撤销临时日程事件 {active.event_id}，同步更新 {changed} 个 Bot。"

    # =========================
    # 状态格式化
    # =========================

    @staticmethod
    def _format_match_intervals(match: SlotMatch) -> str:
        return "、".join(format_interval(interval) for interval in match.intervals)

    def _format_current_state(
        self,
        state: LifeState,
        cycle: BusinessCycle,
        match: SlotMatch,
        *,
        natural_datetime: datetime.datetime | None = None,
        show_current: bool = True,
    ) -> str:
        time_label = "当前时段" if show_current else "时段"
        schedule_label = "当前安排" if show_current else "安排"
        outfit_label = "当前穿搭" if show_current else "穿搭"
        lines = [
            f"📅 业务日期：{state.business_date}",
            f"🔁 状态周期：{format_cycle(cycle)}",
        ]
        if natural_datetime is not None:
            natural_label = "当前自然日期时间" if show_current else "自然日期时间"
            lines.append(f"🗓️ {natural_label}：{format_datetime(natural_datetime)}")
        lines.extend(
            [
                f"🕐 {time_label}：{match.entry.time}",
                f"⌛ 时段范围：{self._format_match_intervals(match) or '无'}",
                f"📋 {schedule_label}：{match.entry.schedule}",
                f"👗 {outfit_label}：{match.entry.outfit}",
                f"🧭 状态来源：{state.persona_source or 'astrbot'}",
                f"✏️ 临时调整：{'是' if match.temporary else '否'}",
                f"⏰ 实际生成时间：{state.generated_at or '未知'}",
            ]
        )
        return "\n".join(lines)

    def _format_full_state(
        self,
        state: LifeState,
        cycle: BusinessCycle,
        display_names: dict[str, str] | None = None,
    ) -> str:
        names = display_names or {}
        lines = [
            f"📅 今日日程（{state.business_date}）",
            f"⏱️ 时间范围：{format_cycle(cycle)}",
            f"📝 日程概览：{state.schedule_summary or '无'}",
            f"🎨 今日氛围：{state.style_summary or '无'}",
            "",
            "🕐 时间线：",
        ]
        for entry in state.timeline:
            intervals = resolve_entry_intervals(entry, cycle)
            interval_text = "、".join(format_interval(item) for item in intervals)
            outfit_text = f"｜👗 {entry.outfit}" if entry.outfit else ""
            lines.append(
                f"· {entry.time}（{interval_text or '全天'}）："
                f"{entry.schedule}{outfit_text}"
            )
        if state.temporary_overrides:
            lines.extend(("", "✏️ 临时调整："))
            for override in state.temporary_overrides:
                participant_names = "、".join(
                    names.get(pid) or pid
                    for pid in override.participant_bot_ids
                ) or "仅自己"
                lines.append(
                    f"· {format_datetime(override.start)} 至 {format_datetime(override.end)}："
                    f"{override.schedule}（参与：{participant_names}）"
                )
        lines.append("")
        lines.append(
            f"🧭 状态来源：{state.persona_source or 'astrbot'}"
            f"（生成于 {state.generated_at or '未知'}）"
        )
        return "\n".join(lines)

    def _format_group_run_status(
        self,
        group_scope: str,
        *,
        heading: str = "联合生成状态",
    ) -> str:
        run = self.group_generator.latest_run(group_scope)
        if run is None:
            return f"{heading}：没有找到生成记录。"
        labels = {
            "generating": "正在请求日程",
            "request_failed": "日程请求失败",
            "empty_response": "模型未返回最终正文",
            "raw_received": "已保存原始回复，等待或准备标准化",
            "normalizing": "正在标准化原始回复",
            "normalization_failed": "标准化请求失败",
            "validation_failed": "标准化结果校验失败",
            "completed": "已完成",
        }
        status = str(run.get("status", "") or "unknown")
        lines = [
            f"{heading}：{labels.get(status, status)}",
            f"请求编号：{run.get('request_id') or '未知'}",
            f"业务日期：{run.get('business_date') or '未知'}",
            f"生成模型：{run.get('provider_id') or '未知'}",
            f"已保存原始回复：{'是' if run.get('raw_text') else '否'}",
            f"标准化尝试次数：{run.get('normalization_attempts', 0)}",
            f"更新时间：{run.get('updated_at') or '未知'}",
        ]
        if run.get("parse_source"):
            lines.append(f"有效结果来源：{run['parse_source']}")
        if run.get("raw_source"):
            source_labels = {
                "completion": "模型最终正文",
                "reasoning_fallback": "模型 reasoning-only 返回",
                "empty": "空响应",
            }
            raw_source = str(run["raw_source"])
            lines.append(
                f"原始回复来源：{source_labels.get(raw_source, raw_source)}"
            )
        diagnostics = run.get("response_diagnostics")
        if isinstance(diagnostics, dict) and diagnostics:
            lines.append(
                "响应诊断："
                f"正文 {diagnostics.get('completion_chars', 0)} 字符，"
                f"推理 {diagnostics.get('reasoning_chars', 0)} 字符，"
                f"结束原因 {diagnostics.get('finish_reason') or '未知'}"
            )
        if run.get("error"):
            lines.append(f"错误：{run['error']}")
        return "\n".join(lines)

    def _format_generation_failure(
        self,
        runtime: ScopeRuntime,
        group_scope: str,
        fallback: str,
    ) -> str:
        if runtime.source != "botmesh":
            return fallback
        run = self.group_generator.latest_run(group_scope)
        if run is None:
            return fallback
        return self._format_group_run_status(
            group_scope,
            heading="状态生成未完成",
        )

    # =========================
    # 命令：/dls
    # =========================

    @filter.command_group("dls")
    def dls(self):
        pass

    @dls.command("enable")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def dls_enable(self, event: AstrMessageEvent):
        """在当前群开启动态生活状态。"""
        if not event.get_group_id():
            yield event.plain_result("该命令只能在群聊中使用。")
            return
        selector = str(event.unified_msg_origin or "").strip()
        if not selector:
            yield event.plain_result("无法识别当前群的会话标识，未修改配置。")
            return
        mode = str(self.config.get("session_list_mode", "whitelist") or "whitelist")
        entries = list(
            dict.fromkeys(
                str(item or "").strip()
                for item in (self.config.get("session_list", []) or [])
                if str(item or "").strip()
            )
        )
        if mode == "blacklist":
            entries = [item for item in entries if item != selector]
        elif mode != "none":
            mode = "whitelist"
            if selector not in entries:
                entries.append(selector)
        self.config["session_list_mode"] = mode
        self.config["session_list"] = entries
        result = self.config.save_config()
        if inspect.isawaitable(result):
            await result
        yield event.plain_result(
            f"已在本群开启动态生活状态。\n保存标识：{selector}\n"
            "从下一轮对话开始生效。"
        )

    @dls.command("disable")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def dls_disable(self, event: AstrMessageEvent):
        """在当前群关闭动态生活状态。"""
        if not event.get_group_id():
            yield event.plain_result("该命令只能在群聊中使用。")
            return
        selector = str(event.unified_msg_origin or "").strip()
        if not selector:
            yield event.plain_result("无法识别当前群的会话标识，未修改配置。")
            return
        mode = str(self.config.get("session_list_mode", "whitelist") or "whitelist")
        entries = list(
            dict.fromkeys(
                str(item or "").strip()
                for item in (self.config.get("session_list", []) or [])
                if str(item or "").strip()
            )
        )
        if mode == "none":
            mode = "blacklist"
            entries = [selector]
        elif mode == "blacklist":
            if selector not in entries:
                entries.append(selector)
        else:
            mode = "whitelist"
            entries = [item for item in entries if item != selector]
        self.config["session_list_mode"] = mode
        self.config["session_list"] = entries
        result = self.config.save_config()
        if inspect.isawaitable(result):
            await result
        yield event.plain_result(
            f"已在本群关闭动态生活状态。\n保存标识：{selector}"
        )

    @dls.command("show")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def dls_show(self, event: AstrMessageEvent, time_query: str = ""):
        """查看当前或指定时段状态。"""
        time_query = time_query.strip()

        # 在加载/生成数据前校验，避免非法输入触发 LLM 调用
        if time_query:
            if time_query in NATURAL_SLOT_NAMES:
                pass
            elif ":" in time_query:
                if not re.fullmatch(r"\d{2}:\d{2}", time_query):
                    yield event.plain_result(
                        "时间格式错误，请使用 HH:MM 格式 (00:00–23:59)。"
                    )
                    return
                try:
                    hour, minute = map(int, time_query.split(":"))
                    if not (0 <= hour <= 23 and 0 <= minute <= 59):
                        raise ValueError
                except ValueError:
                    yield event.plain_result(
                        "时间格式错误，请使用 HH:MM 格式 (00:00–23:59)。"
                    )
                    return
            else:
                allowed = "、".join(NATURAL_SLOT_NAMES)
                yield event.plain_result(
                    f"不支持的时段「{time_query}」，时段仅支持具体时间 (HH:MM) 或自然时段：{allowed}"
                )
                return

        now = self._now()
        runtime, runtimes, group_scope = await self._runtime_bundle_for_event(event)

        if self._is_generating(runtime, group_scope):
            yield event.plain_result("状态正在生成中，请稍后再试。")
            return

        data, cycle = self._select_current_state(runtime, now)
        if data is None:
            yield event.plain_result("当前业务周期状态尚未生成，正在生成...")
            data = await self._generate_bundle(
                runtime,
                runtimes,
                group_scope,
                cycle,
            )

        if not data or data.status == "failed":
            yield event.plain_result(
                self._format_generation_failure(
                    runtime,
                    group_scope,
                    "状态生成失败，请稍后再试或使用 /dls regen 重试。",
                )
            )
            return

        if not data.timeline:
            yield event.plain_result("没有可用的时段状态。")
            return

        # 无参数：当前时间
        if not time_query:
            match = select_effective_slot(data, cycle, now)
            if match is None:
                yield event.plain_result("没有可用的时段状态。")
                return
            yield event.plain_result(
                self._format_current_state(
                    data,
                    cycle,
                    match,
                    natural_datetime=now,
                )
            )
            return

        # 自然时段：直接选择该时段
        if time_query in NATURAL_SLOT_NAMES:
            match = find_slot_by_name(data.timeline, time_query, cycle)
            if match is None:
                yield event.plain_result("没有可用的时段状态。")
                return
            yield event.plain_result(
                self._format_current_state(
                    data,
                    cycle,
                    match,
                    show_current=False,
                )
            )
            return

        # 具体时间：已在数据加载前校验
        query_datetime = resolve_time_in_cycle(cycle, time_query)
        match = select_effective_slot(data, cycle, query_datetime)
        if match is None:
            yield event.plain_result("没有可用的时段状态。")
            return
        yield event.plain_result(
            self._format_current_state(
                data,
                cycle,
                match,
                natural_datetime=query_datetime,
                show_current=False,
            )
        )

    @dls.command("full")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def dls_full(self, event: AstrMessageEvent, date: str = ""):
        """查看今日或指定日期的完整状态。"""
        now = self._now()
        runtime, runtimes, group_scope = await self._runtime_bundle_for_event(event)

        if date:
            date = date.strip()
            try:
                datetime.date.fromisoformat(date)
            except ValueError:
                yield event.plain_result("日期格式错误，请使用 YYYY-MM-DD 格式。")
                return
            data = runtime.data_mgr.get_latest_for_business_date(date)
            if not data:
                yield event.plain_result(f"{date} 的状态不存在。")
                return
            if data.status == "failed":
                yield event.plain_result(f"{date} 的状态生成失败，无有效状态。")
                return
            cycle = data.to_cycle()
            yield event.plain_result(
                self._format_full_state(
                    data,
                    cycle,
                    display_names=self._display_names_for_runtimes(runtimes),
                )
            )
            return

        data, cycle = self._select_current_state(runtime, now)
        if data is None:
            if self._is_generating(runtime, group_scope):
                yield event.plain_result("状态正在生成中，请稍后再试。")
                return
            yield event.plain_result("当前业务周期状态尚未生成，正在生成...")
            data = await self._generate_bundle(
                runtime,
                runtimes,
                group_scope,
                cycle,
            )

        if not data or data.status == "failed":
            yield event.plain_result(
                self._format_generation_failure(
                    runtime,
                    group_scope,
                    "当前暂无有效状态。",
                )
            )
            return

        yield event.plain_result(
            self._format_full_state(
                data,
                cycle,
                display_names=self._display_names_for_runtimes(runtimes),
            )
        )

    @dls.command("regen")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def dls_regen(self, event: AstrMessageEvent):
        """强制重新生成今日状态，可附加额外要求。"""
        runtime, runtimes, group_scope = await self._runtime_bundle_for_event(event)
        if self._is_generating(runtime, group_scope):
            yield event.plain_result("已有生成任务在进行中，请稍后再试。")
            return

        # 从消息中手动提取额外要求，避免命令解析按空格截断
        extra = _extract_args_after(event.message_str, "dls regen")

        now = self._now()
        _, cycle = self._select_current_state(runtime, now)

        if extra:
            yield event.plain_result(f"正在根据附加要求重新生成今日状态：{extra}")
        else:
            yield event.plain_result("正在强制重新生成今日状态...")

        data = await self._generate_bundle(
            runtime,
            runtimes,
            group_scope,
            cycle,
            force=True,
            extra=extra,
        )

        if not data or data.status == "failed":
            yield event.plain_result(
                self._format_generation_failure(
                    runtime,
                    group_scope,
                    "状态生成失败，请稍后再试。",
                )
            )
            return

        formatted = self._format_full_state(
            data,
            cycle,
            display_names=self._display_names_for_runtimes(runtimes),
        )
        yield event.plain_result(
            f"当前 Bot 作用域生活状态重新生成完成。\n\n{formatted}"
        )

    @dls.command("raw")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def dls_raw(self, event: AstrMessageEvent):
        """查看当前 BotMesh 群最近一次联合生成的原始回复。"""
        runtime, runtimes, group_scope = await self._runtime_bundle_for_event(event)
        if runtime.source != "botmesh" or len(runtimes) < 2:
            yield event.plain_result("当前会话没有使用 BotMesh 多 Bot 联合生成。")
            return
        run = self.group_generator.latest_run(group_scope)
        if run is None:
            yield event.plain_result("当前群没有联合生成记录。")
            return
        raw_text = str(run.get("raw_text", "") or "")
        preview_limit = 3500
        preview = raw_text[:preview_limit]
        if len(raw_text) > preview_limit:
            preview += f"\n...（已截断，共 {len(raw_text)} 字符）"
        if not preview:
            preview = "（尚未收到原始回复）"
        yield event.plain_result(
            f"{self._format_group_run_status(group_scope)}\n\n"
            f"原始回复预览：\n{preview}"
        )

    @dls.command("normalize")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def dls_normalize(self, event: AstrMessageEvent):
        """只使用已保存的原始回复重试标准化。"""
        runtime, runtimes, group_scope = await self._runtime_bundle_for_event(event)
        if runtime.source != "botmesh" or len(runtimes) < 2:
            yield event.plain_result("当前会话没有使用 BotMesh 多 Bot 联合生成。")
            return
        if self._is_generating(runtime, group_scope):
            yield event.plain_result("已有生成或标准化任务在进行中，请稍后再试。")
            return

        cycle = self._current_cycle(self._now())
        yield event.plain_result("正在使用已保存的原始回复重新标准化，不会重新生成日程...")
        try:
            states = await self.group_generator.retry_normalization(
                cycle,
                group_scope,
                self._group_subjects(runtimes),
            )
            data = states[runtime.bot_id]
        except Exception as exc:
            logger.error(
                "[DynamicLifeState] BotMesh 标准化重试失败 group=%s: %s",
                group_scope,
                exc,
            )
            yield event.plain_result(
                self._format_group_run_status(
                    group_scope,
                    heading="标准化重试失败",
                )
            )
            return

        formatted = self._format_full_state(
            data,
            cycle,
            display_names=self._display_names_for_runtimes(runtimes),
        )
        yield event.plain_result(
            f"原始回复标准化完成，未重新生成日程。\n\n{formatted}"
        )

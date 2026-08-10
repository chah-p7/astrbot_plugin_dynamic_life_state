from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from astrbot.api import logger

from .generator import Generator, _render_template
from .state import (
    BusinessCycle,
    DataManager,
    LifeState,
    TimelineEntry,
    is_valid_time_slot,
)


DEFAULT_GROUP_PROMPT = """请一次性生成同一 BotMesh 群中所有角色的动态生活状态。

业务日期：{business_date}
业务周期：{cycle_start} <= time < {cycle_end}
逻辑群：{logical_group_id}

角色、人格、关系和各自历史：
{subjects}

额外要求：
{extra_requirements}

规则：
1. 只输出一个 JSON 对象，不要输出 Markdown 或解释。
2. 顶层必须是 business_date、states、shared_events；business_date 必须严格等于目标日期。
3. states 必须恰好覆盖输入中的每个 bot_id。每项包含 bot_id、schedule_summary、style_summary、timeline；timeline 至少 3 项，每项包含 time、schedule、outfit。
4. time 可用凌晨、早上、上午、中午、下午、傍晚、晚上、深夜，或 HH:MM-HH:MM 精确区间。
5. 人格、世界观和对他人的主观看法按各角色分别生成，不要求相同。
6. 时间、地点、是否见面、共同做什么、谁参与等客观事实必须一致。凡涉及两个或更多 Bot 的活动，必须写入 shared_events，不能只在某一个 Bot 的 timeline 中单方面声称发生。
7. shared_events 每项包含 time、activity、participants、outfits；participants 只能使用输入中的 bot_id 且至少两个；outfits 是 bot_id 到穿搭的对象。插件会把共享事件确定性投影到每个参与者的精确时间段，以保证客观内容一致。
8. 不要为了制造互动而强行安排共同活动；只有关系和生活方式自然支持时才创建 shared_events。

输出示例结构：
{
  "business_date": "{business_date}",
  "states": [
    {
      "bot_id": "示例ID",
      "schedule_summary": "概括",
      "style_summary": "概括",
      "timeline": [
        {"time": "上午", "schedule": "正在做的事", "outfit": "穿搭"}
      ]
    }
  ],
  "shared_events": [
    {
      "time": "19:00-20:00",
      "activity": "共同活动的客观描述",
      "participants": ["示例ID", "另一个ID"],
      "outfits": {"示例ID": "穿搭", "另一个ID": "穿搭"}
    }
  ]
}"""


NORMALIZATION_PROMPT = """把下面已经生成的原始回复整理为严格 JSON。

这一步只做格式修复和字段标准化，禁止新增、改写或推测日程与共同事件。
业务日期必须是：{business_date}
有效 Bot ID 必须且只能是：{bot_ids}

目标 JSON Schema：
{{
  "business_date": "{business_date}",
  "states": [
    {{
      "bot_id": "有效 Bot ID",
      "schedule_summary": "原文中的概括",
      "style_summary": "原文中的概括",
      "timeline": [
        {{"time": "时段", "schedule": "原文中的日程", "outfit": "原文中的穿搭"}}
      ]
    }}
  ],
  "shared_events": [
    {{
      "time": "时段",
      "activity": "原文中的共同活动",
      "participants": ["有效 Bot ID"],
      "outfits": {{"有效 Bot ID": "原文中的穿搭"}}
    }}
  ]
}}

规则：
1. 只输出一个 JSON 对象，不要 Markdown、解释或注释。
2. states 必须恰好覆盖全部有效 Bot ID，不能使用其他 ID。
3. 保留原始回复中的事实；无法从原文恢复的内容不要编造。
4. shared_events 没有明确共同活动时输出空数组。

原始回复开始：
<raw_response>
{raw_text}
</raw_response>
原始回复结束。
"""


@dataclass(slots=True)
class GroupScheduleSubject:
    bot_id: str
    display_name: str
    persona_prompt: str
    persona_scope: str
    persona_fingerprint: str
    relations: tuple[dict[str, Any], ...]
    scope_id: str
    data_mgr: DataManager


class GroupGenerator:
    def __init__(
        self,
        context: Any,
        config: Any,
        data_dir: Path | str | None = None,
    ) -> None:
        self.context = context
        self.config = config
        self.data_dir = Path(data_dir) if data_dir is not None else None
        self._locks: dict[str, asyncio.Lock] = {}

    def is_generating(self, group_scope: str) -> bool:
        lock = self._locks.get(group_scope)
        return bool(lock and lock.locked())

    def latest_run(self, group_scope: str) -> dict[str, Any] | None:
        path = self._run_path(group_scope)
        if path is None or not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None

    async def generate(
        self,
        cycle: BusinessCycle,
        group_scope: str,
        subjects: list[GroupScheduleSubject],
        *,
        force: bool = False,
        extra: str | None = None,
    ) -> dict[str, LifeState]:
        if not subjects:
            return {}
        lock = self._locks.setdefault(group_scope, asyncio.Lock())
        async with lock:
            if not force:
                existing = self._existing_states(cycle, subjects)
                if len(existing) == len(subjects):
                    return existing

            business_date = cycle.business_date.isoformat()
            for subject in subjects:
                subject.data_mgr.archive_before_generation(business_date)

            prompt = self._build_prompt(
                cycle,
                group_scope,
                subjects,
                extra=extra,
            )
            if bool(self.config.get("debug_mode", False)):
                logger.info(
                    "[DynamicLifeState] BotMesh 联合生成 prompt:\n%s",
                    prompt,
                )
            run = self._new_run(cycle, group_scope, subjects)
            self._save_run(group_scope, run)
            try:
                provider = await self._get_provider()
            except Exception as exc:
                error = f"请求阶段失败：读取 LLM Provider 失败：{exc}"
                self._update_run(group_scope, run, status="request_failed", error=error)
                raise RuntimeError(error) from exc
            if provider is None:
                error = "请求阶段失败：没有可用的 LLM Provider"
                self._update_run(group_scope, run, status="request_failed", error=error)
                raise RuntimeError(error)
            sid_hash = hashlib.sha256(group_scope.encode("utf-8")).hexdigest()[:12]
            try:
                response = await self._call_provider(
                    provider,
                    prompt,
                    session_id=(
                        f"dynamic_life_state_group_{business_date}_{sid_hash}_"
                        f"{run['request_id'][:12]}"
                    ),
                    timeout=self._config_int(
                        "group_generation_timeout_seconds", 180, 10, 900
                    ),
                    max_tokens=self._config_int(
                        "group_generation_max_tokens", 8192, 512, 32768
                    ),
                    temperature=0.7,
                    response_format={"type": "json_object"},
                    reasoning_effort=self._reasoning_effort(),
                )
            except Exception as exc:
                error = f"请求阶段失败：{exc}"
                self._update_run(group_scope, run, status="request_failed", error=error)
                raise RuntimeError(error) from exc
            completion_text = Generator._extract_completion_text(response)
            text, raw_source = self._recover_response_text(
                response,
                completion_text,
            )
            response_diagnostics = self._response_diagnostics(
                response,
                completion_text,
            )
            self._update_run(
                group_scope,
                run,
                status="raw_received",
                raw_text=text,
                raw_source=raw_source,
                response_diagnostics=response_diagnostics,
                error="",
            )
            if not text.strip():
                diagnostic_text = self._format_response_diagnostics(
                    response_diagnostics
                )
                error = "模型未返回最终正文"
                if diagnostic_text:
                    error += f"（{diagnostic_text}）"
                self._update_run(
                    group_scope,
                    run,
                    status="empty_response",
                    error=error,
                )
                raise RuntimeError(error)

            try:
                payload = Generator._extract_json(text)
                states = self._validate_and_persist(
                    payload,
                    cycle,
                    subjects,
                )
            except Exception as exc:
                self._update_run(
                    group_scope,
                    run,
                    status="raw_received",
                    error=f"本地解析或校验失败：{exc}",
                )
                return await self._normalize_saved_run(
                    cycle,
                    group_scope,
                    subjects,
                    run,
                )

            self._update_run(
                group_scope,
                run,
                status="completed",
                parse_source="raw",
                error="",
            )
            self._log_completed(group_scope, states)
            return states

    async def retry_normalization(
        self,
        cycle: BusinessCycle,
        group_scope: str,
        subjects: list[GroupScheduleSubject],
    ) -> dict[str, LifeState]:
        """仅用已保存原文重试标准化，不再次请求日程生成。"""
        lock = self._locks.setdefault(group_scope, asyncio.Lock())
        async with lock:
            run = self.latest_run(group_scope)
            if run is None:
                raise RuntimeError("没有可供标准化的联合生成原始回复")
            self._validate_retry_context(run, cycle, subjects)
            raw_text = str(run.get("raw_text", "") or "")
            if not raw_text.strip():
                raise RuntimeError("已保存的联合生成记录中没有原始回复")
            return await self._normalize_saved_run(
                cycle,
                group_scope,
                subjects,
                run,
            )

    async def _normalize_saved_run(
        self,
        cycle: BusinessCycle,
        group_scope: str,
        subjects: list[GroupScheduleSubject],
        run: dict[str, Any],
    ) -> dict[str, LifeState]:
        raw_text = str(run.get("raw_text", "") or "")
        attempts = int(run.get("normalization_attempts", 0) or 0) + 1
        self._update_run(
            group_scope,
            run,
            status="normalizing",
            normalization_attempts=attempts,
            normalized_text="",
            error="",
        )
        provider = await self._get_normalization_provider()
        if provider is None:
            error = "标准化阶段失败：没有可用的标准化 LLM Provider"
            self._update_run(
                group_scope, run, status="normalization_failed", error=error
            )
            raise RuntimeError(error)

        prompt = NORMALIZATION_PROMPT.format(
            business_date=cycle.business_date.isoformat(),
            bot_ids=json.dumps(
                [subject.bot_id for subject in subjects], ensure_ascii=False
            ),
            raw_text=raw_text,
        )
        sid_hash = hashlib.sha256(group_scope.encode("utf-8")).hexdigest()[:12]
        try:
            response = await self._call_provider(
                provider,
                prompt,
                session_id=(
                    f"dynamic_life_state_normalize_{sid_hash}_"
                    f"{run['request_id'][:12]}_{attempts}"
                ),
                timeout=self._config_int(
                    "group_normalization_timeout_seconds", 90, 10, 600
                ),
                max_tokens=self._config_int(
                    "group_normalization_max_tokens", 8192, 512, 32768
                ),
                temperature=0,
                response_format={"type": "json_object"},
                reasoning_effort=self._reasoning_effort(),
            )
        except Exception as exc:
            error = f"标准化阶段失败：{exc}"
            self._update_run(
                group_scope, run, status="normalization_failed", error=error
            )
            raise RuntimeError(error) from exc

        normalized_completion = Generator._extract_completion_text(response)
        normalized_text, normalized_source = self._recover_response_text(
            response,
            normalized_completion,
        )
        normalization_diagnostics = self._response_diagnostics(
            response,
            normalized_completion,
        )
        self._update_run(
            group_scope,
            run,
            status="normalizing",
            normalized_text=normalized_text,
            normalized_source=normalized_source,
            normalization_diagnostics=normalization_diagnostics,
        )
        if not normalized_text.strip():
            diagnostic_text = self._format_response_diagnostics(
                normalization_diagnostics
            )
            error = "标准化模型未返回可用内容"
            if diagnostic_text:
                error += f"（{diagnostic_text}）"
            self._update_run(
                group_scope,
                run,
                status="normalization_failed",
                error=error,
            )
            raise RuntimeError(error)
        try:
            payload = Generator._extract_json(normalized_text)
            states = self._validate_and_persist(payload, cycle, subjects)
        except Exception as exc:
            error = f"标准化结果校验失败：{exc}"
            self._update_run(
                group_scope, run, status="validation_failed", error=error
            )
            raise RuntimeError(error) from exc

        self._update_run(
            group_scope,
            run,
            status="completed",
            parse_source="normalized",
            error="",
        )
        self._log_completed(group_scope, states)
        return states

    async def _call_provider(
        self,
        provider: Any,
        prompt: str,
        *,
        session_id: str,
        timeout: int,
        max_tokens: int,
        temperature: float,
        response_format: dict[str, str] | None = None,
        reasoning_effort: str = "",
    ) -> Any:
        kwargs: dict[str, Any] = {
            "session_id": session_id,
            "request_max_retries": 1,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        try:
            return await asyncio.wait_for(
                provider.text_chat(prompt, **kwargs),
                timeout=timeout,
            )
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"LLM 请求超过 {timeout} 秒") from exc

    def _validate_and_persist(
        self,
        payload: dict[str, Any] | None,
        cycle: BusinessCycle,
        subjects: list[GroupScheduleSubject],
    ) -> dict[str, LifeState]:
        generated_at = datetime.datetime.now(cycle.start.tzinfo).isoformat()
        states = self._validate_states(payload, cycle, generated_at, subjects)
        self._project_shared_events(payload, states, subjects)
        for subject in subjects:
            subject.data_mgr.set(states[subject.bot_id])
        return states

    @staticmethod
    def _log_completed(group_scope: str, states: dict[str, LifeState]) -> None:
        logger.info(
            "[DynamicLifeState] BotMesh 群 %s 联合生成完成，Bot 数=%d",
            group_scope,
            len(states),
        )

    def _new_run(
        self,
        cycle: BusinessCycle,
        group_scope: str,
        subjects: list[GroupScheduleSubject],
    ) -> dict[str, Any]:
        now = datetime.datetime.now(cycle.start.tzinfo).isoformat()
        provider_id = str(self.config.get("llm_provider_id", "") or "").strip()
        return {
            "version": 1,
            "request_id": uuid.uuid4().hex,
            "group_scope": group_scope,
            "business_date": cycle.business_date.isoformat(),
            "cycle_start": cycle.start.isoformat(),
            "cycle_end": cycle.end.isoformat(),
            "provider_id": provider_id or "<default>",
            "subject_ids": [subject.bot_id for subject in subjects],
            "subject_fingerprints": {
                subject.bot_id: subject.persona_fingerprint for subject in subjects
            },
            "created_at": now,
            "updated_at": now,
            "status": "generating",
            "raw_text": "",
            "raw_source": "",
            "normalized_text": "",
            "normalized_source": "",
            "normalization_attempts": 0,
            "parse_source": "",
            "response_diagnostics": {},
            "normalization_diagnostics": {},
            "error": "",
        }

    def _run_path(self, group_scope: str) -> Path | None:
        if self.data_dir is None:
            return None
        directory = hashlib.sha256(group_scope.encode("utf-8")).hexdigest()[:24]
        return self.data_dir / "group_runs" / directory / "latest.json"

    def _save_run(self, group_scope: str, run: dict[str, Any]) -> None:
        path = self._run_path(group_scope)
        if path is None:
            raise RuntimeError("GroupGenerator 未配置数据目录")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(run, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(path)

    def _update_run(
        self,
        group_scope: str,
        run: dict[str, Any],
        **changes: Any,
    ) -> None:
        run.update(changes)
        run["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self._save_run(group_scope, run)

    @staticmethod
    def _validate_retry_context(
        run: dict[str, Any],
        cycle: BusinessCycle,
        subjects: list[GroupScheduleSubject],
    ) -> None:
        business_date = cycle.business_date.isoformat()
        if run.get("business_date") != business_date:
            raise RuntimeError(
                f"已保存原文属于 {run.get('business_date') or '未知日期'}，"
                f"当前业务日期是 {business_date}"
            )
        expected_ids = [subject.bot_id for subject in subjects]
        if run.get("subject_ids") != expected_ids:
            raise RuntimeError("已保存原文的 Bot 列表与当前群成员不一致")
        expected_fingerprints = {
            subject.bot_id: subject.persona_fingerprint for subject in subjects
        }
        if run.get("subject_fingerprints") != expected_fingerprints:
            raise RuntimeError("已保存原文对应的人格版本已变化，不能直接重试标准化")

    def _config_int(self, key: str, default: int, minimum: int, maximum: int) -> int:
        try:
            value = int(self.config.get(key, default))
        except (TypeError, ValueError):
            value = default
        return max(minimum, min(value, maximum))

    def _reasoning_effort(self) -> str:
        configured = str(
            self.config.get("group_reasoning_effort", "auto") or "auto"
        ).strip().lower()
        if configured in {"none", "low", "medium", "high"}:
            return configured
        provider_id = str(self.config.get("llm_provider_id", "") or "").lower()
        if "deepseek-v4" in provider_id:
            return "none"
        return ""

    @staticmethod
    def _response_diagnostics(response: Any, text: str) -> dict[str, Any]:
        reasoning = str(getattr(response, "reasoning_content", "") or "")
        usage = getattr(response, "usage", None)
        usage_payload: dict[str, int] = {}
        for source_key, target_key in (
            ("input_other", "input_tokens"),
            ("input_cached", "cached_input_tokens"),
            ("output", "output_tokens"),
        ):
            value = getattr(usage, source_key, None)
            if isinstance(value, int):
                usage_payload[target_key] = value

        finish_reason = ""
        raw_completion = getattr(response, "raw_completion", None)
        choices = getattr(raw_completion, "choices", None)
        if isinstance(choices, list) and choices:
            finish_reason = str(getattr(choices[0], "finish_reason", "") or "")
        return {
            "response_id": str(getattr(response, "id", "") or ""),
            "role": str(getattr(response, "role", "") or ""),
            "finish_reason": finish_reason,
            "completion_chars": len(text),
            "reasoning_chars": len(reasoning),
            "usage": usage_payload,
        }

    @staticmethod
    def _recover_response_text(
        response: Any,
        completion_text: str,
    ) -> tuple[str, str]:
        if completion_text.strip():
            return completion_text, "completion"
        reasoning_text = str(
            getattr(response, "reasoning_content", "") or ""
        ).strip()
        if reasoning_text:
            return reasoning_text, "reasoning_fallback"
        return "", "empty"

    @staticmethod
    def _format_response_diagnostics(diagnostics: dict[str, Any]) -> str:
        parts: list[str] = []
        finish_reason = str(diagnostics.get("finish_reason", "") or "")
        if finish_reason:
            parts.append(f"finish_reason={finish_reason}")
        reasoning_chars = diagnostics.get("reasoning_chars")
        if isinstance(reasoning_chars, int):
            parts.append(f"推理字符={reasoning_chars}")
        usage = diagnostics.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("output_tokens"), int):
            parts.append(f"输出 Token={usage['output_tokens']}")
        return "，".join(parts)

    @staticmethod
    def _existing_states(
        cycle: BusinessCycle,
        subjects: list[GroupScheduleSubject],
    ) -> dict[str, LifeState]:
        result: dict[str, LifeState] = {}
        for subject in subjects:
            state = subject.data_mgr.get_by_cycle(cycle)
            if (
                state is None
                or state.status != "ok"
                or state.persona_source != "botmesh"
                or state.persona_fingerprint != subject.persona_fingerprint
            ):
                return {}
            result[subject.bot_id] = state
        return result

    def _build_prompt(
        self,
        cycle: BusinessCycle,
        group_scope: str,
        subjects: list[GroupScheduleSubject],
        *,
        extra: str | None,
    ) -> str:
        history_days = self._history_days()
        rows: list[dict[str, Any]] = []
        for subject in subjects:
            history = subject.data_mgr.get_recent_history(
                cycle.business_date.isoformat(),
                history_days,
            )
            rows.append(
                {
                    "bot_id": subject.bot_id,
                    "display_name": subject.display_name,
                    "persona_scope": subject.persona_scope,
                    "persona": subject.persona_prompt,
                    "directed_relationships": list(subject.relations),
                    "recent_life_states": [
                        Generator._state_to_dict(state) for state in history
                    ],
                }
            )
        template = str(
            self.config.get("botmesh_group_prompt_template", "")
            or DEFAULT_GROUP_PROMPT
        )
        return _render_template(
            template,
            business_date=cycle.business_date.isoformat(),
            cycle_start=cycle.start.isoformat(timespec="minutes"),
            cycle_end=cycle.end.isoformat(timespec="minutes"),
            logical_group_id=group_scope,
            subjects=json.dumps(rows, ensure_ascii=False, indent=2),
            extra_requirements=(extra or "").strip() or "无",
        )

    def _history_days(self) -> int:
        try:
            value = int(self.config.get("history_reference_days", 3))
        except (TypeError, ValueError):
            value = 3
        return max(0, min(value, 7))

    async def _get_provider(self) -> Any | None:
        provider_id = str(self.config.get("llm_provider_id", "") or "").strip()
        if provider_id:
            return self.context.get_provider_by_id(provider_id)
        return self.context.get_using_provider()

    async def _get_normalization_provider(self) -> Any | None:
        provider_id = str(
            self.config.get("normalization_provider_id", "") or ""
        ).strip()
        if provider_id:
            return self.context.get_provider_by_id(provider_id)
        return await self._get_provider()

    @staticmethod
    def _validate_states(
        payload: dict[str, Any] | None,
        cycle: BusinessCycle,
        generated_at: str,
        subjects: list[GroupScheduleSubject],
    ) -> dict[str, LifeState]:
        if not payload:
            raise ValueError("BotMesh 联合生成未返回有效 JSON")
        business_date = cycle.business_date.isoformat()
        if payload.get("business_date") != business_date:
            raise ValueError("联合生成 business_date 与目标业务日期不一致")
        raw_states = payload.get("states")
        if not isinstance(raw_states, list):
            raise ValueError("联合生成 states 必须是数组")
        subject_map = {item.bot_id: item for item in subjects}
        states: dict[str, LifeState] = {}
        returned_ids: list[str] = []
        for index, item in enumerate(raw_states):
            if not isinstance(item, dict):
                raise ValueError(f"联合生成 states[{index}] 必须是对象")
            bot_id = str(item.get("bot_id", "") or "").strip()
            subject = subject_map.get(bot_id)
            if subject is None:
                raise ValueError(f"联合生成包含无效 Bot ID: {bot_id or '<empty>'}")
            if bot_id in states:
                raise ValueError(f"联合生成包含重复 Bot ID: {bot_id}")
            returned_ids.append(bot_id)
            single_payload = dict(item)
            single_payload["business_date"] = business_date
            states[bot_id] = Generator._validate_and_build(
                single_payload,
                cycle,
                generated_at,
                scope_id=subject.scope_id,
                persona_source="botmesh",
                persona_fingerprint=subject.persona_fingerprint,
            )
        missing = sorted(set(subject_map) - set(states))
        if missing:
            raise ValueError("联合生成缺少 Bot 状态: " + ", ".join(missing))
        if len(returned_ids) != len(subject_map):
            raise ValueError("联合生成 states 数量与 Bot 数量不一致")
        return states

    @staticmethod
    def _project_shared_events(
        payload: dict[str, Any] | None,
        states: dict[str, LifeState],
        subjects: list[GroupScheduleSubject],
    ) -> None:
        raw_events = payload.get("shared_events", []) if payload else []
        if not isinstance(raw_events, list):
            raise ValueError("shared_events 必须是数组")
        valid_ids = {item.bot_id for item in subjects}
        display_by_bot = {
            item.bot_id: (item.display_name or item.bot_id).strip()
            for item in subjects
        }
        for raw in raw_events:
            if not isinstance(raw, dict):
                continue
            time_value = str(raw.get("time", "") or "").strip()
            activity = str(raw.get("activity", "") or "").strip()
            participants_raw = raw.get("participants", [])
            if not isinstance(participants_raw, list):
                continue
            participants = list(
                dict.fromkeys(
                    str(item).strip()
                    for item in participants_raw
                    if str(item).strip() in valid_ids
                )
            )
            if len(participants) < 2 or not activity or not is_valid_time_slot(time_value):
                continue
            outfits = raw.get("outfits", {})
            outfits = outfits if isinstance(outfits, dict) else {}
            participant_label = "、".join(
                display_by_bot.get(bot_id) or bot_id for bot_id in participants
            )
            objective_schedule = f"{activity}（共同参与：{participant_label}）"
            for bot_id in participants:
                state = states[bot_id]
                state.timeline = [
                    entry for entry in state.timeline if entry.time != time_value
                ]
                outfit = str(outfits.get(bot_id, "") or "").strip()
                if not outfit:
                    outfit = next(
                        (entry.outfit for entry in state.timeline if entry.outfit),
                        "日常穿搭",
                    )
                state.timeline.insert(
                    0,
                    TimelineEntry(time_value, objective_schedule, outfit),
                )
                shared_summary = f"共同活动 {time_value}：{objective_schedule}"
                if shared_summary not in state.schedule_summary:
                    state.schedule_summary = "；".join(
                        part
                        for part in (state.schedule_summary, shared_summary)
                        if part
                    )

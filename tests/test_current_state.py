from __future__ import annotations

import importlib
import datetime
import sys
import tempfile
import threading
import types
import unittest
import sqlite3
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from astrbot_plugin_dynamic_life_state.core.current_state import (
    ExtendedCurrentStateStore,
    StateConflictError,
    format_current_state_block,
)
from astrbot_plugin_dynamic_life_state import integration
from astrbot_plugin_dynamic_life_state.core.session_scope import is_session_enabled
from astrbot_plugin_dynamic_life_state.scripts.sync_botmesh_initial_states import sync


def _load_dynamic_life_plugin_class():
    """Load the plugin entrypoint with small framework stubs for unit testing."""

    module_name = "astrbot_plugin_dynamic_life_state.main"
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        return loaded.DynamicLifeStatePlugin

    class _Logger:
        def __getattr__(self, _name):
            return lambda *_args, **_kwargs: None

    def decorator(*_args, **_kwargs):
        return lambda function: function

    def command_group(_name):
        def decorate(function):
            function.command = lambda *_args, **_kwargs: decorator()
            return function

        return decorate

    class Star:
        def __init__(self, context):
            self.context = context

    class StarTools:
        @classmethod
        def get_data_dir(cls):
            return Path(tempfile.gettempdir())

    class Scheduler:
        def __init__(self, *_args, **_kwargs):
            pass

    modules = {
        name: types.ModuleType(name)
        for name in (
            "apscheduler",
            "apscheduler.executors",
            "apscheduler.executors.asyncio",
            "apscheduler.schedulers",
            "apscheduler.schedulers.asyncio",
            "astrbot",
            "astrbot.api",
            "astrbot.api.all",
            "astrbot.api.event",
            "astrbot.core",
            "astrbot.core.agent",
            "astrbot.core.agent.message",
            "astrbot.core.config",
            "astrbot.core.config.astrbot_config",
            "astrbot.core.provider",
            "astrbot.core.provider.entities",
            "astrbot.core.star",
            "astrbot.core.star.context",
            "astrbot.core.star.star_tools",
        )
    }
    for package in (
        "apscheduler",
        "apscheduler.executors",
        "apscheduler.schedulers",
        "astrbot",
        "astrbot.api",
        "astrbot.core",
        "astrbot.core.agent",
        "astrbot.core.config",
        "astrbot.core.provider",
        "astrbot.core.star",
    ):
        modules[package].__path__ = []
    modules["apscheduler.executors.asyncio"].AsyncIOExecutor = object
    modules["apscheduler.schedulers.asyncio"].AsyncIOScheduler = Scheduler
    modules["astrbot.api"].logger = _Logger()
    modules["astrbot.api.all"].Context = object
    modules["astrbot.api.all"].Star = Star
    modules["astrbot.api.event"].AstrMessageEvent = object
    modules["astrbot.api.event"].filter = types.SimpleNamespace(
        on_llm_request=decorator,
        llm_tool=decorator,
        permission_type=decorator,
        command_group=command_group,
        PermissionType=types.SimpleNamespace(ADMIN="admin"),
    )
    modules["astrbot.core.agent.message"].TextPart = str
    modules["astrbot.core.config.astrbot_config"].AstrBotConfig = dict
    modules["astrbot.core.provider.entities"].ProviderRequest = object
    modules["astrbot.core.star.context"].Context = object
    modules["astrbot.core.star.star_tools"].StarTools = StarTools
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in modules}
    try:
        sys.modules.update(modules)
        plugin_module = importlib.import_module(module_name)
    finally:
        for name, original in previous.items():
            if original is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original
    return plugin_module.DynamicLifeStatePlugin


class ExtendedCurrentStateStoreTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.store = ExtendedCurrentStateStore(
            Path(self.tempdir.name) / "current_state.sqlite3"
        )

    def _set(self, *, value, at, event, worldline="w1"):
        return self.store.set_state(
            worldline_id=worldline,
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            state_key="current_location",
            value=value,
            effective_from=at,
            expires_at=at + 100,
            source_type="test",
            source_id=event,
            transition_event_id=event,
        )

    def test_new_current_state_closes_old_and_preserves_time_snapshot(self):
        old = self._set(value="教室", at=1000, event="event-old")
        new = self._set(value="操场", at=1050, event="event-new")

        old_snapshot = self.store.snapshot(
            worldline_id="w1",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            at_time=1025,
        )
        current_snapshot = self.store.snapshot(
            worldline_id="w1",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            at_time=1075,
        )
        history = self.store.history(
            worldline_id="w1",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            state_key="current_location",
        )

        self.assertEqual(old_snapshot["current_location"].value, "教室")
        self.assertEqual(current_snapshot["current_location"].value, "操场")
        self.assertEqual(new.supersedes_id, old.id)
        self.assertEqual([item.version for item in history], [2, 1])

    def test_transition_event_is_idempotent(self):
        first = self._set(value="教室", at=1000, event="same-event")
        second = self._set(value="教室", at=1000, event="same-event")

        self.assertEqual(first.id, second.id)
        self.assertEqual(
            len(
                self.store.history(
                    worldline_id="w1",
                    scope_id="group:g1:bot:a",
                    subject_id="bot_a",
                )
            ),
            1,
        )

    def test_idempotency_key_rejects_a_different_payload_without_side_effects(self):
        first = self._set(value="教室", at=1000, event="same-event")

        with self.assertRaises(StateConflictError) as raised:
            self.store.set_state(
                worldline_id="w1",
                scope_id="group:g1:bot:a",
                subject_id="bot_a",
                state_key="current_location",
                value="操场",
                effective_from=1000,
                expires_at=1100,
                source_type="test",
                source_id="same-event",
                transition_event_id="same-event",
                known_by=("bot_b",),
            )

        self.assertEqual(raised.exception.current_id, first.id)
        self.assertEqual(raised.exception.current_version, 1)
        with self.store._connect() as connection:
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM current_states").fetchone()[0],
                1,
            )
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM state_transition_events"
                ).fetchone()[0],
                1,
            )
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM state_knowledge").fetchone()[0],
                0,
            )

    def test_transition_event_cannot_be_reused_across_worldlines(self):
        first = self._set(value="教室", at=1000, event="global-event")

        with self.assertRaises(StateConflictError) as raised:
            self._set(
                value="森林",
                at=1000,
                event="global-event",
                worldline="other-world",
            )

        self.assertEqual(raised.exception.current_id, first.id)
        self.assertEqual(
            self.store.history(
                worldline_id="other-world",
                scope_id="group:g1:bot:a",
                subject_id="bot_a",
            ),
            [],
        )
        with self.store._connect() as connection:
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM state_transition_events "
                    "WHERE transition_event_id='global-event'"
                ).fetchone()[0],
                1,
            )

    def test_late_event_is_rejected_without_reopening_history(self):
        old = self._set(value="教室", at=1000, event="event-1000")
        current = self._set(value="操场", at=1100, event="event-1100")

        with self.assertRaises(StateConflictError) as raised:
            self._set(value="走廊", at=1050, event="event-1050")

        self.assertEqual(raised.exception.current_id, current.id)
        self.assertEqual(raised.exception.current_version, 2)
        history = self.store.history(
            worldline_id="w1",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            state_key="current_location",
        )
        self.assertEqual([row.id for row in history], [current.id, old.id])
        self.assertEqual(history[0].closed_at, 0)
        self.assertEqual(history[1].closed_at, 1100)
        self.assertGreaterEqual(history[1].closed_at, history[1].effective_from)
        with self.store._connect() as connection:
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM state_transition_events"
                ).fetchone()[0],
                2,
            )

    def test_same_value_new_event_is_audited_without_new_state_version(self):
        common = {
            "worldline_id": "w1",
            "scope_id": "group:g1:bot:a",
            "subject_id": "bot_a",
            "state_key": "current_location",
            "value": "教室",
            "expires_at": 0,
            "source_type": "test",
            "visibility": "public",
            "evidence_kind": "observed_external",
        }
        first = self.store.set_state(
            **common,
            effective_from=1000,
            transition_event_id="observed-once",
        )
        same = self.store.set_state(
            **common,
            effective_from=1100,
            transition_event_id="observed-again",
            reason="再次确认位置未变",
            known_by=("bot_b",),
        )
        retry = self.store.set_state(
            **common,
            effective_from=1100,
            transition_event_id="observed-again",
            reason="再次确认位置未变",
            known_by=("bot_b",),
        )

        self.assertEqual((same.id, retry.id), (first.id, first.id))
        self.assertEqual(
            len(
                self.store.history(
                    worldline_id="w1",
                    scope_id="group:g1:bot:a",
                    subject_id="bot_a",
                    state_key="current_location",
                )
            ),
            1,
        )
        with self.store._connect() as connection:
            events = connection.execute(
                """
                SELECT transition_event_id, from_state_id, to_state_id, reason,
                       base_state_id, occurred_at
                FROM state_transition_events ORDER BY occurred_at, transition_event_id
                """
            ).fetchall()
            knowledge_count = connection.execute(
                "SELECT COUNT(*) FROM state_knowledge "
                "WHERE state_id=? AND knower_id='bot_b'",
                (first.id,),
            ).fetchone()[0]
        self.assertEqual(len(events), 2)
        noop = next(row for row in events if row["transition_event_id"] == "observed-again")
        self.assertEqual((noop["from_state_id"], noop["to_state_id"]), (first.id, first.id))
        self.assertEqual(noop["base_state_id"], first.id)
        self.assertEqual(noop["reason"], "再次确认位置未变")
        self.assertEqual(noop["occurred_at"], 1100)
        self.assertEqual(knowledge_count, 1)

    def test_compare_and_swap_concurrency_allows_exactly_one_winner(self):
        base = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            state_key="emotion",
            value="平静",
            effective_from=1000,
            expires_at=0,
            source_type="test",
            transition_event_id="cas-base",
        )
        database = Path(self.tempdir.name) / "current_state.sqlite3"
        stores = (ExtendedCurrentStateStore(database), ExtendedCurrentStateStore(database))
        barrier = threading.Barrier(2)

        def revise(index: int):
            barrier.wait(timeout=5)
            try:
                record = stores[index].set_state(
                    worldline_id="w1",
                    scope_id="group:g1:bot:a",
                    subject_id="bot_a",
                    state_key="emotion",
                    value=("高兴", "紧张")[index],
                    effective_from=1100,
                    expires_at=0,
                    source_type="admin_state_correction",
                    transition_event_id=f"cas-contender-{index}",
                    expected_current_id=base.id,
                    expected_current_version=base.version,
                    force_new_version=True,
                    base_state_id=base.id,
                )
            except StateConflictError as exc:
                return "conflict", exc
            return "success", record

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(revise, index) for index in range(2)]
            results = [future.result(timeout=15) for future in futures]

        self.assertEqual([kind for kind, _ in results].count("success"), 1)
        self.assertEqual([kind for kind, _ in results].count("conflict"), 1)
        winner = next(value for kind, value in results if kind == "success")
        conflict = next(value for kind, value in results if kind == "conflict")
        self.assertEqual((winner.version, winner.supersedes_id), (2, base.id))
        self.assertEqual(
            (conflict.current_id, conflict.current_version),
            (winner.id, winner.version),
        )
        history = self.store.history(
            worldline_id="w1",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            state_key="emotion",
        )
        self.assertEqual([row.version for row in history], [2, 1])
        with self.store._connect() as connection:
            open_count = connection.execute(
                """
                SELECT COUNT(*) FROM current_states
                WHERE worldline_id='w1' AND scope_id='group:g1:bot:a'
                  AND subject_id='bot_a' AND state_key='emotion' AND closed_at=0
                """
            ).fetchone()[0]
            event_count = connection.execute(
                "SELECT COUNT(*) FROM state_transition_events"
            ).fetchone()[0]
        self.assertEqual(open_count, 1)
        self.assertEqual(event_count, 2)

    def test_worldlines_are_isolated(self):
        self._set(value="教室", at=1000, event="w1-event", worldline="w1")
        self._set(value="森林", at=1000, event="w2-event", worldline="w2")

        first = self.store.snapshot(
            worldline_id="w1",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            at_time=1020,
        )
        second = self.store.snapshot(
            worldline_id="w2",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            at_time=1020,
        )

        self.assertEqual(first["current_location"].value, "教室")
        self.assertEqual(second["current_location"].value, "森林")
        self.assertEqual(self.store.quick_check(), "ok")

    def test_visible_snapshot_separates_public_private_and_shared(self):
        public = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:b",
            subject_id="bot_b",
            state_key="current_location",
            value="图书馆",
            effective_from=1000,
            expires_at=1200,
            source_type="test",
            transition_event_id="public-location",
            visibility="public",
        )
        private = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:b",
            subject_id="bot_b",
            state_key="emotion",
            value="不安",
            effective_from=1000,
            expires_at=1200,
            source_type="test",
            transition_event_id="private-emotion",
            visibility="private",
        )
        shared = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:b",
            subject_id="bot_b",
            state_key="current_goal",
            value="完成一封信",
            effective_from=1000,
            expires_at=1200,
            source_type="test",
            transition_event_id="shared-goal",
            visibility="shared",
        )

        before = self.store.visible_snapshot(
            worldline_id="w1", requester_id="bot_a", at_time=1050
        )
        self.assertEqual([item.id for item in before], [public.id])

        self.store.grant_knowledge(
            state_id=shared.id,
            knower_id="bot_a",
            worldline_id="w1",
            learned_at=1040,
            source_event_id="witness-1",
        )
        self.store.grant_knowledge(
            state_id=shared.id,
            knower_id="bot_a",
            worldline_id="w1",
            learned_at=1040,
            source_event_id="witness-1",
        )
        after = self.store.visible_snapshot(
            worldline_id="w1", requester_id="bot_a", at_time=1050
        )
        self.assertEqual({item.id for item in after}, {public.id, shared.id})
        owner = self.store.visible_snapshot(
            worldline_id="w1", requester_id="bot_b", at_time=1050
        )
        self.assertEqual({item.id for item in owner}, {public.id, private.id, shared.id})
        with self.store._connect() as connection:
            knowledge_count = connection.execute(
                "SELECT COUNT(*) FROM state_knowledge WHERE state_id=? AND knower_id=?",
                (shared.id, "bot_a"),
            ).fetchone()[0]
        self.assertEqual(knowledge_count, 1)

        with self.assertRaisesRegex(ValueError, "worldline"):
            self.store.grant_knowledge(
                state_id=shared.id,
                knower_id="bot_x",
                worldline_id="other",
                source_event_id="cross-worldline",
            )

    def test_visibility_never_crosses_worldlines(self):
        self.store.set_state(
            worldline_id="other",
            scope_id="group:g2:bot:b",
            subject_id="bot_b",
            state_key="current_location",
            value="森林",
            effective_from=1000,
            expires_at=1200,
            source_type="test",
            transition_event_id="other-world-public",
            visibility="public",
        )
        self.assertEqual(
            self.store.visible_snapshot(
                worldline_id="w1", requester_id="bot_a", at_time=1050
            ),
            [],
        )

    def test_external_observation_and_internal_inference_keep_distinct_evidence(self):
        observed = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:b",
            subject_id="bot_b",
            state_key="current_activity",
            value="把书放回书架",
            effective_from=1000,
            expires_at=1200,
            source_type="conversation_observation",
            transition_event_id="observed-activity",
            visibility="public",
            evidence_kind="observed_external",
        )
        inferred = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:b",
            subject_id="bot_b",
            state_key="emotion",
            value="可能有些不安",
            effective_from=1000,
            expires_at=1200,
            source_type="model_inference",
            transition_event_id="inferred-emotion",
            visibility="private",
            evidence_kind="inferred_internal",
            confidence=0.55,
        )

        self.assertEqual(observed.evidence_kind, "observed_external")
        self.assertEqual(inferred.evidence_kind, "inferred_internal")
        self.assertEqual(inferred.confidence, 0.55)
        public_rows = self.store.visible_snapshot(
            worldline_id="w1", requester_id="bot_a", at_time=1050
        )
        self.assertEqual([row.id for row in public_rows], [observed.id])
        owner_rows = self.store.visible_snapshot(
            worldline_id="w1", requester_id="bot_b", at_time=1050
        )
        block = format_current_state_block(owner_rows)
        self.assertIn("已观察到的外部状态", block)
        self.assertIn("推断的内部状态，不等于可观察事实", block)

        reported = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:b",
            subject_id="bot_b",
            state_key="emotion",
            value="可能有些不安",
            effective_from=1100,
            expires_at=1300,
            source_type="owner_statement",
            transition_event_id="reported-emotion",
            visibility="shared",
            evidence_kind="self_reported_internal",
            known_by=("bot_a",),
        )
        self.assertNotEqual(reported.id, inferred.id)
        self.assertEqual(reported.supersedes_id, inferred.id)
        self.assertEqual(reported.evidence_kind, "self_reported_internal")

    def test_historical_snapshot_uses_visibility_and_knowledge_at_that_time(self):
        shared = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:b",
            subject_id="bot_b",
            state_key="emotion",
            value="紧张",
            effective_from=1000,
            expires_at=1300,
            source_type="owner_statement",
            transition_event_id="historical-shared",
            visibility="shared",
            evidence_kind="self_reported_internal",
        )
        self.store.grant_knowledge(
            state_id=shared.id,
            knower_id="bot_a",
            worldline_id="w1",
            learned_at=1100,
            source_event_id="told-at-1100",
        )
        self.assertEqual(
            self.store.visible_snapshot(
                worldline_id="w1", requester_id="bot_a", at_time=1050
            ),
            [],
        )
        self.assertEqual(
            [
                row.id
                for row in self.store.visible_snapshot(
                    worldline_id="w1", requester_id="bot_a", at_time=1150
                )
            ],
            [shared.id],
        )

        public = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:c",
            subject_id="bot_c",
            state_key="current_location",
            value="庭院",
            effective_from=1000,
            expires_at=0,
            source_type="test",
            transition_event_id="location-public",
            visibility="public",
            evidence_kind="observed_external",
        )
        private = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:c",
            subject_id="bot_c",
            state_key="current_location",
            value="密室",
            effective_from=1100,
            expires_at=0,
            source_type="test",
            transition_event_id="location-private",
            visibility="private",
            evidence_kind="observed_external",
        )
        past_ids = {
            row.id
            for row in self.store.visible_snapshot(
                worldline_id="w1", requester_id="bot_a", at_time=1050
            )
        }
        current_ids = {
            row.id
            for row in self.store.visible_snapshot(
                worldline_id="w1", requester_id="bot_a", at_time=1150
            )
        }
        self.assertIn(public.id, past_ids)
        self.assertNotIn(private.id, current_ids)

    def test_admin_snapshot_is_read_only_and_includes_versions_and_knowers(self):
        old = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:b",
            subject_id="bot_b",
            state_key="current_location",
            value="教室",
            effective_from=1000,
            expires_at=0,
            source_type="test",
            source_id="source-old",
            transition_event_id="admin-old",
            visibility="public",
            evidence_kind="observed_external",
        )
        new = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:b",
            subject_id="bot_b",
            state_key="current_location",
            value="操场",
            effective_from=1100,
            expires_at=0,
            source_type="test",
            source_id="source-new",
            transition_event_id="admin-new",
            visibility="shared",
            evidence_kind="observed_external",
        )
        self.store.grant_knowledge(
            state_id=new.id,
            knower_id="bot_a",
            worldline_id="w1",
            learned_at=1120,
            knowledge_kind="direct_witness",
            source_event_id="witness-new",
            confidence=0.8,
            can_reshare=True,
        )
        self.store.set_state(
            worldline_id="w2",
            scope_id="group:g2:bot:c",
            subject_id="bot_c",
            state_key="emotion",
            value="平静",
            effective_from=1200,
            expires_at=0,
            source_type="test",
            transition_event_id="admin-other-worldline",
        )

        rows = self.store.admin_snapshot(worldline_id="w1", limit=20)
        self.assertEqual([row["id"] for row in rows], [new.id, old.id])
        required = {
            "worldline_id",
            "scope_id",
            "subject_id",
            "state_key",
            "value",
            "visibility",
            "owner_id",
            "evidence_kind",
            "effective_from",
            "expires_at",
            "closed_at",
            "version",
            "supersedes_id",
            "transition_event_id",
            "knowers",
        }
        self.assertTrue(required.issubset(rows[0]))
        self.assertEqual(rows[0]["supersedes_id"], old.id)
        self.assertEqual(
            rows[0]["knowers"],
            [
                {
                    "knower_id": "bot_a",
                    "knowledge_kind": "direct_witness",
                    "learned_at": 1120,
                    "source_event_id": "witness-new",
                    "confidence": 0.8,
                    "can_reshare": True,
                }
            ],
        )
        self.assertEqual(len(self.store.admin_snapshot(limit=1)), 1)
        rows[0]["value"] = "被调用方篡改"
        self.assertEqual(self.store.state_by_id(new.id).value, "操场")

    def test_initial_state_never_overwrites_a_real_transition(self):
        initial = self.store.ensure_initial_state(
            worldline_id="w1",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            state_key="body_identity",
            value="莉芙",
            effective_from=1000,
            expires_at=0,
            source_type="persona_initial",
            transition_event_id="body-initial",
        )
        changed = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            state_key="body_identity",
            value="蔚来绀泉",
            effective_from=1100,
            expires_at=0,
            source_type="story_event",
            transition_event_id="body-transition",
        )
        seeded_again = self.store.ensure_initial_state(
            worldline_id="w1",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            state_key="body_identity",
            value="错误旧值",
            effective_from=1200,
            expires_at=0,
            source_type="persona_initial",
            transition_event_id="body-initial-again",
        )

        self.assertEqual(seeded_again.id, changed.id)
        self.assertEqual(changed.supersedes_id, initial.id)
        current = self.store.snapshot(
            worldline_id="w1",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            at_time=1250,
        )
        self.assertEqual(current["body_identity"].value, "蔚来绀泉")

    def test_legacy_schema_migration_is_idempotent(self):
        legacy_path = Path(self.tempdir.name) / "legacy.sqlite3"
        connection = sqlite3.connect(legacy_path)
        try:
            connection.execute(
                """
                CREATE TABLE current_states (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    worldline_id TEXT NOT NULL, scope_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL, state_key TEXT NOT NULL,
                    value_json TEXT NOT NULL, effective_from INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL DEFAULT 0,
                    closed_at INTEGER NOT NULL DEFAULT 0,
                    source_type TEXT NOT NULL, source_id TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 1.0, version INTEGER NOT NULL,
                    supersedes_id INTEGER DEFAULT NULL,
                    transition_event_id TEXT NOT NULL,
                    persona_fingerprint TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                """
                INSERT INTO current_states VALUES(
                    1,'w1','s1','bot_a','current_location','\"教室\"',
                    1000,0,0,'legacy','',1.0,1,NULL,'legacy-event','',1000
                )
                """
            )
            connection.commit()
        finally:
            connection.close()
        migrated = ExtendedCurrentStateStore(legacy_path)
        migrated_again = ExtendedCurrentStateStore(legacy_path)
        rows = migrated_again.visible_snapshot(
            worldline_id="w1", requester_id="bot_b", at_time=1100
        )
        self.assertEqual(rows[0].visibility, "public")
        self.assertEqual(rows[0].owner_id, "bot_a")
        self.assertEqual(rows[0].evidence_kind, "unknown")
        self.assertEqual(migrated.quick_check(), "ok")

    def test_migration_repairs_duplicate_open_rows_and_is_stable_on_reopen(self):
        legacy_path = Path(self.tempdir.name) / "duplicate-open.sqlite3"
        with closing(sqlite3.connect(legacy_path)) as connection:
            connection.execute(
                """
                CREATE TABLE current_states (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    worldline_id TEXT NOT NULL, scope_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL, state_key TEXT NOT NULL,
                    value_json TEXT NOT NULL, effective_from INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL DEFAULT 0,
                    closed_at INTEGER NOT NULL DEFAULT 0,
                    source_type TEXT NOT NULL, source_id TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 1.0, version INTEGER NOT NULL,
                    supersedes_id INTEGER DEFAULT NULL,
                    transition_event_id TEXT NOT NULL,
                    persona_fingerprint TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL
                )
                """
            )
            connection.executemany(
                """
                INSERT INTO current_states(
                    id, worldline_id, scope_id, subject_id, state_key, value_json,
                    effective_from, expires_at, closed_at, source_type, source_id,
                    confidence, version, supersedes_id, transition_event_id,
                    persona_fingerprint, created_at
                ) VALUES (?, 'w1', 's1', 'bot_a', 'current_location', ?, ?, 0, 0,
                          'legacy', '', 1.0, ?, NULL, ?, '', ?)
                """,
                (
                    (1, '"教室"', 1000, 7, "legacy-1000", 1000),
                    (2, '"操场"', 1200, 7, "legacy-1200", 1200),
                    (3, '"走廊"', 1100, 2, "legacy-1100", 1100),
                ),
            )
            connection.commit()

        migrated = ExtendedCurrentStateStore(legacy_path)
        with migrated._connect() as connection:
            first_open = connection.execute(
                """
                SELECT id, version FROM current_states
                WHERE worldline_id='w1' AND scope_id='s1' AND subject_id='bot_a'
                  AND state_key='current_location' AND closed_at=0
                """
            ).fetchall()
            first_rows = connection.execute(
                "SELECT id, version, effective_from, closed_at, supersedes_id "
                "FROM current_states "
                "ORDER BY effective_from"
            ).fetchall()
        self.assertEqual([(row["id"], row["version"]) for row in first_open], [(2, 3)])
        self.assertEqual(
            [
                (
                    row["id"],
                    row["version"],
                    row["effective_from"],
                    row["closed_at"],
                    row["supersedes_id"],
                )
                for row in first_rows
            ],
            [
                (1, 1, 1000, 1100, None),
                (3, 2, 1100, 1200, 1),
                (2, 3, 1200, 0, 3),
            ],
        )

        reopened = ExtendedCurrentStateStore(legacy_path)
        appended = reopened.set_state(
            worldline_id="w1",
            scope_id="s1",
            subject_id="bot_a",
            state_key="current_location",
            value="庭院",
            effective_from=1300,
            expires_at=0,
            source_type="test",
            transition_event_id="post-migration",
        )
        self.assertEqual((appended.version, appended.supersedes_id), (4, 2))
        reopened_again = ExtendedCurrentStateStore(legacy_path)
        history = reopened_again.history(
            worldline_id="w1",
            scope_id="s1",
            subject_id="bot_a",
            state_key="current_location",
        )
        self.assertEqual([row.version for row in history], [4, 3, 2, 1])
        self.assertEqual(sum(row.closed_at == 0 for row in history), 1)
        self.assertEqual(reopened_again.quick_check(), "ok")

    def test_current_body_alias_migrates_alone_or_with_canonical_and_supports_cas(self):
        scenarios = {
            "alias_only": (
                (1, "current_body", '"莉芙"', 1000, 7, "legacy-body-1"),
            ),
            "alias_and_canonical": (
                (1, "current_body", '"莉芙"', 1000, 4, "legacy-body-1"),
                (2, "body_identity", '"蔚来绀泉"', 1100, 1, "legacy-body-2"),
            ),
        }
        for scenario, rows in scenarios.items():
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                legacy_path = Path(directory) / "legacy-body.sqlite3"
                with closing(sqlite3.connect(legacy_path)) as connection:
                    connection.execute(
                        """
                        CREATE TABLE current_states (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            worldline_id TEXT NOT NULL, scope_id TEXT NOT NULL,
                            subject_id TEXT NOT NULL, state_key TEXT NOT NULL,
                            value_json TEXT NOT NULL, effective_from INTEGER NOT NULL,
                            expires_at INTEGER NOT NULL DEFAULT 0,
                            closed_at INTEGER NOT NULL DEFAULT 0,
                            source_type TEXT NOT NULL, source_id TEXT NOT NULL DEFAULT '',
                            confidence REAL NOT NULL DEFAULT 1.0, version INTEGER NOT NULL,
                            supersedes_id INTEGER DEFAULT NULL,
                            transition_event_id TEXT NOT NULL,
                            persona_fingerprint TEXT NOT NULL DEFAULT '',
                            created_at INTEGER NOT NULL
                        )
                        """
                    )
                    connection.executemany(
                        """
                        INSERT INTO current_states(
                            id,worldline_id,scope_id,subject_id,state_key,value_json,
                            effective_from,expires_at,closed_at,source_type,source_id,
                            confidence,version,supersedes_id,transition_event_id,
                            persona_fingerprint,created_at
                        ) VALUES (?, 'w1', 's1', 'bot_a', ?, ?, ?, 0, 0,
                                  'legacy', '', 1.0, ?, NULL, ?, '', ?)
                        """,
                        tuple((*row, row[3]) for row in rows),
                    )
                    connection.commit()

                migrated = ExtendedCurrentStateStore(legacy_path)
                history = migrated.history(
                    worldline_id="w1",
                    scope_id="s1",
                    subject_id="bot_a",
                    state_key="current_body",
                )
                self.assertEqual(len(history), len(rows))
                self.assertEqual({row.state_key for row in history}, {"body_identity"})
                self.assertEqual(
                    [row.version for row in history],
                    list(range(len(rows), 0, -1)),
                )
                current = history[0]
                revised = migrated.set_state(
                    worldline_id="w1",
                    scope_id="s1",
                    subject_id="bot_a",
                    state_key="current_body",
                    value="琪亚娜",
                    effective_from=current.effective_from + 100,
                    expires_at=0,
                    source_type="admin_state_correction",
                    transition_event_id=f"cas-body-{scenario}",
                    expected_current_id=current.id,
                    expected_current_version=current.version,
                    force_new_version=True,
                    base_state_id=current.id,
                )
                self.assertEqual(revised.state_key, "body_identity")
                self.assertEqual(revised.version, len(rows) + 1)
                self.assertEqual(revised.supersedes_id, current.id)
                snapshot = migrated.snapshot(
                    worldline_id="w1",
                    scope_id="s1",
                    subject_id="bot_a",
                    at_time=revised.effective_from,
                )
                self.assertEqual(set(snapshot), {"body_identity"})
                block = format_current_state_block(snapshot.values())
                self.assertIn("身体身份: 琪亚娜", block)
                self.assertNotIn("current_body", block)
                self.assertNotIn("body_identity", block)

    def test_visibility_downgrade_does_not_fall_back_to_old_public_version(self):
        public = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            state_key="current_location",
            value="公开大厅",
            effective_from=1000,
            expires_at=0,
            source_type="test",
            transition_event_id="visibility-public",
            visibility="public",
        )
        private = self.store.set_state(
            worldline_id="w1",
            scope_id="group:g1:bot:a",
            subject_id="bot_a",
            state_key="current_location",
            value="私人房间",
            effective_from=1100,
            expires_at=0,
            source_type="test",
            transition_event_id="visibility-private",
            visibility="private",
            owner_id="bot_a",
            expected_current_id=public.id,
            expected_current_version=public.version,
        )

        before = self.store.visible_snapshot(
            worldline_id="w1", requester_id="bot_b", at_time=1050
        )
        after = self.store.visible_snapshot(
            worldline_id="w1", requester_id="bot_b", at_time=1150
        )
        owner_after = self.store.visible_snapshot(
            worldline_id="w1", requester_id="bot_a", at_time=1150
        )
        self.assertEqual([row.id for row in before], [public.id])
        self.assertEqual(after, [])
        self.assertEqual([row.id for row in owner_after], [private.id])

    def test_idempotency_hash_covers_expiry_reason_base_persona_and_source(self):
        variations = {
            "expiry": {"expires_at": 2000},
            "reason": {"reason": "另一个原因"},
            "persona": {"persona_fingerprint": "persona-b"},
            "source_type": {"source_type": "another_source"},
            "source_id": {"source_id": "source-b"},
        }
        for field, changes in variations.items():
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                store = ExtendedCurrentStateStore(Path(directory) / "state.sqlite3")
                kwargs = {
                    "worldline_id": "w1",
                    "scope_id": "s1",
                    "subject_id": "bot_a",
                    "state_key": "emotion",
                    "value": "平静",
                    "expires_at": 0,
                    "source_type": "test",
                    "source_id": "source-a",
                    "transition_event_id": f"same-event-{field}",
                    "reason": "原始原因",
                    "persona_fingerprint": "persona-a",
                }
                with patch(
                    "astrbot_plugin_dynamic_life_state.core.current_state.time.time",
                    return_value=1000,
                ):
                    first = store.set_state(**kwargs)
                retry = dict(kwargs)
                retry.update(changes)
                if field == "expiry":
                    retry["expires_at"] = 2000
                with patch(
                    "astrbot_plugin_dynamic_life_state.core.current_state.time.time",
                    return_value=1000,
                ):
                    with self.assertRaises(StateConflictError):
                        store.set_state(**retry)
                with store._connect() as connection:
                    self.assertEqual(
                        connection.execute("SELECT COUNT(*) FROM current_states").fetchone()[0],
                        1,
                    )
                    self.assertEqual(
                        connection.execute(
                            "SELECT COUNT(*) FROM state_transition_events"
                        ).fetchone()[0],
                        1,
                    )
                self.assertEqual(store.state_by_id(first.id).value, "平静")

        with tempfile.TemporaryDirectory() as directory:
            store = ExtendedCurrentStateStore(Path(directory) / "state.sqlite3")
            kwargs = {
                "worldline_id": "w1",
                "scope_id": "s1",
                "subject_id": "bot_a",
                "state_key": "emotion",
                "value": "平静",
                "expires_at": 0,
                "source_type": "test",
                "transition_event_id": "same-event-base",
            }
            with patch(
                "astrbot_plugin_dynamic_life_state.core.current_state.time.time",
                return_value=1000,
            ):
                first = store.set_state(**kwargs)
            with self.assertRaises(StateConflictError):
                store.set_state(**kwargs, base_state_id=first.id)

    def test_exact_retry_without_effective_from_survives_delay(self):
        kwargs = {
            "worldline_id": "w1",
            "scope_id": "s1",
            "subject_id": "bot_a",
            "state_key": "emotion",
            "value": "平静",
            "expires_at": 0,
            "source_type": "test",
            "source_id": "source-a",
            "transition_event_id": "delayed-exact-retry",
            "reason": "精确重试",
        }
        with patch(
            "astrbot_plugin_dynamic_life_state.core.current_state.time.time",
            return_value=1000,
        ):
            first = self.store.set_state(**kwargs)
        with patch(
            "astrbot_plugin_dynamic_life_state.core.current_state.time.time",
            return_value=9000,
        ):
            retried = self.store.set_state(**kwargs)
        self.assertEqual((retried.id, retried.version), (first.id, first.version))
        self.assertEqual(retried.effective_from, 1000)
        self.assertEqual(
            len(
                self.store.history(
                    worldline_id="w1",
                    scope_id="s1",
                    subject_id="bot_a",
                    state_key="emotion",
                )
            ),
            1,
        )

    def test_base_and_acl_inheritance_reject_cross_stream_references(self):
        target = self.store.set_state(
            worldline_id="w1",
            scope_id="s1",
            subject_id="bot_a",
            state_key="current_location",
            value="教室",
            effective_from=1000,
            expires_at=0,
            source_type="test",
            transition_event_id="target-stream",
        )
        references = {
            "scope": self.store.set_state(
                worldline_id="w1",
                scope_id="s2",
                subject_id="bot_a",
                state_key="current_location",
                value="操场",
                effective_from=1000,
                expires_at=0,
                source_type="test",
                transition_event_id="foreign-scope",
                known_by=("bot_x",),
            ),
            "subject": self.store.set_state(
                worldline_id="w1",
                scope_id="s1",
                subject_id="bot_b",
                state_key="current_location",
                value="操场",
                effective_from=1000,
                expires_at=0,
                source_type="test",
                transition_event_id="foreign-subject",
                known_by=("bot_x",),
            ),
            "key": self.store.set_state(
                worldline_id="w1",
                scope_id="s1",
                subject_id="bot_a",
                state_key="current_activity",
                value="散步",
                effective_from=1000,
                expires_at=0,
                source_type="test",
                transition_event_id="foreign-key",
                known_by=("bot_x",),
            ),
        }
        for reference_name in ("base_state_id", "inherit_knowledge_from_id"):
            for dimension, reference in references.items():
                with self.subTest(reference=reference_name, dimension=dimension):
                    with self.assertRaisesRegex(ValueError, "state stream"):
                        self.store.set_state(
                            worldline_id="w1",
                            scope_id="s1",
                            subject_id="bot_a",
                            state_key="current_location",
                            value="图书馆",
                            effective_from=1100,
                            expires_at=0,
                            source_type="admin_state_correction",
                            transition_event_id=f"reject-{reference_name}-{dimension}",
                            expected_current_id=target.id,
                            expected_current_version=target.version,
                            force_new_version=True,
                            **{reference_name: reference.id},
                        )
        history = self.store.history(
            worldline_id="w1",
            scope_id="s1",
            subject_id="bot_a",
            state_key="current_location",
        )
        self.assertEqual([row.id for row in history], [target.id])


class CurrentStateMirrorTests(unittest.TestCase):
    def test_late_mirror_conflict_does_not_abort_remaining_state_keys(self):
        calls: list[str] = []

        class Store:
            def set_state(self, **kwargs):
                calls.append(kwargs["state_key"])
                if kwargs["state_key"] == "current_activity":
                    raise StateConflictError(
                        "late mirror", current_id=9, current_version=3
                    )

            def snapshot(self, **_kwargs):
                return {}

        plugin_class = _load_dynamic_life_plugin_class()
        plugin = plugin_class.__new__(plugin_class)
        plugin.current_state_store = Store()
        now = datetime.datetime(2026, 8, 11, 12, 0, tzinfo=datetime.timezone.utc)
        runtime = types.SimpleNamespace(
            bot_id="bot_a",
            scope_id="scope-a",
            logical_group_id="world",
            group_scope="group-a",
            persona_fingerprint="persona-a",
        )
        current_match = types.SimpleNamespace(
            active_interval=types.SimpleNamespace(
                start=now - datetime.timedelta(hours=1),
                end=now + datetime.timedelta(hours=1),
            ),
            entry=types.SimpleNamespace(
                schedule="在图书馆整理资料",
                outfit="校服",
                location="图书馆",
                mood="平静",
                goal="整理完资料",
                physical_state="良好",
                time="11:00",
            ),
            event_id="slot-1",
            participant_bot_ids=("bot_b",),
        )
        cycle = types.SimpleNamespace(end=now + datetime.timedelta(hours=6))

        plugin._mirror_extended_current_state(
            runtime,
            cycle,
            current_match,
            now,
            {"bot_b": "小B"},
        )

        self.assertEqual(calls[0], "current_activity")
        self.assertEqual(
            calls[1:],
            [
                "schedule",
                "outfit",
                "current_location",
                "emotion",
                "current_goal",
                "physical_state",
                "participants",
            ],
        )


class CurrentStateAdminRevisionTests(unittest.IsolatedAsyncioTestCase):
    async def test_admin_correct_and_restore_append_audit_and_preserve_acl(self):
        with tempfile.TemporaryDirectory() as tempdir:
            store = ExtendedCurrentStateStore(Path(tempdir) / "state.sqlite3")
            old = store.set_state(
                worldline_id="w1",
                scope_id="group:g1:bot:a",
                subject_id="bot_a",
                state_key="emotion",
                value="平静",
                effective_from=1000,
                expires_at=0,
                source_type="owner_statement",
                transition_event_id="emotion-v1",
                visibility="shared",
                owner_id="bot_a",
                evidence_kind="self_reported_internal",
                known_by=("bot_b",),
                knowledge_kind="direct_witness",
            )
            current = store.set_state(
                worldline_id="w1",
                scope_id="group:g1:bot:a",
                subject_id="bot_a",
                state_key="emotion",
                value="焦虑",
                effective_from=1100,
                expires_at=0,
                source_type="owner_statement",
                transition_event_id="emotion-v2",
                visibility="shared",
                owner_id="bot_a",
                evidence_kind="self_reported_internal",
                known_by=("bot_b",),
                knowledge_kind="direct_witness",
            )
            plugin_class = _load_dynamic_life_plugin_class()
            plugin = plugin_class.__new__(plugin_class)
            plugin.current_state_store = store

            with patch("astrbot_plugin_dynamic_life_state.main.time.time", return_value=1200):
                corrected_result = await plugin.revise_current_state_payload(
                    action="correct",
                    state_id=current.id,
                    expected_current_id=current.id,
                    expected_version=current.version,
                    value="专注",
                    value_format="string",
                    visibility="shared",
                    evidence_kind="self_reported_internal",
                    confidence=0.9,
                    expiry_mode="never",
                    expires_at=0,
                    reason="管理员确认先前状态录入错误",
                    idempotency_key="correct-emotion-0001",
                    actor_id="admin-user",
                )
            self.assertTrue(corrected_result["success"])
            corrected = store.state_by_id(corrected_result["state"]["id"])
            self.assertIsNotNone(corrected)
            self.assertEqual(
                (corrected.value, corrected.version, corrected.supersedes_id),
                ("专注", 3, current.id),
            )
            self.assertEqual(corrected.source_type, "admin_state_correction")

            with patch("astrbot_plugin_dynamic_life_state.main.time.time", return_value=1300):
                restored_result = await plugin.revise_current_state_payload(
                    action="restore",
                    state_id=old.id,
                    expected_current_id=corrected.id,
                    expected_version=corrected.version,
                    value=old.value,
                    value_format="string",
                    visibility=old.visibility,
                    evidence_kind=old.evidence_kind,
                    confidence=old.confidence,
                    expiry_mode="never",
                    expires_at=0,
                    reason="恢复经核实的第一版状态",
                    idempotency_key="restore-emotion-0001",
                    actor_id="admin-user",
                )
            self.assertTrue(restored_result["success"])
            restored = store.state_by_id(restored_result["state"]["id"])
            self.assertIsNotNone(restored)
            self.assertEqual(
                (restored.value, restored.version, restored.supersedes_id),
                (old.value, 4, corrected.id),
            )
            self.assertEqual(restored.source_type, "admin_state_restore")

            rows = {row["id"]: row for row in store.admin_snapshot(worldline_id="w1")}
            self.assertEqual(rows[corrected.id]["transition_base_state_id"], current.id)
            self.assertEqual(rows[restored.id]["transition_base_state_id"], old.id)
            self.assertEqual(
                rows[corrected.id]["transition_reason"],
                "管理员确认先前状态录入错误",
            )
            self.assertEqual(
                rows[restored.id]["transition_reason"],
                "恢复经核实的第一版状态",
            )
            self.assertEqual(
                [item["knower_id"] for item in rows[corrected.id]["knowers"]],
                ["bot_b"],
            )
            self.assertEqual(
                [item["knower_id"] for item in rows[restored.id]["knowers"]],
                ["bot_b"],
            )
            visible = store.visible_snapshot(
                worldline_id="w1", requester_id="bot_b", at_time=1350
            )
            self.assertEqual([row.id for row in visible], [restored.id])
            self.assertEqual(
                [row.version for row in store.history(
                    worldline_id="w1",
                    scope_id="group:g1:bot:a",
                    subject_id="bot_a",
                    state_key="emotion",
                )],
                [4, 3, 2, 1],
            )

    async def test_same_admin_idempotency_key_rejects_different_action(self):
        with tempfile.TemporaryDirectory() as tempdir:
            store = ExtendedCurrentStateStore(Path(tempdir) / "state.sqlite3")
            current = store.set_state(
                worldline_id="w1",
                scope_id="group:g1:bot:a",
                subject_id="bot_a",
                state_key="emotion",
                value="平静",
                effective_from=1000,
                expires_at=0,
                source_type="owner_statement",
                transition_event_id="emotion-action-v1",
                visibility="shared",
                owner_id="bot_a",
                evidence_kind="self_reported_internal",
            )
            plugin_class = _load_dynamic_life_plugin_class()
            plugin = plugin_class.__new__(plugin_class)
            plugin.current_state_store = store
            payload = {
                "state_id": current.id,
                "expected_current_id": current.id,
                "expected_version": current.version,
                "value": "专注",
                "value_format": "string",
                "visibility": "shared",
                "evidence_kind": "self_reported_internal",
                "confidence": 1.0,
                "expiry_mode": "never",
                "expires_at": 0,
                "reason": "管理员核实",
                "idempotency_key": "same-action-key",
                "actor_id": "admin-user",
            }
            with patch("astrbot_plugin_dynamic_life_state.main.time.time", return_value=1100):
                corrected = await plugin.revise_current_state_payload(
                    action="correct", **payload
                )
                restored = await plugin.revise_current_state_payload(
                    action="restore", **payload
                )

            self.assertTrue(corrected["success"])
            self.assertEqual(restored["error"], "state_conflict")
            self.assertEqual(
                [row.version for row in store.history(
                    worldline_id="w1",
                    scope_id="group:g1:bot:a",
                    subject_id="bot_a",
                    state_key="emotion",
                )],
                [2, 1],
            )


class SessionScopeTests(unittest.TestCase):
    def test_logical_group_scope_survives_platform_account_change(self):
        configured = ["group:灵魂互换群"]
        self.assertTrue(
            is_session_enabled(
                mode="whitelist",
                configured_scopes=configured,
                unified_msg_origin="new_account:GroupMessage:new_raw_id",
                logical_group_id="灵魂互换群",
                raw_group_id="new_raw_id",
            )
        )

    def test_full_umo_and_raw_group_remain_supported(self):
        self.assertTrue(
            is_session_enabled(
                mode="whitelist",
                configured_scopes=["account:GroupMessage:raw"],
                unified_msg_origin="account:GroupMessage:raw",
            )
        )
        self.assertFalse(
            is_session_enabled(
                mode="blacklist",
                configured_scopes=["raw_group:raw"],
                raw_group_id="raw",
            )
        )


class CurrentStateIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_provider_snapshot_is_exposed_without_leaking_failures(self):
        class Provider:
            async def current_state_payload(self, **_kwargs):
                return [{"subject_id": "bot_a", "state_key": "emotion", "value": "平静"}]

            def admin_state_snapshot_payload(self, **kwargs):
                return [
                    {
                        "id": 9,
                        "worldline_id": kwargs["worldline_id"],
                        "limit": kwargs["limit"],
                        "knowers": [],
                    }
                ]

            async def grant_state_knowledge_payload(self, **kwargs):
                return {
                    "success": True,
                    "state_id": kwargs["state_id"],
                    "granted": kwargs["knower_ids"],
                }

        provider = Provider()
        integration.register_provider(provider)
        self.addCleanup(integration.unregister_provider, provider)

        rows = await integration.get_current_state(
            bot_id="bot_a", logical_group_id="g1"
        )
        self.assertEqual(rows[0]["state_key"], "emotion")
        self.assertTrue(integration.api_status()["capabilities"]["get_current_state"])
        admin_rows = integration.get_admin_state_snapshot(
            worldline_id="g1", limit=25
        )
        self.assertEqual(admin_rows[0]["worldline_id"], "g1")
        self.assertEqual(admin_rows[0]["limit"], 25)
        self.assertTrue(
            integration.api_status()["capabilities"]["get_admin_state_snapshot"]
        )
        grant = await integration.grant_state_knowledge(
            state_id=1,
            knower_ids=["bot_b"],
            worldline_id="g1",
            source_event_id="event-1",
        )
        self.assertTrue(grant["success"])
        self.assertEqual(grant["granted"], ["bot_b"])
        self.assertTrue(
            integration.api_status()["capabilities"]["grant_state_knowledge"]
        )


class BotMeshInitialStateSyncTests(unittest.TestCase):
    def test_sync_seeds_both_identities_and_versions_legacy_relationship_text(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            config_path = root / "botmesh.json"
            botmesh_database = root / "botmesh.sqlite3"
            state_database = root / "current_state.sqlite3"
            config_path.write_text(
                json.dumps(
                    {
                        "persona_profiles": [
                            {
                                "bot_id": "bot_a",
                                "group_id": "world",
                                "self_identity": "甲",
                                "soul_identity": "甲",
                                "body_identity": "乙",
                            },
                            {
                                "bot_id": "bot_b",
                                "group_id": "world",
                                "self_identity": "乙",
                                "soul_identity": "乙",
                                "body_identity": "甲",
                            },
                        ],
                        "relations": [
                            {
                                "source_bot_id": "bot_a",
                                "target_bot_id": "bot_b",
                                "group_id": "world",
                                "relationship_stage": "acquaintance",
                            },
                            {
                                "source_bot_id": "bot_b",
                                "target_bot_id": "bot_a",
                                "group_id": "world",
                                "relationship_stage": "friend",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with closing(sqlite3.connect(botmesh_database)) as connection:
                connection.execute(
                    """
                    CREATE TABLE relationship_state_scoped(
                        source_bot_id TEXT, target_bot_id TEXT, group_id TEXT,
                        relationship_stage TEXT, version INTEGER, updated_at INTEGER
                    )
                    """
                )
                connection.execute(
                    "INSERT INTO relationship_state_scoped VALUES(?,?,?,?,?,?)",
                    ("bot_a", "bot_b", "world", "mutual_interest", 3, 1234),
                )
                connection.commit()
            store = ExtendedCurrentStateStore(state_database)
            legacy = store.set_state(
                worldline_id="world",
                scope_id="botmesh:bot_a:world",
                subject_id="bot_a",
                state_key="relationship_stage",
                value={"bot_b": "渴望彻底占有"},
                effective_from=1000,
                expires_at=0,
                source_type="botmesh_relation",
                transition_event_id="legacy-relation",
                visibility="shared",
                owner_id="bot_a",
            )

            first = sync(
                config_path=config_path,
                botmesh_database=botmesh_database,
                state_database=state_database,
            )
            with closing(sqlite3.connect(state_database)) as connection:
                count_after_first = connection.execute(
                    "SELECT COUNT(*) FROM current_states"
                ).fetchone()[0]
            second = sync(
                config_path=config_path,
                botmesh_database=botmesh_database,
                state_database=state_database,
            )
            with closing(sqlite3.connect(state_database)) as connection:
                count_after_second = connection.execute(
                    "SELECT COUNT(*) FROM current_states"
                ).fetchone()[0]

            current_a = store.snapshot(
                worldline_id="world",
                scope_id="botmesh:bot_a:world",
                subject_id="bot_a",
            )
            current_b = store.snapshot(
                worldline_id="world",
                scope_id="botmesh:bot_b:world",
                subject_id="bot_b",
            )
            history = store.history(
                worldline_id="world",
                scope_id="botmesh:bot_a:world",
                subject_id="bot_a",
                state_key="relationship_stage",
            )
            self.assertEqual(current_a["soul_identity"].value, "甲")
            self.assertEqual(current_a["soul_identity"].evidence_kind, "configured")
            self.assertEqual(current_a["body_identity"].value, "乙")
            self.assertEqual(
                current_a["relationship_stage"].value,
                {"bot_b": "mutual_interest"},
            )
            self.assertEqual(
                current_a["relationship_stage"].evidence_kind,
                "configured",
            )
            self.assertEqual(current_b["body_identity"].value, "甲")
            self.assertEqual(
                current_b["relationship_stage"].value,
                {"bot_a": "friend"},
            )
            self.assertEqual(history[-1].id, legacy.id)
            self.assertEqual(len(history), 2)
            self.assertEqual(first["closed_legacy_relationship_states"], 1)
            self.assertEqual(second["quick_check"], "ok")
            self.assertEqual(count_after_first, count_after_second)


if __name__ == "__main__":
    unittest.main()

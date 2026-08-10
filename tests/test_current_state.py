from __future__ import annotations

import tempfile
import unittest
import sqlite3
import json
from contextlib import closing
from pathlib import Path

from astrbot_plugin_dynamic_life_state.core.current_state import (
    ExtendedCurrentStateStore,
    format_current_state_block,
)
from astrbot_plugin_dynamic_life_state import integration
from astrbot_plugin_dynamic_life_state.core.session_scope import is_session_enabled
from astrbot_plugin_dynamic_life_state.scripts.sync_botmesh_initial_states import sync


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

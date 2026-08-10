from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any


PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from core.current_state import ExtendedCurrentStateStore  # noqa: E402


VALID_RELATIONSHIP_STAGES = {
    "stranger",
    "aware_of",
    "acquaintance",
    "friend",
    "close_friend",
    "mutual_interest",
    "relationship",
    "estranged",
}


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _event_id(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _dynamic_relationships(database: Path) -> dict[tuple[str, str, str], dict[str, int | str]]:
    if not database.is_file():
        return {}
    with closing(sqlite3.connect(database)) as connection:
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "relationship_state_scoped" not in tables:
            return {}
        rows = connection.execute(
            """
            SELECT source_bot_id, target_bot_id, group_id,
                   relationship_stage, version, updated_at
            FROM relationship_state_scoped
            """
        ).fetchall()
    return {
        (_clean(row[2]), _clean(row[0]), _clean(row[1])): {
            "stage": _clean(row[3]),
            "version": int(row[4] or 0),
            "updated_at": int(row[5] or 0),
        }
        for row in rows
    }


def sync(
    *,
    config_path: Path,
    botmesh_database: Path,
    state_database: Path,
) -> dict[str, Any]:
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes.decode("utf-8-sig"))
    profiles = [
        item
        for item in config.get("persona_profiles", [])
        if isinstance(item, dict)
        and _clean(item.get("bot_id"))
        and _clean(item.get("group_id"))
    ]
    relations = [
        item for item in config.get("relations", []) if isinstance(item, dict)
    ]
    dynamic = _dynamic_relationships(botmesh_database)
    store = ExtendedCurrentStateStore(state_database)
    started_at = int(time.time())
    source_id = f"botmesh-config:{hashlib.sha256(config_bytes).hexdigest()[:16]}"
    group_bot_ids: dict[str, set[str]] = {}
    for profile in profiles:
        group_bot_ids.setdefault(_clean(profile.get("group_id")), set()).add(
            _clean(profile.get("bot_id"))
        )

    report: dict[str, Any] = {
        "config": str(config_path),
        "botmesh_database": str(botmesh_database),
        "state_database": str(state_database),
        "profiles": len(profiles),
        "identity_records": [],
        "relationship_records": [],
        "skipped_invalid_relationships": [],
    }
    for profile in profiles:
        group_id = _clean(profile.get("group_id"))
        bot_id = _clean(profile.get("bot_id"))
        scope_id = f"botmesh:{bot_id}:{group_id}"
        identity_values = {
            "soul_identity": _clean(
                profile.get("soul_identity") or profile.get("self_identity")
            ),
            "body_identity": _clean(profile.get("body_identity")),
        }
        for state_key, value in identity_values.items():
            if not value:
                continue
            record = store.ensure_initial_state(
                worldline_id=group_id,
                scope_id=scope_id,
                subject_id=bot_id,
                state_key=state_key,
                value=value,
                effective_from=started_at,
                expires_at=0,
                source_type="botmesh_persona_initial",
                source_id=source_id,
                confidence=1.0,
                transition_event_id=_event_id(
                    {
                        "kind": "initial_identity",
                        "worldline_id": group_id,
                        "scope_id": scope_id,
                        "subject_id": bot_id,
                        "state_key": state_key,
                    }
                ),
                persona_fingerprint=source_id,
                reason="seed_identity_once",
                visibility="public",
                owner_id=bot_id,
                evidence_kind="configured",
            )
            report["identity_records"].append(
                {
                    "id": record.id,
                    "worldline_id": group_id,
                    "subject_id": bot_id,
                    "state_key": state_key,
                    "value": value,
                    "version": record.version,
                }
            )

        stage_map: dict[str, str] = {}
        versions: dict[str, dict[str, int]] = {}
        for relation in relations:
            if _clean(relation.get("group_id")) != group_id:
                continue
            if _clean(relation.get("source_bot_id")) != bot_id:
                continue
            target_id = _clean(relation.get("target_bot_id"))
            if not target_id:
                continue
            dynamic_row = dynamic.get((group_id, bot_id, target_id), {})
            dynamic_stage = _clean(dynamic_row.get("stage"))
            configured_stage = _clean(relation.get("relationship_stage"))
            stage = (
                dynamic_stage
                if dynamic_stage in VALID_RELATIONSHIP_STAGES
                else configured_stage
                if configured_stage in VALID_RELATIONSHIP_STAGES
                else ""
            )
            if not stage:
                report["skipped_invalid_relationships"].append(
                    {
                        "worldline_id": group_id,
                        "source_bot_id": bot_id,
                        "target_id": target_id,
                    }
                )
                continue
            stage_map[target_id] = stage
            versions[target_id] = {
                "version": int(dynamic_row.get("version", 0) or 0),
                "updated_at": int(dynamic_row.get("updated_at", 0) or 0),
            }
        if not stage_map:
            continue
        record = store.set_state(
            worldline_id=group_id,
            scope_id=scope_id,
            subject_id=bot_id,
            state_key="relationship_stage",
            value=stage_map,
            effective_from=started_at,
            expires_at=0,
            source_type="botmesh_relationship_state",
            source_id=source_id,
            confidence=1.0,
            transition_event_id=_event_id(
                {
                    "kind": "relationship_stage_sync",
                    "worldline_id": group_id,
                    "scope_id": scope_id,
                    "subject_id": bot_id,
                    "relationship_stage": stage_map,
                    "relationship_versions": versions,
                }
            ),
            persona_fingerprint=source_id,
            reason="sync_structured_relationship_stage",
            visibility="shared",
            owner_id=bot_id,
            evidence_kind="configured",
            known_by=tuple(
                target_id
                for target_id in stage_map
                if target_id in group_bot_ids.get(group_id, set())
                and target_id != bot_id
            ),
            knowledge_kind="relation_participant",
        )
        report["relationship_records"].append(
            {
                "id": record.id,
                "worldline_id": group_id,
                "subject_id": bot_id,
                "value": stage_map,
                "version": record.version,
            }
        )

    with closing(sqlite3.connect(state_database)) as connection:
        report["quick_check"] = connection.execute("PRAGMA quick_check").fetchone()[0]
        report["active_state_count"] = int(
            connection.execute(
                "SELECT COUNT(*) FROM current_states WHERE closed_at=0"
            ).fetchone()[0]
        )
        report["closed_legacy_relationship_states"] = int(
            connection.execute(
                """
                SELECT COUNT(*) FROM current_states
                WHERE state_key='relationship_stage'
                  AND source_type IN ('botmesh_relation', 'botmesh_relation_initial')
                  AND closed_at<>0
                """
            ).fetchone()[0]
        )
    return report


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Idempotently seed BotMesh identity states and sync structured relationship stages."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--botmesh-database", type=Path, required=True)
    parser.add_argument("--state-database", type=Path, required=True)
    args = parser.parse_args()
    report = sync(
        config_path=args.config.resolve(),
        botmesh_database=args.botmesh_database.resolve(),
        state_database=args.state_database.resolve(),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["quick_check"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

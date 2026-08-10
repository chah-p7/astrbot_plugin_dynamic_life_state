from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator


DEFAULT_STATE_TTLS: dict[str, int] = {
    "current_location": 4 * 3600,
    "current_activity": 2 * 3600,
    "current_goal": 24 * 3600,
    "current_commitments": 7 * 24 * 3600,
    "relationship_stage": 0,
    "emotion": 6 * 3600,
    "physical_state": 12 * 3600,
    "body_identity": 0,
    "soul_identity": 0,
    "schedule": 24 * 3600,
    "outfit": 12 * 3600,
    "participants": 12 * 3600,
}

DEFAULT_STATE_VISIBILITY: dict[str, str] = {
    "current_location": "public",
    "current_activity": "public",
    "current_goal": "private",
    "current_commitments": "shared",
    "relationship_stage": "shared",
    "emotion": "private",
    "physical_state": "private",
    "body_identity": "public",
    "soul_identity": "public",
    "schedule": "public",
    "outfit": "public",
    "participants": "public",
}

VALID_STATE_VISIBILITIES = frozenset({"private", "shared", "public"})

# State value and evidence are deliberately separate.  In particular, a model-
# generated mood is an inference about an internal state; it must not become an
# observed fact merely because the neighbouring schedule describes visible
# behaviour.
DEFAULT_STATE_EVIDENCE_KIND: dict[str, str] = {
    "current_location": "scheduled_external",
    "current_activity": "scheduled_external",
    "current_goal": "inferred_internal",
    "current_commitments": "declared_internal",
    "relationship_stage": "configured",
    "emotion": "inferred_internal",
    "physical_state": "inferred_internal",
    "body_identity": "configured",
    "soul_identity": "configured",
    "schedule": "scheduled_external",
    "outfit": "scheduled_external",
    "participants": "scheduled_external",
}

VALID_STATE_EVIDENCE_KINDS = frozenset(
    {
        "observed_external",
        "scheduled_external",
        "self_reported_internal",
        "declared_internal",
        "inferred_internal",
        "configured",
        "unknown",
    }
)


@dataclass(frozen=True, slots=True)
class CurrentStateRecord:
    id: int
    worldline_id: str
    scope_id: str
    subject_id: str
    state_key: str
    value: Any
    visibility: str
    owner_id: str
    evidence_kind: str
    effective_from: int
    expires_at: int
    closed_at: int
    source_type: str
    source_id: str
    confidence: float
    version: int
    supersedes_id: int
    transition_event_id: str
    persona_fingerprint: str
    created_at: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExtendedCurrentStateStore:
    """Versioned, idempotent Current State store used behind a feature flag."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS current_states (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    worldline_id TEXT NOT NULL,
                    scope_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    state_key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    visibility TEXT NOT NULL DEFAULT 'private',
                    owner_id TEXT NOT NULL DEFAULT '',
                    evidence_kind TEXT NOT NULL DEFAULT 'unknown',
                    effective_from INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL DEFAULT 0,
                    closed_at INTEGER NOT NULL DEFAULT 0,
                    source_type TEXT NOT NULL,
                    source_id TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    version INTEGER NOT NULL,
                    supersedes_id INTEGER DEFAULT NULL,
                    transition_event_id TEXT NOT NULL,
                    persona_fingerprint TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL,
                    FOREIGN KEY(supersedes_id) REFERENCES current_states(id),
                    UNIQUE(worldline_id, scope_id, subject_id, state_key, version),
                    UNIQUE(transition_event_id, state_key)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_current_states_one_open
                ON current_states(worldline_id, scope_id, subject_id, state_key)
                WHERE closed_at = 0;
                CREATE INDEX IF NOT EXISTS idx_current_states_snapshot
                ON current_states(worldline_id, scope_id, subject_id, effective_from, closed_at);
                CREATE INDEX IF NOT EXISTS idx_current_states_source
                ON current_states(source_type, source_id);

                CREATE TABLE IF NOT EXISTS state_knowledge (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    state_id INTEGER NOT NULL,
                    knower_id TEXT NOT NULL,
                    knowledge_kind TEXT NOT NULL DEFAULT 'witnessed',
                    learned_at INTEGER NOT NULL,
                    source_event_id TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    can_reshare INTEGER NOT NULL DEFAULT 0,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    FOREIGN KEY(state_id) REFERENCES current_states(id) ON DELETE CASCADE,
                    UNIQUE(state_id, knower_id)
                );
                CREATE INDEX IF NOT EXISTS idx_state_knowledge_knower
                ON state_knowledge(knower_id, state_id);

                CREATE TABLE IF NOT EXISTS state_transition_events (
                    transition_event_id TEXT PRIMARY KEY,
                    worldline_id TEXT NOT NULL,
                    scope_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    state_key TEXT NOT NULL,
                    from_state_id INTEGER DEFAULT NULL,
                    to_state_id INTEGER NOT NULL,
                    source_type TEXT NOT NULL,
                    source_id TEXT NOT NULL DEFAULT '',
                    reason TEXT NOT NULL DEFAULT '',
                    occurred_at INTEGER NOT NULL,
                    created_at INTEGER NOT NULL,
                    FOREIGN KEY(from_state_id) REFERENCES current_states(id),
                    FOREIGN KEY(to_state_id) REFERENCES current_states(id)
                );
                """
            )
            columns = {
                str(row[1])
                for row in connection.execute("PRAGMA table_info(current_states)")
            }
            visibility_added = "visibility" not in columns
            if visibility_added:
                connection.execute(
                    "ALTER TABLE current_states ADD COLUMN visibility TEXT NOT NULL DEFAULT 'private'"
                )
            if "owner_id" not in columns:
                connection.execute(
                    "ALTER TABLE current_states ADD COLUMN owner_id TEXT NOT NULL DEFAULT ''"
                )
            evidence_kind_added = "evidence_kind" not in columns
            if evidence_kind_added:
                connection.execute(
                    "ALTER TABLE current_states ADD COLUMN evidence_kind TEXT NOT NULL DEFAULT 'unknown'"
                )
            connection.execute(
                "UPDATE current_states SET owner_id=subject_id WHERE owner_id=''"
            )
            if evidence_kind_added:
                # Old DLS schedule rows are plans/projections.  Their outward
                # fields must not be labelled as witnessed, while model-created
                # inner states remain explicit inferences.  BotMesh seeds are
                # configuration anchors rather than observations.
                connection.execute(
                    """
                    UPDATE current_states
                    SET evidence_kind=CASE
                        WHEN source_type LIKE 'botmesh_%' THEN 'configured'
                        WHEN source_type LIKE 'dls_%'
                             AND state_key IN ('emotion','physical_state','current_goal')
                            THEN 'inferred_internal'
                        WHEN source_type LIKE 'dls_%'
                             AND state_key IN (
                                 'current_location','current_activity','schedule',
                                 'outfit','participants'
                             )
                            THEN 'scheduled_external'
                        ELSE 'unknown'
                    END
                    """
                )
            if visibility_added:
                public_keys = tuple(
                    key
                    for key, visibility in DEFAULT_STATE_VISIBILITY.items()
                    if visibility == "public"
                )
                shared_keys = tuple(
                    key
                    for key, visibility in DEFAULT_STATE_VISIBILITY.items()
                    if visibility == "shared"
                )
                connection.execute(
                    f"UPDATE current_states SET visibility='public' WHERE state_key IN ({','.join('?' for _ in public_keys)})",
                    public_keys,
                )
                connection.execute(
                    f"UPDATE current_states SET visibility='shared' WHERE state_key IN ({','.join('?' for _ in shared_keys)})",
                    shared_keys,
                )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_current_states_visible
                ON current_states(worldline_id, visibility, owner_id, effective_from, closed_at)
                """
            )

    @staticmethod
    def _clean(value: Any) -> str:
        return str(value or "").strip()

    @staticmethod
    def _decode(row: sqlite3.Row) -> CurrentStateRecord:
        try:
            value = json.loads(row["value_json"])
        except (TypeError, ValueError, json.JSONDecodeError):
            value = row["value_json"]
        return CurrentStateRecord(
            id=int(row["id"]),
            worldline_id=str(row["worldline_id"]),
            scope_id=str(row["scope_id"]),
            subject_id=str(row["subject_id"]),
            state_key=str(row["state_key"]),
            value=value,
            visibility=str(row["visibility"] or "private"),
            owner_id=str(row["owner_id"] or row["subject_id"]),
            evidence_kind=str(row["evidence_kind"] or "unknown"),
            effective_from=int(row["effective_from"]),
            expires_at=int(row["expires_at"]),
            closed_at=int(row["closed_at"]),
            source_type=str(row["source_type"]),
            source_id=str(row["source_id"]),
            confidence=float(row["confidence"]),
            version=int(row["version"]),
            supersedes_id=int(row["supersedes_id"] or 0),
            transition_event_id=str(row["transition_event_id"]),
            persona_fingerprint=str(row["persona_fingerprint"]),
            created_at=int(row["created_at"]),
        )

    def set_state(
        self,
        *,
        worldline_id: str,
        scope_id: str,
        subject_id: str,
        state_key: str,
        value: Any,
        effective_from: int | None = None,
        expires_at: int | None = None,
        ttl_seconds: int | None = None,
        source_type: str,
        source_id: str = "",
        confidence: float = 1.0,
        transition_event_id: str,
        reason: str = "",
        persona_fingerprint: str = "",
        visibility: str | None = None,
        owner_id: str = "",
        evidence_kind: str | None = None,
        known_by: Iterable[str] = (),
        knowledge_kind: str = "witnessed",
        can_reshare: bool = False,
    ) -> CurrentStateRecord:
        worldline_id = self._clean(worldline_id) or "default"
        scope_id = self._clean(scope_id)
        subject_id = self._clean(subject_id)
        state_key = self._clean(state_key)
        source_type = self._clean(source_type)
        transition_event_id = self._clean(transition_event_id)
        visibility = self._clean(
            visibility or DEFAULT_STATE_VISIBILITY.get(state_key, "private")
        ).lower()
        owner_id = self._clean(owner_id) or subject_id
        evidence_kind = self._clean(
            evidence_kind
            or DEFAULT_STATE_EVIDENCE_KIND.get(state_key, "unknown")
        ).lower()
        if not scope_id or not subject_id or not state_key or not source_type:
            raise ValueError("scope_id, subject_id, state_key and source_type are required")
        if not transition_event_id:
            raise ValueError("transition_event_id is required for idempotency")
        if state_key not in DEFAULT_STATE_TTLS:
            raise ValueError(f"unknown state_key: {state_key}")
        if visibility not in VALID_STATE_VISIBILITIES:
            raise ValueError(f"unknown visibility: {visibility}")
        if evidence_kind not in VALID_STATE_EVIDENCE_KINDS:
            raise ValueError(f"unknown evidence_kind: {evidence_kind}")

        now = int(time.time())
        start = int(effective_from if effective_from is not None else now)
        if expires_at is None:
            ttl = DEFAULT_STATE_TTLS[state_key] if ttl_seconds is None else max(0, int(ttl_seconds))
            end = start + ttl if ttl else 0
        else:
            end = max(0, int(expires_at))
        if end and end <= start:
            raise ValueError("expires_at must be greater than effective_from")
        confidence = max(0.0, min(1.0, float(confidence)))
        value_json = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM current_states WHERE transition_event_id=? AND state_key=?",
                (transition_event_id, state_key),
            ).fetchone()
            if existing is not None:
                record = self._decode(existing)
                self._grant_knowledge_rows(
                    connection,
                    state_id=record.id,
                    knower_ids=known_by,
                    knowledge_kind=knowledge_kind,
                    learned_at=start,
                    source_event_id=transition_event_id,
                    confidence=confidence,
                    can_reshare=can_reshare,
                    now=now,
                )
                return record

            previous = connection.execute(
                """
                SELECT * FROM current_states
                WHERE worldline_id=? AND scope_id=? AND subject_id=? AND state_key=?
                  AND closed_at=0
                """,
                (worldline_id, scope_id, subject_id, state_key),
            ).fetchone()
            if (
                previous is not None
                and previous["value_json"] == value_json
                and int(previous["expires_at"]) == end
                and str(previous["visibility"] or "private") == visibility
                and str(previous["owner_id"] or previous["subject_id"]) == owner_id
                and str(previous["evidence_kind"] or "unknown") == evidence_kind
            ):
                record = self._decode(previous)
                self._grant_knowledge_rows(
                    connection,
                    state_id=record.id,
                    knower_ids=known_by,
                    knowledge_kind=knowledge_kind,
                    learned_at=start,
                    source_event_id=transition_event_id,
                    confidence=confidence,
                    can_reshare=can_reshare,
                    now=now,
                )
                return record
            previous_id = int(previous["id"]) if previous is not None else 0
            if previous is not None:
                connection.execute(
                    "UPDATE current_states SET closed_at=? WHERE id=? AND closed_at=0",
                    (start, previous_id),
                )
            version = int(
                connection.execute(
                    """
                    SELECT COALESCE(MAX(version), 0) + 1
                    FROM current_states
                    WHERE worldline_id=? AND scope_id=? AND subject_id=? AND state_key=?
                    """,
                    (worldline_id, scope_id, subject_id, state_key),
                ).fetchone()[0]
            )
            cursor = connection.execute(
                """
                INSERT INTO current_states(
                    worldline_id, scope_id, subject_id, state_key, value_json,
                    visibility, owner_id, evidence_kind,
                    effective_from, expires_at, closed_at, source_type, source_id,
                    confidence, version, supersedes_id, transition_event_id,
                    persona_fingerprint, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    worldline_id,
                    scope_id,
                    subject_id,
                    state_key,
                    value_json,
                    visibility,
                    owner_id,
                    evidence_kind,
                    start,
                    end,
                    source_type,
                    self._clean(source_id),
                    confidence,
                    version,
                    previous_id or None,
                    transition_event_id,
                    self._clean(persona_fingerprint),
                    now,
                ),
            )
            state_id = int(cursor.lastrowid)
            connection.execute(
                """
                INSERT INTO state_transition_events(
                    transition_event_id, worldline_id, scope_id, subject_id,
                    state_key, from_state_id, to_state_id, source_type,
                    source_id, reason, occurred_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    transition_event_id,
                    worldline_id,
                    scope_id,
                    subject_id,
                    state_key,
                    previous_id or None,
                    state_id,
                    source_type,
                    self._clean(source_id),
                    self._clean(reason),
                    start,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM current_states WHERE id=?", (state_id,)
            ).fetchone()
            self._grant_knowledge_rows(
                connection,
                state_id=state_id,
                knower_ids=known_by,
                knowledge_kind=knowledge_kind,
                learned_at=start,
                source_event_id=transition_event_id,
                confidence=confidence,
                can_reshare=can_reshare,
                now=now,
            )
        if row is None:  # pragma: no cover - guarded by transaction
            raise RuntimeError("state insert did not return a row")
        return self._decode(row)

    @classmethod
    def _grant_knowledge_rows(
        cls,
        connection: sqlite3.Connection,
        *,
        state_id: int,
        knower_ids: Iterable[str],
        knowledge_kind: str,
        learned_at: int,
        source_event_id: str,
        confidence: float,
        can_reshare: bool,
        now: int,
    ) -> None:
        kind = cls._clean(knowledge_kind) or "witnessed"
        for raw_knower_id in knower_ids:
            knower_id = cls._clean(raw_knower_id)
            if not knower_id:
                continue
            connection.execute(
                """
                INSERT INTO state_knowledge(
                    state_id, knower_id, knowledge_kind, learned_at,
                    source_event_id, confidence, can_reshare, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(state_id, knower_id) DO UPDATE SET
                    knowledge_kind=excluded.knowledge_kind,
                    learned_at=MIN(state_knowledge.learned_at, excluded.learned_at),
                    source_event_id=CASE
                        WHEN excluded.source_event_id<>'' THEN excluded.source_event_id
                        ELSE state_knowledge.source_event_id
                    END,
                    confidence=MAX(state_knowledge.confidence, excluded.confidence),
                    can_reshare=MAX(state_knowledge.can_reshare, excluded.can_reshare),
                    updated_at=excluded.updated_at
                """,
                (
                    int(state_id),
                    knower_id,
                    kind,
                    int(learned_at),
                    cls._clean(source_event_id),
                    max(0.0, min(1.0, float(confidence))),
                    1 if can_reshare else 0,
                    int(now),
                    int(now),
                ),
            )

    def grant_knowledge(
        self,
        *,
        state_id: int,
        knower_id: str,
        worldline_id: str = "",
        knowledge_kind: str = "witnessed",
        learned_at: int | None = None,
        source_event_id: str = "",
        confidence: float = 1.0,
        can_reshare: bool = False,
    ) -> CurrentStateRecord:
        knower_id = self._clean(knower_id)
        if not knower_id:
            raise ValueError("knower_id is required")
        now = int(time.time())
        with self._connect() as connection:
            record_row = connection.execute(
                "SELECT * FROM current_states WHERE id=?", (int(state_id),)
            ).fetchone()
            if record_row is None:
                raise ValueError(f"unknown state_id: {state_id}")
            expected_worldline = self._clean(worldline_id)
            if expected_worldline and str(record_row["worldline_id"]) != expected_worldline:
                raise ValueError("state does not belong to the requested worldline")
            self._grant_knowledge_rows(
                connection,
                state_id=int(state_id),
                knower_ids=(knower_id,),
                knowledge_kind=knowledge_kind,
                learned_at=int(learned_at if learned_at is not None else now),
                source_event_id=source_event_id,
                confidence=confidence,
                can_reshare=can_reshare,
                now=now,
            )
        return self._decode(record_row)

    def state_by_id(self, state_id: int) -> CurrentStateRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM current_states WHERE id=?", (int(state_id),)
            ).fetchone()
        return self._decode(row) if row is not None else None

    def admin_snapshot(
        self,
        *,
        worldline_id: str = "",
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Return current and historical versions for an in-process admin UI.

        This deliberately uses SQLite read-only/query-only mode and exposes no
        mutation callback.  It is an administrative inventory, not a prompt
        visibility API; runtime injection must continue to use
        :meth:`visible_snapshot`.
        """
        selected_worldline = self._clean(worldline_id)
        try:
            selected_limit = max(1, min(5000, int(limit)))
        except (TypeError, ValueError):
            selected_limit = 500
        parameters: list[Any] = []
        where = ""
        if selected_worldline:
            where = "WHERE worldline_id=?"
            parameters.append(selected_worldline)
        parameters.append(selected_limit)
        uri = f"{self.path.resolve().as_uri()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA query_only=ON")
            rows = connection.execute(
                f"""
                WITH selected_states AS (
                    SELECT * FROM current_states
                    {where}
                    ORDER BY effective_from DESC, version DESC, id DESC
                    LIMIT ?
                )
                SELECT
                    cs.*,
                    sk.knower_id AS knowledge_knower_id,
                    sk.knowledge_kind AS knowledge_kind,
                    sk.learned_at AS knowledge_learned_at,
                    sk.source_event_id AS knowledge_source_event_id,
                    sk.confidence AS knowledge_confidence,
                    sk.can_reshare AS knowledge_can_reshare
                FROM selected_states AS cs
                LEFT JOIN state_knowledge AS sk ON sk.state_id=cs.id
                ORDER BY cs.effective_from DESC, cs.version DESC, cs.id DESC,
                         sk.learned_at ASC, sk.knower_id ASC
                """,
                parameters,
            ).fetchall()
        finally:
            connection.close()

        now = int(time.time())
        result_by_id: dict[int, dict[str, Any]] = {}
        ordered_ids: list[int] = []
        for row in rows:
            state_id = int(row["id"])
            item = result_by_id.get(state_id)
            if item is None:
                record = self._decode(row)
                item = record.to_dict()
                item["is_current"] = bool(
                    record.effective_from <= now
                    and record.closed_at == 0
                    and (record.expires_at == 0 or record.expires_at > now)
                )
                item["knowers"] = []
                result_by_id[state_id] = item
                ordered_ids.append(state_id)
            knower_id = str(row["knowledge_knower_id"] or "")
            if knower_id:
                item["knowers"].append(
                    {
                        "knower_id": knower_id,
                        "knowledge_kind": str(row["knowledge_kind"] or ""),
                        "learned_at": int(row["knowledge_learned_at"] or 0),
                        "source_event_id": str(
                            row["knowledge_source_event_id"] or ""
                        ),
                        "confidence": float(row["knowledge_confidence"] or 0.0),
                        "can_reshare": bool(row["knowledge_can_reshare"]),
                    }
                )
        return [result_by_id[state_id] for state_id in ordered_ids]

    def ensure_initial_state(self, **kwargs: Any) -> CurrentStateRecord:
        """Seed a state once; never replace a real transition or its history."""
        worldline_id = self._clean(kwargs.get("worldline_id")) or "default"
        scope_id = self._clean(kwargs.get("scope_id"))
        subject_id = self._clean(kwargs.get("subject_id"))
        state_key = self._clean(kwargs.get("state_key"))
        if not scope_id or not subject_id or not state_key:
            raise ValueError("scope_id, subject_id and state_key are required")
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM current_states
                WHERE worldline_id=? AND scope_id=? AND subject_id=? AND state_key=?
                ORDER BY version DESC LIMIT 1
                """,
                (worldline_id, scope_id, subject_id, state_key),
            ).fetchone()
        if row is not None:
            return self._decode(row)
        return self.set_state(**kwargs)

    def snapshot(
        self,
        *,
        worldline_id: str,
        scope_id: str,
        subject_id: str,
        at_time: int | None = None,
    ) -> dict[str, CurrentStateRecord]:
        point = int(at_time if at_time is not None else time.time())
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM current_states
                WHERE worldline_id=? AND scope_id=? AND subject_id=?
                  AND effective_from<=?
                  AND (closed_at=0 OR closed_at>?)
                  AND (expires_at=0 OR expires_at>?)
                ORDER BY state_key, version DESC
                """,
                (worldline_id or "default", scope_id, subject_id, point, point, point),
            ).fetchall()
        result: dict[str, CurrentStateRecord] = {}
        for row in rows:
            record = self._decode(row)
            result.setdefault(record.state_key, record)
        return result

    def history(
        self,
        *,
        worldline_id: str,
        scope_id: str,
        subject_id: str,
        state_key: str = "",
        limit: int = 100,
    ) -> list[CurrentStateRecord]:
        parameters: list[Any] = [worldline_id or "default", scope_id, subject_id]
        where = "worldline_id=? AND scope_id=? AND subject_id=?"
        if state_key:
            where += " AND state_key=?"
            parameters.append(state_key)
        parameters.append(max(1, min(1000, int(limit))))
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM current_states WHERE {where} ORDER BY effective_from DESC, version DESC LIMIT ?",
                parameters,
            ).fetchall()
        return [self._decode(row) for row in rows]

    def visible_snapshot(
        self,
        *,
        worldline_id: str,
        requester_id: str,
        at_time: int | None = None,
    ) -> list[CurrentStateRecord]:
        """Return the worldline state and permissions as they existed at ``at_time``.

        Visibility/ownership comes from the selected state version, while a
        knowledge grant only applies on or after its own ``learned_at``.  This
        prevents a fact learned later from being injected into an earlier point
        of view.
        """
        worldline_id = self._clean(worldline_id) or "default"
        requester_id = self._clean(requester_id)
        if not requester_id:
            return []
        point = int(at_time if at_time is not None else time.time())
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT cs.* FROM current_states AS cs
                WHERE cs.worldline_id=?
                  AND cs.effective_from<=?
                  AND (cs.closed_at=0 OR cs.closed_at>?)
                  AND (cs.expires_at=0 OR cs.expires_at>?)
                  AND (
                    cs.visibility='public'
                    OR cs.owner_id=?
                    OR EXISTS (
                        SELECT 1 FROM state_knowledge AS sk
                        WHERE sk.state_id=cs.id AND sk.knower_id=?
                          AND sk.learned_at<=?
                    )
                  )
                ORDER BY cs.subject_id, cs.state_key, cs.version DESC
                """,
                (
                    worldline_id,
                    point,
                    point,
                    point,
                    requester_id,
                    requester_id,
                    point,
                ),
            ).fetchall()
        result: list[CurrentStateRecord] = []
        seen: set[tuple[str, str, str]] = set()
        for row in rows:
            record = self._decode(row)
            key = (record.scope_id, record.subject_id, record.state_key)
            if key in seen:
                continue
            seen.add(key)
            result.append(record)
        return result

    def quick_check(self) -> str:
        with self._connect() as connection:
            return str(connection.execute("PRAGMA quick_check").fetchone()[0])


def format_current_state_block(
    records: Iterable[CurrentStateRecord],
    *,
    max_chars: int = 3200,
    subject_labels: dict[str, str] | None = None,
) -> str:
    labels = {
        "current_location": "当前位置",
        "current_activity": "当前活动",
        "current_goal": "当前目标",
        "current_commitments": "当前承诺",
        "relationship_stage": "关系阶段",
        "emotion": "情绪",
        "physical_state": "身体状态",
        "body_identity": "身体身份",
        "soul_identity": "灵魂身份",
        "schedule": "日程",
        "outfit": "穿搭",
        "participants": "共同参与者",
    }
    evidence_notes = {
        "observed_external": "已观察到的外部状态",
        "scheduled_external": "计划/生成，尚不等于已观察行为",
        "self_reported_internal": "本人陈述的内部状态",
        "declared_internal": "已声明的内部状态",
        "inferred_internal": "推断的内部状态，不等于可观察事实",
        "configured": "配置锚点",
        "unknown": "来源性质未确认",
    }
    lines = [
        '<current_state priority="higher_than_memory">',
        "以下是当前世界线内对本角色可见且仍有效的版本化状态。每行都标明主体；不得把别人的状态套到当前角色或用户身上。与普通 Memory 冲突时以此处为准。",
    ]
    for record in records:
        label = labels.get(record.state_key, record.state_key)
        if isinstance(record.value, (dict, list)):
            value = json.dumps(record.value, ensure_ascii=False, separators=(",", ":"))
        else:
            value = str(record.value)
        subject = (subject_labels or {}).get(record.subject_id, record.subject_id)
        evidence_note = evidence_notes.get(record.evidence_kind, record.evidence_kind)
        line = f"{subject}｜{label}: {value}（{evidence_note}）"
        if sum(len(item) + 1 for item in lines) + len(line) + 18 > max_chars:
            break
        lines.append(line)
    lines.append("</current_state>")
    return "\n".join(lines)

"""Token-keyed server-side persistence for consent and conversation history.

A short token is placed in the page URL (?c=...) so it survives refresh
without relying on browser storage (localStorage can be blocked by
tracking-prevention settings). Consent flags and merged chat messages are
kept on the app host; nothing leaves the server.

Storage backend: SQLite (stdlib ``sqlite3``, WAL mode). Compared to the
previous whole-file JSON blob this gives:

* atomic per-token writes — a crash mid-write can never truncate every
  visitor's history, and concurrent writers no longer race a
  read-modify-write cycle over the whole store (mutations run inside
  ``BEGIN IMMEDIATE`` transactions);
* no write amplification — updating one token no longer rewrites every
  other visitor's data;
* a real migration path — the legacy ``dyadlink_store.json`` is imported
  once, transparently, on first use.

One row per token, one JSON document per row: the app's access pattern is
always whole-record reads and writes, so per-column normalization would
buy nothing here — what SQLite buys is atomicity, isolation and durable
transactions, which are exactly the properties the JSON file lacked.
"""

import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path

_STORE_PATH = Path(
    os.environ.get("DYADLINK_STORE_PATH", Path(tempfile.gettempdir()) / "dyadlink_store.json")
)
_STORE_DB_OVERRIDE = os.environ.get("DYADLINK_STORE_DB") or ""
_MAX_TOKENS = 500
_MAX_MESSAGES = 400
_RETENTION_SECONDS = 26 * 3600.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    token TEXT PRIMARY KEY,
    data TEXT NOT NULL,
    updated_at REAL NOT NULL
);
"""

_initialized_paths: set[str] = set()


def _db_path() -> Path:
    """Return the SQLite path, deriving it from the legacy JSON path unless
    ``DYADLINK_STORE_DB`` points at a persistent volume location."""
    if _STORE_DB_OVERRIDE:
        return Path(_STORE_DB_OVERRIDE)
    return _STORE_PATH.with_suffix(".sqlite3")


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    key = str(path)
    if key not in _initialized_paths:
        conn.executescript(_SCHEMA)
        _initialized_paths.add(key)
        _migrate_legacy(conn)
    cutoff = time.time() - _RETENTION_SECONDS
    conn.execute(
        "DELETE FROM records WHERE updated_at < ?"
        " AND (json_valid(data) = 0"
        " OR COALESCE(json_extract(data, '$.account_bound'), 0) != 1)",
        (cutoff,),
    )
    conn.commit()
    return conn


def _migrate_legacy(conn: sqlite3.Connection) -> None:
    """One-shot import of the pre-SQLite JSON store, so upgrading never
    strands existing visitors' consent flags or conversations."""
    legacy = _STORE_PATH
    if not legacy.exists():
        return
    try:
        data = json.loads(legacy.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(data, dict) or not data:
        return
    now = time.time()
    with conn:
        for token, record in data.items():
            if not isinstance(token, str) or not isinstance(record, dict):
                continue
            conn.execute(
                "INSERT OR IGNORE INTO records (token, data, updated_at)"
                " VALUES (?, ?, ?)",
                (token, json.dumps(record, ensure_ascii=False), now),
            )
    try:
        legacy.rename(legacy.with_suffix(".json.migrated"))
    except OSError:
        pass


def _read(conn: sqlite3.Connection, token: str) -> dict:
    row = conn.execute(
        "SELECT data FROM records WHERE token = ?", (token,)
    ).fetchone()
    if not row:
        return {}
    try:
        record = json.loads(row[0])
    except (TypeError, json.JSONDecodeError):
        return {}
    return record if isinstance(record, dict) else {}


def _mutate(token: str, fn) -> None:
    """Read-modify-write one token's record inside a single immediate
    transaction — atomic across threads *and* processes."""
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        record = _read(conn, token)
        if not record:
            count = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
            if count >= _MAX_TOKENS:
                rows = conn.execute(
                    "SELECT token, data FROM records ORDER BY updated_at ASC"
                ).fetchall()
                evict: list[str] = []
                for candidate, blob in rows:
                    try:
                        existing = json.loads(blob)
                    except (TypeError, json.JSONDecodeError):
                        existing = {}
                    if isinstance(existing, dict) and existing.get("account_bound"):
                        continue
                    evict.append(candidate)
                    if len(evict) >= max(1, count - _MAX_TOKENS + 1):
                        break
                if evict:
                    conn.execute(
                        "DELETE FROM records WHERE token IN"
                        f" ({','.join('?' for _ in evict)})",
                        evict,
                    )
        fn(record)
        conn.execute(
            "INSERT OR REPLACE INTO records (token, data, updated_at)"
            " VALUES (?, ?, ?)",
            (token, json.dumps(record, ensure_ascii=False), time.time()),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_record(token: str) -> dict:
    if not token:
        return {}
    conn = _connect()
    try:
        return _read(conn, token)
    finally:
        conn.close()


def mutate_record(token: str, fn):
    """Atomically read-modify-write one token's whole record.

    ``fn(record)`` runs inside the same ``BEGIN IMMEDIATE`` transaction as
    ``_mutate``; its return value is handed back to the caller.  Preference
    and emotion workers use this to apply a result only if the consent
    switches / tombstones are still valid at commit time — a stale worker can
    never resurrect cleared or revoked data.
    """
    if not token:
        return None
    outcome: dict[str, object] = {}

    def apply(record: dict) -> None:
        outcome["value"] = fn(record)

    _mutate(token, apply)
    return outcome.get("value")


def set_consent(token: str) -> None:
    if not token:
        return

    def apply(record: dict) -> None:
        record["consent"] = "1"

    _mutate(token, apply)


def has_consent(token: str) -> bool:
    return get_record(token).get("consent") == "1"


def get_messages(token: str) -> list[dict]:
    messages = get_record(token).get("messages")
    return messages if isinstance(messages, list) else []


def save_messages(token: str, messages: list[dict]) -> None:
    if not token:
        return

    def apply(record: dict) -> None:
        record["messages"] = messages[-_MAX_MESSAGES:]

    _mutate(token, apply)


_MAX_CAPTURES = 16


def get_captures(token: str) -> list[dict]:
    captures = get_record(token).get("captures")
    return captures if isinstance(captures, list) else []


def save_captures(token: str, captures: list[dict]) -> None:
    """Persist sanitized capture dicts; keeps the most recent entries."""
    if not token:
        return
    clean = [c for c in captures if isinstance(c, dict)]

    def apply(record: dict) -> None:
        record["captures"] = clean[-_MAX_CAPTURES:]

    _mutate(token, apply)


_MAX_SAMPLES = 200
_MAX_FEATURES_PER_SAMPLE = 24


def get_feature_samples(token: str) -> list[dict]:
    samples = get_record(token).get("feature_samples")
    return samples if isinstance(samples, list) else []


def append_feature_sample(token: str, sample: dict) -> None:
    """Append one numeric feature sample; keeps the most recent entries."""
    if not token or not isinstance(sample, dict) or not sample:
        return
    clean = {
        key: float(value)
        for key, value in list(sample.items())[:_MAX_FEATURES_PER_SAMPLE]
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    if not clean:
        return
    if not isinstance(clean.get("ts"), (int, float)):
        clean["ts"] = time.time()

    def apply(record: dict) -> None:
        samples = record.get("feature_samples")
        if not isinstance(samples, list):
            samples = []
        samples.append(clean)
        record["feature_samples"] = samples[-_MAX_SAMPLES:]

    _mutate(token, apply)


def get_settings(token: str) -> dict:
    settings = get_record(token).get("settings")
    return settings if isinstance(settings, dict) else {}


def save_settings(token: str, settings: dict) -> None:
    """Persist small user preferences (e.g. accessibility options)."""
    if not token or not isinstance(settings, dict):
        return
    clean = {
        str(key)[:40]: value
        for key, value in list(settings.items())[:20]
        if isinstance(value, (str, int, float, bool)) or value is None
    }

    def apply(record: dict) -> None:
        record["settings"] = clean

    _mutate(token, apply)


def update_settings(token: str, updates: dict) -> dict:
    """Atomically merge validated scalar settings without clobbering others."""
    if not token or not isinstance(updates, dict):
        return get_settings(token)
    clean = {
        str(key)[:40]: value
        for key, value in updates.items()
        if isinstance(value, (str, int, float, bool)) or value is None
    }

    def apply(record: dict) -> dict:
        settings = record.get("settings")
        if not isinstance(settings, dict):
            settings = {}
        settings.update(clean)
        record["settings"] = settings
        return settings

    return mutate_record(token, apply) or {}


def save_extra(token: str, key: str, value) -> None:
    """Persist a small JSON-serializable blob (report, notes) per token."""
    if not token or not isinstance(key, str) or not key:
        return
    try:
        blob = json.loads(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError):
        return

    def apply(record: dict) -> None:
        extras = record.get("extras")
        if not isinstance(extras, dict):
            extras = {}
        extras[key] = blob
        record["extras"] = extras

    _mutate(token, apply)


def get_extra(token: str, key: str):
    record = get_record(token)
    extras = record.get("extras")
    if isinstance(extras, dict):
        return extras.get(key)
    return None


def clear_extra(token: str, key: str) -> None:
    """Delete one namespaced extra without disturbing other saved extras."""
    if not token or not isinstance(key, str) or not key:
        return

    def apply(record: dict) -> None:
        extras = record.get("extras")
        if not isinstance(extras, dict):
            return
        extras.pop(key, None)
        if extras:
            record["extras"] = extras
        else:
            record.pop("extras", None)

    _mutate(token, apply)



def _canonical_json(value) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return repr(value)


def _record_time(item: dict, keys: tuple[str, ...]) -> float:
    for key in keys:
        value = item.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return 0.0


def _merge_dict_lists(
    target: list,
    source: list,
    *,
    limit: int,
    id_keys: tuple[str, ...],
    time_keys: tuple[str, ...],
) -> list:
    """Merge chronologically, deduplicating by explicit id before content.

    Target entries win exact id/content collisions so the canonical account
    record is never overwritten by a freshly bound anonymous token.
    """
    seen: set[str] = set()
    merged: list[tuple[float, int, object]] = []
    order = 0
    for entries in (target, source):
        for item in entries if isinstance(entries, list) else []:
            if not isinstance(item, dict):
                continue
            explicit = next(
                (str(item.get(key)) for key in id_keys if item.get(key)),
                "",
            )
            dedupe = explicit or _canonical_json(item)
            if dedupe in seen:
                continue
            seen.add(dedupe)
            merged.append((_record_time(item, time_keys), order, item))
            order += 1
    merged.sort(key=lambda entry: (entry[0], entry[1]))
    return [item for _, _, item in merged][-limit:]


def merge_records(source_token: str, target_token: str) -> bool:
    """Merge one token's observable data into another and remove the source.

    Used when an anonymous session is bound to an account: messages,
    captures, feature samples, settings and report/memory extras must move
    as one atomic transaction so a crash cannot duplicate or split a user's
    history. Returns False when there is nothing to merge.
    """
    if not source_token or not target_token or source_token == target_token:
        return False
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        source = _read(conn, source_token)
        if not source:
            conn.rollback()
            return False
        target = _read(conn, target_token)

        merged = dict(target)
        if target.get("account_bound") or source.get("account_bound"):
            merged["account_bound"] = True
        merged["consent"] = "1" if target.get("consent") == "1" or source.get("consent") == "1" else ""
        merged["messages"] = _merge_dict_lists(
            target.get("messages") if isinstance(target.get("messages"), list) else [],
            source.get("messages") if isinstance(source.get("messages"), list) else [],
            limit=_MAX_MESSAGES,
            id_keys=("mid",),
            time_keys=("ts",),
        )
        merged["captures"] = _merge_dict_lists(
            target.get("captures") if isinstance(target.get("captures"), list) else [],
            source.get("captures") if isinstance(source.get("captures"), list) else [],
            limit=_MAX_CAPTURES,
            id_keys=("capture_id",),
            time_keys=("captured_at", "ts"),
        )
        merged["feature_samples"] = _merge_dict_lists(
            target.get("feature_samples") if isinstance(target.get("feature_samples"), list) else [],
            source.get("feature_samples") if isinstance(source.get("feature_samples"), list) else [],
            limit=_MAX_SAMPLES,
            id_keys=("id",),
            time_keys=("ts",),
        )

        target_settings = target.get("settings") if isinstance(target.get("settings"), dict) else {}
        source_settings = source.get("settings") if isinstance(source.get("settings"), dict) else {}
        merged["settings"] = {**source_settings, **target_settings}

        target_extras = target.get("extras") if isinstance(target.get("extras"), dict) else {}
        source_extras = source.get("extras") if isinstance(source.get("extras"), dict) else {}
        extras = {**source_extras, **target_extras}
        if isinstance(source_extras.get("memory_log"), list) or isinstance(target_extras.get("memory_log"), list):
            extras["memory_log"] = _merge_dict_lists(
                target_extras.get("memory_log") if isinstance(target_extras.get("memory_log"), list) else [],
                source_extras.get("memory_log") if isinstance(source_extras.get("memory_log"), list) else [],
                limit=300,
                id_keys=("id",),
                time_keys=("created_at", "ts"),
            )
        target_report = target_extras.get("informant_report")
        source_report = source_extras.get("informant_report")
        if isinstance(target_report, dict) and isinstance(source_report, dict):
            extras["informant_report"] = max(
                (target_report, source_report),
                key=lambda report: _record_time(report, ("generated_at", "ts")),
            )
        target_checkins = target_extras.get("wellbeing_checkins")
        source_checkins = source_extras.get("wellbeing_checkins")
        if merged["settings"].get("wellbeing_checkin_enabled") is True and (
            isinstance(target_checkins, list) or isinstance(source_checkins, list)
        ):
            by_day: dict[str, dict] = {}
            for item in source_checkins if isinstance(source_checkins, list) else []:
                if isinstance(item, dict) and isinstance(item.get("date"), str):
                    by_day[item["date"]] = item
            # Existing account data wins when both tokens contain the same day.
            for item in target_checkins if isinstance(target_checkins, list) else []:
                if isinstance(item, dict) and isinstance(item.get("date"), str):
                    by_day[item["date"]] = item
            extras["wellbeing_checkins"] = [
                by_day[day] for day in sorted(by_day)[-90:]
            ]
        elif merged["settings"].get("wellbeing_checkin_enabled") is not True:
            if isinstance(target_checkins, list) or isinstance(source_checkins, list):
                extras.pop("wellbeing_checkins", None)
            if (
                "wellbeing_checkin_enabled" in merged["settings"]
                or "wellbeing_family_report_enabled" in merged["settings"]
            ):
                merged["settings"]["wellbeing_family_report_enabled"] = False
        if extras:
            merged["extras"] = extras
        else:
            merged.pop("extras", None)

        # Preference memory and emotion events are separate namespaces; merge
        # them deterministically instead of letting the shallow extras merge
        # pick one side.  Imported lazily to keep session_store dependency-free
        # at module import time.
        from modules import emotion_assessment, preferences

        if isinstance(target.get(preferences.PROFILE_NAMESPACE), dict) or isinstance(
            source.get(preferences.PROFILE_NAMESPACE), dict
        ):
            merged[preferences.PROFILE_NAMESPACE] = preferences.merge_profile_states(
                target.get(preferences.PROFILE_NAMESPACE),
                source.get(preferences.PROFILE_NAMESPACE),
            )
        for namespace in (
            emotion_assessment.EMOTION_NAMESPACE,
            emotion_assessment.DEMO_NAMESPACE,
        ):
            if isinstance(target.get(namespace), dict) or isinstance(source.get(namespace), dict):
                merged[namespace] = emotion_assessment.merge_emotion_states(
                    target.get(namespace), source.get(namespace), namespace=namespace
                )

        conn.execute(
            "INSERT OR REPLACE INTO records (token, data, updated_at)"
            " VALUES (?, ?, ?)",
            (target_token, json.dumps(merged, ensure_ascii=False), time.time()),
        )
        conn.execute("DELETE FROM records WHERE token = ?", (source_token,))
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def mark_account_bound(token: str) -> None:
    """Protect an account-linked record from anonymous-token capacity eviction."""
    if not token:
        return

    def apply(record: dict) -> None:
        record["account_bound"] = True

    _mutate(token, apply)


def clear_observational_data(token: str) -> None:
    """Wipe messages, captures, feature samples, reports and notes — but
    keep consent and settings so the visitor can keep using the app."""
    if not token:
        return

    def apply(record: dict) -> None:
        settings = record.get("settings")
        if isinstance(settings, dict):
            if settings.get("wellbeing_checkin_enabled"):
                settings["wellbeing_epoch"] = str(time.time_ns())
            settings["family_account_share_enabled"] = False
        for key in (
            "messages",
            "captures",
            "feature_samples",
            "extras",
            "profile_v2",
            "emotion_feed_v2",
            "emotion_demo_v1",
        ):
            record.pop(key, None)

    _mutate(token, apply)


def clear_companion_data(token: str) -> None:
    """Clear conversation-derived preference/emotion memory, keeping settings."""
    if not token:
        return

    def apply(record: dict) -> None:
        for key in ("profile_v2", "emotion_feed_v2", "emotion_demo_v1"):
            record.pop(key, None)

    _mutate(token, apply)


def clear_emotion_data(token: str, *, include_demo: bool = True) -> None:
    """Delete derived emotion events (used when the emotion switch is off)."""
    if not token:
        return

    def apply(record: dict) -> None:
        record.pop("emotion_feed_v2", None)
        if include_demo:
            record.pop("emotion_demo_v1", None)

    _mutate(token, apply)


def clear_demo_data(token: str) -> None:
    """Delete only the isolated demo emotion namespace."""
    if not token:
        return

    def apply(record: dict) -> None:
        record.pop("emotion_demo_v1", None)

    _mutate(token, apply)


def clear_token(token: str) -> None:
    if not token:
        return
    conn = _connect()
    try:
        with conn:
            conn.execute("DELETE FROM records WHERE token = ?", (token,))
    finally:
        conn.close()

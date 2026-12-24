import sqlite3

import pytest

from services.auth_db import AuthDatabase


def _db(tmp_path):
    db = AuthDatabase(db_path=tmp_path / "auth.db")
    with db._connect() as conn:
        columns = [r for r in conn.execute("PRAGMA table_info(users)") if r["notnull"] and r["dflt_value"] is None]
        for user_id in ("usr_a", "usr_b"):
            values = {c["name"]: 0 if "INT" in c["type"] else f"{c['name']}-{user_id}" for c in columns}
            values["id"] = user_id
            conn.execute(
                f"INSERT INTO users ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
                tuple(values.values()),
            )
    return db


def _create(db, user_id="usr_a", target="hin"):
    return db.create_job(
        job_id="job_retry1", tenant_id="ten_a", user_id=user_id, original_filename="book.pdf",
        source_lang="eng", target_lang=target, mode="balanced",
    )


def _rows(db):
    with db._connect() as conn:
        return [tuple(r) for r in conn.execute("SELECT user_id, status, error_message FROM jobs")]


def test_retry_reopens_the_same_job(tmp_path, monkeypatch):
    db = _db(tmp_path)
    monkeypatch.setattr(db, "log_event", lambda **kwargs: None)
    _create(db)
    with db._connect() as conn:
        conn.execute("UPDATE jobs SET status = 'failed', error_message = 'boom'")

    _create(db)

    assert _rows(db) == [("usr_a", "running", None)]


def test_another_user_cannot_take_over_a_job_id(tmp_path, monkeypatch):
    db = _db(tmp_path)
    monkeypatch.setattr(db, "log_event", lambda **kwargs: None)
    _create(db)

    with pytest.raises(sqlite3.IntegrityError):
        _create(db, user_id="usr_b")

    assert _rows(db) == [("usr_a", "running", None)]

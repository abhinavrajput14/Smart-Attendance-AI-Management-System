"""
database/db.py - Centralized parameterized SQLite database layer.
"""

from contextlib import contextmanager
import os
import sqlite3

import config


class DatabaseError(Exception):
    """Raised on database constraint or connectivity issues."""


def get_schema_path():
    return os.path.join(config.BASE_DIR, "database", "schema.sql")


@contextmanager
def get_connection():
    """Context manager returning a SQLite connection with foreign keys enabled."""
    os.makedirs(os.path.dirname(config.DB_PATH), exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 10000;")
    try:
        yield conn
    except sqlite3.IntegrityError as err:
        conn.rollback()
        raise DatabaseError(f"Duplicate or constraint error: {err}") from err
    except sqlite3.Error as err:
        conn.rollback()
        raise DatabaseError(f"Database error: {err}") from err
    finally:
        conn.close()


def init_db():
    """Initialize SQLite tables from database/schema.sql."""
    with open(get_schema_path(), "r", encoding="utf-8") as file:
        schema_sql = file.read()
    with get_connection() as conn:
        conn.executescript(schema_sql)
        conn.commit()


def query_one(sql, params=()):
    """Execute a SELECT query and return a single dict or None."""
    with get_connection() as conn:
        row = conn.execute(sql, params).fetchone()
        return dict(row) if row else None


def query_all(sql, params=()):
    """Execute a SELECT query and return a list of dicts."""
    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def execute(sql, params=()):
    """Execute an INSERT/UPDATE/DELETE query and return lastrowid or rowcount."""
    with get_connection() as conn:
        cur = conn.execute(sql, params)
        conn.commit()
        return cur.lastrowid if cur.lastrowid else cur.rowcount

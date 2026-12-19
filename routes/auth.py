"""
routes/auth.py - Teacher authentication, initial setup lock, CSRF, and profile routes.
"""

from datetime import date
from functools import wraps
import hmac
import re
import secrets

from flask import Blueprint, g, jsonify, request, session
from werkzeug.security import check_password_hash, generate_password_hash

from database import db
from services.attendance_service import load_settings


auth_bp = Blueprint("auth", __name__, url_prefix="/api/auth")


def get_or_create_csrf_token():
    token = session.get("csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


def _serialize_teacher(row):
    if not row:
        return None
    return {
        "teacher_id": row["teacher_id"],
        "teacher_name": row["teacher_name"],
        "username": row["username"],
        "created_at": row["created_at"],
    }


def login_required(fn):
    """Protect teacher-only API endpoints using Flask session validation."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        teacher_id = session.get("teacher_id")
        if not teacher_id:
            return jsonify({"error": "Authentication required. Please log in."}), 401
        teacher = db.query_one(
            "SELECT teacher_id, teacher_name, username, created_at FROM teachers WHERE teacher_id = ?",
            (teacher_id,),
        )
        if not teacher:
            session.clear()
            return jsonify({"error": "Session expired. Please log in again."}), 401
        g.current_teacher = teacher
        return fn(*args, **kwargs)
    return wrapper


def csrf_required(fn):
    """Verify X-CSRF-Token header matches the session CSRF token."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        expected = session.get("csrf_token")
        provided = request.headers.get("X-CSRF-Token", "")
        if not expected or not provided or not hmac.compare_digest(expected, provided):
            return jsonify({"error": "Invalid or missing CSRF token. Refresh the page and retry."}), 403
        return fn(*args, **kwargs)
    return wrapper


def _validate_teacher_input(name, username, password):
    if len(name) < 2:
        return "Teacher full name must be at least 2 characters."
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,50}", username):
        return "Username must be 3-50 characters (letters, numbers, '.', '-', '_')."
    if len(password) < 6:
        return "Password must be at least 6 characters long."
    return None


@auth_bp.get("/status")
def auth_status():
    """Return setup status, current teacher session if authenticated, and CSRF token."""
    csrf_token = get_or_create_csrf_token()
    row = db.query_one("SELECT COUNT(*) AS cnt FROM teachers")
    has_teachers = (int(row["cnt"]) if row else 0) > 0

    teacher_id = session.get("teacher_id")
    teacher = None
    if teacher_id:
        teacher = db.query_one(
            "SELECT teacher_id, teacher_name, username, created_at FROM teachers WHERE teacher_id = ?",
            (teacher_id,),
        )
        if not teacher:
            session.pop("teacher_id", None)

    settings = load_settings()
    return jsonify({
        "has_teachers": has_teachers,
        "requires_signup_code": bool(settings.get("teacher_signup_code_hash")),
        "authenticated": teacher is not None,
        "teacher": _serialize_teacher(teacher),
        "csrf_token": csrf_token,
    })


def _register_teacher_common(require_signup_code=True):
    """Shared handler to register a new teacher account safely."""
    data = request.get_json(silent=True) or {}
    name = (data.get("teacher_name") or "").strip()
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    signup_code = (data.get("signup_code") or "").strip()

    if require_signup_code:
        code_hash = load_settings().get("teacher_signup_code_hash")
        if code_hash and not check_password_hash(code_hash, signup_code):
            return jsonify({"error": "Invalid School Teacher Code."}), 403

    err = _validate_teacher_input(name, username, password)
    if err:
        return jsonify({"error": err}), 400

    existing = db.query_one("SELECT teacher_id FROM teachers WHERE username = ?", (username,))
    if existing:
        return jsonify({"error": f"Username '{username}' is already taken."}), 409

    pw_hash = generate_password_hash(password)
    teacher_id = db.execute(
        "INSERT INTO teachers (teacher_name, username, password_hash, created_at) VALUES (?, ?, ?, ?)",
        (name, username, pw_hash, date.today().isoformat()),
    )

    session["teacher_id"] = teacher_id
    new_csrf = secrets.token_urlsafe(32)
    session["csrf_token"] = new_csrf

    teacher = db.query_one(
        "SELECT teacher_id, teacher_name, username, created_at FROM teachers WHERE teacher_id = ?",
        (teacher_id,),
    )
    return jsonify({"teacher": _serialize_teacher(teacher), "csrf_token": new_csrf}), 201


@auth_bp.post("/register")
@csrf_required
def register_teacher():
    """Allow each teacher to create their own account (optionally guarded by School Code)."""
    return _register_teacher_common(require_signup_code=True)


@auth_bp.post("/setup")
@csrf_required
def initial_setup():
    """Initial setup endpoint (also delegates to self-registration)."""
    return _register_teacher_common(require_signup_code=True)


@auth_bp.post("/login")
@csrf_required
def login():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    if not username or not password:
        return jsonify({"error": "Username and password are required."}), 400

    teacher = db.query_one(
        "SELECT teacher_id, teacher_name, username, password_hash, created_at FROM teachers WHERE username = ?",
        (username,),
    )
    if not teacher or not check_password_hash(teacher["password_hash"], password):
        return jsonify({"error": "Invalid teacher username or password."}), 401

    session["teacher_id"] = teacher["teacher_id"]
    new_csrf = secrets.token_urlsafe(32)
    session["csrf_token"] = new_csrf

    return jsonify({
        "teacher": _serialize_teacher(teacher),
        "csrf_token": new_csrf,
    })


@auth_bp.post("/logout")
@login_required
@csrf_required
def logout():
    session.clear()
    new_csrf = get_or_create_csrf_token()
    return jsonify({"ok": True, "csrf_token": new_csrf})


@auth_bp.post("/teachers")
@login_required
@csrf_required
def create_colleague_teacher():
    """Allow an already authenticated teacher to create another teacher account."""
    data = request.get_json(silent=True) or {}
    name = (data.get("teacher_name") or "").strip()
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    err = _validate_teacher_input(name, username, password)
    if err:
        return jsonify({"error": err}), 400

    existing = db.query_one("SELECT teacher_id FROM teachers WHERE username = ?", (username,))
    if existing:
        return jsonify({"error": f"Username '{username}' already exists."}), 409

    pw_hash = generate_password_hash(password)
    teacher_id = db.execute(
        "INSERT INTO teachers (teacher_name, username, password_hash, created_at) VALUES (?, ?, ?, ?)",
        (name, username, pw_hash, date.today().isoformat()),
    )
    teacher = db.query_one(
        "SELECT teacher_id, teacher_name, username, created_at FROM teachers WHERE teacher_id = ?",
        (teacher_id,),
    )
    return jsonify({"teacher": _serialize_teacher(teacher)}), 201


@auth_bp.put("/profile")
@login_required
@csrf_required
def update_profile():
    data = request.get_json(silent=True) or {}
    new_name = (data.get("teacher_name") or "").strip()
    if len(new_name) < 2:
        return jsonify({"error": "Display name must be at least 2 characters."}), 400

    db.execute(
        "UPDATE teachers SET teacher_name = ? WHERE teacher_id = ?",
        (new_name, g.current_teacher["teacher_id"]),
    )
    updated = db.query_one(
        "SELECT teacher_id, teacher_name, username, created_at FROM teachers WHERE teacher_id = ?",
        (g.current_teacher["teacher_id"],),
    )
    return jsonify({"teacher": _serialize_teacher(updated)})


@auth_bp.put("/password")
@login_required
@csrf_required
def update_password():
    data = request.get_json(silent=True) or {}
    old_pw = data.get("current_password") or ""
    new_pw = data.get("new_password") or ""

    if len(new_pw) < 6:
        return jsonify({"error": "New password must be at least 6 characters."}), 400

    row = db.query_one(
        "SELECT password_hash FROM teachers WHERE teacher_id = ?",
        (g.current_teacher["teacher_id"],),
    )
    if not row or not check_password_hash(row["password_hash"], old_pw):
        return jsonify({"error": "Current password is incorrect."}), 400

    db.execute(
        "UPDATE teachers SET password_hash = ? WHERE teacher_id = ?",
        (generate_password_hash(new_pw), g.current_teacher["teacher_id"]),
    )
    return jsonify({"ok": True})

"""
services/attendance_service.py - AI face verification attendance marking,
duplicate session prevention, manual verification, and attendance queries.
"""

from datetime import date, datetime
import json
import os

import config
from database import db
from services.face_recognition import face_service
from services.student_service import get_student_raw, serialize_student


def load_settings():
    settings = dict(config.DEFAULT_SETTINGS)
    settings["teacher_signup_code_hash"] = ""
    if os.path.exists(config.APP_SETTINGS_PATH):
        try:
            with open(config.APP_SETTINGS_PATH, "r", encoding="utf-8") as file:
                saved = json.load(file)
            if isinstance(saved, dict):
                settings.update(saved)
        except (OSError, json.JSONDecodeError):
            pass
    return settings


def public_settings():
    """Return settings safe to expose to the frontend (never exposes code hashes)."""
    s = load_settings()
    return {
        "default_session": s["default_session"],
        "confidence_threshold": s["confidence_threshold"],
        "uncertain_threshold": s["uncertain_threshold"],
        "has_signup_code": bool(s.get("teacher_signup_code_hash")),
    }


def save_settings(new_values):
    from werkzeug.security import generate_password_hash

    current = load_settings()
    if new_values.get("default_session") in config.VALID_SESSIONS:
        current["default_session"] = new_values["default_session"]
    if "confidence_threshold" in new_values:
        conf = float(new_values["confidence_threshold"])
        current["confidence_threshold"] = max(30.0, min(100.0, conf))
    if "uncertain_threshold" in new_values:
        unc = float(new_values["uncertain_threshold"])
        current["uncertain_threshold"] = max(current["confidence_threshold"] + 10.0, min(130.0, unc))
    else:
        current["uncertain_threshold"] = max(current["uncertain_threshold"], current["confidence_threshold"] + 15.0)

    if new_values.get("clear_signup_code"):
        current["teacher_signup_code_hash"] = ""
    elif new_values.get("teacher_signup_code"):
        code = str(new_values["teacher_signup_code"]).strip()
        if code:
            current["teacher_signup_code_hash"] = generate_password_hash(code)

    os.makedirs(os.path.dirname(config.APP_SETTINGS_PATH), exist_ok=True)
    with open(config.APP_SETTINGS_PATH, "w", encoding="utf-8") as file:
        json.dump(current, file, indent=4)
    return public_settings()


def get_existing_attendance(student_id, target_date, session_name):
    return db.query_one(
        """
        SELECT attendance_id, student_id, attendance_date, attendance_time,
               status, attendance_method, session_name
        FROM attendance
        WHERE student_id = ? AND attendance_date = ? AND session_name = ?
        """,
        (student_id, target_date, session_name),
    )


def verify_face_and_mark(image_data_url, session_name="Morning", expected_student_id=None):
    """
    Decode browser camera frame, detect & recognize face via centralized OpenCV models,
    optionally verify identity against an expected student_id, prevent duplicates,
    and save attendance ONLY for confident matches.
    """
    if session_name not in config.VALID_SESSIONS:
        session_name = "Morning"

    bgr_frame = face_service.decode_data_url(image_data_url)
    settings = load_settings()
    prediction = face_service.predict_frame(
        bgr_frame,
        confident_threshold=float(settings["confidence_threshold"]),
        uncertain_threshold=float(settings["uncertain_threshold"]),
    )

    status = prediction["status"]
    if status in ("no_face", "untrained", "unknown"):
        return {
            "status": status,
            "message": (
                "Face Not Recognized. Please try again."
                if expected_student_id is not None
                else prediction["message"]
            ),
            "distance": prediction["distance"],
            "student": None,
            "record": None,
        }

    student_raw = get_student_raw(prediction["student_id"])
    if not student_raw:
        return {
            "status": "unknown",
            "message": (
                "Face Not Recognized. Please try again."
                if expected_student_id is not None
                else "Unknown Face"
            ),
            "distance": prediction["distance"],
            "student": None,
            "record": None,
        }
    student_dto = serialize_student(student_raw)

    if expected_student_id is not None and int(student_raw["student_id"]) != int(expected_student_id):
        return {
            "status": "unknown",
            "message": "Face Not Recognized. Please try again.",
            "distance": prediction["distance"],
            "student": None,
            "record": None,
        }

    if status == "uncertain":
        # Never auto-mark uncertain recognition
        return {
            "status": "uncertain",
            "message": (
                "Face Not Recognized. Please try again."
                if expected_student_id is not None
                else "Unable to Verify"
            ),
            "distance": prediction["distance"],
            "student": None if expected_student_id is not None else student_dto,
            "record": None,
        }

    # Confident match -> check duplicate for today + session
    today_str = date.today().isoformat()
    existing = get_existing_attendance(student_raw["student_id"], today_str, session_name)
    if existing:
        return {
            "status": "already_marked",
            "message": (
                "Your attendance has already been marked."
                if expected_student_id is not None
                else "Attendance Already Recorded"
            ),
            "distance": prediction["distance"],
            "student": student_dto,
            "record": existing,
        }

    now_str = datetime.now().strftime("%H:%M:%S")
    att_id = db.execute(
        """
        INSERT INTO attendance (
            student_id, attendance_date, attendance_time,
            status, attendance_method, session_name
        ) VALUES (?, ?, ?, 'Present', 'AI', ?)
        """,
        (student_raw["student_id"], today_str, now_str, session_name),
    )
    record = db.query_one("SELECT * FROM attendance WHERE attendance_id = ?", (att_id,))
    return {
        "status": "success",
        "message": "Attendance Marked Successfully",
        "distance": prediction["distance"],
        "student": student_dto,
        "record": record,
    }


def mark_or_update_manual(student_id, status, attendance_date=None, session_name="Morning"):
    """Insert or update manual attendance for a student on a given date and session."""
    if status not in config.VALID_STATUSES:
        raise ValueError("Invalid attendance status.")
    if session_name not in config.VALID_SESSIONS:
        session_name = "Morning"

    student = get_student_raw(student_id)
    if not student:
        raise ValueError("Student not found.")

    target_date = attendance_date or date.today().isoformat()
    existing = get_existing_attendance(student_id, target_date, session_name)
    if existing:
        db.execute(
            """
            UPDATE attendance
            SET status = ?, attendance_method = 'Manual'
            WHERE attendance_id = ?
            """,
            (status, existing["attendance_id"]),
        )
        rec = db.query_one(
            "SELECT * FROM attendance WHERE attendance_id = ?",
            (existing["attendance_id"],),
        )
        return rec, True

    now_str = datetime.now().strftime("%H:%M:%S")
    att_id = db.execute(
        """
        INSERT INTO attendance (
            student_id, attendance_date, attendance_time,
            status, attendance_method, session_name
        ) VALUES (?, ?, ?, ?, 'Manual', ?)
        """,
        (student_id, target_date, now_str, status, session_name),
    )
    rec = db.query_one("SELECT * FROM attendance WHERE attendance_id = ?", (att_id,))
    return rec, False


def list_attendance_records(
    attendance_date="",
    class_name="All",
    section="All",
    status="All",
    search="",
):
    conditions = []
    params = []

    if attendance_date:
        conditions.append("a.attendance_date = ?")
        params.append(attendance_date)
    if class_name and class_name != "All":
        conditions.append("s.class_name = ?")
        params.append(class_name)
    if section and section != "All":
        conditions.append("s.section = ?")
        params.append(section)
    if status and status != "All":
        conditions.append("a.status = ?")
        params.append(status)
    if search and search.strip():
        like = f"%{search.strip()}%"
        conditions.append("(s.student_name LIKE ? OR s.roll_number LIKE ?)")
        params.extend([like, like])

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    return db.query_all(
        f"""
        SELECT a.attendance_id, a.student_id, s.student_name, s.roll_number,
               s.class_name, s.section, a.attendance_date, a.attendance_time,
               a.status, a.attendance_method, a.session_name
        FROM attendance a
        INNER JOIN students s ON a.student_id = s.student_id
        {where_sql}
        ORDER BY a.attendance_date DESC, a.attendance_time DESC, a.attendance_id DESC
        """,
        tuple(params),
    )


def get_dashboard_data():
    """Compute real dashboard statistics, daily trends, class comparison, and recent activity."""
    today_str = date.today().isoformat()
    total_row = db.query_one("SELECT COUNT(*) AS total FROM students")
    total_students = int(total_row["total"]) if total_row else 0

    present_row = db.query_one(
        """
        SELECT COUNT(DISTINCT student_id) AS present_count
        FROM attendance
        WHERE attendance_date = ?
          AND status IN ('Present', 'Manually Verified')
        """,
        (today_str,),
    )
    present_today = int(present_row["present_count"]) if present_row else 0
    absent_today = max(total_students - present_today, 0)
    pct = round((present_today / total_students) * 100, 1) if total_students > 0 else 0.0

    # Last 7 recorded dates for trend chart
    trend_rows = db.query_all(
        """
        SELECT attendance_date,
               COUNT(DISTINCT CASE
                   WHEN status IN ('Present', 'Manually Verified') THEN student_id
                   ELSE NULL
               END) AS present_count
        FROM attendance
        GROUP BY attendance_date
        ORDER BY attendance_date DESC
        LIMIT 7
        """
    )
    trend_rows.reverse()
    if not trend_rows:
        trend_rows = [{"attendance_date": today_str, "present_count": 0}]
    for tr in trend_rows:
        tr["absent_count"] = max(total_students - int(tr["present_count"]), 0)

    # Class-wise comparison today
    class_rows = db.query_all(
        """
        SELECT s.class_name, s.section,
               COUNT(DISTINCT s.student_id) AS total_students,
               COUNT(DISTINCT CASE
                   WHEN a.status IN ('Present', 'Manually Verified') THEN a.student_id
                   ELSE NULL
               END) AS present_count
        FROM students s
        LEFT JOIN attendance a
            ON s.student_id = a.student_id
            AND a.attendance_date = ?
        GROUP BY s.class_name, s.section
        ORDER BY s.class_name, s.section
        """,
        (today_str,),
    )
    for cr in class_rows:
        t = int(cr["total_students"] or 0)
        p = int(cr["present_count"] or 0)
        cr["rate"] = round((p / t) * 100, 1) if t > 0 else 0.0

    recent = db.query_all(
        """
        SELECT a.attendance_id, a.student_id, s.student_name, s.roll_number,
               s.class_name, s.section, a.attendance_date, a.attendance_time,
               a.status, a.attendance_method, a.session_name
        FROM attendance a
        INNER JOIN students s ON a.student_id = s.student_id
        ORDER BY a.attendance_date DESC, a.attendance_time DESC, a.attendance_id DESC
        LIMIT 8
        """
    )

    return {
        "stats": {
            "total_students": total_students,
            "present_today": present_today,
            "absent_today": absent_today,
            "attendance_percentage": pct,
        },
        "trends": trend_rows,
        "class_summary": class_rows,
        "recent_activity": recent,
    }

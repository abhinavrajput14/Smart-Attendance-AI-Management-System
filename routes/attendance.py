"""
routes/attendance.py - AI face verification, attendance logs, manual verification,
and recognition settings routes.
"""

from flask import Blueprint, jsonify, request

from routes.auth import csrf_required, login_required
from services.attendance_service import (
    list_attendance_records,
    load_settings,
    mark_or_update_manual,
    public_settings,
    save_settings,
    verify_face_and_mark,
)
from services.face_recognition import ImageValidationError, face_service
from services.student_service import get_all_students_raw, get_student_raw, lookup_students_by_roll


attendance_bp = Blueprint("attendance", __name__, url_prefix="/api")


@attendance_bp.post("/attendance/verify-face")
@login_required
@csrf_required
def verify_face():
    data = request.get_json(silent=True) or {}
    image_data = data.get("image")
    session_name = (data.get("session_name") or "Morning").strip()
    try:
        result = verify_face_and_mark(image_data, session_name=session_name)
    except ImageValidationError as err:
        return jsonify({"error": str(err)}), 400
    return jsonify(result)


@attendance_bp.get("/student-attendance/config")
def student_kiosk_config():
    """Return safe session defaults for the Student Give Attendance screen."""
    settings = load_settings()
    return jsonify({"default_session": settings.get("default_session", "Morning")})


@attendance_bp.post("/student-attendance/lookup")
@csrf_required
def student_lookup():
    """Check central SQL DB for a student's Roll Number before opening student attendance camera."""
    data = request.get_json(silent=True) or {}
    roll_number = (data.get("roll_number") or "").strip()
    if not roll_number:
        return jsonify({"registered": False, "error": "Please enter your Roll Number."}), 400

    matches = lookup_students_by_roll(roll_number)
    if not matches:
        return (
            jsonify({
                "registered": False,
                "error": "Student Not Registered. Please contact your teacher.",
            }),
            404,
        )
    return jsonify({"registered": True, "students": matches, "student": matches[0]})


@attendance_bp.post("/student-attendance/mark")
@csrf_required
def student_give_attendance():
    """
    Public Student Self-Attendance endpoint (CSRF-protected).
    Recognizes only already-registered students via central OpenCV models, verifies
    Roll Number / student_id when provided, prevents duplicates centrally, and returns
    minimal confirmation without exposing private student data.
    """
    data = request.get_json(silent=True) or {}
    image_data = data.get("image")
    session_name = (data.get("session_name") or load_settings().get("default_session", "Morning")).strip()

    expected_student_id = None
    raw_student_id = data.get("student_id")
    roll_number = (data.get("roll_number") or "").strip()

    if raw_student_id is not None and str(raw_student_id).strip() != "":
        try:
            sid = int(raw_student_id)
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid student identifier."}), 400
        if not get_student_raw(sid):
            return jsonify({"error": "Student Not Registered. Please contact your teacher."}), 404
        expected_student_id = sid
    elif roll_number:
        matches = lookup_students_by_roll(roll_number)
        if not matches:
            return jsonify({"error": "Student Not Registered. Please contact your teacher."}), 404
        if len(matches) == 1:
            expected_student_id = int(matches[0]["student_id"])
        else:
            return jsonify({"error": "Multiple classes match this Roll Number. Please select your Class & Section."}), 400

    try:
        result = verify_face_and_mark(
            image_data,
            session_name=session_name,
            expected_student_id=expected_student_id,
        )
    except ImageValidationError as err:
        return jsonify({"error": str(err)}), 400

    safe_student = None
    if result.get("student") and result["status"] in ("success", "already_marked"):
        s = result["student"]
        safe_student = {
            "student_name": s["student_name"],
            "roll_number": s["roll_number"],
            "class_name": s["class_name"],
            "section": s["section"],
        }
    elif result.get("student") and result["status"] == "uncertain":
        # Do not expose identity on uncertain public check-in
        safe_student = None

    safe_record = None
    if result.get("record"):
        r = result["record"]
        safe_record = {
            "attendance_date": r["attendance_date"],
            "attendance_time": r["attendance_time"],
            "status": r["status"],
            "session_name": r["session_name"],
        }

    msg = result["message"]
    if result["status"] == "already_marked":
        msg = "Your attendance has already been marked."
    elif result["status"] == "untrained":
        msg = "No registered students found in central database yet. Please contact your teacher."
    elif result["status"] == "no_face":
        msg = "Face Not Recognized. Please try again." if expected_student_id is not None else "No face detected in photo. Look clearly at the camera and try again."
    elif result["status"] == "unknown":
        msg = "Face Not Recognized. Please try again."
    elif result["status"] == "uncertain":
        msg = (
            "Face Not Recognized. Please try again."
            if expected_student_id is not None
            else "Unable to verify face automatically. Please ask your teacher to verify manually."
        )

    return jsonify({
        "status": result["status"],
        "message": msg,
        "student": safe_student,
        "record": safe_record,
    })


@attendance_bp.post("/attendance/manual")
@login_required
@csrf_required
def manual_attendance():
    data = request.get_json(silent=True) or {}
    try:
        student_id = int(data.get("student_id"))
    except (TypeError, ValueError):
        return jsonify({"error": "Valid student_id is required."}), 400

    status = (data.get("status") or "Manually Verified").strip()
    att_date = (data.get("attendance_date") or "").strip() or None
    session_name = (data.get("session_name") or "Morning").strip()

    try:
        record, updated = mark_or_update_manual(
            student_id=student_id,
            status=status,
            attendance_date=att_date,
            session_name=session_name,
        )
    except ValueError as err:
        return jsonify({"error": str(err)}), 400

    return jsonify({"record": record, "updated": updated})


@attendance_bp.get("/attendance")
@login_required
def get_attendance():
    records = list_attendance_records(
        attendance_date=request.args.get("date", ""),
        class_name=request.args.get("class_name", "All"),
        section=request.args.get("section", "All"),
        status=request.args.get("status", "All"),
        search=request.args.get("search", ""),
    )
    return jsonify({"records": records})


@attendance_bp.get("/settings")
@login_required
def get_settings():
    return jsonify({"settings": public_settings()})


@attendance_bp.put("/settings")
@login_required
@csrf_required
def update_settings():
    data = request.get_json(silent=True) or {}
    updated = save_settings(data)
    return jsonify({"settings": updated})


@attendance_bp.post("/settings/retrain")
@login_required
@csrf_required
def retrain_model():
    count = face_service.retrain_all(get_all_students_raw())
    return jsonify({"trained_students": count})

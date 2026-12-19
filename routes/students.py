"""
routes/students.py - Protected student CRUD and private photo serving routes.
"""

import os

from flask import Blueprint, jsonify, request, send_file

from database import db
from routes.auth import csrf_required, login_required
from services.face_recognition import ImageValidationError
from services.student_service import (
    ValidationError,
    delete_student,
    get_student_raw,
    import_legacy_students,
    list_students,
    register_student,
    update_student,
)


students_bp = Blueprint("students", __name__, url_prefix="/api")


@students_bp.get("/students")
@login_required
def get_students():
    search = request.args.get("search", "")
    class_name = request.args.get("class_name", "All")
    section = request.args.get("section", "All")

    students = list_students(search=search, class_name=class_name, section=section)
    classes = [
        r["class_name"]
        for r in db.query_all("SELECT DISTINCT class_name FROM students ORDER BY class_name")
    ]
    sections = [
        r["section"]
        for r in db.query_all("SELECT DISTINCT section FROM students ORDER BY section")
    ]
    return jsonify({"students": students, "classes": classes, "sections": sections})


@students_bp.post("/students")
@login_required
@csrf_required
def create_student():
    data = request.get_json(silent=True) or {}
    try:
        student = register_student(data)
    except (ValidationError, ImageValidationError) as err:
        return jsonify({"error": str(err)}), 400
    return jsonify({"student": student}), 201


@students_bp.put("/students/<int:student_id>")
@login_required
@csrf_required
def edit_student(student_id):
    data = request.get_json(silent=True) or {}
    try:
        student = update_student(student_id, data)
    except (ValidationError, ImageValidationError) as err:
        return jsonify({"error": str(err)}), 400
    return jsonify({"student": student})


@students_bp.delete("/students/<int:student_id>")
@login_required
@csrf_required
def remove_student(student_id):
    try:
        delete_student(student_id)
    except ValidationError as err:
        return jsonify({"error": str(err)}), 404
    return jsonify({"ok": True})


@students_bp.post("/students/import-legacy")
@login_required
@csrf_required
def import_legacy():
    """Safely migrate legacy browser-local student records into central SQL + OpenCV storage."""
    data = request.get_json(silent=True) or {}
    records = data.get("students") or []
    try:
        summary = import_legacy_students(records)
    except ValidationError as err:
        return jsonify({"error": str(err)}), 400
    return jsonify(summary)


@students_bp.get("/student-photo/<int:student_id>")
@login_required
def get_student_photo(student_id):
    """Serve student photo only to authenticated teachers (never public static)."""
    student = get_student_raw(student_id)
    if not student or not student.get("photo_path") or not os.path.exists(student["photo_path"]):
        return jsonify({"error": "Photo not found."}), 404
    return send_file(student["photo_path"], mimetype="image/png", max_age=0)

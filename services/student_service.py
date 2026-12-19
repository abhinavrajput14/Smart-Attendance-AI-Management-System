"""
services/student_service.py - Student CRUD, validation, private photo storage,
and LBPH model synchronization.
"""

from datetime import date
import os
import re
import shutil

import cv2

import config
from database import db
from services.face_recognition import ImageValidationError, face_service


class ValidationError(Exception):
    """Raised when student form input is invalid or duplicate."""


def validate_student_fields(data):
    name = (data.get("student_name") or "").strip()
    roll = (data.get("roll_number") or "").strip()
    cls = (data.get("class_name") or "").strip()
    sec = (data.get("section") or "").strip()
    contact = (data.get("contact_number") or "").strip()

    if len(name) < 2:
        raise ValidationError("Full Name must be at least 2 characters.")
    if not roll or not re.fullmatch(r"[A-Za-z0-9-]+", roll):
        raise ValidationError("Roll Number is required and may contain only letters, numbers, and hyphens.")
    if not cls:
        raise ValidationError("Class is required.")
    if not sec:
        raise ValidationError("Section is required.")
    if contact:
        digits = re.sub(r"[\s+-]", "", contact)
        if not digits.isdigit() or not (7 <= len(digits) <= 15):
            raise ValidationError("Contact Number must contain 7 to 15 digits.")

    return {
        "student_name": name,
        "roll_number": roll,
        "admission_number": (data.get("admission_number") or "").strip(),
        "class_name": cls,
        "section": sec,
        "guardian_name": (data.get("guardian_name") or "").strip(),
        "contact_number": contact,
    }


def _photo_count_for_student(photo_path):
    if not photo_path:
        return 0
    folder = os.path.dirname(photo_path)
    if not os.path.isdir(folder):
        return 1 if os.path.exists(photo_path) else 0
    return sum(
        1 for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )


def serialize_student(row):
    """Return safe JSON representation without exposing local filesystem paths or biometric data."""
    if not row:
        return None
    return {
        "student_id": row["student_id"],
        "student_name": row["student_name"],
        "roll_number": row["roll_number"],
        "admission_number": row["admission_number"] or "",
        "class_name": row["class_name"],
        "section": row["section"],
        "guardian_name": row["guardian_name"] or "",
        "contact_number": row["contact_number"] or "",
        "registration_date": row["registration_date"],
        "photo_count": _photo_count_for_student(row["photo_path"]),
        "photo_url": f"/api/student-photo/{row['student_id']}",
    }


def get_all_students_raw():
    return db.query_all(
        """
        SELECT student_id, student_name, roll_number, admission_number,
               class_name, section, guardian_name, contact_number,
               photo_path, registration_date
        FROM students
        ORDER BY class_name, section, roll_number
        """
    )


def list_students(search="", class_name="All", section="All"):
    conditions = []
    params = []

    if search and search.strip():
        like = f"%{search.strip()}%"
        conditions.append("(student_name LIKE ? OR roll_number LIKE ? OR COALESCE(admission_number, '') LIKE ?)")
        params.extend([like, like, like])
    if class_name and class_name != "All":
        conditions.append("class_name = ?")
        params.append(class_name)
    if section and section != "All":
        conditions.append("section = ?")
        params.append(section)

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    rows = db.query_all(
        f"""
        SELECT student_id, student_name, roll_number, admission_number,
               class_name, section, guardian_name, contact_number,
               photo_path, registration_date
        FROM students
        {where_sql}
        ORDER BY student_id DESC
        """,
        tuple(params),
    )
    return [serialize_student(r) for r in rows]


def get_student_raw(student_id):
    return db.query_one(
        """
        SELECT student_id, student_name, roll_number, admission_number,
               class_name, section, guardian_name, contact_number,
               photo_path, registration_date
        FROM students WHERE student_id = ?
        """,
        (student_id,),
    )


def lookup_students_by_roll(roll_number):
    """Look up registered student(s) in the central DB by Roll Number (non-PII DTO)."""
    clean_roll = str(roll_number or "").strip()
    if not clean_roll:
        return []
    rows = db.query_all(
        """
        SELECT student_id, student_name, roll_number, class_name, section
        FROM students
        WHERE LOWER(TRIM(roll_number)) = LOWER(?)
        ORDER BY class_name, section, student_name
        """,
        (clean_roll,),
    )
    return [
        {
            "student_id": r["student_id"],
            "student_name": r["student_name"],
            "roll_number": r["roll_number"],
            "class_name": r["class_name"],
            "section": r["section"],
        }
        for r in rows
    ]


def register_student(data):
    """Validate fields & enrollment photos, persist student in SQL, save photos privately, retrain LBPH."""
    fields = validate_student_fields(data)
    if not data.get("consent"):
        raise ValidationError("Student or guardian consent confirmation is required.")

    photos = data.get("photos") or []
    if not isinstance(photos, list) or not (1 <= len(photos) <= 5):
        raise ValidationError("Please provide between 1 and 5 clear student photographs.")

    existing = db.query_one(
        "SELECT student_id FROM students WHERE roll_number = ? AND class_name = ? AND section = ?",
        (fields["roll_number"], fields["class_name"], fields["section"]),
    )
    if existing:
        raise ValidationError(
            f"Roll Number '{fields['roll_number']}' is already registered in "
            f"{fields['class_name']} - {fields['section']}."
        )

    # Decode and validate every enrollment photo BEFORE touching DB
    decoded_frames = []
    for photo_data in photos:
        frame = face_service.decode_data_url(photo_data)
        face_service.validate_enrollment_frame(frame)
        decoded_frames.append(frame)

    today_str = date.today().isoformat()
    student_id = db.execute(
        """
        INSERT INTO students (
            student_name, roll_number, admission_number, class_name, section,
            guardian_name, contact_number, photo_path, registration_date
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            fields["student_name"],
            fields["roll_number"],
            fields["admission_number"] or None,
            fields["class_name"],
            fields["section"],
            fields["guardian_name"] or None,
            fields["contact_number"] or None,
            "pending",
            today_str,
        ),
    )

    student_dir = os.path.join(config.STUDENT_PHOTOS_DIR, f"student_{student_id}")
    try:
        os.makedirs(student_dir, exist_ok=True)
        primary_path = ""
        for idx, frame in enumerate(decoded_frames, start=1):
            out_path = os.path.join(student_dir, f"photo_{idx}.png")
            if not cv2.imwrite(out_path, frame):
                raise OSError("Failed to write enrollment photograph to storage.")
            if idx == 1:
                primary_path = out_path

        db.execute(
            "UPDATE students SET photo_path = ? WHERE student_id = ?",
            (primary_path, student_id),
        )
        face_service.retrain_all(get_all_students_raw())
    except Exception:
        # Roll back student row and folder if image write or LBPH training fails
        db.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
        shutil.rmtree(student_dir, ignore_errors=True)
        raise

    return serialize_student(get_student_raw(student_id))


def update_student(student_id, data):
    """Update student profile and optionally replace photograph, then retrain LBPH."""
    current = get_student_raw(student_id)
    if not current:
        raise ValidationError("Student not found.")

    fields = validate_student_fields(data)
    dup = db.query_one(
        """
        SELECT student_id FROM students
        WHERE roll_number = ? AND class_name = ? AND section = ? AND student_id != ?
        """,
        (fields["roll_number"], fields["class_name"], fields["section"], student_id),
    )
    if dup:
        raise ValidationError(
            f"Another student already has Roll '{fields['roll_number']}' in "
            f"{fields['class_name']} - {fields['section']}."
        )

    new_photo_data = data.get("photo")
    new_primary_path = current["photo_path"]
    if new_photo_data:
        frame = face_service.decode_data_url(new_photo_data)
        face_service.validate_enrollment_frame(frame)
        student_dir = os.path.join(config.STUDENT_PHOTOS_DIR, f"student_{student_id}")
        shutil.rmtree(student_dir, ignore_errors=True)
        os.makedirs(student_dir, exist_ok=True)
        new_primary_path = os.path.join(student_dir, "photo_1.png")
        if not cv2.imwrite(new_primary_path, frame):
            raise OSError("Failed to save updated photograph.")

    db.execute(
        """
        UPDATE students
        SET student_name = ?, roll_number = ?, admission_number = ?,
            class_name = ?, section = ?, guardian_name = ?,
            contact_number = ?, photo_path = ?
        WHERE student_id = ?
        """,
        (
            fields["student_name"],
            fields["roll_number"],
            fields["admission_number"] or None,
            fields["class_name"],
            fields["section"],
            fields["guardian_name"] or None,
            fields["contact_number"] or None,
            new_primary_path,
            student_id,
        ),
    )
    face_service.retrain_all(get_all_students_raw())
    return serialize_student(get_student_raw(student_id))


def delete_student(student_id):
    """Delete student record, remove private photo directory, and retrain LBPH model."""
    current = get_student_raw(student_id)
    if not current:
        raise ValidationError("Student not found.")

    db.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
    student_dir = os.path.join(config.STUDENT_PHOTOS_DIR, f"student_{student_id}")
    shutil.rmtree(student_dir, ignore_errors=True)
    face_service.retrain_all(get_all_students_raw())


def import_legacy_students(records):
    """
    Safely migrate legacy browser-local student records into the central SQLite DB
    and centralized OpenCV storage without overwriting existing students.
    """
    if not isinstance(records, list) or not records:
        raise ValidationError("No legacy student records were provided.")

    imported = []
    skipped = []
    failed = []
    today_str = date.today().isoformat()

    for idx, raw in enumerate(records, start=1):
        if not isinstance(raw, dict):
            failed.append({"index": idx, "error": "Invalid student record format."})
            continue

        candidate = {
            "student_name": raw.get("student_name") or raw.get("name") or raw.get("fullName") or "",
            "roll_number": raw.get("roll_number") or raw.get("rollNo") or raw.get("roll") or "",
            "admission_number": raw.get("admission_number") or raw.get("admissionNo") or "",
            "class_name": raw.get("class_name") or raw.get("className") or "",
            "section": raw.get("section") or "",
            "guardian_name": raw.get("guardian_name") or raw.get("guardianName") or "",
            "contact_number": raw.get("contact_number") or raw.get("contactNo") or "",
        }
        try:
            fields = validate_student_fields(candidate)
        except ValidationError as err:
            failed.append({
                "index": idx,
                "student_name": candidate["student_name"],
                "roll_number": candidate["roll_number"],
                "error": str(err),
            })
            continue

        existing = db.query_one(
            "SELECT student_id FROM students WHERE roll_number = ? AND class_name = ? AND section = ?",
            (fields["roll_number"], fields["class_name"], fields["section"]),
        )
        if existing:
            skipped.append({
                "student_name": fields["student_name"],
                "roll_number": fields["roll_number"],
                "class_name": fields["class_name"],
                "section": fields["section"],
                "reason": "Already registered in central database.",
            })
            continue

        photos = raw.get("photos")
        if not isinstance(photos, list) or not photos:
            single = raw.get("photo") or raw.get("photoDataUrl") or raw.get("photo_data")
            photos = [single] if single else []

        decoded_frames = []
        try:
            if not photos:
                raise ValidationError("Legacy record has no photo; teacher re-registration needed.")
            for photo_data in photos[:5]:
                frame = face_service.decode_data_url(photo_data)
                face_service.validate_enrollment_frame(frame)
                decoded_frames.append(frame)
        except (ValidationError, ImageValidationError) as err:
            failed.append({
                "index": idx,
                "student_name": fields["student_name"],
                "roll_number": fields["roll_number"],
                "error": str(err),
            })
            continue

        reg_date = str(raw.get("registration_date") or raw.get("createdAt") or "").strip()[:10] or today_str
        student_id = db.execute(
            """
            INSERT INTO students (
                student_name, roll_number, admission_number, class_name, section,
                guardian_name, contact_number, photo_path, registration_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fields["student_name"],
                fields["roll_number"],
                fields["admission_number"] or None,
                fields["class_name"],
                fields["section"],
                fields["guardian_name"] or None,
                fields["contact_number"] or None,
                "pending",
                reg_date,
            ),
        )
        student_dir = os.path.join(config.STUDENT_PHOTOS_DIR, f"student_{student_id}")
        try:
            os.makedirs(student_dir, exist_ok=True)
            primary_path = ""
            for p_idx, frame in enumerate(decoded_frames, start=1):
                out_path = os.path.join(student_dir, f"photo_{p_idx}.png")
                if not cv2.imwrite(out_path, frame):
                    raise OSError("Failed to store migrated photograph.")
                if p_idx == 1:
                    primary_path = out_path
            db.execute(
                "UPDATE students SET photo_path = ? WHERE student_id = ?",
                (primary_path, student_id),
            )
            imported.append({
                "student_id": student_id,
                "student_name": fields["student_name"],
                "roll_number": fields["roll_number"],
                "class_name": fields["class_name"],
                "section": fields["section"],
            })
        except Exception as err:
            db.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
            shutil.rmtree(student_dir, ignore_errors=True)
            failed.append({
                "index": idx,
                "student_name": fields["student_name"],
                "roll_number": fields["roll_number"],
                "error": str(err),
            })

    if imported:
        face_service.retrain_all(get_all_students_raw())

    return {
        "imported_count": len(imported),
        "skipped_count": len(skipped),
        "failed_count": len(failed),
        "imported": imported,
        "skipped": skipped,
        "failed": failed,
    }

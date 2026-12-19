-- =====================================================================
-- SMART ATTENDANCE PRO - SQL Schema (SQLite / SQL)
-- =====================================================================

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS teachers (
    teacher_id INTEGER PRIMARY KEY AUTOINCREMENT,
    teacher_name TEXT NOT NULL,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS students (
    student_id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_name TEXT NOT NULL,
    roll_number TEXT NOT NULL,
    admission_number TEXT,
    class_name TEXT NOT NULL,
    section TEXT NOT NULL,
    guardian_name TEXT,
    contact_number TEXT,
    photo_path TEXT NOT NULL,
    registration_date TEXT NOT NULL,
    UNIQUE (roll_number, class_name, section)
);

CREATE INDEX IF NOT EXISTS idx_students_name ON students(student_name);
CREATE INDEX IF NOT EXISTS idx_students_class_sec ON students(class_name, section);

CREATE TABLE IF NOT EXISTS attendance (
    attendance_id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    attendance_date TEXT NOT NULL,
    attendance_time TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('Present', 'Absent', 'Manually Verified')),
    attendance_method TEXT NOT NULL CHECK (attendance_method IN ('AI', 'Manual')),
    session_name TEXT NOT NULL DEFAULT 'Morning',
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE,
    UNIQUE (student_id, attendance_date, session_name)
);

CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(attendance_date);
CREATE INDEX IF NOT EXISTS idx_attendance_student ON attendance(student_id);

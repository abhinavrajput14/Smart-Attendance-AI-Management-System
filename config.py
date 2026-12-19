"""
config.py - Configuration for SMART ATTENDANCE PRO (Flask + OpenCV + SQLite/SQL).
"""

import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", BASE_DIR)

# Persistent storage directories (outside static/)
DATABASE_DIR = os.path.join(DATA_DIR, "database")
UPLOADS_DIR = os.path.join(DATA_DIR, "uploads")
STUDENT_PHOTOS_DIR = os.path.join(UPLOADS_DIR, "student_photos")
TRAINED_DATA_DIR = os.path.join(DATA_DIR, "trained_data")

DB_PATH = os.environ.get("SQLITE_DB_PATH", os.path.join(DATABASE_DIR, "smart_attendance_pro.db"))
LBPH_MODEL_PATH = os.path.join(TRAINED_DATA_DIR, "lbph_model.yml")
LABEL_MAP_PATH = os.path.join(TRAINED_DATA_DIR, "label_map.json")
APP_SETTINGS_PATH = os.path.join(DATA_DIR, "app_settings.json")

# Security & Session Settings
HOST = os.environ.get("HOST", "0.0.0.0")
SECRET_KEY = os.environ.get("SECRET_KEY") or os.urandom(32).hex()
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = os.environ.get(
    "SESSION_COOKIE_SAMESITE",
    "None" if os.environ.get("CORS_ALLOW_ORIGINS") else "Lax",
)
SESSION_COOKIE_SECURE = (
    os.environ.get("FLASK_ENV") == "production"
    or SESSION_COOKIE_SAMESITE == "None"
)

# Upload limits (supports high-res DSLR and smartphone photos)
MAX_CONTENT_LENGTH = 32 * 1024 * 1024  # 32 MB total request limit
MAX_PHOTO_BYTES = 12 * 1024 * 1024     # 12 MB per photo
ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png"}

# Default AI / Attendance settings
DEFAULT_SETTINGS = {
    "default_session": "Morning",
    "confidence_threshold": 68.0,
    "uncertain_threshold": 80.0,
}

VALID_SESSIONS = ("Morning", "Afternoon", "Lab", "Extra Class")
VALID_STATUSES = ("Present", "Absent", "Manually Verified")


def ensure_directories():
    """Ensure required persistent directories exist."""
    for path in (DATABASE_DIR, UPLOADS_DIR, STUDENT_PHOTOS_DIR, TRAINED_DATA_DIR):
        os.makedirs(path, exist_ok=True)

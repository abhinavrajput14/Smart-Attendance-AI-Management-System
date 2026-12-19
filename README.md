# SMART ATTENDANCE PRO – Intelligent Face Recognition Attendance Management System

**Class 12 Computer Science Practical Project**

## Overview
**SMART ATTENDANCE PRO** is a full-stack web application powered by **Python Flask**, **OpenCV (Haar Cascade + LBPH Face Recognizer)**, **SQLite/SQL**, **Pandas + OpenPyXL**, and a responsive single-file SaaS frontend (`index.html`).

### Strict Teacher-Only Security
- **No unauthenticated access or demo bypass:** Visitors on the landing page cannot view student lists, access photographs, or submit student/attendance data.
- **Locked First-Launch Setup:** The first teacher creates an account via Initial Setup; once created, public account registration locks permanently (`403 Forbidden`). Additional teacher accounts can only be added by an already signed-in teacher inside **Settings**.
- **Protected Routes & CSRF:** All student, attendance, report, photo, and settings endpoints enforce Flask session authentication (`@login_required`), Werkzeug password hashing (`pbkdf2:sha256`), and `X-CSRF-Token` validation.

## Local Setup & Running
1. Install dependencies:
   ```powershell
   cd C:\Users\Abhin\.gemini\antigravity\scratch\smart_attendance_pro_web
   pip install -r requirements.txt
   ```
2. Start the Flask application:
   ```powershell
   python app.py
   ```
3. Open `http://127.0.0.1:5000/` in your browser (browser webcam APIs work on `127.0.0.1` / `localhost` and HTTPS in production).

## GitHub & Render Deployment
1. Push this directory to a GitHub repository (`.gitignore` excludes `.env`, `database/*.db`, `uploads/`, and `trained_data/` so private student data is never committed).
2. Create a Web Service on **Render** using the included `render.yaml`:
   - `buildCommand: pip install -r requirements.txt`
   - `startCommand: gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4`
   - Mount a Persistent Disk at `/var/data` (`DATA_DIR=/var/data`, `SQLITE_DB_PATH=/var/data/smart_attendance_pro.db`) so SQLite records, student photos, and `lbph_model.yml` persist across deploys.
   -Note: `--workers 1` ensures all requests share the in-memory LBPH recognizer cleanly and Render provides HTTPS automatically so browser `getUserMedia()` works.

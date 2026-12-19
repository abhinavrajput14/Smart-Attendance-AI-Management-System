"""
tests/test_backend_api.py - End-to-end tests for Smart Attendance Pro Flask API,
strict teacher authentication, CSRF protection, OpenCV Haar+LBPH, SQLite, and exports.
"""

import base64
import csv
from io import BytesIO
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config


def make_synthetic_face_data_url(variant=0, two_faces=False, blank=False):
    """Generate a PNG data URL with a textured synthetic face detectable by Haar Cascade."""
    if blank:
        img = np.zeros((300, 300, 3), dtype=np.uint8)
    else:
        rng = np.random.default_rng(seed=200 + variant)
        img = rng.integers(205, 230, size=(300, 300, 3), dtype=np.uint8)
        if variant == 2:
            img = rng.integers(220, 245, size=(300, 300, 3), dtype=np.uint8)

        head_shade = 175 - (variant * 22)
        cv2.ellipse(img, (150, 150), (76, 96), 0, 0, 360, (head_shade, head_shade, head_shade), -1)
        texture = rng.integers(-8, 9, size=(300, 300, 3), dtype=np.int16)
        img = np.clip(img.astype(np.int16) + texture, 0, 255).astype(np.uint8)
        cv2.ellipse(img, (150, 108), (48, 28), 0, 0, 360, (208, 208, 208), -1)

        eye_y = 130 + (variant * 4)
        cv2.ellipse(img, (122, eye_y), (18, 12), 0, 0, 360, (85, 85, 85), -1)
        cv2.ellipse(img, (178, eye_y), (18, 12), 0, 0, 360, (85, 85, 85), -1)
        cv2.rectangle(img, (104, eye_y - 20), (140, eye_y - 12), (35, 35, 35), -1)
        cv2.rectangle(img, (160, eye_y - 20), (196, eye_y - 12), (35, 35, 35), -1)
        cv2.circle(img, (122, eye_y), 6, (20, 20, 20), -1)
        cv2.circle(img, (178, eye_y), 6, (20, 20, 20), -1)
        cv2.rectangle(img, (143, eye_y + 2), (157, eye_y + 36), (145, 145, 145), -1)
        cv2.ellipse(img, (150, eye_y + 39), (14, 7), 0, 0, 360, (105, 105, 105), -1)
        cv2.ellipse(img, (150, 196), (24 + variant * 6, 9), 0, 0, 360, (65, 65, 65), -1)
        if variant >= 1:
            for row in range(175, 235, 6):
                cv2.line(img, (105, row), (195, row), (45 + variant * 15, 45, 45), 2)

        if two_faces:
            img = np.hstack([img, img])

    ok, buf = cv2.imencode(".png", img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}", img


class SmartAttendanceBackendTestSuite(unittest.TestCase):
    """Tests strict authentication, CSRF, student enrollment, OpenCV LBPH, attendance & exports."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="sap_backend_test_")
        self.orig_paths = {
            "DB_PATH": config.DB_PATH,
            "STUDENT_PHOTOS_DIR": config.STUDENT_PHOTOS_DIR,
            "TRAINED_DATA_DIR": config.TRAINED_DATA_DIR,
            "LBPH_MODEL_PATH": config.LBPH_MODEL_PATH,
            "LABEL_MAP_PATH": config.LABEL_MAP_PATH,
            "APP_SETTINGS_PATH": config.APP_SETTINGS_PATH,
        }
        config.DB_PATH = os.path.join(self.temp_dir, "test.db")
        config.STUDENT_PHOTOS_DIR = os.path.join(self.temp_dir, "uploads", "student_photos")
        config.TRAINED_DATA_DIR = os.path.join(self.temp_dir, "trained_data")
        config.LBPH_MODEL_PATH = os.path.join(config.TRAINED_DATA_DIR, "lbph_model.yml")
        config.LABEL_MAP_PATH = os.path.join(config.TRAINED_DATA_DIR, "label_map.json")
        config.APP_SETTINGS_PATH = os.path.join(self.temp_dir, "app_settings.json")

        from app import create_app
        from services.face_recognition import face_service

        self._face_service = face_service
        self._orig_yunet = face_service.yunet
        self._orig_sface = face_service.sface
        # Keep synthetic gray-ellipse tests deterministic on Haar+LBPH; test_06 tests SFace directly
        face_service.yunet = None
        face_service.sface = None
        face_service.load_model()
        self.app = create_app({"TESTING": True})
        self.client = self.app.test_client()

    def tearDown(self):
        self._face_service.yunet = self._orig_yunet
        self._face_service.sface = self._orig_sface
        for k, v in self.orig_paths.items():
            setattr(config, k, v)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _get_csrf(self):
        resp = self.client.get("/api/auth/status")
        return resp.get_json()["csrf_token"], resp.get_json()

    def test_01_strict_auth_setup_lock_and_csrf(self):
        # Unauthenticated access must fail with 401
        for path in ("/api/dashboard", "/api/students", "/api/attendance", "/api/reports", "/api/student-photo/1"):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 401, f"Expected 401 for {path}")

        csrf, status = self._get_csrf()
        self.assertFalse(status["has_teachers"])
        self.assertFalse(status["authenticated"])

        # Missing CSRF must fail with 403
        r_nocsrf = self.client.post(
            "/api/auth/setup",
            json={"teacher_name": "Anita", "username": "anita_v", "password": "password123"},
        )
        self.assertEqual(r_nocsrf.status_code, 403)

        # Create first teacher with valid CSRF
        r_setup = self.client.post(
            "/api/auth/register",
            headers={"X-CSRF-Token": csrf},
            json={"teacher_name": "Anita Verma", "username": "anita_v", "password": "password123"},
        )
        self.assertEqual(r_setup.status_code, 201)
        csrf = r_setup.get_json()["csrf_token"]

        # Duplicate username must be rejected (409)
        r_dup_user = self.client.post(
            "/api/auth/register",
            headers={"X-CSRF-Token": csrf},
            json={"teacher_name": "Another Anita", "username": "anita_v", "password": "password123"},
        )
        self.assertEqual(r_dup_user.status_code, 409)

        # Logout, then a SECOND teacher can create their own account directly
        r_out = self.client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})
        self.assertEqual(r_out.status_code, 200)
        csrf = r_out.get_json()["csrf_token"]

        r_t2 = self.client.post(
            "/api/auth/register",
            headers={"X-CSRF-Token": csrf},
            json={"teacher_name": "Rajesh Kumar", "username": "rajesh_k", "password": "password123"},
        )
        self.assertEqual(r_t2.status_code, 201)
        csrf = r_t2.get_json()["csrf_token"]

        # Optional signup code protection from Settings
        r_set_code = self.client.put(
            "/api/settings",
            headers={"X-CSRF-Token": csrf},
            json={"teacher_signup_code": "SCHOOL2026"},
        )
        self.assertTrue(r_set_code.get_json()["settings"]["has_signup_code"])

        r_out2 = self.client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})
        csrf = r_out2.get_json()["csrf_token"]

        # Signup without valid school code rejected (403)
        r_t3_bad = self.client.post(
            "/api/auth/register",
            headers={"X-CSRF-Token": csrf},
            json={"teacher_name": "Outsider", "username": "outsider", "password": "password123", "signup_code": "WRONG"},
        )
        self.assertEqual(r_t3_bad.status_code, 403)

        # Signup WITH valid school code succeeds (201)
        r_t3_ok = self.client.post(
            "/api/auth/register",
            headers={"X-CSRF-Token": csrf},
            json={"teacher_name": "Meera Nair", "username": "meera_n", "password": "password123", "signup_code": "SCHOOL2026"},
        )
        self.assertEqual(r_t3_ok.status_code, 201)
        csrf = r_t3_ok.get_json()["csrf_token"]

        r_out3 = self.client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})
        csrf = r_out3.get_json()["csrf_token"]

        # Unauthenticated student creation blocked
        r_unauth_stu = self.client.post(
            "/api/students",
            headers={"X-CSRF-Token": csrf},
            json={"student_name": "Hacker"},
        )
        self.assertEqual(r_unauth_stu.status_code, 401)

        r_bad = self.client.post(
            "/api/auth/login",
            headers={"X-CSRF-Token": csrf},
            json={"username": "anita_v", "password": "wrongpassword"},
        )
        self.assertEqual(r_bad.status_code, 401)

        r_ok = self.client.post(
            "/api/auth/login",
            headers={"X-CSRF-Token": csrf},
            json={"username": "anita_v", "password": "password123"},
        )
        self.assertEqual(r_ok.status_code, 200)

    def test_02_full_student_opencv_attendance_and_reports_workflow(self):
        csrf, _ = self._get_csrf()
        r_setup = self.client.post(
            "/api/auth/setup",
            headers={"X-CSRF-Token": csrf},
            json={"teacher_name": "Anita Verma", "username": "anita_v", "password": "password123"},
        )
        csrf = r_setup.get_json()["csrf_token"]

        face1_url, _ = make_synthetic_face_data_url(variant=0)
        face2_url, _ = make_synthetic_face_data_url(variant=2)
        blank_url, _ = make_synthetic_face_data_url(blank=True)
        two_faces_url, _ = make_synthetic_face_data_url(variant=0, two_faces=True)

        # Reject blank photo (no face)
        r_blank = self.client.post(
            "/api/students",
            headers={"X-CSRF-Token": csrf},
            json={
                "student_name": "Rohan Sharma", "roll_number": "101", "class_name": "Class 12",
                "section": "A", "consent": True, "photos": [blank_url],
            },
        )
        self.assertEqual(r_blank.status_code, 400)

        # Reject multi-face enrollment photo
        r_multi = self.client.post(
            "/api/students",
            headers={"X-CSRF-Token": csrf},
            json={
                "student_name": "Rohan Sharma", "roll_number": "101", "class_name": "Class 12",
                "section": "A", "consent": True, "photos": [two_faces_url],
            },
        )
        self.assertEqual(r_multi.status_code, 400)

        # Register Student 1 & Student 2
        r_s1 = self.client.post(
            "/api/students",
            headers={"X-CSRF-Token": csrf},
            json={
                "student_name": "Rohan Sharma", "roll_number": "101", "admission_number": "ADM-01",
                "class_name": "Class 12", "section": "A", "contact_number": "9876543210",
                "consent": True, "photos": [face1_url],
            },
        )
        self.assertEqual(r_s1.status_code, 201)
        s1_id = r_s1.get_json()["student"]["student_id"]

        # Duplicate roll number in same class+section rejected
        r_dup = self.client.post(
            "/api/students",
            headers={"X-CSRF-Token": csrf},
            json={
                "student_name": "Other Student", "roll_number": "101",
                "class_name": "Class 12", "section": "A", "consent": True, "photos": [face2_url],
            },
        )
        self.assertEqual(r_dup.status_code, 400)

        r_s2 = self.client.post(
            "/api/students",
            headers={"X-CSRF-Token": csrf},
            json={
                "student_name": "Diya Nair", "roll_number": "102",
                "class_name": "Class 12", "section": "A", "consent": True, "photos": [face2_url],
            },
        )
        self.assertEqual(r_s2.status_code, 201)

        # Protected student photo accessible when authenticated
        r_photo = self.client.get(f"/api/student-photo/{s1_id}")
        self.assertEqual(r_photo.status_code, 200)
        r_photo.close()

        # Verify Student 1 via OpenCV LBPH -> success
        r_ver = self.client.post(
            "/api/attendance/verify-face",
            headers={"X-CSRF-Token": csrf},
            json={"image": face1_url, "session_name": "Morning"},
        )
        self.assertEqual(r_ver.status_code, 200)
        ver_json = r_ver.get_json()
        self.assertEqual(ver_json["status"], "success")
        self.assertEqual(ver_json["student"]["student_id"], s1_id)

        # Second verification in same session -> already_marked (duplicate prevention)
        r_ver_dup = self.client.post(
            "/api/attendance/verify-face",
            headers={"X-CSRF-Token": csrf},
            json={"image": face1_url, "session_name": "Morning"},
        )
        self.assertEqual(r_ver_dup.get_json()["status"], "already_marked")

        # Unknown / unrecognized face -> Haar detects face, LBPH distance > 85.0 -> status == 'unknown'
        _, unk_img = make_synthetic_face_data_url(variant=1)
        unk_img = cv2.GaussianBlur(unk_img, (11, 11), 3.0)
        ok_enc, buf_unk = cv2.imencode(".png", unk_img)
        assert ok_enc
        unk_url = "data:image/png;base64," + base64.b64encode(buf_unk.tobytes()).decode("ascii")

        r_unk = self.client.post(
            "/api/attendance/verify-face",
            headers={"X-CSRF-Token": csrf},
            json={"image": unk_url, "session_name": "Morning"},
        )
        unk_json = r_unk.get_json()
        self.assertEqual(unk_json["status"], "unknown")
        # Unknown face must NOT mark attendance
        att_rows = self.client.get("/api/attendance").get_json()["records"]
        self.assertEqual(len(att_rows), 1)

        # Dashboard reflects real DB stats (2 total, 1 present, 1 absent, 50.0%)
        dash = self.client.get("/api/dashboard").get_json()
        self.assertEqual(dash["stats"]["total_students"], 2)
        self.assertEqual(dash["stats"]["present_today"], 1)
        self.assertEqual(dash["stats"]["absent_today"], 1)
        self.assertEqual(dash["stats"]["attendance_percentage"], 50.0)

        # Reports + CSV + real OpenPyXL Excel export
        rep = self.client.get("/api/reports?type=student").get_json()
        self.assertEqual(len(rep["rows"]), 2)

        r_csv = self.client.get("/api/reports/export/csv?type=student")
        self.assertEqual(r_csv.status_code, 200)
        csv_rows = list(csv.reader(r_csv.data.decode("utf-8-sig").splitlines()))
        self.assertEqual(len(csv_rows), 3)

        r_xlsx = self.client.get("/api/reports/export/excel?type=student")
        self.assertEqual(r_xlsx.status_code, 200)
        df = pd.read_excel(BytesIO(r_xlsx.data), engine="openpyxl")
        self.assertEqual(len(df), 2)
        self.assertIn("Attendance %", df.columns)

        # Student self-attendance kiosk works WITHOUT teacher login (with CSRF token)
        # while protecting private fields (no contact_number or photo_url leaked)
        r_out_stu = self.client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})
        csrf = r_out_stu.get_json()["csrf_token"]

        r_kiosk_ok = self.client.post(
            "/api/student-attendance/mark",
            headers={"X-CSRF-Token": csrf},
            json={"image": face2_url, "session_name": "Morning"},
        )
        self.assertEqual(r_kiosk_ok.status_code, 200)
        kiosk_json = r_kiosk_ok.get_json()
        self.assertEqual(kiosk_json["status"], "success")
        self.assertEqual(kiosk_json["student"]["student_name"], "Diya Nair")
        self.assertNotIn("contact_number", kiosk_json["student"])
        self.assertNotIn("photo_url", kiosk_json["student"])

        # Duplicate student kiosk scan -> already_marked
        r_kiosk_dup = self.client.post(
            "/api/student-attendance/mark",
            headers={"X-CSRF-Token": csrf},
            json={"image": face2_url, "session_name": "Morning"},
        )
        self.assertEqual(r_kiosk_dup.get_json()["status"], "already_marked")

        # Unknown face via student kiosk -> unknown & not marked
        r_kiosk_unk = self.client.post(
            "/api/student-attendance/mark",
            headers={"X-CSRF-Token": csrf},
            json={"image": unk_url, "session_name": "Morning"},
        )
        self.assertEqual(r_kiosk_unk.get_json()["status"], "unknown")

        # Log back in as teacher to verify delete cleanup
        r_relogin = self.client.post(
            "/api/auth/login",
            headers={"X-CSRF-Token": csrf},
            json={"username": "anita_v", "password": "password123"},
        )
        self.assertEqual(r_relogin.status_code, 200)
        csrf = r_relogin.get_json()["csrf_token"]

        # Delete student removes photo directory and updates dashboard
        r_del = self.client.delete(f"/api/students/{s1_id}", headers={"X-CSRF-Token": csrf})
        self.assertEqual(r_del.status_code, 200)
        self.assertFalse(os.path.exists(os.path.join(config.STUDENT_PHOTOS_DIR, f"student_{s1_id}")))

    def test_03_dslr_exif_portrait_to_webcam_probe_recognition(self):
        """DSLR 1800x2400 portrait with EXIF Orientation=6 recognizes mirrored/blurred 640x480 webcam probe."""
        csrf, _ = self._get_csrf()
        r_setup = self.client.post(
            "/api/auth/setup",
            headers={"X-CSRF-Token": csrf},
            json={"teacher_name": "Rajesh Sir", "username": "rajesh_s", "password": "password123"},
        )
        self.assertEqual(r_setup.status_code, 201)
        csrf = r_setup.get_json()["csrf_token"]

        # Create base upright portrait (1800x2400) with face in upper-center & wide DSLR background
        _, base_face = make_synthetic_face_data_url(variant=0)
        dslr_upright = np.full((2400, 1800, 3), 232, dtype=np.uint8)
        rng = np.random.default_rng(seed=99)
        bg_noise = rng.integers(-6, 7, size=(2400, 1800, 3), dtype=np.int16)
        dslr_upright = np.clip(dslr_upright.astype(np.int16) + bg_noise, 0, 255).astype(np.uint8)
        face_large = cv2.resize(base_face, (900, 900), interpolation=cv2.INTER_CUBIC)
        dslr_upright[350:1250, 450:1350] = face_large

        # Store rotated 90 deg CCW on disk/JPEG bytes with EXIF Orientation=6 (90 deg CW to display upright)
        pil_upright = Image.fromarray(cv2.cvtColor(dslr_upright, cv2.COLOR_BGR2RGB))
        pil_raw_rotated = pil_upright.rotate(90, expand=True)
        exif = Image.Exif()
        exif[274] = 6  # Orientation = Rotate 90 CW
        buf_dslr = BytesIO()
        pil_raw_rotated.save(buf_dslr, format="JPEG", quality=92, exif=exif.tobytes())
        dslr_url = "data:image/jpeg;base64," + base64.b64encode(buf_dslr.getvalue()).decode("ascii")

        # Register a second distinct student as negative control
        other_face_url, _ = make_synthetic_face_data_url(variant=2)
        r_other = self.client.post(
            "/api/students",
            headers={"X-CSRF-Token": csrf},
            json={
                "student_name": "Karan Mehta",
                "roll_number": "202",
                "class_name": "Class 12",
                "section": "B",
                "consent": True,
                "photos": [other_face_url],
            },
        )
        self.assertEqual(r_other.status_code, 201)

        r_dslr = self.client.post(
            "/api/students",
            headers={"X-CSRF-Token": csrf},
            json={
                "student_name": "Aarav Verma",
                "roll_number": "201",
                "class_name": "Class 12",
                "section": "B",
                "consent": True,
                "photos": [dslr_url],
            },
        )
        self.assertEqual(r_dslr.status_code, 201)
        aarav_id = r_dslr.get_json()["student"]["student_id"]

        # Log out to test student kiosk Check-In (no teacher session)
        r_out = self.client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})
        csrf = r_out.get_json()["csrf_token"]

        # Simulate 640x480 webcam probe: cropped, horizontally mirrored, slightly softer & slightly darker
        webcam = np.full((480, 640, 3), 210, dtype=np.uint8)
        webcam_face = cv2.resize(base_face, (340, 340), interpolation=cv2.INTER_LINEAR)
        webcam_face = cv2.flip(webcam_face, 1)
        webcam_face = cv2.GaussianBlur(webcam_face, (3, 3), 0.7)
        webcam_face = cv2.convertScaleAbs(webcam_face, alpha=0.94, beta=-8)
        webcam[70:410, 150:490] = webcam_face
        ok_w, buf_w = cv2.imencode(".jpg", webcam, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        assert ok_w
        webcam_url = "data:image/jpeg;base64," + base64.b64encode(buf_w.tobytes()).decode("ascii")

        r_mark = self.client.post(
            "/api/student-attendance/mark",
            headers={"X-CSRF-Token": csrf},
            json={"image": webcam_url, "session_name": "Morning"},
        )
        self.assertEqual(r_mark.status_code, 200)
        mark_json = r_mark.get_json()
        self.assertEqual(mark_json["status"], "success")
        self.assertEqual(mark_json["student"]["roll_number"], "201")
        self.assertEqual(mark_json["student"]["student_name"], "Aarav Verma")
        self.assertNotIn("contact_number", mark_json["student"])

        # Distinct unknown face must still be rejected as 'unknown'
        _, unk_raw = make_synthetic_face_data_url(variant=1)
        unk_raw = cv2.GaussianBlur(unk_raw, (11, 11), 3.0)
        ok_u, buf_u = cv2.imencode(".png", unk_raw)
        assert ok_u
        unk_url = "data:image/png;base64," + base64.b64encode(buf_u.tobytes()).decode("ascii")
        r_unk = self.client.post(
            "/api/student-attendance/mark",
            headers={"X-CSRF-Token": csrf},
            json={"image": unk_url, "session_name": "Morning"},
        )
        self.assertEqual(r_unk.status_code, 200)
        self.assertEqual(r_unk.get_json()["status"], "unknown")

    def test_04_tilted_shadowed_portrait_to_upright_webcam_probe(self):
        """Enrolled photo with 8-deg head tilt & side lighting shadow still matches upright webcam."""
        csrf, _ = self._get_csrf()
        r_setup = self.client.post(
            "/api/auth/setup",
            headers={"X-CSRF-Token": csrf},
            json={"teacher_name": "Neha Mam", "username": "neha_m", "password": "password123"},
        )
        self.assertEqual(r_setup.status_code, 201)
        csrf = r_setup.get_json()["csrf_token"]

        _, base_face = make_synthetic_face_data_url(variant=0)
        # Apply 7-degree tilt + left-to-right directional lighting gradient on waist-up frame
        m = cv2.getRotationMatrix2D((150, 150), 7.0, 1.0)
        tilted = cv2.warpAffine(base_face, m, (300, 300), borderMode=cv2.BORDER_REPLICATE)
        grad = np.linspace(0.65, 1.25, 300, dtype=np.float32)[None, :, None]
        shadowed = np.clip(tilted.astype(np.float32) * grad, 0, 255).astype(np.uint8)
        waist_up = np.full((900, 1200, 3), 224, dtype=np.uint8)
        waist_up[120:420, 450:750] = shadowed
        ok_p, buf_p = cv2.imencode(".jpg", waist_up, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        assert ok_p
        portrait_url = "data:image/jpeg;base64," + base64.b64encode(buf_p.tobytes()).decode("ascii")

        r_reg = self.client.post(
            "/api/students",
            headers={"X-CSRF-Token": csrf},
            json={
                "student_name": "Kabir Joshi",
                "roll_number": "301",
                "class_name": "Class 11",
                "section": "A",
                "consent": True,
                "photos": [portrait_url],
            },
        )
        self.assertEqual(r_reg.status_code, 201)

        # Upright 640x480 webcam probe
        wc = np.full((480, 640, 3), 212, dtype=np.uint8)
        wc[80:380, 170:470] = base_face
        ok_w, buf_w = cv2.imencode(".jpg", wc, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        assert ok_w
        wc_url = "data:image/jpeg;base64," + base64.b64encode(buf_w.tobytes()).decode("ascii")

        r_ver = self.client.post(
            "/api/student-attendance/mark",
            headers={"X-CSRF-Token": csrf},
            json={"image": wc_url, "session_name": "Morning"},
        )
        self.assertEqual(r_ver.status_code, 200)
        res = r_ver.get_json()
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["student"]["student_name"], "Kabir Joshi")

    def test_05_periocular_cap_mask_and_lying_sideways_recognition(self):
        """Recognizes a student even with a cap/mask or lying 90-deg sideways."""
        csrf, _ = self._get_csrf()
        r_setup = self.client.post(
            "/api/auth/setup",
            headers={"X-CSRF-Token": csrf},
            json={"teacher_name": "Sunita Mam", "username": "sunita_s", "password": "password123"},
        )
        self.assertEqual(r_setup.status_code, 201)
        csrf = r_setup.get_json()["csrf_token"]

        face_url, base_face = make_synthetic_face_data_url(variant=0)
        r_reg = self.client.post(
            "/api/students",
            headers={"X-CSRF-Token": csrf},
            json={
                "student_name": "Riya Singh",
                "roll_number": "401",
                "class_name": "Class 12",
                "section": "C",
                "consent": True,
                "photos": [face_url],
            },
        )
        self.assertEqual(r_reg.status_code, 201)

        # 1) Simulate student lying sideways (90 deg rotated 640x480 webcam probe)
        wc_upright = np.full((480, 640, 3), 218, dtype=np.uint8)
        wc_upright[90:390, 170:470] = base_face
        lying_img = cv2.rotate(wc_upright, cv2.ROTATE_90_CLOCKWISE)
        ok_l, buf_l = cv2.imencode(".jpg", lying_img)
        assert ok_l
        lying_url = "data:image/jpeg;base64," + base64.b64encode(buf_l.tobytes()).decode("ascii")

        r_lying = self.client.post(
            "/api/student-attendance/mark",
            headers={"X-CSRF-Token": csrf},
            json={"image": lying_url, "session_name": "Morning"},
        )
        self.assertEqual(r_lying.status_code, 200)
        self.assertEqual(r_lying.get_json()["status"], "success")
        self.assertEqual(r_lying.get_json()["student"]["student_name"], "Riya Singh")

        # 2) Simulate wearing a cap above eyebrows + scarf/mask over lower face in Afternoon session
        cap_mask = wc_upright.copy()
        cv2.rectangle(cap_mask, (150, 0), (490, 178), (25, 25, 30), -1)
        cv2.rectangle(cap_mask, (150, 285), (490, 480), (40, 65, 110), -1)
        ok_c, buf_c = cv2.imencode(".jpg", cap_mask)
        assert ok_c
        cap_url = "data:image/jpeg;base64," + base64.b64encode(buf_c.tobytes()).decode("ascii")

        r_cap = self.client.post(
            "/api/student-attendance/mark",
            headers={"X-CSRF-Token": csrf},
            json={"image": cap_url, "session_name": "Afternoon"},
        )
        self.assertEqual(r_cap.status_code, 200)
        self.assertEqual(r_cap.get_json()["status"], "success")
        self.assertEqual(r_cap.get_json()["student"]["student_name"], "Riya Singh")

    def test_06_sface_neural_threshold_and_isolation(self):
        """Verify YuNet+SFace neural models load cleanly and isolate distinct 128-D embeddings."""
        self._face_service.yunet = self._orig_yunet
        self._face_service.sface = self._orig_sface
        if self._face_service.yunet is None or self._face_service.sface is None:
            self.skipTest("YuNet/SFace ONNX files not present offline")

        # Verify unit 128-D cosine boundaries (same person >=0.40, uncertain 0.34..0.40, stranger <0.34)
        e_student1 = np.zeros(128, dtype=np.float32); e_student1[0] = 1.0
        e_student2 = np.zeros(128, dtype=np.float32); e_student2[1] = 1.0
        self._face_service.label_map = {
            "1": {"student_name": "Friend", "roll_number": "1"},
            "2": {"student_name": "Abhinav", "roll_number": "2"},
        }
        self._face_service.sface_bank = {
            "1": [e_student1.tolist()],
            "2": [e_student2.tolist()],
        }

        # Mock embedding extraction cleanly to verify routing & thresholds deterministically
        orig_extract = self._face_service._extract_sface_embeddings
        try:
            _, dummy_img = make_synthetic_face_data_url(0)
            # 1) Confident match to student 2 (0.78 >> 0.17 to student 1)
            probe_u2 = np.zeros(128, dtype=np.float32); probe_u2[1] = 0.78; probe_u2[0] = 0.17; probe_u2[2] = 0.60
            probe_u2 /= np.linalg.norm(probe_u2)
            self._face_service._extract_sface_embeddings = lambda *_a, **_kw: [probe_u2.tolist()]
            res_ok = self._face_service.predict_frame(dummy_img)
            self.assertEqual(res_ok["status"], "recognized")
            self.assertEqual(res_ok["student_id"], 2)

            # 2) Stranger (< 0.34) must NEVER mark either student or fall back to pixel matching
            stranger = np.zeros(128, dtype=np.float32); stranger[0] = 0.18; stranger[1] = 0.16; stranger[3] = 0.97
            stranger /= np.linalg.norm(stranger)
            self._face_service._extract_sface_embeddings = lambda *_a, **_kw: [stranger.tolist()]
            res_unk = self._face_service.predict_frame(dummy_img)
            self.assertEqual(res_unk["status"], "unknown")
        finally:
            self._face_service._extract_sface_embeddings = orig_extract

    def test_07_cross_device_roll_lookup_restart_persistence_and_legacy_import(self):
        """
        Verify Tests 1-10: Teacher Device A registers once -> Student Device B looks up
        roll, verifies face match, prevents duplicates & mismatch -> Server restart retains
        DB, photos, and recognition data -> Legacy import safely skips duplicates.
        """
        from app import create_app

        # TEST 1: Device A (Teacher) registers teacher & students
        client_a = self.client
        csrf_a, _ = self._get_csrf()
        r_t = client_a.post(
            "/api/auth/register",
            headers={"X-CSRF-Token": csrf_a},
            json={"teacher_name": "Sunita Sharma", "username": "sunita_s", "password": "password123"},
        )
        self.assertEqual(r_t.status_code, 201)
        csrf_a = r_t.get_json()["csrf_token"]

        img_abhi, _ = make_synthetic_face_data_url(0)
        img_rohan, _ = make_synthetic_face_data_url(2)
        img_meera, _ = make_synthetic_face_data_url(1)

        r_s1 = client_a.post(
            "/api/students",
            headers={"X-CSRF-Token": csrf_a},
            json={
                "student_name": "Abhinav Rajput",
                "roll_number": "501",
                "class_name": "Class 12",
                "section": "A",
                "consent": True,
                "photos": [img_abhi],
            },
        )
        self.assertEqual(r_s1.status_code, 201)
        abhinav_id = r_s1.get_json()["student"]["student_id"]

        r_s2 = client_a.post(
            "/api/students",
            headers={"X-CSRF-Token": csrf_a},
            json={
                "student_name": "Rohan Kumar",
                "roll_number": "502",
                "class_name": "Class 12",
                "section": "A",
                "consent": True,
                "photos": [img_rohan],
            },
        )
        self.assertEqual(r_s2.status_code, 201)

        # TESTS 2-7: Device B (Unauthenticated Student Phone) opens website
        client_b = self.app.test_client()
        csrf_b = client_b.get("/api/auth/status").get_json()["csrf_token"]

        # Unregistered roll must fail with exact message
        r_missing = client_b.post(
            "/api/student-attendance/lookup",
            headers={"X-CSRF-Token": csrf_b},
            json={"roll_number": "999"},
        )
        self.assertEqual(r_missing.status_code, 404)
        self.assertEqual(r_missing.get_json()["error"], "Student Not Registered. Please contact your teacher.")

        # Registered roll lookup returns safe DTO without needing teacher auth
        r_found = client_b.post(
            "/api/student-attendance/lookup",
            headers={"X-CSRF-Token": csrf_b},
            json={"roll_number": "501"},
        )
        self.assertEqual(r_found.status_code, 200)
        self.assertTrue(r_found.get_json()["registered"])
        self.assertEqual(r_found.get_json()["student"]["student_id"], abhinav_id)
        self.assertNotIn("contact_number", r_found.get_json()["student"])

        # Mismatched face (Rohan's face for Abhinav's roll 501) must be rejected
        r_mismatch = client_b.post(
            "/api/student-attendance/mark",
            headers={"X-CSRF-Token": csrf_b},
            json={"image": img_rohan, "session_name": "Morning", "student_id": abhinav_id, "roll_number": "501"},
        )
        self.assertEqual(r_mismatch.status_code, 200)
        self.assertEqual(r_mismatch.get_json()["status"], "unknown")
        self.assertEqual(r_mismatch.get_json()["message"], "Face Not Recognized. Please try again.")

        # Genuine face for roll 501 marks attendance
        r_mark = client_b.post(
            "/api/student-attendance/mark",
            headers={"X-CSRF-Token": csrf_b},
            json={"image": img_abhi, "session_name": "Morning", "student_id": abhinav_id, "roll_number": "501"},
        )
        self.assertEqual(r_mark.status_code, 200)
        self.assertEqual(r_mark.get_json()["status"], "success")
        self.assertEqual(r_mark.get_json()["message"], "Attendance Marked Successfully")

        # TEST 9: Duplicate prevention on Device B
        r_dup = client_b.post(
            "/api/student-attendance/mark",
            headers={"X-CSRF-Token": csrf_b},
            json={"image": img_abhi, "session_name": "Morning", "student_id": abhinav_id, "roll_number": "501"},
        )
        self.assertEqual(r_dup.status_code, 200)
        self.assertEqual(r_dup.get_json()["status"], "already_marked")
        self.assertEqual(r_dup.get_json()["message"], "Your attendance has already been marked.")

        # TEST 8: Device A immediately sees the marked attendance
        r_logs = client_a.get("/api/attendance").get_json()["records"]
        self.assertEqual(len(r_logs), 1)
        self.assertEqual(r_logs[0]["student_id"], abhinav_id)

        # Safe legacy import skips duplicate roll 501 and imports new roll 503
        r_mig = client_a.post(
            "/api/students/import-legacy",
            headers={"X-CSRF-Token": csrf_a},
            json={
                "students": [
                    {"student_name": "Duplicate Abhi", "roll_number": "501", "class_name": "Class 12", "section": "A", "photos": [img_abhi]},
                    {"student_name": "Meera Nair", "roll_number": "503", "class_name": "Class 12", "section": "A", "photos": [img_meera]},
                ]
            },
        )
        self.assertEqual(r_mig.status_code, 200)
        mig_data = r_mig.get_json()
        self.assertEqual(mig_data["skipped_count"], 1)
        self.assertEqual(mig_data["imported_count"], 1)

        # TEST 10: Simulate full Flask backend restart pointing at same persistent disk
        self._face_service.load_model()
        restarted_app = create_app({"TESTING": True})
        client_c = restarted_app.test_client()
        csrf_c = client_c.get("/api/auth/status").get_json()["csrf_token"]
        r_after_restart = client_c.post(
            "/api/student-attendance/mark",
            headers={"X-CSRF-Token": csrf_c},
            json={"image": img_abhi, "session_name": "Afternoon", "roll_number": "501"},
        )
        self.assertEqual(r_after_restart.status_code, 200)
        self.assertEqual(r_after_restart.get_json()["status"], "success")
        self.assertEqual(r_after_restart.get_json()["student"]["student_name"], "Abhinav Rajput")


if __name__ == "__main__":
    unittest.main(verbosity=2)

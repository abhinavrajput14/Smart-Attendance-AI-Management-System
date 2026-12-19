"""
services/face_recognition.py - Enhanced OpenCV Haar Cascade + Eye Alignment + LBPH
recognizer tuned for real cross-camera enrollment (DSLR/phone -> live webcam).
"""

import base64
from io import BytesIO
import json
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config


FACE_SIZE = (200, 200)
MAX_IMAGE_DIMENSION = 1280


class ImageValidationError(Exception):
    """Raised when an uploaded/captured image fails format, size, or face checks."""


class FaceRecognitionService:
    """Manages multi-cascade Haar face detection, eye alignment, DoG/CLAHE, and LBPH matching."""

    def __init__(self):
        self.face_cascades = []
        for fname in (
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_frontalface_alt.xml",
        ):
            path = os.path.join(cv2.data.haarcascades, fname)
            if os.path.exists(path):
                self.face_cascades.append(cv2.CascadeClassifier(path))
        if not self.face_cascades:
            raise RuntimeError("OpenCV Haar Cascade XML files not found.")

        self.eye_cascades = []
        for fname in ("haarcascade_eye_tree_eyeglasses.xml", "haarcascade_eye.xml"):
            path = os.path.join(cv2.data.haarcascades, fname)
            if os.path.exists(path):
                self.eye_cascades.append(cv2.CascadeClassifier(path))

        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self.recognizer = None
        self.eye_recognizer = None
        self.label_map = {}
        self.pattern_bank = {}
        self.sface_bank = {}
        self.yunet = None
        self.sface = None
        self._init_neural_models()
        self.load_model()

    def _init_neural_models(self):
        """Load OpenCV Zoo YuNet face detector and SFace 128-D neural face recognizer."""
        if not (hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")):
            return

        candidate_dirs = [
            os.path.join(config.BASE_DIR, "trained_data", "models"),
            os.path.join(config.TRAINED_DATA_DIR, "models"),
        ]
        yunet_name = "face_detection_yunet_2023mar.onnx"
        sface_name = "face_recognition_sface_2021dec.onnx"

        yunet_path = None
        sface_path = None
        for d in candidate_dirs:
            yp = os.path.join(d, yunet_name)
            sp = os.path.join(d, sface_name)
            if os.path.exists(yp) and os.path.exists(sp):
                yunet_path, sface_path = yp, sp
                break

        if not (yunet_path and sface_path) and os.environ.get("AUTO_DOWNLOAD_FACE_MODELS", "1") == "1":
            target_dir = os.path.join(config.TRAINED_DATA_DIR, "models")
            os.makedirs(target_dir, exist_ok=True)
            yunet_path = os.path.join(target_dir, yunet_name)
            sface_path = os.path.join(target_dir, sface_name)
            urls = {
                yunet_path: "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                sface_path: "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            }
            try:
                import urllib.request

                for dest, url in urls.items():
                    if not os.path.exists(dest):
                        urllib.request.urlretrieve(url, dest)
            except Exception:
                pass

        if yunet_path and sface_path and os.path.exists(yunet_path) and os.path.exists(sface_path):
            try:
                self.yunet = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), 0.60, 0.30, 5000)
                self.sface = cv2.FaceRecognizerSF.create(sface_path, "")
            except cv2.error:
                self.yunet = None
                self.sface = None

    @staticmethod
    def check_lbph_available():
        return hasattr(cv2, "face") and hasattr(cv2.face, "LBPHFaceRecognizer_create")

    def _create_recognizer(self):
        if not self.check_lbph_available():
            raise RuntimeError(
                "cv2.face.LBPHFaceRecognizer_create unavailable. Install opencv-contrib-python."
            )
        return cv2.face.LBPHFaceRecognizer_create(
            radius=2, neighbors=8, grid_x=8, grid_y=8
        )

    def _create_eye_recognizer(self):
        if not self.check_lbph_available():
            return None
        return cv2.face.LBPHFaceRecognizer_create(
            radius=2, neighbors=8, grid_x=8, grid_y=4
        )

    def decode_data_url(self, data_url):
        """
        Validate and decode a base64 image data URL into an OpenCV BGR array.
        Applies EXIF orientation (fixing rotated DSLR/phone portraits) and scales large photos.
        """
        if not data_url or not isinstance(data_url, str):
            raise ImageValidationError("No image payload provided.")

        if "," in data_url and data_url.startswith("data:image/"):
            header, b64_data = data_url.split(",", 1)
            mime = header.split(";")[0].replace("data:", "").lower()
            if mime not in ("image/jpeg", "image/jpg", "image/png", "image/webp"):
                raise ImageValidationError("Only JPG, PNG, or WebP image formats are allowed.")
        else:
            b64_data = data_url

        try:
            raw_bytes = base64.b64decode(b64_data, validate=True)
        except Exception as err:
            raise ImageValidationError("Invalid base64 image data.") from err

        if len(raw_bytes) > config.MAX_PHOTO_BYTES:
            raise ImageValidationError("Image exceeds 12 MB maximum upload size.")

        try:
            with Image.open(BytesIO(raw_bytes)) as pil_img:
                pil_img.verify()
            with Image.open(BytesIO(raw_bytes)) as pil_img:
                pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
                w, h = pil_img.size
                if max(w, h) > MAX_IMAGE_DIMENSION:
                    scale = MAX_IMAGE_DIMENSION / float(max(w, h))
                    pil_img = pil_img.resize(
                        (max(1, int(w * scale)), max(1, int(h * scale))),
                        Image.Resampling.LANCZOS,
                    )
                rgb_arr = np.array(pil_img)
        except (UnidentifiedImageError, OSError) as err:
            raise ImageValidationError("Uploaded file is not a valid image.") from err

        return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)

    def _detect_face_from_eyes_only(self, gray):
        """
        Reconstruct a face bounding box purely from a detected eye pair when caps,
        hats, hairstyles, or lower-face masks hide the full face contour.
        """
        if not self.eye_cascades:
            return []
        min_eye = max(16, int(min(gray.shape[:2]) * 0.04))
        for eye_cascade in self.eye_cascades:
            eyes = eye_cascade.detectMultiScale(
                gray,
                scaleFactor=1.08,
                minNeighbors=4,
                minSize=(min_eye, min_eye),
            )
            if len(eyes) < 2:
                continue
            eyes_list = sorted([tuple(map(int, e)) for e in eyes], key=lambda b: b[2] * b[3], reverse=True)[:6]
            best_pair = None
            best_score = -1.0
            for i in range(len(eyes_list)):
                x1, y1, w1, h1 = eyes_list[i]
                c1x, c1y = x1 + w1 / 2.0, y1 + h1 / 2.0
                for j in range(i + 1, len(eyes_list)):
                    x2, y2, w2, h2 = eyes_list[j]
                    c2x, c2y = x2 + w2 / 2.0, y2 + h2 / 2.0
                    dx = abs(c2x - c1x)
                    dy = abs(c2y - c1y)
                    if dx < max(w1, w2) * 1.1 or dx > max(w1, w2) * 5.0:
                        continue
                    if dy > dx * 0.48:
                        continue
                    size_ratio = min(w1, w2) / float(max(w1, w2))
                    if size_ratio < 0.60:
                        continue
                    score = (w1 * h1 + w2 * h2) * size_ratio
                    if score > best_score:
                        best_score = score
                        best_pair = ((c1x, c1y), (c2x, c2y))
            if best_pair:
                (p1x, p1y), (p2x, p2y) = best_pair
                eye_dist = math.hypot(p2x - p1x, p2y - p1y)
                face_w = int(eye_dist / 0.36)
                cx = (p1x + p2x) / 2.0
                cy = (p1y + p2y) / 2.0
                fx = max(0, int(cx - face_w * 0.5))
                fy = max(0, int(cy - face_w * 0.36))
                fw = min(gray.shape[1] - fx, face_w)
                fh = min(gray.shape[0] - fy, face_w)
                if fw >= 44 and fh >= 44:
                    return [(fx, fy, fw, fh)]
        return []

    def detect_faces_oriented(self, bgr_frame, relaxed=False):
        """
        Detect faces upright, and when relaxed=True also check 90/-90/180-degree
        orientations (e.g. student lying down or sideways phone capture).
        """
        gray, faces = self.detect_faces(bgr_frame, relaxed=relaxed)
        if faces:
            return gray, faces
        if not relaxed:
            return gray, []

        for rot_code in (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180):
            rot_bgr = cv2.rotate(bgr_frame, rot_code)
            r_gray, r_faces = self.detect_faces(rot_bgr, relaxed=True)
            if r_faces:
                return r_gray, r_faces

        # Last-resort eye-pair reconstruction across upright & sideways frames
        eye_boxes = self._detect_face_from_eyes_only(gray)
        if eye_boxes:
            return gray, eye_boxes
        for rot_code in (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE):
            r_gray = cv2.cvtColor(cv2.rotate(bgr_frame, rot_code), cv2.COLOR_BGR2GRAY)
            eye_boxes = self._detect_face_from_eyes_only(r_gray)
            if eye_boxes:
                return r_gray, eye_boxes
        return gray, []

    def detect_faces(self, bgr_frame, relaxed=False):
        """Return (gray_image, list_of_(x, y, w, h)) using multi-cascade Haar ensemble."""
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        min_dim = max(44, int(min(gray.shape[:2]) * 0.08))

        for idx, cascade in enumerate(self.face_cascades):
            if not relaxed and idx > 1:
                break
            faces = cascade.detectMultiScale(
                gray,
                scaleFactor=1.10 if (relaxed or idx > 0) else 1.15,
                minNeighbors=4 if (relaxed or idx > 0) else 5,
                minSize=(min_dim, min_dim),
            )
            if len(faces) > 0:
                return gray, [tuple(map(int, box)) for box in faces]

        if not relaxed:
            faces = self.face_cascades[0].detectMultiScale(
                gray,
                scaleFactor=1.08,
                minNeighbors=4,
                minSize=(40, 40),
            )
            if len(faces) > 0:
                return gray, [tuple(map(int, box)) for box in faces]

        return gray, []

    def _extract_tight_roi(self, gray_image, box):
        """Trim outer 7% around Haar box to isolate core facial features."""
        x, y, w, h = box
        pad_x = int(w * 0.07)
        pad_y = int(h * 0.07)
        x1 = max(0, x + pad_x)
        y1 = max(0, y + pad_y)
        x2 = min(gray_image.shape[1], x + w - pad_x)
        y2 = min(gray_image.shape[0], y + h - pad_y)
        if x2 <= x1 or y2 <= y1:
            return gray_image[y : y + h, x : x + w]
        return gray_image[y1:y2, x1:x2]

    def _align_face_by_eyes(self, gray_image, box):
        """
        Locate eyes inside the upper face region and warp-align the face so both
        eyes sit horizontally at canonical positions inside a 200x200 crop.
        """
        x, y, w, h = box
        upper_h = max(20, int(h * 0.60))
        face_upper = gray_image[y : y + upper_h, x : x + w]
        if face_upper.size == 0 or not self.eye_cascades:
            return None

        eyes = []
        min_eye = max(12, int(w * 0.12))
        for eye_cascade in self.eye_cascades:
            detected = eye_cascade.detectMultiScale(
                face_upper,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(min_eye, min_eye),
            )
            if len(detected) >= 2:
                eyes = [tuple(map(int, e)) for e in detected]
                break

        if len(eyes) < 2:
            return None

        # Filter eyes inside expected upper-face horizontal/vertical proportions
        candidates = []
        for ex, ey, ew, eh in eyes:
            cx = ex + ew / 2.0
            cy = ey + eh / 2.0
            if 0.12 * w <= cx <= 0.88 * w and 0.16 * h <= cy <= 0.56 * h and ew <= 0.45 * w:
                candidates.append((cx, cy, ew * eh))

        if len(candidates) < 2:
            return None

        # Pick best left and right eye pair separated cleanly across the face midline
        left_opts = [c for c in candidates if c[0] < 0.52 * w]
        right_opts = [c for c in candidates if c[0] > 0.48 * w]
        if not left_opts or not right_opts:
            return None

        left = max(left_opts, key=lambda c: c[2])
        right = max(right_opts, key=lambda c: c[2])

        dx = right[0] - left[0]
        dy = right[1] - left[1]
        if dx < 0.22 * w:
            return None

        angle_deg = math.degrees(math.atan2(dy, dx))
        if abs(angle_deg) > 26.0:
            return None

        eye_dist = math.hypot(dx, dy)
        desired_eye_dist = FACE_SIZE[0] * 0.36
        scale = desired_eye_dist / max(eye_dist, 1.0)

        eyes_center_x = x + (left[0] + right[0]) / 2.0
        eyes_center_y = y + (left[1] + right[1]) / 2.0

        rot_mat = cv2.getRotationMatrix2D((eyes_center_x, eyes_center_y), angle_deg, scale)
        rot_mat[0, 2] += (FACE_SIZE[0] * 0.5) - eyes_center_x
        rot_mat[1, 2] += (FACE_SIZE[1] * 0.36) - eyes_center_y

        aligned = cv2.warpAffine(
            gray_image,
            rot_mat,
            FACE_SIZE,
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return aligned

    def _normalize_face_roi(self, roi):
        """
        Resize to 200x200, harmonize DSLR-vs-webcam sharpness, normalize uneven
        illumination using CLAHE + Difference-of-Gaussians, and mask outer corners.
        """
        resized = cv2.resize(roi, FACE_SIZE, interpolation=cv2.INTER_AREA)
        smoothed = cv2.GaussianBlur(resized, (3, 3), 0)
        clahe_img = self.clahe.apply(smoothed).astype(np.float32)

        # Difference-of-Gaussians removes broad directional shadows while keeping facial patterns
        g_small = cv2.GaussianBlur(smoothed.astype(np.float32), (0, 0), 1.0)
        g_large = cv2.GaussianBlur(smoothed.astype(np.float32), (0, 0), 5.0)
        dog = g_small - g_large
        dog_norm = np.clip((dog * 2.4) + 128.0, 0, 255)

        blended = (0.78 * clahe_img) + (0.22 * dog_norm)
        return np.clip(blended, 0, 255).astype(np.uint8)

    def _normalize_periocular_roi(self, base_200):
        """
        Extract and normalize strictly the eyes + eyebrows + upper nose-bridge strip
        (y: 18%..56%, x: 12%..88%) so caps, hair changes, masks, and outfits are ignored.
        """
        strip = base_200[36:112, 24:176]
        resized = cv2.resize(strip, (160, 80), interpolation=cv2.INTER_AREA)
        smoothed = cv2.GaussianBlur(resized, (3, 3), 0)
        clahe_img = self.clahe.apply(smoothed).astype(np.float32)

        g_small = cv2.GaussianBlur(smoothed.astype(np.float32), (0, 0), 1.0)
        g_large = cv2.GaussianBlur(smoothed.astype(np.float32), (0, 0), 5.0)
        dog = g_small - g_large
        dog_norm = np.clip((dog * 2.4) + 128.0, 0, 255)
        blended = (0.75 * clahe_img) + (0.25 * dog_norm)
        return np.clip(blended, 0, 255).astype(np.uint8)

    def _compute_pattern_descriptor(self, norm_face):
        """
        Compute a compact 256-dim facial structural descriptor (12x12 intensity +
        4x4 7-bin gradient orientation/edge pattern) for secondary consensus.
        """
        small = cv2.resize(norm_face, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
        s_mean = float(np.mean(small))
        s_centered = small - s_mean
        s_norm = float(np.linalg.norm(s_centered)) + 1e-6
        i_vec = s_centered / s_norm

        f32 = cv2.resize(norm_face, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        gx = cv2.Sobel(f32, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(f32, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0

        hog_parts = []
        for by in range(4):
            for bx in range(4):
                m_blk = mag[by * 12 : (by + 1) * 12, bx * 12 : (bx + 1) * 12]
                a_blk = ang[by * 12 : (by + 1) * 12, bx * 12 : (bx + 1) * 12]
                hist, _ = np.histogram(a_blk, bins=7, range=(0.0, 180.0), weights=m_blk)
                h_f = hist.astype(np.float32)
                hog_parts.append(h_f / (float(np.linalg.norm(h_f)) + 1e-6))
        h_vec = np.concatenate(hog_parts)
        h_vec = (h_vec - float(np.mean(h_vec))) / (float(np.linalg.norm(h_vec - float(np.mean(h_vec)))) + 1e-6)

        combined = np.concatenate([0.55 * i_vec, 0.45 * h_vec])
        combined = combined / (float(np.linalg.norm(combined)) + 1e-6)
        return [round(float(v), 4) for v in combined]

    def _get_canonical_face(self, gray_image, box):
        aligned = self._align_face_by_eyes(gray_image, box)
        if aligned is not None:
            return aligned
        roi = self._extract_tight_roi(gray_image, box)
        return cv2.resize(roi, FACE_SIZE, interpolation=cv2.INTER_AREA)

    def preprocess_face(self, gray_image, box):
        """Extract aligned/tight face ROI and normalize for LBPH matching."""
        base_200 = self._get_canonical_face(gray_image, box)
        return self._normalize_face_roi(base_200)

    def _augment_training_samples(self, gray_image, box):
        """
        Generate realistic cross-camera training variations from one enrolled photo:
        - Eye-aligned base face & horizontal mirror
        - Slight -5° / +5° head tilt variations
        - Darker / brighter exposure shifts
        - Mild webcam softness blur
        - Slight 8% tight crop zoom
        """
        base_200 = self._get_canonical_face(gray_image, box)
        h, w = base_200.shape
        zoom_margin = int(w * 0.08)
        zoomed = cv2.resize(
            base_200[zoom_margin : h - zoom_margin, zoom_margin : w - zoom_margin],
            FACE_SIZE,
            interpolation=cv2.INTER_AREA,
        )

        m_left = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -5.0, 1.0)
        m_right = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 5.0, 1.0)
        rot_left = cv2.warpAffine(base_200, m_left, FACE_SIZE, borderMode=cv2.BORDER_REPLICATE)
        rot_right = cv2.warpAffine(base_200, m_right, FACE_SIZE, borderMode=cv2.BORDER_REPLICATE)

        variants = [
            base_200,
            cv2.flip(base_200, 1),
            rot_left,
            rot_right,
            cv2.convertScaleAbs(base_200, alpha=0.86, beta=-14),
            cv2.convertScaleAbs(base_200, alpha=1.14, beta=14),
            cv2.GaussianBlur(base_200, (5, 5), 1.2),
            zoomed,
        ]
        return [self._normalize_face_roi(v) for v in variants]

    def validate_enrollment_frame(self, bgr_frame):
        """Validate a student enrollment photo contains exactly 1 foreground face."""
        if self.yunet is not None:
            _, y_faces = self._detect_yunet_oriented(bgr_frame, allow_rotations=False)
            if y_faces:
                boxes = [(int(f[0]), int(f[1]), int(f[2]), int(f[3])) for f in y_faces]
                largest_area = max(w * h for (_, _, w, h) in boxes)
                significant = [b for b in boxes if (b[2] * b[3]) >= largest_area * 0.35]
                if len(significant) > 1:
                    raise ImageValidationError(
                        f"Multiple faces detected ({len(significant)}) in an enrollment photo. "
                        "Only the registering student should appear in frame."
                    )
                return significant[0]

        gray, faces = self.detect_faces(bgr_frame)
        if len(faces) == 0:
            raise ImageValidationError(
                "No face detected in one of the photographs. Please ensure clear front lighting."
            )
        if len(faces) > 1:
            largest_area = max(w * h for (_, _, w, h) in faces)
            significant = [b for b in faces if (b[2] * b[3]) >= largest_area * 0.30]
            if len(significant) > 1:
                raise ImageValidationError(
                    f"Multiple faces detected ({len(significant)}) in an enrollment photo. "
                    "Only the registering student should appear in frame."
                )
            faces = significant

        x, y, w, h = faces[0]
        roi = gray[y : y + h, x : x + w]
        if float(np.std(roi)) < 8.0:
            raise ImageValidationError("Image contrast is too low or blank. Please retake photo.")
        return faces[0]

    def _detect_yunet_oriented(self, bgr_frame, allow_rotations=True):
        """Detect face + 5 landmarks via YuNet across 0, -90, +90, 180-deg orientations."""
        if self.yunet is None:
            return bgr_frame, []
        candidates = [(bgr_frame, None)]
        if allow_rotations:
            candidates.extend([
                (cv2.rotate(bgr_frame, cv2.ROTATE_90_COUNTERCLOCKWISE), 90),
                (cv2.rotate(bgr_frame, cv2.ROTATE_90_CLOCKWISE), -90),
                (cv2.rotate(bgr_frame, cv2.ROTATE_180), 180),
            ])
        for frame_rot, _ in candidates:
            h, w = frame_rot.shape[:2]
            if h < 32 or w < 32:
                continue
            self.yunet.setInputSize((w, h))
            _, faces = self.yunet.detect(frame_rot)
            if faces is not None and len(faces) > 0:
                return frame_rot, list(faces)
        return bgr_frame, []

    def _extract_sface_embeddings(self, bgr_frame, allow_rotations=True):
        """Return list of normalized 128-D SFace embeddings (upright + mirrored) for foreground face."""
        if self.yunet is None or self.sface is None:
            return []
        frame_used, faces = self._detect_yunet_oriented(bgr_frame, allow_rotations=allow_rotations)
        if not faces:
            return []
        largest = max(faces, key=lambda f: float(f[2] * f[3]))
        aligned = self.sface.alignCrop(frame_used, largest)
        mirrored = cv2.flip(aligned, 1)
        out = []
        for patch in (aligned, mirrored):
            feat = self.sface.feature(patch).flatten().astype(np.float32)
            norm = float(np.linalg.norm(feat))
            if norm > 1e-6:
                out.append((feat / norm).tolist())
        return out

    def _sface_file(self):
        return os.path.join(config.TRAINED_DATA_DIR, "sface_embeddings.json")

    def _patterns_file(self):
        return os.path.join(config.TRAINED_DATA_DIR, "face_patterns.json")

    def _eye_model_file(self):
        return os.path.join(config.TRAINED_DATA_DIR, "lbph_eye_model.yml")

    def load_model(self):
        """Load SFace 128-D embeddings, Full-Face & Periocular LBPH models, and label map."""
        self.recognizer = None
        self.eye_recognizer = None
        self.label_map = {}
        self.pattern_bank = {}
        self.sface_bank = {}

        if os.path.exists(config.LABEL_MAP_PATH):
            try:
                with open(config.LABEL_MAP_PATH, "r", encoding="utf-8") as file:
                    self.label_map = json.load(file)
            except (OSError, json.JSONDecodeError):
                self.label_map = {}

        sf_path = self._sface_file()
        if os.path.exists(sf_path):
            try:
                with open(sf_path, "r", encoding="utf-8") as file:
                    self.sface_bank = json.load(file)
            except (OSError, json.JSONDecodeError):
                self.sface_bank = {}

        p_path = self._patterns_file()
        if os.path.exists(p_path):
            try:
                with open(p_path, "r", encoding="utf-8") as file:
                    self.pattern_bank = json.load(file)
            except (OSError, json.JSONDecodeError):
                self.pattern_bank = {}

        if os.path.exists(config.LBPH_MODEL_PATH) and self.check_lbph_available():
            try:
                rec = self._create_recognizer()
                rec.read(config.LBPH_MODEL_PATH)
                self.recognizer = rec
            except cv2.error:
                self.recognizer = None

        eye_path = self._eye_model_file()
        if os.path.exists(eye_path) and self.check_lbph_available():
            try:
                erec = self._create_eye_recognizer()
                erec.read(eye_path)
                self.eye_recognizer = erec
            except cv2.error:
                self.eye_recognizer = None

    def retrain_all(self, students):
        """
        Rebuild SFace 128-D neural embeddings, Full-Face LBPH, and Eye LBPH models.
        """
        os.makedirs(config.TRAINED_DATA_DIR, exist_ok=True)
        faces = []
        eye_faces = []
        labels = []
        eye_labels = []
        new_map = {}
        new_patterns = {}
        new_sface = {}

        for student in students:
            sid = int(student["student_id"])
            primary_photo = student.get("photo_path", "")
            if not primary_photo:
                continue

            student_dir = os.path.dirname(primary_photo)
            photo_files = []
            if os.path.isdir(student_dir):
                for name in sorted(os.listdir(student_dir)):
                    if name.lower().endswith((".png", ".jpg", ".jpeg")):
                        photo_files.append(os.path.join(student_dir, name))
            elif os.path.exists(primary_photo):
                photo_files.append(primary_photo)

            enrolled_for_student = 0
            stu_descs = []
            stu_sface = []
            for path in photo_files:
                img = cv2.imread(path)
                if img is None:
                    continue
                embs = self._extract_sface_embeddings(img, allow_rotations=True)
                if embs:
                    stu_sface.extend(embs)

                gray, detected = self.detect_faces(img, relaxed=True)
                if detected:
                    largest = max(detected, key=lambda b: b[2] * b[3])
                    samples = self._augment_training_samples(gray, largest)
                    for sample in samples:
                        faces.append(sample)
                        labels.append(sid)
                        eye_faces.append(self._normalize_periocular_roi(sample))
                        eye_labels.append(sid)
                    stu_descs.append(self._compute_pattern_descriptor(samples[0]))
                    stu_descs.append(self._compute_pattern_descriptor(samples[1]))
                    enrolled_for_student += 1
                elif embs:
                    enrolled_for_student += 1

            if enrolled_for_student > 0:
                new_map[str(sid)] = {
                    "student_name": student["student_name"],
                    "roll_number": student["roll_number"],
                }
                if stu_descs:
                    new_patterns[str(sid)] = stu_descs
                if stu_sface:
                    new_sface[str(sid)] = stu_sface

        if not new_map:
            for path in (config.LBPH_MODEL_PATH, self._eye_model_file(), config.LABEL_MAP_PATH, self._patterns_file(), self._sface_file()):
                if os.path.exists(path):
                    os.remove(path)
            self.recognizer = None
            self.eye_recognizer = None
            self.label_map = {}
            self.pattern_bank = {}
            self.sface_bank = {}
            return 0

        if faces:
            rec = self._create_recognizer()
            rec.train(faces, np.array(labels, dtype=np.int32))
            rec.write(config.LBPH_MODEL_PATH)
            self.recognizer = rec
        else:
            self.recognizer = None

        if eye_faces:
            erec = self._create_eye_recognizer()
            if erec is not None:
                erec.train(eye_faces, np.array(eye_labels, dtype=np.int32))
                erec.write(self._eye_model_file())
                self.eye_recognizer = erec

        with open(config.LABEL_MAP_PATH, "w", encoding="utf-8") as file:
            json.dump(new_map, file, indent=4)
        with open(self._patterns_file(), "w", encoding="utf-8") as file:
            json.dump(new_patterns, file)
        with open(self._sface_file(), "w", encoding="utf-8") as file:
            json.dump(new_sface, file)

        self.label_map = new_map
        self.pattern_bank = new_patterns
        self.sface_bank = new_sface
        return len(new_map)

    def _pattern_consensus_for_student(self, probe_face, target_sid):
        """Return (target_similarity, max_other_similarity) using structural pattern bank."""
        if not self.pattern_bank or str(target_sid) not in self.pattern_bank:
            return 0.0, 0.0
        probe_vec = np.array(self._compute_pattern_descriptor(probe_face), dtype=np.float32)

        best_target = -1.0
        best_other = -1.0
        for sid_str, descs in self.pattern_bank.items():
            for desc in descs:
                sim = float(np.dot(probe_vec, np.array(desc, dtype=np.float32)))
                if sid_str == str(target_sid):
                    if sim > best_target:
                        best_target = sim
                elif sim > best_other:
                    best_other = sim
        return best_target, best_other

    def predict_frame(self, bgr_frame, confident_threshold=68.0, uncertain_threshold=80.0):
        """
        Primary: OpenCV YuNet + SFace 128-D Deep Neural Face Recognition (handles outfits,
        caps, masks, sideways/lying poses, lateral inversion, and background bystanders).
        Fallback: Dual Full-Face + Periocular Eye LBPH for synthetic/offline images.
        """
        if not self.label_map or (self.recognizer is None and not self.sface_bank):
            return {
                "status": "untrained",
                "student_id": None,
                "distance": None,
                "message": "No registered student faces trained yet. Register a student first.",
            }

        # 1) Deep Neural SFace 128-D recognition when both enrollment & probe yield YuNet detections
        if self.yunet is not None and self.sface is not None and self.sface_bank:
            probe_embs = self._extract_sface_embeddings(bgr_frame, allow_rotations=True)
            if probe_embs:
                best_sid = None
                best_cos = -1.0
                for sid_str, ref_embs in self.sface_bank.items():
                    if sid_str not in self.label_map:
                        continue
                    for pe in probe_embs:
                        pe_arr = np.array(pe, dtype=np.float32)
                        for re in ref_embs:
                            cos = float(np.dot(pe_arr, np.array(re, dtype=np.float32)))
                            if cos > best_cos:
                                best_cos = cos
                                best_sid = int(sid_str)

                sf_score = round(best_cos, 3)
                if best_sid is not None and best_cos >= 0.40:
                    return {
                        "status": "recognized",
                        "student_id": best_sid,
                        "distance": sf_score,
                        "message": "Face Recognized",
                    }
                if best_sid is not None and best_cos >= 0.34:
                    return {
                        "status": "uncertain",
                        "student_id": best_sid,
                        "distance": sf_score,
                        "message": "Unable to Verify (Low Confidence)",
                    }
                return {
                    "status": "unknown",
                    "student_id": None,
                    "distance": sf_score,
                    "message": "Unknown Face",
                }

        gray, faces = self.detect_faces_oriented(bgr_frame, relaxed=True)
        if not faces:
            return {
                "status": "no_face",
                "student_id": None,
                "distance": None,
                "message": "No face detected. Please align one face clearly in front of the camera.",
            }

        if self.recognizer is None:
            return {
                "status": "untrained",
                "student_id": None,
                "distance": None,
                "message": "No registered student faces trained yet. Register a student first.",
            }

        largest = max(faces, key=lambda b: b[2] * b[3])
        processed = self.preprocess_face(gray, largest)
        mirrored = cv2.flip(processed, 1)

        pred_id_1, dist_1 = self.recognizer.predict(processed)
        pred_id_2, dist_2 = self.recognizer.predict(mirrored)

        if dist_2 < dist_1:
            predicted_id, distance, best_probe = pred_id_2, float(dist_2), mirrored
        else:
            predicted_id, distance, best_probe = pred_id_1, float(dist_1), processed

        # If borderline (already near uncertain range), try subtle scale alignment & un-mirrored frame
        if confident_threshold < distance <= uncertain_threshold + 4.0:
            bx, by, bw, bh = largest
            h_img, w_img = gray.shape
            for z in (0.92, 1.10):
                nw = max(40, int(bw * z))
                nh = max(40, int(bh * z))
                nx = max(0, min(w_img - nw, bx - (nw - bw) // 2))
                ny = max(0, min(h_img - nh, by - (nh - bh) // 2))
                alt_proc = self.preprocess_face(gray, (nx, ny, nw, nh))
                for cand in (alt_proc, cv2.flip(alt_proc, 1)):
                    p_id, p_dist = self.recognizer.predict(cand)
                    if float(p_dist) < distance:
                        predicted_id, distance, best_probe = p_id, float(p_dist), cand
            # Also check raw horizontally un-inverted camera frame for asymmetric eye/Haar alignment
            _, flip_faces = self.detect_faces(cv2.flip(bgr_frame, 1), relaxed=True)
            if flip_faces:
                flip_largest = max(flip_faces, key=lambda b: b[2] * b[3])
                flip_proc = self.preprocess_face(cv2.flip(gray, 1), flip_largest)
                p_id, p_dist = self.recognizer.predict(flip_proc)
                if float(p_dist) < distance:
                    predicted_id, distance, best_probe = p_id, float(p_dist), flip_proc

        distance = round(distance, 2)

        if str(predicted_id) not in self.label_map:
            return {
                "status": "unknown",
                "student_id": None,
                "distance": distance,
                "message": "Unknown Face",
            }

        if distance <= confident_threshold:
            return {
                "status": "recognized",
                "student_id": int(predicted_id),
                "distance": distance,
                "message": "Face Recognized",
            }

        # Borderline cross-camera check: if LBPH is close AND structural HOG+intensity consensus is strong
        if distance <= uncertain_threshold + 6.0:
            target_sim, other_sim = self._pattern_consensus_for_student(best_probe, predicted_id)
            margin_ok = len(self.label_map) <= 1 or (target_sim - other_sim) >= 0.04
            if target_sim >= 0.86 and margin_ok:
                return {
                    "status": "recognized",
                    "student_id": int(predicted_id),
                    "distance": distance,
                    "message": "Face Recognized",
                }

        # Eye+Eyebrow Periocular LBPH fallback (handles caps/hats, hair changes, masks/beards)
        if self.eye_recognizer is not None:
            eye_p1 = self._normalize_periocular_roi(processed)
            eye_p2 = cv2.flip(eye_p1, 1)
            eid1, edist1 = self.eye_recognizer.predict(eye_p1)
            eid2, edist2 = self.eye_recognizer.predict(eye_p2)
            eye_id, eye_dist = (eid2, float(edist2)) if edist2 < edist1 else (eid1, float(edist1))
            if str(eye_id) in self.label_map and eye_dist <= 35.0:
                return {
                    "status": "recognized",
                    "student_id": int(eye_id),
                    "distance": round(eye_dist, 2),
                    "message": "Face Recognized (Eye-Region Match)",
                }
            if str(eye_id) in self.label_map and eye_dist <= 40.0 and distance > uncertain_threshold:
                return {
                    "status": "uncertain",
                    "student_id": int(eye_id),
                    "distance": round(eye_dist, 2),
                    "message": "Unable to Verify (Low Confidence)",
                }

        if distance <= uncertain_threshold:
            return {
                "status": "uncertain",
                "student_id": int(predicted_id),
                "distance": distance,
                "message": "Unable to Verify (Low Confidence)",
            }

        return {
            "status": "unknown",
            "student_id": None,
            "distance": distance,
            "message": "Unknown Face",
        }


face_service = FaceRecognitionService()

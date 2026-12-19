"""
app.py - Main Flask application entry point for SMART ATTENDANCE PRO.
"""

import os

from flask import Flask, jsonify, send_file

import config
from database.db import init_db
from routes.attendance import attendance_bp
from routes.auth import auth_bp
from routes.dashboard import dashboard_bp
from routes.reports import reports_bp
from routes.students import students_bp


def create_app(test_config=None):
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["SESSION_COOKIE_HTTPONLY"] = config.SESSION_COOKIE_HTTPONLY
    app.config["SESSION_COOKIE_SAMESITE"] = config.SESSION_COOKIE_SAMESITE
    app.config["SESSION_COOKIE_SECURE"] = config.SESSION_COOKIE_SECURE
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

    if test_config:
        app.config.update(test_config)

    config.ensure_directories()
    init_db()

    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(students_bp)
    app.register_blueprint(attendance_bp)
    app.register_blueprint(reports_bp)

    @app.get("/")
    def serve_index():
        return send_file(os.path.join(config.BASE_DIR, "index.html"))

    @app.before_request
    def _cors_preflight():
        from flask import make_response, request

        if request.method == "OPTIONS" and request.path.startswith("/api/"):
            return make_response("", 204)

    @app.get("/api/health")
    def health():
        return jsonify({"ok": True, "service": "Smart Attendance Pro"})

    @app.errorhandler(413)
    def handle_too_large(_err):
        return jsonify({"error": "Uploaded payload exceeds the 32 MB request limit."}), 413

    @app.after_request
    def apply_security_headers(response):
        from flask import request

        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")

        origin = request.headers.get("Origin", "")
        if origin and request.path.startswith("/api/"):
            allowed_raw = os.environ.get("CORS_ALLOW_ORIGINS", "*").strip()
            allowed_list = [item.strip() for item in allowed_raw.split(",") if item.strip()]
            if "*" in allowed_list or origin in allowed_list:
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers["Access-Control-Allow-Credentials"] = "true"
                response.headers["Access-Control-Allow-Headers"] = "Content-Type, X-CSRF-Token"
                response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
                response.headers.add("Vary", "Origin")
        return response

    return app


app = create_app()


if __name__ == "__main__":
    host = os.environ.get("HOST", config.HOST)
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV") != "production"
    app.run(host=host, port=port, debug=debug, use_reloader=False)

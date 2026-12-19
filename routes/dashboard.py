"""
routes/dashboard.py - Authenticated dashboard analytics API endpoint.
"""

from flask import Blueprint, jsonify

from routes.auth import login_required
from services.attendance_service import get_dashboard_data


dashboard_bp = Blueprint("dashboard", __name__, url_prefix="/api")


@dashboard_bp.get("/dashboard")
@login_required
def dashboard_summary():
    return jsonify(get_dashboard_data())

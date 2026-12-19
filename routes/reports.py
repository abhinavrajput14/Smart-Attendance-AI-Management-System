"""
routes/reports.py - Attendance reports and CSV / Excel export endpoints.
"""

from datetime import date

from flask import Blueprint, Response, jsonify, request

from routes.auth import login_required
from services.report_service import build_report, export_csv_bytes, export_excel_bytes


reports_bp = Blueprint("reports", __name__, url_prefix="/api/reports")


def _extract_report_params():
    today_str = date.today().isoformat()
    return {
        "report_type": request.args.get("type", "daily"),
        "start_date": request.args.get("start_date") or today_str,
        "end_date": request.args.get("end_date") or today_str,
        "class_name": request.args.get("class_name", "All"),
        "section": request.args.get("section", "All"),
    }


@reports_bp.get("")
@login_required
def get_reports():
    params = _extract_report_params()
    return jsonify(build_report(**params))


@reports_bp.get("/export/csv")
@login_required
def export_csv():
    params = _extract_report_params()
    report = build_report(**params)
    data = export_csv_bytes(report)
    filename = f"{params['report_type']}_attendance_report_{params['end_date']}.csv"
    return Response(
        data,
        mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@reports_bp.get("/export/excel")
@login_required
def export_excel():
    params = _extract_report_params()
    report = build_report(**params)
    data = export_excel_bytes(report)
    filename = f"{params['report_type']}_attendance_report_{params['end_date']}.xlsx"
    return Response(
        data,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

"""
services/report_service.py - Attendance reports, percentage analytics,
and CSV / Excel (.xlsx via Pandas + OpenPyXL) export generation.
"""

import csv
from datetime import date
from io import BytesIO, StringIO

import pandas as pd

from database import db


def build_report(
    report_type="daily",
    start_date=None,
    end_date=None,
    class_name="All",
    section="All",
):
    """
    Build report columns, rows, and chart breakdown from SQLite records.
    Percentage formula: (Total Present Days / Total Applicable Attendance Days) * 100
    """
    today_str = date.today().isoformat()
    start = start_date or today_str
    end = end_date or today_str

    stu_conds = []
    stu_params = []
    if class_name and class_name != "All":
        stu_conds.append("s.class_name = ?")
        stu_params.append(class_name)
    if section and section != "All":
        stu_conds.append("s.section = ?")
        stu_params.append(section)
    stu_where = f"WHERE {' AND '.join(stu_conds)}" if stu_conds else ""

    # Records inside date range for chart breakdown & daily/weekly/monthly views
    rec_conds = ["a.attendance_date >= ?", "a.attendance_date <= ?"]
    rec_params = [start, end]
    if class_name and class_name != "All":
        rec_conds.append("s.class_name = ?")
        rec_params.append(class_name)
    if section and section != "All":
        rec_conds.append("s.section = ?")
        rec_params.append(section)

    in_range_records = db.query_all(
        f"""
        SELECT a.attendance_id, a.student_id, s.student_name, s.roll_number,
               s.class_name, s.section, a.attendance_date, a.attendance_time,
               a.status, a.attendance_method, a.session_name
        FROM attendance a
        INNER JOIN students s ON a.student_id = s.student_id
        WHERE {' AND '.join(rec_conds)}
        ORDER BY a.attendance_date DESC, a.attendance_time DESC
        """,
        tuple(rec_params),
    )

    status_counts = {"Present": 0, "Manually Verified": 0, "Absent": 0}
    method_counts = {"AI": 0, "Manual": 0}
    for r in in_range_records:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
        method_counts[r["attendance_method"]] = method_counts.get(r["attendance_method"], 0) + 1

    if report_type in ("daily", "weekly", "monthly"):
        titles = {
            "daily": "Daily Attendance Report",
            "weekly": "Weekly Attendance Overview",
            "monthly": "Monthly Attendance Report",
        }
        columns = [
            "Student Name",
            "Roll No.",
            "Class",
            "Section",
            "Date",
            "Time",
            "Status",
            "Method",
            "Session",
        ]
        rows = [
            [
                r["student_name"],
                r["roll_number"],
                r["class_name"],
                r["section"],
                r["attendance_date"],
                r["attendance_time"],
                r["status"],
                r["attendance_method"],
                r["session_name"],
            ]
            for r in in_range_records
        ]
        title = titles[report_type]

    elif report_type in ("student", "class"):
        # Applicable attendance days per class/section = distinct dates with attendance in range
        days_rows = db.query_all(
            """
            SELECT s.class_name, s.section,
                   COUNT(DISTINCT a.attendance_date) AS applicable_days
            FROM attendance a
            INNER JOIN students s ON a.student_id = s.student_id
            WHERE a.attendance_date >= ? AND a.attendance_date <= ?
            GROUP BY s.class_name, s.section
            """,
            (start, end),
        )
        applicable_map = {
            (r["class_name"], r["section"]): int(r["applicable_days"] or 0)
            for r in days_rows
        }

        stu_rows = db.query_all(
            f"""
            SELECT s.student_id, s.student_name, s.roll_number, s.class_name, s.section,
                   COUNT(DISTINCT CASE
                       WHEN a.status IN ('Present', 'Manually Verified')
                            AND a.attendance_date >= ? AND a.attendance_date <= ?
                       THEN a.attendance_date
                       ELSE NULL
                   END) AS present_days
            FROM students s
            LEFT JOIN attendance a ON s.student_id = a.student_id
            {stu_where}
            GROUP BY s.student_id, s.student_name, s.roll_number, s.class_name, s.section
            ORDER BY s.class_name, s.section, s.roll_number
            """,
            tuple([start, end] + stu_params),
        )

        if report_type == "student":
            title = "Student-Wise Attendance Report"
            columns = [
                "Student Name",
                "Roll No.",
                "Class",
                "Section",
                "Present Days",
                "Applicable Days",
                "Absent Days",
                "Attendance %",
            ]
            rows = []
            for r in stu_rows:
                app = applicable_map.get((r["class_name"], r["section"]), 0)
                pres = int(r["present_days"] or 0)
                ab = max(app - pres, 0)
                pct = round((pres / app) * 100, 2) if app > 0 else 0.0
                rows.append([
                    r["student_name"],
                    r["roll_number"],
                    r["class_name"],
                    r["section"],
                    pres,
                    app,
                    ab,
                    f"{pct:.2f}%",
                ])
        else:
            title = "Class-Wise Attendance Report"
            columns = [
                "Class",
                "Section",
                "Students",
                "Present Student-Days",
                "Applicable Student-Days",
                "Average %",
            ]
            grouped = {}
            for r in stu_rows:
                key = (r["class_name"], r["section"])
                g = grouped.setdefault(key, {"count": 0, "pres": 0, "app": 0})
                app = applicable_map.get(key, 0)
                g["count"] += 1
                g["pres"] += int(r["present_days"] or 0)
                g["app"] += app

            rows = []
            for (cls_n, sec_n), g in sorted(grouped.items()):
                pct = round((g["pres"] / g["app"]) * 100, 2) if g["app"] > 0 else 0.0
                rows.append([cls_n, sec_n, g["count"], g["pres"], g["app"], f"{pct:.2f}%"])

    elif report_type == "present":
        title = f"Present Students ({end})"
        columns = ["Student Name", "Roll No.", "Class", "Section", "Time", "Status", "Method"]
        present_rows = [
            r for r in in_range_records
            if r["attendance_date"] == end and r["status"] in ("Present", "Manually Verified")
        ]
        rows = [
            [
                r["student_name"],
                r["roll_number"],
                r["class_name"],
                r["section"],
                r["attendance_time"],
                r["status"],
                r["attendance_method"],
            ]
            for r in present_rows
        ]

    else:
        title = f"Absent Students ({end})"
        columns = ["Student Name", "Roll No.", "Class", "Section", "Contact", "Status"]
        absent_rows = db.query_all(
            f"""
            SELECT s.student_name, s.roll_number, s.class_name, s.section,
                   s.contact_number, COALESCE(a.status, 'Absent / Unmarked') AS current_status
            FROM students s
            LEFT JOIN attendance a
                ON s.student_id = a.student_id
                AND a.attendance_date = ?
                AND a.status IN ('Present', 'Manually Verified')
            {stu_where + ' AND a.attendance_id IS NULL' if stu_where else 'WHERE a.attendance_id IS NULL'}
            ORDER BY s.class_name, s.section, s.roll_number
            """,
            tuple([end] + stu_params),
        )
        rows = [
            [
                r["student_name"],
                r["roll_number"],
                r["class_name"],
                r["section"],
                r["contact_number"] or "-",
                r["current_status"],
            ]
            for r in absent_rows
        ]

    return {
        "title": title,
        "columns": columns,
        "rows": rows,
        "charts": {
            "status_counts": status_counts,
            "method_counts": method_counts,
        },
    }


def export_csv_bytes(report):
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow(report["columns"])
    writer.writerows(report["rows"])
    return buf.getvalue().encode("utf-8-sig")


def export_excel_bytes(report):
    buf = BytesIO()
    df = pd.DataFrame(report["rows"], columns=report["columns"])
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Attendance Report")
    buf.seek(0)
    return buf.getvalue()

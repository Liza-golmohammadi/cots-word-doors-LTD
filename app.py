import json
import os
import tempfile
import uuid

from dotenv import load_dotenv
from flask import Flask, flash, redirect, render_template, request, session, url_for

from compliance_ai import build_checker
from excel_reader import read_schedule


load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "cotswold-dev-secret-change-me")

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
SESSION_STORE: dict[str, dict[str, object]] = {}


def _session_id() -> str:
    if "session_id" not in session:
        session["session_id"] = uuid.uuid4().hex
    return session["session_id"]


def _get_session_value(key: str, default):
    return SESSION_STORE.get(_session_id(), {}).get(key, default)


def _set_session_value(key: str, value) -> None:
    SESSION_STORE.setdefault(_session_id(), {})[key] = value


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/extract", methods=["POST"])
def extract():
    if "schedule" not in request.files:
        flash("No file selected.")
        return redirect(url_for("index"))

    file = request.files["schedule"]
    if file.filename == "":
        flash("No file selected.")
        return redirect(url_for("index"))

    suffix = os.path.splitext(file.filename)[1] or ".xlsx"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        doors = read_schedule(tmp_path)
    except Exception as exc:
        flash(f"Error reading file: {exc}")
        return redirect(url_for("index"))
    finally:
        os.unlink(tmp_path)

    _set_session_value("doors", doors)
    return redirect(url_for("review"))


@app.route("/review")
def review():
    doors = _get_session_value("doors", [])
    if not doors:
        flash("No data to review. Please upload a schedule first.")
        return redirect(url_for("index"))
    return render_template("review.html", doors=doors)


@app.route("/confirm", methods=["POST"])
def confirm():
    doors = _get_session_value("doors", [])
    if not doors:
        flash("Session expired. Please upload again.")
        return redirect(url_for("index"))

    form = request.form
    updated = []
    for i, door in enumerate(doors):
        prefix = f"door_{i}_"
        updated_door = dict(door)
        for field in [
            "door_ref",
            "level",
            "location",
            "fire_rating",
            "door_description",
            "field_of_application",
            "dropseals",
            "lock_and_latch",
            "price",
        ]:
            key = f"{prefix}{field}"
            if key in form:
                updated_door[field] = form[key]
        updated.append(updated_door)

    _set_session_value("doors", updated)
    return redirect(url_for("check"))


@app.route("/check")
def check():
    doors = _get_session_value("doors", [])
    if not doors:
        flash("No data to check. Please upload a schedule first.")
        return redirect(url_for("index"))

    if not os.environ.get("GEMINI_API_KEY"):
        flash("GEMINI_API_KEY not set in .env file.")
        return redirect(url_for("index"))

    try:
        checker = build_checker(model_name=GEMINI_MODEL)
        results = checker.check_doors(doors)
    except Exception as exc:
        flash(f"Gemini compliance check error: {exc}")
        return redirect(url_for("review"))

    _set_session_value("results", results)

    total = len(results)
    red_count = sum(1 for r in results if r.get("status") == "RED")
    amber_count = sum(1 for r in results if r.get("status") == "AMBER")
    green_count = sum(1 for r in results if r.get("status") == "GREEN")
    erp_count = sum(1 for r in results if r.get("erp_ready"))

    return render_template(
        "results.html",
        results=results,
        total=total,
        red_count=red_count,
        amber_count=amber_count,
        green_count=green_count,
        erp_count=erp_count,
    )


@app.route("/download_results")
def download_results():
    results = _get_session_value("results", [])
    response = app.response_class(
        response=json.dumps(results, ensure_ascii=False, indent=2),
        status=200,
        mimetype="application/json",
    )
    response.headers["Content-Disposition"] = "attachment; filename=erp_results.json"
    return response


if __name__ == "__main__":
    app.run(debug=True, port=5000)

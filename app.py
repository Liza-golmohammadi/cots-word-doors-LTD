import json
import os
import re
import tempfile

from dotenv import load_dotenv
from flask import Flask, flash, redirect, render_template, request, session, url_for

import anthropic
from excel_reader import read_schedule

load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "cotswold-dev-secret-change-me")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

COMPLIANCE_SYSTEM = """Act as a human-in-the-loop AI specification checking assistant for Cotswold Doors Ltd.

You will receive a list of door specifications as JSON. For each door, check the following rules and flag issues:

RULES:
- If fire_rating is FD30s or FD60s and field_of_application is empty or missing, flag RED: "No field of application reference — compliance cannot be confirmed"
- If fire_rating is FD30s or FD60s and door_description contains "softwood", flag RED: "Softwood material may not meet fire door requirements — check field of application"
- If fire_rating is FD30s or FD60s and dropseals is empty or "NOR810" is missing, flag AMBER: "Smoke seal not confirmed"
- If dB_rating is present but vision_panel info is empty, flag AMBER: "Acoustic rating specified but no vision panel detail — check glass spec"
- If schedule_size is "*Existing" and survey_SOW is empty, flag AMBER: "Existing opening — no survey dimensions recorded"
- If lock_and_latch is empty or "-", flag AMBER: "No lock/latch specified"
- Otherwise flag GREEN: "No issues found"

Return ONLY a valid JSON array (no markdown fences, no extra text). Each item must have:
- door_ref
- fire_rating
- status (RED / AMBER / GREEN)
- issues (array of issue strings)
- erp_ready (true if status is GREEN, false otherwise)
- human_action (string summarising what the reviewer needs to do, or "None" if GREEN)"""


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

    session["doors"] = doors
    return redirect(url_for("review"))


@app.route("/review")
def review():
    doors = session.get("doors", [])
    if not doors:
        flash("No data to review. Please upload a schedule first.")
        return redirect(url_for("index"))
    return render_template("review.html", doors=doors)


@app.route("/confirm", methods=["POST"])
def confirm():
    doors = session.get("doors", [])
    if not doors:
        flash("Session expired. Please upload again.")
        return redirect(url_for("index"))

    form = request.form
    updated = []
    for i, door in enumerate(doors):
        prefix = f"door_{i}_"
        updated_door = dict(door)
        for field in [
            "door_ref", "level", "location", "fire_rating",
            "door_description", "field_of_application",
            "dropseals", "lock_and_latch", "price",
        ]:
            key = f"{prefix}{field}"
            if key in form:
                updated_door[field] = form[key]
        updated.append(updated_door)

    session["doors"] = updated
    return redirect(url_for("check"))


@app.route("/check")
def check():
    doors = session.get("doors", [])
    if not doors:
        flash("No data to check. Please upload a schedule first.")
        return redirect(url_for("index"))

    if not ANTHROPIC_API_KEY:
        flash("ANTHROPIC_API_KEY not set in .env file.")
        return redirect(url_for("index"))

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    try:
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=8192,
            system=COMPLIANCE_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": json.dumps(doors, ensure_ascii=False, indent=2),
                }
            ],
        )
    except Exception as exc:
        flash(f"Claude API error: {exc}")
        return redirect(url_for("review"))

    raw_text = message.content[0].text if message.content else ""

    # Strip markdown fences if present
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text.strip())
    raw_text = re.sub(r"\s*```$", "", raw_text)

    try:
        results = json.loads(raw_text)
    except json.JSONDecodeError:
        flash(f"Could not parse Claude response as JSON. Raw: {raw_text[:300]}")
        return redirect(url_for("review"))

    door_map = {d["door_ref"]: d for d in doors}
    for r in results:
        original = door_map.get(r.get("door_ref"), {})
        r.setdefault("location", original.get("location", ""))

    session["results"] = results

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
    results = session.get("results", [])
    response = app.response_class(
        response=json.dumps(results, ensure_ascii=False, indent=2),
        status=200,
        mimetype="application/json",
    )
    response.headers["Content-Disposition"] = "attachment; filename=erp_results.json"
    return response


if __name__ == "__main__":
    app.run(debug=True, port=5000)
"""Gemini RAG compliance checks for Cotswold Doors schedules."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


DEFAULT_PDF_NAMES = [
    "strebord-44mm-fd30-exova-bm-trada.pdf",
    "417523-final.pdf",
    "Cotswold_Doors_Client_Project_Pack.pdf",
]

IMPORTANT_FIELDS = [
    "door_ref",
    "door_type",
    "level",
    "location",
    "schedule_size",
    "survey_SOW",
    "survey_SOH",
    "survey_partition",
    "door_description",
    "field_of_application",
    "fire_rating",
    "dB_rating",
    "dropseals",
    "leaf_width",
    "leaf_height",
    "leaf_thickness",
    "handing",
    "lock_and_latch",
    "primary_lock_code",
]

FIELD_LABELS = {
    "door_ref": "Door Ref",
    "door_type": "Door Type",
    "level": "Level",
    "location": "Location",
    "schedule_size": "Schedule Size",
    "survey_SOW": "Survey SOW",
    "survey_SOH": "Survey SOH",
    "survey_partition": "Survey Partition",
    "door_description": "Door Description",
    "field_of_application": "Field of Application Reference",
    "fire_rating": "Fire Rating",
    "dB_rating": "dB Rating",
    "dropseals": "Dropseals",
    "leaf_width": "Leaf Width",
    "leaf_height": "Leaf Height",
    "leaf_thickness": "Leaf Thickness",
    "handing": "Handing",
    "lock_and_latch": "Lock & Latch",
    "primary_lock_code": "Primary Lock Code",
}

STATUS_ORDER = {"GREEN": 0, "AMBER": 1, "RED": 2}


@dataclass(frozen=True)
class DocumentChunk:
    document: str
    page: int
    text: str


def configured_pdf_paths() -> list[Path]:
    """Return compliance PDF paths from env, or the default Downloads files."""
    configured = os.environ.get("COMPLIANCE_PDF_PATHS", "").strip()
    if configured:
        separators = ";" if ";" in configured else ","
        return [Path(part.strip()) for part in configured.split(separators) if part.strip()]
    return [Path.home() / "Downloads" / name for name in DEFAULT_PDF_NAMES]


def validate_pdf_paths(pdf_paths: Sequence[Path]) -> None:
    missing = [str(path) for path in pdf_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Compliance PDF(s) not found. Set COMPLIANCE_PDF_PATHS in .env. Missing: "
            + "; ".join(missing)
        )


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _tokenize(text: str) -> set[str]:
    stopwords = {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "door",
        "doors",
        "doorset",
        "field",
    }
    return {
        token
        for token in re.findall(r"[A-Za-z0-9]+", text.lower())
        if len(token) > 2 and token not in stopwords
    }


def _chunk_words(text: str, max_words: int = 420, overlap: int = 70) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    step = max(max_words - overlap, 1)
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks


def _load_pdf_reader():
    try:
        from pypdf import PdfReader  # type: ignore

        return PdfReader
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install pypdf with: pip install -r requirements.txt") from exc


def load_pdf_chunks(pdf_paths: Sequence[Path]) -> list[DocumentChunk]:
    PdfReader = _load_pdf_reader()
    validate_pdf_paths(pdf_paths)
    chunks: list[DocumentChunk] = []
    for path in pdf_paths:
        reader = PdfReader(str(path))
        for page_index, page in enumerate(reader.pages, start=1):
            text = _clean_text(page.extract_text() or "")
            for chunk in _chunk_words(text):
                chunks.append(DocumentChunk(path.name, page_index, chunk))
    if not chunks:
        raise ValueError("No text could be extracted from the compliance PDFs.")
    return chunks


class SimpleRetriever:
    """Keyword retriever for demo-friendly RAG without a vector database."""

    def __init__(self, chunks: Sequence[DocumentChunk]):
        self._indexed = [(chunk, _tokenize(chunk.text)) for chunk in chunks]

    def retrieve(self, door: dict[str, Any], top_k: int = 3) -> list[tuple[DocumentChunk, int]]:
        query_parts = []
        for field in IMPORTANT_FIELDS:
            value = str(door.get(field, "")).strip()
            if value and value != "-":
                query_parts.append(f"{FIELD_LABELS.get(field, field)} {value}")

        rating = str(door.get("fire_rating", "")).lower()
        if "fd30" in rating:
            query_parts.append("30 minutes fire resistance 44 door assembly")
        elif "fd60" in rating:
            query_parts.append("60 minutes fire resistance 54 door assembly")

        query = _tokenize(" ".join(query_parts))
        scored: list[tuple[DocumentChunk, int]] = []
        for chunk, tokens in self._indexed:
            score = len(query & tokens)
            if "fd30" in rating and "30 minutes fire resistance" in chunk.text.lower():
                score += 5
            if "fd60" in rating and "60 minutes fire resistance" in chunk.text.lower():
                score += 5
            if score:
                scored.append((chunk, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


class GeminiClient:
    def __init__(self, model_name: str = "gemini-2.5-flash"):
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set in .env file.")

        try:
            import google.generativeai as genai  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError("Install google-generativeai with: pip install -r requirements.txt") from exc

        self.model_name = model_name
        genai.configure(api_key=api_key)
        self._model = genai.GenerativeModel(
            model_name,
            generation_config={"response_mime_type": "application/json"},
        )

    def generate_json(self, prompt: str) -> tuple[Any, str]:
        response = self._model.generate_content(prompt)
        text = getattr(response, "text", "") or ""
        return _extract_json(text), text


def _extract_json(text: str) -> Any:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\[.*\]|\{.*\})", cleaned, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(1))


def _compact_door(door: dict[str, Any]) -> dict[str, Any]:
    compact = {}
    for field in IMPORTANT_FIELDS:
        value = str(door.get(field, "")).strip()
        if value:
            compact[field] = {"label": FIELD_LABELS.get(field, field), "value": value}
    return compact


def _build_prompt(door_contexts: list[dict[str, Any]]) -> str:
    return f"""
You are checking Cotswold Doors schedule rows against supplied compliance PDF evidence.

Rules:
- Use only the evidence snippets supplied for each door.
- Return JSON only, with no markdown.
- For each door, use status "GREEN" if it is supported, "RED" if it conflicts or must be fixed, and "AMBER" if evidence is missing or unclear.
- Treat "TBC", "#VALUE!", "unknown", blank required values, or malformed schedule formulas as RED because a human must correct them.
- Metadata fields such as door_ref, level, and location can be GREEN if present.
- Include short issue text suitable for the UI.
- Include evidence refs like "[D0.34-1]" when possible.
- Keep human_action specific and practical.

Return an array. Each item must have this shape:
{{
  "door_ref": "string",
  "fire_rating": "string",
  "status": "RED|AMBER|GREEN",
  "issues": ["short issue"],
  "field_checks": [
    {{
      "field": "snake_case_field_key",
      "label": "Human label",
      "value": "field value",
      "status": "RED|AMBER|GREEN",
      "reason": "short reason",
      "evidence_refs": ["[D0.34-1]"]
    }}
  ],
  "erp_ready": false,
  "human_action": "what reviewer should do, or None"
}}

Door contexts:
{json.dumps(door_contexts, ensure_ascii=False, indent=2)}
""".strip()


def _normalise_status(value: Any) -> str:
    status = str(value or "AMBER").upper()
    return status if status in STATUS_ORDER else "AMBER"


def _result_from_model_item(item: dict[str, Any], original: dict[str, Any]) -> dict[str, Any]:
    field_checks = []
    for check in item.get("field_checks", []) or []:
        field = str(check.get("field", "")).strip()
        field_checks.append(
            {
                "field": field,
                "label": check.get("label") or FIELD_LABELS.get(field, field),
                "value": str(check.get("value", original.get(field, ""))),
                "status": _normalise_status(check.get("status")),
                "reason": str(check.get("reason", "")),
                "evidence_refs": check.get("evidence_refs", []) or [],
            }
        )

    issues = [str(issue) for issue in item.get("issues", []) if str(issue).strip()]
    if not issues:
        issues = [
            f"{check['label']}: {check['reason']}"
            for check in field_checks
            if check["status"] != "GREEN" and check["reason"]
        ]

    status = _normalise_status(item.get("status"))
    if field_checks:
        status = max((check["status"] for check in field_checks), key=lambda s: STATUS_ORDER[s])

    return {
        "door_ref": str(item.get("door_ref") or original.get("door_ref", "")),
        "location": original.get("location", ""),
        "fire_rating": str(item.get("fire_rating") or original.get("fire_rating", "")),
        "status": status,
        "issues": issues,
        "field_checks": field_checks,
        "erp_ready": bool(item.get("erp_ready")) and status == "GREEN",
        "human_action": str(
            item.get("human_action") or ("None" if status == "GREEN" else "Review flagged fields")
        ),
    }


class ComplianceRagChecker:
    def __init__(self, pdf_paths: Sequence[Path], model_name: str = "gemini-2.5-flash"):
        self.retriever = SimpleRetriever(load_pdf_chunks(pdf_paths))
        self.gemini = GeminiClient(model_name)
        self.batch_size = int(os.environ.get("GEMINI_BATCH_SIZE", "12"))

    def check_doors(self, doors: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for start in range(0, len(doors), self.batch_size):
            batch = list(doors[start : start + self.batch_size])
            results.extend(self._check_batch(batch))
        return results

    def _check_batch(self, doors: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        contexts = []
        for door in doors:
            evidence = []
            for index, (chunk, score) in enumerate(self.retriever.retrieve(door), start=1):
                ref = f"[{door.get('door_ref', 'door')}-{index}]"
                evidence.append(
                    {
                        "ref": ref,
                        "document": chunk.document,
                        "page": chunk.page,
                        "score": score,
                        "text": chunk.text[:900],
                    }
                )
            contexts.append({"door": _compact_door(door), "evidence": evidence})

        parsed, _raw = self.gemini.generate_json(_build_prompt(contexts))
        if isinstance(parsed, dict):
            parsed = parsed.get("results", [])
        if not isinstance(parsed, list):
            raise ValueError("Gemini response was not a JSON array.")

        originals = {str(door.get("door_ref", "")): door for door in doors}
        results: list[dict[str, Any]] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            original = originals.get(str(item.get("door_ref", "")), {})
            results.append(_result_from_model_item(item, original))
        return results


def build_checker(model_name: str = "gemini-2.5-flash") -> ComplianceRagChecker:
    return ComplianceRagChecker(configured_pdf_paths(), model_name=model_name)

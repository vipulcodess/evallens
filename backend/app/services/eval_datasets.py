"""Parsers for importing golden evaluation datasets from JSON, JSONL, and CSV files."""

import csv
import io
import json
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.models.eval_dataset import EvalDatasetCreateRequest


class UnsupportedDatasetFormatError(Exception):
    """Raised when an uploaded golden dataset file uses an unsupported extension."""


class EvalDatasetParseError(Exception):
    """Raised when an uploaded golden dataset file cannot be parsed or validated."""


def _split_delimited_values(raw: str | None) -> list[str]:
    """Parse list-like CSV cells encoded as JSON arrays or semicolon/pipe/comma lists."""
    if raw is None:
        return []
    cleaned = raw.strip()
    if not cleaned:
        return []
    if cleaned.startswith("["):
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise EvalDatasetParseError(f"Invalid JSON array in CSV cell: {exc}") from exc
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            raise EvalDatasetParseError("JSON array cells in CSV must be lists of strings.")
        return parsed
    return [part.strip() for part in re.split(r"[;|,]", cleaned) if part.strip()]


def _parse_json_payload(
    text: str,
    *,
    default_name: str,
    default_description: str,
    default_corpus_id: str,
) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise EvalDatasetParseError(f"Invalid JSON dataset payload: {exc}") from exc

    if isinstance(parsed, list):
        return {
            "name": default_name,
            "description": default_description,
            "corpus_id": default_corpus_id,
            "cases": parsed,
        }

    if isinstance(parsed, dict):
        if "cases" not in parsed or not isinstance(parsed["cases"], list):
            raise EvalDatasetParseError("JSON dataset object must contain a 'cases' array.")
        payload: dict[str, Any] = dict(parsed)
        payload["name"] = (
            default_name
            if not isinstance(payload.get("name"), str) or not str(payload["name"]).strip()
            else payload["name"]
        )
        if not isinstance(payload.get("description"), str):
            payload["description"] = default_description
        if not isinstance(payload.get("corpus_id"), str) or not str(payload["corpus_id"]).strip():
            payload["corpus_id"] = default_corpus_id
        return payload

    raise EvalDatasetParseError("JSON dataset must be either an object with 'cases' or an array.")


def _parse_jsonl_payload(
    text: str,
    *,
    default_name: str,
    default_description: str,
    default_corpus_id: str,
) -> dict[str, Any]:
    cases: list[Any] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise EvalDatasetParseError(f"Invalid JSON on line {line_no}: {exc}") from exc
        if not isinstance(item, dict):
            raise EvalDatasetParseError(f"Line {line_no} must be a JSON object.")
        cases.append(item)

    return {
        "name": default_name,
        "description": default_description,
        "corpus_id": default_corpus_id,
        "cases": cases,
    }


def _parse_csv_payload(
    text: str,
    *,
    default_name: str,
    default_description: str,
    default_corpus_id: str,
) -> dict[str, Any]:
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise EvalDatasetParseError("CSV file is missing a header row.")

    normalized_headers = {h.strip() for h in reader.fieldnames if h}
    if "question" not in normalized_headers or "expected_answer" not in normalized_headers:
        raise EvalDatasetParseError(
            "CSV dataset must include 'question' and 'expected_answer' columns."
        )

    cases: list[dict[str, Any]] = []
    for row in reader:
        normalized_row = {
            (key.strip() if key else ""): (val if val is not None else "")
            for key, val in row.items()
        }
        chunk_raw = (
            normalized_row.get("expected_source_chunk_ids")
            or normalized_row.get("expected_chunk_ids")
            or ""
        )
        cases.append(
            {
                "id": normalized_row.get("id") or None,
                "question": normalized_row.get("question", ""),
                "expected_answer": normalized_row.get("expected_answer", ""),
                "expected_source_chunk_ids": _split_delimited_values(chunk_raw),
                "tags": _split_delimited_values(normalized_row.get("tags")),
                "notes": normalized_row.get("notes", ""),
            }
        )

    return {
        "name": default_name,
        "description": default_description,
        "corpus_id": default_corpus_id,
        "cases": cases,
    }


def parse_eval_dataset_bytes(
    raw_bytes: bytes,
    *,
    filename: str,
    name_override: str | None = None,
    description_override: str | None = None,
    corpus_id_override: str | None = None,
) -> EvalDatasetCreateRequest:
    """Parse and validate a golden eval dataset uploaded as JSON, JSONL, or CSV."""
    suffix = Path(filename).suffix.lower()
    if suffix not in {".json", ".jsonl", ".csv"}:
        raise UnsupportedDatasetFormatError(
            f"Unsupported dataset format '{suffix or 'unknown'}'. Expected .json, .jsonl, or .csv."
        )

    if not raw_bytes.strip():
        raise EvalDatasetParseError("Uploaded dataset file is empty.")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise EvalDatasetParseError("Dataset file must be valid UTF-8 text.") from exc

    fallback_name = Path(filename).stem.strip() or "Imported Golden Dataset"
    clean_name_override = name_override.strip() if name_override and name_override.strip() else None
    clean_desc_override = (
        description_override.strip()
        if description_override and description_override.strip()
        else None
    )
    clean_corpus_override = (
        corpus_id_override.strip() if corpus_id_override and corpus_id_override.strip() else None
    )

    if suffix == ".json":
        payload = _parse_json_payload(
            text,
            default_name=clean_name_override or fallback_name,
            default_description=clean_desc_override or "",
            default_corpus_id=clean_corpus_override or "default",
        )
    elif suffix == ".jsonl":
        payload = _parse_jsonl_payload(
            text,
            default_name=clean_name_override or fallback_name,
            default_description=clean_desc_override or "",
            default_corpus_id=clean_corpus_override or "default",
        )
    else:
        payload = _parse_csv_payload(
            text,
            default_name=clean_name_override or fallback_name,
            default_description=clean_desc_override or "",
            default_corpus_id=clean_corpus_override or "default",
        )

    if clean_name_override is not None:
        payload["name"] = clean_name_override
    if clean_desc_override is not None:
        payload["description"] = clean_desc_override
    if clean_corpus_override is not None:
        payload["corpus_id"] = clean_corpus_override

    try:
        validated = EvalDatasetCreateRequest.model_validate(payload)
    except ValidationError as exc:
        raise EvalDatasetParseError(str(exc)) from exc

    if not validated.cases:
        raise EvalDatasetParseError("Dataset file must contain at least one evaluation case.")

    return validated

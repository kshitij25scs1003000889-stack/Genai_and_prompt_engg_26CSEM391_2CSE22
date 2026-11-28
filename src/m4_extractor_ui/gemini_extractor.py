"""Module 4 (Member 4): Gemini 2.5 Flash Structured Document Extractor with SHA-256 Disk Cache & Offline Fallback."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel
from pypdf import PdfReader

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None

from src.config import (
    DEFAULT_GEMINI_MODEL_ID,
    GEMINI_TEMPERATURE,
    M1_PDF_MANIFEST_PARQUET,
    M1_SYNTHETIC_PDF_DIR,
    M4_ARTIFACTS_DIR,
    PROJECT_ROOT,
    ensure_directories,
)
from src.schemas import ExtractedStatement

MOCK_CACHE_JSON: Path = M4_ARTIFACTS_DIR / "mock_extractions_cache.json"

EXTRACTION_SYSTEM_PROMPT: str = (
    "You are a precise financial table extractor. Extract the printed values from this "
    "6-month credit card statement into the exact JSON schema. "
    "Extract ONLY the printed numbers and status text: account_id, credit_limit_ntd, "
    "borrower_profile (SEX, EDUCATION, MARRIAGE, AGE integer codes), and the 6 monthly "
    "billing rows (2005-04 through 2005-09). Never estimate risk or invent missing values."
)


class _GeminiBorrowerProfile(BaseModel):
    SEX: int
    EDUCATION: int
    MARRIAGE: int
    AGE: int


class _GeminiMonthRow(BaseModel):
    statement_month: str
    activity_status: Literal[
        "NO_CONSUMPTION",
        "PAID_IN_FULL",
        "REVOLVING_MIN_MET",
        "PAST_DUE",
    ]
    months_past_due: int
    billed_amount_ntd: float
    payment_received_ntd: float


class _GeminiStatementSchema(BaseModel):
    account_id: int
    credit_limit_ntd: float
    borrower_profile: _GeminiBorrowerProfile
    monthly_rows: list[_GeminiMonthRow]


def compute_bytes_sha256(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def get_valid_gemini_api_key(explicit_key: str | None = None) -> str | None:
    if "PYTEST_CURRENT_TEST" in os.environ:
        return None
    if load_dotenv is not None:
        env_path = PROJECT_ROOT / ".env"
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=True)
    candidate = explicit_key if explicit_key is not None else os.getenv("GEMINI_API_KEY", "")
    clean_key = candidate.strip()
    if not clean_key or clean_key.lower().startswith("your_gemini_api_key"):
        return None
    return clean_key


def build_or_load_offline_cache(
    manifest_path: Path = M1_PDF_MANIFEST_PARQUET,
    pdf_dir: Path = M1_SYNTHETIC_PDF_DIR,
    cache_path: Path = MOCK_CACHE_JSON,
) -> dict[str, dict[str, Any]]:
    ensure_directories()
    cache_data: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        try:
            cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache_data = {}
    if manifest_path.exists():
        manifest_df = pd.read_parquet(manifest_path)
        updated = False
        for _, row in manifest_df.iterrows():
            pdf_file = pdf_dir / str(row["pdf_filename"])
            if pdf_file.exists():
                sha_key = compute_bytes_sha256(pdf_file.read_bytes())
                if sha_key not in cache_data:
                    cache_data[sha_key] = {
                        "source": "pre_cached_manifest_fallback",
                        "pdf_filename": str(row["pdf_filename"]),
                        "statement": json.loads(str(row["ground_truth_statement_json"])),
                    }
                    updated = True
        if updated or not cache_path.exists():
            cache_path.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
    return cache_data


def _parse_synthetic_pdf_locally(file_bytes: bytes) -> ExtractedStatement | None:
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        if not reader.pages:
            return None
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        acct_match = re.search(r"Account ID:\s*(\d+)", text)
        limit_match = re.search(r"Credit Limit \(NT\$\):\s*([\d,]+\.\d{2})", text)
        sex_match = re.search(r"Sex Code:\s*(\d)", text)
        edu_match = re.search(r"Education Code:\s*(\d)", text)
        mar_match = re.search(r"Marriage Code:\s*(\d)", text)
        age_match = re.search(r"Applicant Age \(Years\):\s*(\d+)", text)
        if not limit_match:
            return None
        row_pattern = re.compile(
            r"(2005-0[4-9])\s+Month\s+[1-6]\s+"
            r"(NO_CONSUMPTION|PAID_IN_FULL|REVOLVING_MIN_MET|PAST_DUE)\s+"
            r"(\d+)\s+([-\d,]+\.\d{2})\s+([\d,]+\.\d{2})"
        )
        monthly_rows = [
            {
                "statement_month": m.group(1),
                "activity_status": m.group(2),
                "months_past_due": int(m.group(3)),
                "billed_amount_ntd": float(m.group(4).replace(",", "")),
                "payment_received_ntd": float(m.group(5).replace(",", "")),
            }
            for m in row_pattern.finditer(text)
        ]
        if len(monthly_rows) != 6:
            return None
        return ExtractedStatement(
            account_id=int(acct_match.group(1)) if acct_match else 0,
            credit_limit_ntd=float(limit_match.group(1).replace(",", "")),
            borrower_profile={
                "SEX": int(sex_match.group(1)) if sex_match else 2,
                "EDUCATION": int(edu_match.group(1)) if edu_match else 2,
                "MARRIAGE": int(mar_match.group(1)) if mar_match else 2,
                "AGE": int(age_match.group(1)) if age_match else 30,
            },
            monthly_rows=monthly_rows,
        )
    except Exception:
        return None


def extract_statement_via_gemini(
    file_bytes: bytes,
    mime_type: str = "application/pdf",
    api_key: str | None = None,
    model_id: str = DEFAULT_GEMINI_MODEL_ID,
    use_cache: bool = True,
    max_retries: int = 3,
) -> tuple[ExtractedStatement, str]:
    sha_key = compute_bytes_sha256(file_bytes)
    cache_data = build_or_load_offline_cache()

    if use_cache and sha_key in cache_data:
        entry = cache_data[sha_key]
        if entry.get("source") == "live_gemini_cached":
            return ExtractedStatement(**entry["statement"]), "cached_gemini_hit"

    valid_key = get_valid_gemini_api_key(api_key)
    if valid_key is not None and genai is not None and genai_types is not None:
        model_id = os.getenv('GEMINI_MODEL_ID', model_id).strip() or model_id
        client = genai.Client(api_key=valid_key, http_options=genai_types.HttpOptions(timeout=20000))
        for attempt in range(max_retries):
            try:
                part = genai_types.Part.from_bytes(data=file_bytes, mime_type=mime_type)
                config = genai_types.GenerateContentConfig(
                    temperature=GEMINI_TEMPERATURE,
                    response_mime_type="application/json",
                    response_schema=_GeminiStatementSchema,
                    system_instruction=EXTRACTION_SYSTEM_PROMPT,
                )
                response = client.models.generate_content(
                    model=model_id,
                    contents=[part, "Extract the 6-month credit card statement into JSON."],
                    config=config,
                )
                parsed_dict = json.loads(response.text or "")
                validated = ExtractedStatement(**parsed_dict)
                cache_data[sha_key] = {
                    "source": "live_gemini_cached",
                    "model_id": model_id,
                    "statement": validated.model_dump()
                    if hasattr(validated, "model_dump")
                    else validated.dict(),
                }
                MOCK_CACHE_JSON.write_text(
                    json.dumps(cache_data, indent=2), encoding="utf-8"
                )
                return validated, f"live_gemini ({model_id})"
            except Exception as exc:
                err_str = str(exc)
                print(f"[M4 Gemini Extractor] Attempt {attempt + 1} error: {err_str}")
                if attempt < max_retries - 1 and ("429" in err_str or "503" in err_str):
                    time.sleep(4.5 * (2**attempt))
                    continue
                break

    if sha_key in cache_data:
        return (
            ExtractedStatement(**cache_data[sha_key]["statement"]),
            "offline_cache_fallback",
        )

    local_parsed = _parse_synthetic_pdf_locally(file_bytes)
    if local_parsed is not None:
        return local_parsed, "offline_pypdf_fallback"

    raise RuntimeError(
        "Could not extract statement: no active GEMINI_API_KEY configured and file is not "
        "in the offline synthetic PDF cache."
    )

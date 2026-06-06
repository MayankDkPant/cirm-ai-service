import json
import logging
import os
import re
import time
import uuid
from typing import Optional

import requests
from pydantic import ValidationError

from override_engine import default_engine
from prompt_loader import load_prompt, render_prompt
from validator import ClassificationResponse

logger = logging.getLogger("cxp.classifier")

# ---------------------------------------------------------------------------
# Configuration — externalised so Docker Compose can override without a rebuild
# ---------------------------------------------------------------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
MODEL = os.getenv("OLLAMA_MODEL", "llama3:8b")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "10"))

# PROMPT_VERSION drives which file under prompts/ is loaded at startup.
# Change this env var (or update its default) when deploying a new prompt.
# The version is logged with every classification so you can filter logs
# by prompt revision in any log aggregator.
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "civic_classifier_v2")

# Load the prompt template at module import time so a missing file causes
# an immediate startup failure rather than a silent runtime degradation.
SYSTEM_PROMPT = load_prompt(PROMPT_VERSION)

# ---------------------------------------------------------------------------
# Error categories
# Typed string constants kept simple so they are always JSON-serialisable.
# ---------------------------------------------------------------------------
class ErrorCategory:
    OLLAMA_CONNECTION_ERROR = "OLLAMA_CONNECTION_ERROR"
    MODEL_TIMEOUT = "MODEL_TIMEOUT"
    JSON_PARSE_ERROR = "JSON_PARSE_ERROR"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    PROMPT_INJECTION_ERROR = "PROMPT_INJECTION_ERROR"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"


# Base fields for the safe fallback response.
# request_id, classified_by, and latency_ms are injected dynamically.
_FALLBACK_BASE = {
    "type": "COMPLAINT",
    "category": "OTHER",
    "priority": "MEDIUM",
    "confidence": 0.5,
}


# ---------------------------------------------------------------------------
# Input sanitization (business logic unchanged)
# ---------------------------------------------------------------------------
def sanitize_input(text: str) -> str:
    return text.strip()[:1000]


# ---------------------------------------------------------------------------
# Ollama LLM call (business logic unchanged)
# ---------------------------------------------------------------------------
def call_ollama(prompt: str) -> str:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "top_p": 0.1,
            "num_predict": 200,
        },
    }
    response = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT)
    response.raise_for_status()
    return response.json()["response"]


# ---------------------------------------------------------------------------
# JSON extraction (business logic unchanged)
# ---------------------------------------------------------------------------
def extract_json(text: str) -> dict:
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in LLM response")
    return json.loads(match.group())


# ---------------------------------------------------------------------------
# Override layer — delegates to the rule engine in override_engine.py
# ---------------------------------------------------------------------------
def apply_overrides(text: str, validated: ClassificationResponse) -> tuple[ClassificationResponse, list[dict]]:
    """
    Apply deterministic override rules to the validated LLM classification.

    Uses ``override_engine.default_engine`` which compiles all rules once at
    startup. Returns the (possibly mutated) response together with a list of
    applied-override dicts for caller logging — keeping observability in the
    classify() function where request_id is available.

    Returns
    -------
    tuple[ClassificationResponse, list[dict]]
        The updated response and a list of override records (may be empty).
    """
    decision = default_engine.evaluate(text)
    overrides_applied: list[dict] = []

    if decision.category_override:
        c = decision.category_override
        if validated.category != c.target_value:
            overrides_applied.append({
                "field": "category",
                "from": validated.category,
                "to": c.target_value,
                "rule_id": c.rule_id,
                "matched_keyword": c.matched_keyword,
                "rule_priority": c.rule_priority,
                "reason": c.override_reason,
            })
        validated.category = c.target_value

    if decision.priority_override:
        p = decision.priority_override
        if validated.priority != p.target_value:
            overrides_applied.append({
                "field": "priority",
                "from": validated.priority,
                "to": p.target_value,
                "rule_id": p.rule_id,
                "matched_keyword": p.matched_keyword,
                "rule_priority": p.rule_priority,
                "reason": p.override_reason,
            })
        validated.priority = p.target_value

    return validated, overrides_applied


# ---------------------------------------------------------------------------
# Error categorisation
# ---------------------------------------------------------------------------
def _categorize_error(exc: Exception) -> str:
    if isinstance(exc, requests.exceptions.ConnectionError):
        return ErrorCategory.OLLAMA_CONNECTION_ERROR
    if isinstance(exc, requests.exceptions.Timeout):
        return ErrorCategory.MODEL_TIMEOUT
    # JSONDecodeError is a subclass of ValueError; both map to parse failure.
    if isinstance(exc, (json.JSONDecodeError, ValueError)):
        return ErrorCategory.JSON_PARSE_ERROR
    if isinstance(exc, ValidationError):
        return ErrorCategory.VALIDATION_ERROR
    return ErrorCategory.UNKNOWN_ERROR


# ---------------------------------------------------------------------------
# Main classification entry point
# ---------------------------------------------------------------------------
def classify(text: str, request_id: Optional[str] = None) -> dict:
    """
    Classify a civic service request.

    Returns a dict containing the classification fields plus observability
    metadata: request_id, classified_by, and latency_ms.
    The caller (FastAPI) passes request_id so the same UUID appears in
    both the HTTP response and the structured log entry.
    """
    request_id = request_id or str(uuid.uuid4())
    total_start = time.perf_counter()

    # Pipeline state — captured here so the error handler can log whatever
    # was collected before the failure point.
    raw_llm_output: Optional[str] = None
    extracted_json_data: Optional[dict] = None
    ollama_latency_ms: float = 0.0
    parse_latency_ms: float = 0.0

    try:
        clean_text = sanitize_input(text)

        full_prompt = render_prompt(SYSTEM_PROMPT, clean_text)

        # --- LLM inference ---
        t0 = time.perf_counter()
        raw_llm_output = call_ollama(full_prompt)
        ollama_latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        # --- JSON extraction ---
        t1 = time.perf_counter()
        extracted_json_data = extract_json(raw_llm_output)
        parse_latency_ms = round((time.perf_counter() - t1) * 1000, 2)

        # --- Pydantic validation ---
        validated = ClassificationResponse(**extracted_json_data)

        # --- Confidence gate (business rule unchanged) ---
        if validated.confidence < 0.6:
            validated.category = "OTHER"

        # --- Deterministic override layer ---
        validated, overrides_applied = apply_overrides(clean_text, validated)

        total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)

        logger.info({
            "event": "classification_success",
            "request_id": request_id,
            "model": MODEL,
            "prompt_version": PROMPT_VERSION,
            "input_text": clean_text,
            "raw_llm_output": raw_llm_output,
            "extracted_json": extracted_json_data,
            "overrides_applied": overrides_applied,
            "classified_by": "llm",
            "result": validated.model_dump(),
            "latency": {
                "total_ms": total_latency_ms,
                "ollama_ms": ollama_latency_ms,
                "parse_ms": parse_latency_ms,
            },
        })

        return {
            **validated.model_dump(),
            "request_id": request_id,
            "classified_by": "llm",
            "latency_ms": total_latency_ms,
        }

    except Exception as exc:
        error_category = _categorize_error(exc)
        total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)

        logger.error({
            "event": "classification_error",
            "request_id": request_id,
            "model": MODEL,
            "prompt_version": PROMPT_VERSION,
            "error_type": error_category,
            "error_message": str(exc),
            "raw_llm_output": raw_llm_output,
            "extracted_json": extracted_json_data,
            "classified_by": "fallback",
            "latency": {
                "total_ms": total_latency_ms,
                "ollama_ms": ollama_latency_ms,
                "parse_ms": parse_latency_ms,
            },
        })

        return {
            **_FALLBACK_BASE,
            "request_id": request_id,
            "classified_by": "fallback",
            "latency_ms": total_latency_ms,
        }

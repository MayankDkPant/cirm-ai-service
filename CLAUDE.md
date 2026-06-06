# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CIRM AI Classification Service — a civic service request classification microservice. Accepts raw complaint text and classifies it into type, category, priority, and confidence for routing to government departments.

## Running the Service

Ollama must be running before starting the API:

```bash
# Terminal 1
ollama serve

# Terminal 2
python -m fastapi dev main.py
# Runs at http://localhost:8000
```

Test classification:
```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "There is a pothole on Main Street"}'
```

## Docker

```bash
docker build -t ai-service .
docker run -p 8000:8000 ai-service
# Note: Ollama must be reachable from inside the container at localhost:11434
```

## Dependencies

```bash
pip install -r requirements.txt
```

## Architecture

```
POST /classify → classify() → sanitize_input() → call_ollama() → extract_json() → ClassificationResponse (Pydantic) → apply_overrides() → dict
```

- **main.py**: FastAPI app with `/health` and `/classify` endpoints only
- **classifier.py**: All classification logic — Ollama call, JSON extraction, override rules
- **validator.py**: Pydantic schema (`ClassificationResponse`) enforcing valid enum values and confidence range

### Classification pipeline (in order)

1. Input sanitized: stripped and truncated to 1000 chars
2. System prompt + text sent to Ollama (`llama3:8b`, `temperature=0`)
3. JSON extracted from raw LLM output via regex (`extract_json`)
4. Pydantic validates structure and field values
5. Confidence < 0.6 forces `category = "OTHER"`
6. Deterministic keyword overrides applied for both category and priority
7. Any exception returns a hardcoded safe fallback

### Override system

`apply_overrides()` runs keyword matching on the original input text after LLM classification. Category and priority can both be overridden by keyword rules — category overrides are in `override_department()`, priority overrides are in `override_priority()`. Duration-based priority escalation (≥4 days → HIGH) is handled by regex in `override_priority()`.

## Critical Constraints

- **Enum values are strict**: `type`, `category`, and `priority` must match the `Literal` types in `validator.py` exactly. Changing them requires updating the system prompt in `classifier.py`, the `Literal` types in `validator.py`, and the keyword lists in the override functions.
- **Do not change `temperature`** away from 0 without testing — deterministic output is required for consistent JSON parsing.
- **Do not modify the system prompt format** — `extract_json()` relies on the LLM outputting a bare JSON object with no markdown.
- **Do not change `sanitize_input()`** without impact analysis — it affects every request.
- The `type` field defaults to `"COMPLAINT"` in the schema; the LLM does set it, but the Pydantic default is `"COMPLAINT"`.
- All failures in `classify()` are caught silently and return the hardcoded fallback — this is intentional for production stability.

## Adding a New Category

1. Add the value to the `Literal` type in `validator.py`
2. Add it to the enum list in the system prompt in `classifier.py`
3. Add keyword rules to `override_department()` if deterministic routing is needed
4. Test with Ollama to confirm the model recognizes the new value

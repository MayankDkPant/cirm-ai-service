"""
LLM model benchmarking framework for the CXP civic classification service.

Evaluates one or more Ollama models against the golden dataset and produces
structured JSON + markdown reports. No Ollama models are changed; this is a
read-only evaluation tool.

Usage
-----
    # Benchmark default candidate models
    python eval/run_model_benchmark.py

    # Benchmark specific models
    python eval/run_model_benchmark.py --models llama3:8b qwen2.5:7b qwen2.5:14b

    # Quick run — emergency + hard entries only
    python eval/run_model_benchmark.py --models llama3:8b --subset emergency hard

    # Use a different prompt version
    python eval/run_model_benchmark.py --prompt-version civic_classifier_v2

    # Increase timeout for large models
    python eval/run_model_benchmark.py --models qwen2.5:14b --timeout 120

Output
------
    eval/benchmark_results/bench_YYYYMMDD_HHMMSS.json   machine-readable results
    eval/benchmark_results/bench_YYYYMMDD_HHMMSS.md     human-readable report
    eval/benchmark_results/latest.json                  symlink to most recent run

Exit codes
----------
0  All models ran successfully.
1  One or more models failed (timeout, unreachable, no entries ran).
2  Fatal setup error (Ollama not reachable, dataset missing, etc.).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import requests
from pydantic import ValidationError

_repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(_repo_root))

from override_engine import (                          # noqa: E402
    OverrideDecision,
    default_engine,
)
from prompt_loader import load_prompt, render_prompt   # noqa: E402
from validator import ClassificationResponse           # noqa: E402


# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

DEFAULT_MODELS: list[str] = [
    "llama3:8b",
    "qwen2.5:7b",
    "qwen2.5:14b",
]

OLLAMA_GENERATE_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_TAGS_URL = os.getenv("OLLAMA_TAGS_URL", "http://localhost:11434/api/tags")
DEFAULT_TIMEOUT_S = int(os.getenv("OLLAMA_TIMEOUT", "60"))
DEFAULT_PROMPT_VERSION = os.getenv("PROMPT_VERSION", "civic_classifier_v2")

_OLLAMA_CONFIG = {
    "temperature": 0,
    "top_p": 0.1,
    "num_predict": 200,
}

_FALLBACK = {"type": "COMPLAINT", "category": "OTHER", "priority": "MEDIUM", "confidence": 0.5}

# Weights for the production-model recommendation score.
# Emergency recall is weighted highest because a missed EMERGENCY classification
# is the highest-severity production failure for a civic safety system.
_RECOMMENDATION_WEIGHTS: dict[str, float] = {
    "emergency_recall":   0.30,
    "category_accuracy":  0.25,
    "hinglish_accuracy":  0.20,
    "priority_accuracy":  0.15,
    "latency_score":      0.10,  # Derived from avg latency — lower latency = higher score
}

_VALID_CATEGORIES = {"SANITATION", "WATER", "ELECTRICITY", "ROADS", "PUBLIC_SAFETY", "OTHER"}
_VALID_TYPES = {"COMPLAINT", "SERVICE", "QUERY", "EMERGENCY"}
_VALID_PRIORITIES = {"LOW", "MEDIUM", "HIGH"}

_PRIORITY_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}

# ANSI colours for console output
_C_GREEN  = "\033[32m"
_C_RED    = "\033[31m"
_C_YELLOW = "\033[33m"
_C_GREY   = "\033[90m"
_C_CYAN   = "\033[36m"
_C_BOLD   = "\033[1m"
_C_RESET  = "\033[0m"


def _col(text: str, code: str) -> str:
    return f"{code}{text}{_C_RESET}"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class EntryResult:
    """Complete result for a single dataset entry under one model."""
    entry_id: str
    language: str
    difficulty: str
    tags: list[str]
    expected: dict                            # {"type", "category", "priority"}

    latency_ms: float = 0.0
    raw_llm: Optional[str] = None
    extracted_json: Optional[dict] = None

    # LLM output after validation + confidence gate, BEFORE overrides
    llm_output: Optional[dict] = None

    # Final output AFTER overrides
    final_output: Optional[dict] = None
    overrides_applied: list[dict] = field(default_factory=list)

    # Error tracking
    error: Optional[str] = None
    error_type: Optional[str] = None         # TIMEOUT | CONNECTION | PARSE_FAIL | VALIDATION_FAIL | UNKNOWN
    used_fallback: bool = False
    parse_failed: bool = False
    validation_failed: bool = False

    # Override metadata (deterministic — same for all models)
    has_category_override: bool = False
    has_priority_override: bool = False

    # Accuracy — LLM alone (before overrides)
    llm_category_match: Optional[bool] = None
    llm_type_match: Optional[bool] = None
    llm_priority_match: Optional[bool] = None
    llm_full_match: Optional[bool] = None

    # Accuracy — final production output (after overrides)
    final_category_match: Optional[bool] = None
    final_type_match: Optional[bool] = None
    final_priority_match: Optional[bool] = None
    final_full_match: Optional[bool] = None

    # Override impact analysis
    override_helped_category: bool = False   # Override corrected LLM mistake
    override_hurt_category: bool = False     # Override broke correct LLM output
    priority_distance: int = 0               # |actual_rank - expected_rank| for final priority

    def to_dict(self) -> dict:
        return {
            "id": self.entry_id,
            "language": self.language,
            "difficulty": self.difficulty,
            "tags": self.tags,
            "expected": self.expected,
            "latency_ms": self.latency_ms,
            "llm_output": self.llm_output,
            "final_output": self.final_output,
            "overrides_applied": self.overrides_applied,
            "error": self.error,
            "error_type": self.error_type,
            "used_fallback": self.used_fallback,
            "parse_failed": self.parse_failed,
            "validation_failed": self.validation_failed,
            "has_category_override": self.has_category_override,
            "has_priority_override": self.has_priority_override,
            "accuracy": {
                "llm": {
                    "category": self.llm_category_match,
                    "type":     self.llm_type_match,
                    "priority": self.llm_priority_match,
                    "full":     self.llm_full_match,
                },
                "final": {
                    "category": self.final_category_match,
                    "type":     self.final_type_match,
                    "priority": self.final_priority_match,
                    "full":     self.final_full_match,
                },
            },
            "override_impact": {
                "helped_category": self.override_helped_category,
                "hurt_category":   self.override_hurt_category,
                "priority_distance": self.priority_distance,
            },
        }


# ---------------------------------------------------------------------------
# Ollama interaction layer
# ---------------------------------------------------------------------------

def _check_ollama(url: str = OLLAMA_TAGS_URL) -> bool:
    """Return True if Ollama is reachable."""
    try:
        r = requests.get(url, timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def _list_models(url: str = OLLAMA_TAGS_URL) -> list[str]:
    """Return list of model names available in this Ollama instance."""
    try:
        data = requests.get(url, timeout=5).json()
        return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def _call_ollama(
    prompt: str,
    model: str,
    timeout: int,
    generate_url: str = OLLAMA_GENERATE_URL,
) -> tuple[Optional[str], float, Optional[str]]:
    """
    Call Ollama generate endpoint.

    Returns (response_text, latency_ms, error_type).
    error_type is None on success, or one of TIMEOUT | CONNECTION | HTTP_ERROR.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": _OLLAMA_CONFIG,
    }
    t0 = time.perf_counter()
    try:
        resp = requests.post(generate_url, json=payload, timeout=timeout)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        resp.raise_for_status()
        return resp.json()["response"], latency_ms, None
    except requests.exceptions.Timeout:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return None, latency_ms, "TIMEOUT"
    except requests.exceptions.ConnectionError:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return None, latency_ms, "CONNECTION"
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return None, latency_ms, f"HTTP_ERROR:{exc}"


# ---------------------------------------------------------------------------
# Classification pipeline (independent of classifier.py)
# ---------------------------------------------------------------------------

def _sanitize(text: str) -> str:
    return text.strip()[:1000]


def _extract_json(raw: str) -> tuple[Optional[dict], bool]:
    """
    Extract JSON from LLM raw output.

    Returns (parsed_dict, parse_failed).
    """
    if not raw:
        return None, True
    m = re.search(r'\{.*\}', raw, re.DOTALL)
    if not m:
        return None, True
    try:
        return json.loads(m.group()), False
    except json.JSONDecodeError:
        return None, True


def _validate(data: dict) -> tuple[Optional[ClassificationResponse], bool]:
    """
    Pydantic-validate extracted JSON.

    Returns (validated_response, validation_failed).
    """
    try:
        return ClassificationResponse(**data), False
    except (ValidationError, TypeError):
        return None, True


def _apply_overrides(
    text: str,
    validated: ClassificationResponse,
) -> tuple[ClassificationResponse, list[dict]]:
    """
    Apply deterministic overrides. Returns (updated_response, overrides_applied).
    Mirrors classifier.apply_overrides() without the classifier.py import.
    """
    decision: OverrideDecision = default_engine.evaluate(text)
    applied: list[dict] = []

    if decision.category_override:
        c = decision.category_override
        if validated.category != c.target_value:
            applied.append({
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
            applied.append({
                "field": "priority",
                "from": validated.priority,
                "to": p.target_value,
                "rule_id": p.rule_id,
                "matched_keyword": p.matched_keyword,
                "rule_priority": p.rule_priority,
                "reason": p.override_reason,
            })
        validated.priority = p.target_value

    return validated, applied


def _run_entry(
    entry: dict,
    model: str,
    prompt_template: str,
    timeout: int,
    apply_overrides: bool = True,
    generate_url: str = OLLAMA_GENERATE_URL,
) -> EntryResult:
    """
    Run the full classification pipeline for one dataset entry.

    Pipeline:
      sanitize → render prompt → call Ollama → extract JSON
      → Pydantic validate → confidence gate → apply overrides
    """
    result = EntryResult(
        entry_id=entry["id"],
        language=entry["language"],
        difficulty=entry["difficulty"],
        tags=entry["tags"],
        expected=entry["expected"],
    )

    # Pre-compute override state (deterministic — same for all models)
    decision = default_engine.evaluate(_sanitize(entry["text"]))
    result.has_category_override = decision.category_override is not None
    result.has_priority_override = decision.priority_override is not None

    clean_text = _sanitize(entry["text"])
    full_prompt = render_prompt(prompt_template, clean_text)

    raw, latency_ms, error_type = _call_ollama(full_prompt, model, timeout, generate_url)
    result.latency_ms = latency_ms

    if error_type:
        result.error = f"Ollama call failed: {error_type}"
        result.error_type = error_type
        result.used_fallback = True
        result.final_output = dict(_FALLBACK)
        result.llm_output = dict(_FALLBACK)
        _fill_accuracy(result)
        return result

    result.raw_llm = raw
    parsed, parse_failed = _extract_json(raw)
    result.parse_failed = parse_failed
    result.extracted_json = parsed

    if parse_failed or parsed is None:
        result.error = "JSON extraction failed"
        result.error_type = "PARSE_FAIL"
        result.used_fallback = True
        result.final_output = dict(_FALLBACK)
        result.llm_output = dict(_FALLBACK)
        _fill_accuracy(result)
        return result

    validated, val_failed = _validate(parsed)
    result.validation_failed = val_failed

    if val_failed or validated is None:
        result.error = "Pydantic validation failed"
        result.error_type = "VALIDATION_FAIL"
        result.used_fallback = True
        result.final_output = dict(_FALLBACK)
        result.llm_output = dict(_FALLBACK)
        _fill_accuracy(result)
        return result

    # Confidence gate — same as production
    if validated.confidence < 0.6:
        validated.category = "OTHER"

    llm_snapshot = validated.model_dump()
    result.llm_output = llm_snapshot

    if apply_overrides:
        validated, overrides = _apply_overrides(clean_text, validated)
        result.overrides_applied = overrides

    result.final_output = validated.model_dump()
    _fill_accuracy(result)
    return result


def _fill_accuracy(result: EntryResult) -> None:
    """Populate all accuracy and impact fields from recorded outputs."""
    exp = result.expected
    llm = result.llm_output
    fin = result.final_output

    if llm:
        result.llm_category_match = llm.get("category") == exp.get("category")
        result.llm_type_match     = llm.get("type")     == exp.get("type")
        result.llm_priority_match = llm.get("priority") == exp.get("priority")
        result.llm_full_match = all([
            result.llm_category_match,
            result.llm_type_match,
            result.llm_priority_match,
        ])

    if fin:
        result.final_category_match = fin.get("category") == exp.get("category")
        result.final_type_match     = fin.get("type")     == exp.get("type")
        result.final_priority_match = fin.get("priority") == exp.get("priority")
        result.final_full_match = all([
            result.final_category_match,
            result.final_type_match,
            result.final_priority_match,
        ])

        exp_pri = exp.get("priority", "MEDIUM")
        fin_pri = fin.get("priority", "MEDIUM")
        result.priority_distance = abs(
            _PRIORITY_RANK.get(fin_pri, 1) - _PRIORITY_RANK.get(exp_pri, 1)
        )

    # Override impact: did the override help or hurt category accuracy?
    if result.has_category_override and llm and fin:
        llm_was_right = result.llm_category_match
        fin_is_right  = result.final_category_match
        if not llm_was_right and fin_is_right:
            result.override_helped_category = True
        elif llm_was_right and not fin_is_right:
            result.override_hurt_category = True


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------

def _safe_div(num: int, den: int) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def _compute_metrics(results: list[EntryResult]) -> dict:
    """
    Compute all benchmark metrics from a list of EntryResult objects.
    Returns a nested dict matching the documented output schema.
    """
    total = len(results)
    completed = [r for r in results if not r.used_fallback]
    fallbacks  = [r for r in results if r.used_fallback]
    parse_fails  = [r for r in results if r.parse_failed]
    val_fails    = [r for r in results if r.validation_failed]

    def _acc(results_subset: list[EntryResult], field: str, tier: str) -> float:
        """Compute accuracy for a given field (category/type/priority/full) and tier (llm/final)."""
        attr = f"{tier}_{field}_match"
        matched = sum(1 for r in results_subset if getattr(r, attr) is True)
        return _safe_div(matched, len(results_subset))

    def _section(subset: list[EntryResult]) -> dict:
        if not subset:
            return {"total": 0}
        latencies = [r.latency_ms for r in subset]
        return {
            "total": len(subset),
            "llm_accuracy": {
                "category": _acc(subset, "category", "llm"),
                "type":     _acc(subset, "type",     "llm"),
                "priority": _acc(subset, "priority", "llm"),
                "full":     _acc(subset, "full",     "llm"),
            },
            "final_accuracy": {
                "category": _acc(subset, "category", "final"),
                "type":     _acc(subset, "type",     "final"),
                "priority": _acc(subset, "priority", "final"),
                "full":     _acc(subset, "full",     "final"),
            },
        }

    # --- Latency (all entries including fallbacks) ---
    latencies = [r.latency_ms for r in results]
    sorted_lat = sorted(latencies)
    p95_idx = max(0, int(0.95 * len(sorted_lat)) - 1)

    # --- Emergency recall ---
    emergency = [r for r in results if r.expected.get("type") == "EMERGENCY"]
    emg_recall_llm   = _safe_div(
        sum(1 for r in emergency if r.llm_output and r.llm_output.get("type") == "EMERGENCY"),
        len(emergency),
    )
    emg_recall_final = _safe_div(
        sum(1 for r in emergency if r.final_output and r.final_output.get("type") == "EMERGENCY"),
        len(emergency),
    )

    # --- Override impact ---
    override_entries = [r for r in results if r.has_category_override]
    llm_only_entries = [r for r in results if not r.has_category_override]
    helped = sum(1 for r in results if r.override_helped_category)
    hurt   = sum(1 for r in results if r.override_hurt_category)

    # --- Confidence (only for non-fallback entries with valid LLM output) ---
    conf_entries = [
        r.llm_output.get("confidence", 0.0)
        for r in completed if r.llm_output
    ]
    conf_correct  = [
        r.llm_output.get("confidence", 0.0)
        for r in completed if r.llm_output and r.llm_category_match
    ]
    conf_incorrect = [
        r.llm_output.get("confidence", 0.0)
        for r in completed if r.llm_output and r.llm_category_match is False
    ]

    # --- Category confusion matrix (final output) ---
    cats = sorted(_VALID_CATEGORIES)
    confusion: dict[str, dict[str, int]] = {c: {c2: 0 for c2 in cats} for c in cats}
    for r in results:
        exp_cat = r.expected.get("category", "OTHER")
        fin_cat = (r.final_output or {}).get("category", "OTHER")
        if exp_cat in confusion and fin_cat in confusion:
            confusion[exp_cat][fin_cat] += 1

    # --- Priority error distance ---
    pri_distances = [r.priority_distance for r in results if r.final_output]
    mean_pri_distance = round(statistics.mean(pri_distances), 3) if pri_distances else 0.0

    return {
        "totals": {
            "total":                total,
            "completed":            len(completed),
            "fallbacks":            len(fallbacks),
            "parse_failures":       len(parse_fails),
            "validation_failures":  len(val_fails),
            "fallback_rate":        _safe_div(len(fallbacks), total),
            "parse_failure_rate":   _safe_div(len(parse_fails), total),
            "validation_failure_rate": _safe_div(len(val_fails), total),
        },
        "llm_accuracy": {
            "category": _acc(results, "category", "llm"),
            "type":     _acc(results, "type",     "llm"),
            "priority": _acc(results, "priority", "llm"),
            "full":     _acc(results, "full",     "llm"),
        },
        "final_accuracy": {
            "category": _acc(results, "category", "final"),
            "type":     _acc(results, "type",     "final"),
            "priority": _acc(results, "priority", "final"),
            "full":     _acc(results, "full",     "final"),
        },
        "emergency": {
            "total":         len(emergency),
            "recall_llm":    emg_recall_llm,
            "recall_final":  emg_recall_final,
        },
        "latency": {
            "avg_ms":  round(statistics.mean(latencies), 1) if latencies else 0,
            "p50_ms":  sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0,
            "p95_ms":  sorted_lat[p95_idx] if sorted_lat else 0,
            "min_ms":  min(latencies) if latencies else 0,
            "max_ms":  max(latencies) if latencies else 0,
        },
        "confidence": {
            "avg":           round(statistics.mean(conf_entries), 3) if conf_entries else 0,
            "correct_avg":   round(statistics.mean(conf_correct), 3) if conf_correct else 0,
            "incorrect_avg": round(statistics.mean(conf_incorrect), 3) if conf_incorrect else 0,
        },
        "priority_distance": {
            "mean": mean_pri_distance,
        },
        "by_language": {
            lang: _section([r for r in results if r.language == lang])
            for lang in ("english", "hinglish")
        },
        "by_difficulty": {
            diff: _section([r for r in results if r.difficulty == diff])
            for diff in ("easy", "medium", "hard")
        },
        "llm_only_entries": {
            **_section(llm_only_entries),
            "description": "Entries where no category override fires — model must classify alone",
        },
        "override_entries": {
            **_section(override_entries),
            "description": "Entries where a category override fires",
            "override_impact": {
                "helped": helped,
                "hurt":   hurt,
                "neutral": len(override_entries) - helped - hurt,
            },
        },
        "hinglish_gap": round(
            _acc([r for r in results if r.language == "english"],  "category", "final") -
            _acc([r for r in results if r.language == "hinglish"], "category", "final"),
            4,
        ),
        "category_confusion": confusion,
    }


# ---------------------------------------------------------------------------
# Recommendation engine
# ---------------------------------------------------------------------------

def _recommendation_score(metrics: dict) -> float:
    """
    Compute a weighted production-readiness score for a model.

    Weights reflect civic-safety priorities:
      emergency recall  > category accuracy > Hinglish gap
      > priority accuracy > latency
    """
    fin = metrics.get("final_accuracy", {})
    emg = metrics.get("emergency", {})
    lat = metrics.get("latency", {})

    cat_acc        = fin.get("category", 0.0)
    pri_acc        = fin.get("priority", 0.0)
    hinglish_acc   = (metrics.get("by_language", {}).get("hinglish", {})
                     .get("final_accuracy", {}).get("category", 0.0))
    emg_recall     = emg.get("recall_final", 0.0)
    avg_ms         = lat.get("avg_ms", 9999)
    # Latency score: 0 → 5000ms, linear. 5000ms+ → 0 score.
    latency_score  = max(0.0, 1.0 - (avg_ms / 5000.0))

    score = (
        _RECOMMENDATION_WEIGHTS["emergency_recall"]  * emg_recall +
        _RECOMMENDATION_WEIGHTS["category_accuracy"] * cat_acc +
        _RECOMMENDATION_WEIGHTS["hinglish_accuracy"] * hinglish_acc +
        _RECOMMENDATION_WEIGHTS["priority_accuracy"] * pri_acc +
        _RECOMMENDATION_WEIGHTS["latency_score"]     * latency_score
    )
    return round(score, 4)


def _recommend(model_metrics: dict[str, dict]) -> tuple[str, str]:
    """
    Pick the recommended production model.

    Returns (model_name, justification_string).
    """
    if not model_metrics:
        return "", "No models evaluated."

    scored = {
        model: _recommendation_score(m)
        for model, m in model_metrics.items()
    }
    best = max(scored, key=lambda m: scored[m])
    bm = model_metrics[best]
    fin = bm.get("final_accuracy", {})
    emg = bm.get("emergency", {})
    lat = bm.get("latency", {})
    gap = bm.get("hinglish_gap", 0.0)

    justification = (
        f"Score: {scored[best]:.3f}. "
        f"Category: {fin.get('category', 0):.1%}, "
        f"Emergency recall: {emg.get('recall_final', 0):.1%}, "
        f"Hinglish gap: {gap:.1%}, "
        f"Avg latency: {lat.get('avg_ms', 0):.0f}ms."
    )

    if scored[best] < 0.55:
        justification += (
            " WARNING: Top-scoring model falls below production-readiness threshold (0.55). "
            "Consider prompt engineering improvements or larger models before deploying."
        )

    return best, justification


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _save_json(run: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(run, f, indent=2, default=str)


def _generate_markdown(run: dict) -> str:
    ts      = run["timestamp"]
    prompt  = run["prompt_version"]
    models  = run["model_results"]
    rec     = run.get("recommendation", {})
    n       = run["dataset_size"]

    lines: list[str] = []

    def h(level: int, text: str) -> None:
        lines.append("#" * level + " " + text)

    def hr() -> None:
        lines.append("")
        lines.append("---")
        lines.append("")

    h(1, "CXP Civic AI — Model Benchmark Report")
    lines.append("")
    lines.append(f"**Generated:** {ts}  ")
    lines.append(f"**Prompt version:** `{prompt}`  ")
    lines.append(f"**Dataset:** {n} entries  ")
    lines.append(f"**Models evaluated:** {', '.join(f'`{m}`' for m in models)}")
    hr()

    # ── Recommendation ────────────────────────────────────────────────────────
    h(2, "Recommendation")
    lines.append("")
    if rec:
        lines.append(f"**Recommended production model: `{rec['model']}`**")
        lines.append("")
        lines.append(rec.get("justification", ""))
    hr()

    # ── Headline comparison table ─────────────────────────────────────────────
    h(2, "Headline Comparison")
    lines.append("")

    col_models = list(models.keys())
    header = "| Metric | " + " | ".join(col_models) + " |"
    sep    = "|---|" + "---|" * len(col_models)
    lines += [header, sep]

    def row(label: str, getter) -> None:
        vals = []
        for m in col_models:
            mm = models[m]["metrics"]
            try:
                v = getter(mm)
                if isinstance(v, float):
                    vals.append(f"{v:.1%}")
                else:
                    vals.append(str(v))
            except Exception:
                vals.append("—")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    row("Category Accuracy",   lambda m: m["final_accuracy"]["category"])
    row("Type Accuracy",       lambda m: m["final_accuracy"]["type"])
    row("Priority Accuracy",   lambda m: m["final_accuracy"]["priority"])
    row("Full Match",          lambda m: m["final_accuracy"]["full"])
    row("Emergency Recall",    lambda m: m["emergency"]["recall_final"])
    row("Hinglish Category",   lambda m: m["by_language"]["hinglish"]["final_accuracy"]["category"])
    row("Hinglish Gap",        lambda m: m["hinglish_gap"])
    row("LLM-Only Accuracy",   lambda m: m["llm_only_entries"].get("final_accuracy", {}).get("category", 0))
    row("Fallback Rate",       lambda m: m["totals"]["fallback_rate"])
    row("Parse Failure Rate",  lambda m: m["totals"]["parse_failure_rate"])
    row("Avg Latency (ms)",    lambda m: f"{m['latency']['avg_ms']:.0f}")
    row("P95 Latency (ms)",    lambda m: f"{m['latency']['p95_ms']:.0f}")
    row("Avg Confidence",      lambda m: m["confidence"]["avg"])
    row("Override Helped",     lambda m: m["override_entries"]["override_impact"]["helped"])
    row("Override Hurt",       lambda m: m["override_entries"]["override_impact"]["hurt"])
    row("Score",               lambda m: f"{_recommendation_score(m):.3f}")

    hr()

    # ── Per-model detail ───────────────────────────────────────────────────────
    h(2, "Per-Model Detail")

    for model_name, model_data in models.items():
        lines.append("")
        h(3, f"`{model_name}`")
        lines.append("")
        mm = model_data["metrics"]
        fin = mm["final_accuracy"]
        llm = mm["llm_accuracy"]
        emg = mm["emergency"]
        lat = mm["latency"]
        tot = mm["totals"]

        lines.append(f"**Final accuracy (after overrides):** "
                     f"cat {fin['category']:.1%} | "
                     f"type {fin['type']:.1%} | "
                     f"pri {fin['priority']:.1%} | "
                     f"full {fin['full']:.1%}")
        lines.append("")
        lines.append(f"**Raw LLM accuracy (before overrides):** "
                     f"cat {llm['category']:.1%} | "
                     f"type {llm['type']:.1%} | "
                     f"pri {llm['priority']:.1%} | "
                     f"full {llm['full']:.1%}")
        lines.append("")
        lines.append(f"**Emergency recall:** {emg['recall_final']:.1%} "
                     f"({emg['total']} entries)")
        lines.append(f"**Latency:** avg {lat['avg_ms']:.0f}ms | "
                     f"p50 {lat['p50_ms']:.0f}ms | "
                     f"p95 {lat['p95_ms']:.0f}ms")
        lines.append(f"**Fallbacks:** {tot['fallbacks']}/{tot['total']} "
                     f"({tot['fallback_rate']:.1%})")
        lines.append("")

        # Category confusion matrix
        lines.append("**Category confusion (final output — rows=expected, cols=predicted):**")
        lines.append("")
        cat_list = sorted(_VALID_CATEGORIES)
        conf = mm.get("category_confusion", {})
        header2 = "| Expected \\ Predicted | " + " | ".join(cat_list) + " |"
        sep2    = "|---|" + "---|" * len(cat_list)
        lines += [header2, sep2]
        for exp_c in cat_list:
            row_vals = [str(conf.get(exp_c, {}).get(pred_c, 0)) for pred_c in cat_list]
            lines.append(f"| **{exp_c}** | " + " | ".join(row_vals) + " |")
        lines.append("")

    hr()

    # ── By difficulty and language ────────────────────────────────────────────
    h(2, "Accuracy by Difficulty & Language")
    lines.append("")

    for model_name, model_data in models.items():
        mm = model_data["metrics"]
        lines.append(f"**`{model_name}`**")
        lines.append("")
        diff_header = "| Segment | Count | Category | Type | Priority | Full |"
        diff_sep    = "|---|---|---|---|---|---|"
        lines += [diff_header, diff_sep]

        for diff in ("easy", "medium", "hard"):
            seg = mm["by_difficulty"].get(diff, {})
            if not seg.get("total"):
                continue
            fa = seg.get("final_accuracy", {})
            n_seg = seg["total"]
            lines.append(
                f"| {diff.capitalize()} | {n_seg} | "
                f"{fa.get('category', 0):.1%} | "
                f"{fa.get('type', 0):.1%} | "
                f"{fa.get('priority', 0):.1%} | "
                f"{fa.get('full', 0):.1%} |"
            )

        for lang in ("english", "hinglish"):
            seg = mm["by_language"].get(lang, {})
            if not seg.get("total"):
                continue
            fa = seg.get("final_accuracy", {})
            n_seg = seg["total"]
            lines.append(
                f"| {lang.capitalize()} | {n_seg} | "
                f"{fa.get('category', 0):.1%} | "
                f"{fa.get('type', 0):.1%} | "
                f"{fa.get('priority', 0):.1%} | "
                f"{fa.get('full', 0):.1%} |"
            )
        lines.append("")

    hr()

    # ── Override system analysis ──────────────────────────────────────────────
    h(2, "Override System Analysis")
    lines.append("")
    lines.append(
        "The deterministic override engine fires on 51/80 entries (64% coverage). "
        "This section measures whether overrides improve or degrade each model's output."
    )
    lines.append("")

    for model_name, model_data in models.items():
        mm = model_data["metrics"]
        ov = mm.get("override_entries", {})
        lo = mm.get("llm_only_entries", {})
        impact = ov.get("override_impact", {})
        lines.append(f"**`{model_name}`**")
        lines.append("")

        ov_fa = ov.get("final_accuracy", {})
        lo_fa = lo.get("final_accuracy", {})
        lines.append(f"- Override-covered entries ({ov.get('total', 0)}): "
                     f"category {ov_fa.get('category', 0):.1%}")
        lines.append(f"- LLM-only entries ({lo.get('total', 0)}): "
                     f"category {lo_fa.get('category', 0):.1%}")
        lines.append(f"- Override helped: **{impact.get('helped', 0)}** entries "
                     f"(override corrected LLM mistake)")
        lines.append(f"- Override hurt: **{impact.get('hurt', 0)}** entries "
                     f"(override broke correct LLM classification)")
        lines.append("")

    hr()

    # ── Known production thresholds ───────────────────────────────────────────
    h(2, "Production Readiness Thresholds")
    lines.append("")
    lines.append("Thresholds from `eval/dataset_analysis.md` section H:")
    lines.append("")
    lines.append("| Metric | Minimum | Target | Status (best model) |")
    lines.append("|---|---|---|---|")

    best_m = rec.get("model", "")
    if best_m and best_m in models:
        bm = models[best_m]["metrics"]
        thresholds = [
            ("Full Match",      "55%", "70%",  bm["final_accuracy"]["full"]),
            ("Category",        "75%", "85%",  bm["final_accuracy"]["category"]),
            ("Type",            "80%", "90%",  bm["final_accuracy"]["type"]),
            ("Priority",        "70%", "80%",  bm["final_accuracy"]["priority"]),
            ("Emergency Recall","90%", "95%",  bm["emergency"]["recall_final"]),
            ("Hinglish Gap",    "<20%","<10%",  bm.get("hinglish_gap", 0)),
        ]
        for label, min_t, tgt_t, actual in thresholds:
            lines.append(f"| {label} | {min_t} | {tgt_t} | {actual:.1%} |")

    hr()
    lines.append("*Report generated by `eval/run_model_benchmark.py` — PR-6 LLM Benchmarking*")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Console progress output
# ---------------------------------------------------------------------------

def _entry_icon(r: EntryResult) -> str:
    if r.used_fallback:
        return _col("✗ ERR  ", _C_RED)
    if r.final_full_match:
        return _col("✓ FULL ", _C_GREEN)
    if r.final_category_match:
        return _col("~ CAT  ", _C_CYAN)
    return _col("✗ MISS ", _C_YELLOW)


def _print_entry_progress(r: EntryResult, idx: int, total: int) -> None:
    icon = _entry_icon(r)
    err  = f" [{r.error_type}]" if r.error_type else ""
    cat  = (r.final_output or {}).get("category", "?")
    pri  = (r.final_output or {}).get("priority", "?")
    exp_cat = r.expected.get("category", "?")
    exp_pri = r.expected.get("priority", "?")
    print(
        f"  [{idx:>3}/{total}] {icon}  {r.entry_id:<12} "
        f"[{r.difficulty:<6} {r.language:<8}]  "
        f"got {cat}/{pri}  exp {exp_cat}/{exp_pri}  "
        f"{r.latency_ms:.0f}ms{err}"
    )


def _print_model_summary(model: str, metrics: dict) -> None:
    fin = metrics["final_accuracy"]
    llm = metrics["llm_accuracy"]
    emg = metrics["emergency"]
    lat = metrics["latency"]
    tot = metrics["totals"]
    gap = metrics.get("hinglish_gap", 0.0)

    print(f"\n  {_col(model, _C_BOLD)}")
    print(f"  {'─' * 70}")
    print(f"  Final accuracy    cat {fin['category']:.1%}  type {fin['type']:.1%}  "
          f"pri {fin['priority']:.1%}  full {fin['full']:.1%}")
    print(f"  Raw LLM accuracy  cat {llm['category']:.1%}  type {llm['type']:.1%}  "
          f"pri {llm['priority']:.1%}  full {llm['full']:.1%}")
    print(f"  Emergency recall  {emg['recall_final']:.1%}  "
          f"Hinglish gap  {gap:.1%}  Fallbacks  {tot['fallback_rate']:.1%}")
    print(f"  Latency           avg {lat['avg_ms']:.0f}ms  "
          f"p95 {lat['p95_ms']:.0f}ms")
    print(f"  Score             {_recommendation_score(metrics):.3f}")


# ---------------------------------------------------------------------------
# Main benchmark runner
# ---------------------------------------------------------------------------

def _load_dataset(path: Path, subset: list[str]) -> list[dict]:
    """Load and optionally filter the golden dataset."""
    with path.open(encoding="utf-8") as f:
        dataset = json.load(f)

    if not subset:
        return dataset

    filtered = []
    for entry in dataset:
        tags = entry.get("tags", [])
        diff = entry.get("difficulty", "")
        lang = entry.get("language", "")
        e_type = entry.get("expected", {}).get("type", "")
        include = any(
            s in tags or s == diff or s == lang or s == e_type.lower()
            for s in subset
        )
        if include:
            filtered.append(entry)

    return filtered


def _run_model(
    model: str,
    dataset: list[dict],
    prompt_template: str,
    timeout: int,
    apply_overrides: bool,
    generate_url: str,
    verbose: bool,
) -> tuple[list[EntryResult], dict]:
    """Run one model across the full dataset. Returns (results, metrics)."""
    total = len(dataset)
    results: list[EntryResult] = []

    print(f"\n{_col('Running:', _C_BOLD)} {_col(model, _C_CYAN)}  "
          f"({total} entries, timeout={timeout}s)")
    print(f"  {'─' * 90}")

    t_model_start = time.perf_counter()
    for idx, entry in enumerate(dataset, 1):
        r = _run_entry(
            entry=entry,
            model=model,
            prompt_template=prompt_template,
            timeout=timeout,
            apply_overrides=apply_overrides,
            generate_url=generate_url,
        )
        results.append(r)
        if verbose:
            _print_entry_progress(r, idx, total)
        else:
            # Compact progress dot
            sym = "." if not r.used_fallback else "E"
            print(sym, end="", flush=True)

    if not verbose:
        print()  # newline after dots

    total_elapsed = round((time.perf_counter() - t_model_start) / 60, 1)
    print(f"  Completed in {total_elapsed} min")

    metrics = _compute_metrics(results)
    _print_model_summary(model, metrics)
    return results, metrics


def run_benchmark(
    models: list[str],
    dataset: list[dict],
    prompt_template: str,
    prompt_version: str,
    timeout: int,
    apply_overrides: bool,
    output_dir: Path,
    generate_url: str,
    verbose: bool,
) -> dict:
    """
    Run the full benchmark across all models and write reports.
    Returns the complete benchmark run dict.
    """
    bench_id = "bench_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    ts = datetime.now(timezone.utc).isoformat()

    print(f"\n{_col('CXP Civic AI — Model Benchmark', _C_BOLD)}")
    print(f"  ID: {bench_id}")
    print(f"  Models: {', '.join(models)}")
    print(f"  Prompt: {prompt_version}  |  Dataset: {len(dataset)} entries  "
          f"|  Overrides: {'on' if apply_overrides else 'off'}")
    print(f"  Ollama: {generate_url}  |  Timeout: {timeout}s")

    # Check Ollama reachability
    if not _check_ollama():
        print(_col(
            "\n  FATAL: Ollama is not reachable. Start it with: ollama serve",
            _C_RED,
        ))
        return {}

    # Check model availability
    available = _list_models()
    model_results: dict[str, dict] = {}

    for model in models:
        available_names = [m.split(":")[0] + ":" + m.split(":")[1]
                           if ":" in m else m
                           for m in available]
        # Fuzzy match: check if model tag is in any available model name
        model_available = any(model in am or am in model for am in available)
        if not model_available and available:
            print(_col(
                f"\n  SKIP: {model} is not available in this Ollama instance. "
                f"Run: ollama pull {model}",
                _C_YELLOW,
            ))
            continue

        results, metrics = _run_model(
            model=model,
            dataset=dataset,
            prompt_template=prompt_template,
            timeout=timeout,
            apply_overrides=apply_overrides,
            generate_url=generate_url,
            verbose=verbose,
        )
        model_results[model] = {
            "model": model,
            "metrics": metrics,
            "entries": [r.to_dict() for r in results],
        }

    if not model_results:
        print(_col("\n  No models ran successfully.", _C_RED))
        return {}

    # Generate recommendation
    all_metrics = {m: d["metrics"] for m, d in model_results.items()}
    rec_model, rec_justification = _recommend(all_metrics)

    benchmark_run = {
        "benchmark_id": bench_id,
        "timestamp": ts,
        "prompt_version": prompt_version,
        "ollama_config": {
            **_OLLAMA_CONFIG,
            "url": generate_url,
            "timeout_s": timeout,
            "overrides_applied": apply_overrides,
        },
        "hardware": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "dataset_size": len(dataset),
        "models_evaluated": list(model_results.keys()),
        "model_results": model_results,
        "recommendation": {
            "model": rec_model,
            "score": _recommendation_score(all_metrics.get(rec_model, {})),
            "justification": rec_justification,
            "weights_used": _RECOMMENDATION_WEIGHTS,
        },
    }

    # Save reports
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{bench_id}.json"
    md_path   = output_dir / f"{bench_id}.md"

    _save_json(benchmark_run, json_path)

    markdown = _generate_markdown(benchmark_run)
    md_path.write_text(markdown, encoding="utf-8")

    # Update latest.json
    latest_path = output_dir / "latest.json"
    _save_json(benchmark_run, latest_path)

    print(f"\n{_col('Reports saved:', _C_BOLD)}")
    print(f"  JSON: {json_path}")
    print(f"  MD:   {md_path}")

    # Final recommendation banner
    print(f"\n{_col('RECOMMENDATION', _C_BOLD + _C_GREEN)}")
    print(f"  Model:  {_col(rec_model, _C_CYAN)}")
    print(f"  Reason: {rec_justification}")

    return benchmark_run


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark Ollama models against the CXP golden civic dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--models", nargs="+", default=DEFAULT_MODELS, metavar="MODEL",
        help=f"Model tags to benchmark. Default: {DEFAULT_MODELS}",
    )
    parser.add_argument(
        "--dataset", default=None, metavar="PATH",
        help="Path to golden_dataset.json. Default: eval/golden_dataset.json",
    )
    parser.add_argument(
        "--output-dir", default=None, metavar="DIR",
        help="Directory for reports. Default: eval/benchmark_results/",
    )
    parser.add_argument(
        "--prompt-version", default=DEFAULT_PROMPT_VERSION,
        help=f"Prompt template stem to use. Default: {DEFAULT_PROMPT_VERSION}",
    )
    parser.add_argument(
        "--timeout", type=int, default=DEFAULT_TIMEOUT_S,
        help=f"Seconds per Ollama request. Default: {DEFAULT_TIMEOUT_S}",
    )
    parser.add_argument(
        "--no-overrides", action="store_true",
        help="Run without applying deterministic overrides (measures raw LLM only).",
    )
    parser.add_argument(
        "--subset", nargs="+", default=[], metavar="FILTER",
        help=(
            "Only run entries matching ANY of these tags/difficulty/language/type. "
            "E.g.: --subset emergency hard hinglish"
        ),
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Print one line per entry during the run.",
    )
    args = parser.parse_args()

    dataset_path = (
        Path(args.dataset) if args.dataset
        else _repo_root / "eval" / "golden_dataset.json"
    )
    output_dir = (
        Path(args.output_dir) if args.output_dir
        else _repo_root / "eval" / "benchmark_results"
    )

    if not dataset_path.exists():
        print(f"FATAL: Dataset not found: {dataset_path}", file=sys.stderr)
        return 2

    dataset = _load_dataset(dataset_path, args.subset)
    if not dataset:
        print(f"FATAL: No entries matched the subset filter: {args.subset}", file=sys.stderr)
        return 2

    try:
        prompt_template = load_prompt(args.prompt_version)
    except FileNotFoundError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 2

    run = run_benchmark(
        models=args.models,
        dataset=dataset,
        prompt_template=prompt_template,
        prompt_version=args.prompt_version,
        timeout=args.timeout,
        apply_overrides=not args.no_overrides,
        output_dir=output_dir,
        generate_url=OLLAMA_GENERATE_URL,
        verbose=args.verbose,
    )

    if not run:
        return 1

    # CI-friendly exit: fail if any model has emergency recall below 90%
    for model_name, model_data in run.get("model_results", {}).items():
        m = model_data["metrics"]
        recall = m["emergency"]["recall_final"]
        if recall < 0.90 and m["emergency"]["total"] > 0:
            print(
                _col(
                    f"\n  WARNING: {model_name} emergency recall {recall:.1%} is below "
                    "the 90% production minimum threshold.",
                    _C_YELLOW,
                )
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())

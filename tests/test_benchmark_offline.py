"""
Offline unit tests for the benchmark framework.

Tests everything that can run without Ollama:
- JSON extraction
- Pipeline validation
- Accuracy filling
- Metrics computation
- Report generation
- Subset filtering
- Recommendation scoring

These run in CI with no external dependencies.
"""

import json
import sys
from pathlib import Path

import pytest

_repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(_repo_root))

from eval.run_model_benchmark import (
    EntryResult,
    _check_ollama,
    _compute_metrics,
    _extract_json,
    _fill_accuracy,
    _generate_markdown,
    _load_dataset,
    _recommend,
    _recommendation_score,
    _sanitize,
    _validate,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def golden_dataset() -> list[dict]:
    path = _repo_root / "eval" / "golden_dataset.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _make_result(
    entry_id="CXP-TEST",
    language="english",
    difficulty="easy",
    expected=None,
    llm_cat="ROADS",
    llm_type="COMPLAINT",
    llm_pri="HIGH",
    final_cat=None,
    final_type=None,
    final_pri=None,
    latency_ms=1000.0,
    used_fallback=False,
    has_cat_override=False,
    has_pri_override=False,
) -> EntryResult:
    expected = expected or {"type": "COMPLAINT", "category": "ROADS", "priority": "HIGH"}
    r = EntryResult(
        entry_id=entry_id,
        language=language,
        difficulty=difficulty,
        tags=[],
        expected=expected,
        latency_ms=latency_ms,
        llm_output={
            "type": llm_type, "category": llm_cat,
            "priority": llm_pri, "confidence": 0.85,
        },
        final_output={
            "type": final_type or llm_type,
            "category": final_cat or llm_cat,
            "priority": final_pri or llm_pri,
            "confidence": 0.85,
        },
        used_fallback=used_fallback,
        has_category_override=has_cat_override,
        has_priority_override=has_pri_override,
    )
    _fill_accuracy(r)
    return r


# ---------------------------------------------------------------------------
# JSON extraction tests
# ---------------------------------------------------------------------------

class TestExtractJson:
    def test_valid_bare_json(self):
        raw = '{"type": "COMPLAINT", "category": "ROADS", "priority": "HIGH", "confidence": 0.9}'
        d, failed = _extract_json(raw)
        assert not failed
        assert d["category"] == "ROADS"

    def test_json_with_preamble(self):
        raw = 'Here is the classification: {"type": "QUERY", "category": "WATER", "priority": "LOW", "confidence": 0.8}'
        d, failed = _extract_json(raw)
        assert not failed
        assert d["type"] == "QUERY"

    def test_json_with_markdown_block(self):
        raw = '```json\n{"type": "COMPLAINT", "category": "SANITATION", "priority": "MEDIUM", "confidence": 0.75}\n```'
        d, failed = _extract_json(raw)
        assert not failed
        assert d["category"] == "SANITATION"

    def test_empty_string(self):
        d, failed = _extract_json("")
        assert failed
        assert d is None

    def test_no_json_object(self):
        d, failed = _extract_json("I cannot classify this complaint.")
        assert failed
        assert d is None

    def test_malformed_json(self):
        d, failed = _extract_json('{"type": "COMPLAINT", "category": ROADS}')
        assert failed

    def test_nested_json_extracts_outermost(self):
        # LLMs sometimes output explanations with JSON embedded
        raw = 'Classification: {"type": "COMPLAINT", "category": "ELECTRICITY", "priority": "HIGH", "confidence": 0.92}'
        d, failed = _extract_json(raw)
        assert not failed
        assert d["category"] == "ELECTRICITY"


# ---------------------------------------------------------------------------
# Pipeline validation tests
# ---------------------------------------------------------------------------

class TestValidate:
    def test_valid_response(self):
        data = {"type": "COMPLAINT", "category": "ROADS", "priority": "HIGH", "confidence": 0.9}
        v, failed = _validate(data)
        assert not failed
        assert v is not None
        assert v.category == "ROADS"

    def test_invalid_category(self):
        data = {"type": "COMPLAINT", "category": "INFRASTRUCTURE", "priority": "HIGH", "confidence": 0.9}
        v, failed = _validate(data)
        assert failed

    def test_invalid_priority(self):
        data = {"type": "COMPLAINT", "category": "ROADS", "priority": "CRITICAL", "confidence": 0.9}
        v, failed = _validate(data)
        assert failed

    def test_invalid_type(self):
        data = {"type": "BUG_REPORT", "category": "ROADS", "priority": "HIGH", "confidence": 0.9}
        v, failed = _validate(data)
        assert failed

    def test_confidence_out_of_range(self):
        data = {"type": "COMPLAINT", "category": "ROADS", "priority": "HIGH", "confidence": 1.5}
        v, failed = _validate(data)
        assert failed

    def test_missing_field(self):
        data = {"type": "COMPLAINT", "category": "ROADS"}
        v, failed = _validate(data)
        assert failed


# ---------------------------------------------------------------------------
# Accuracy filling tests
# ---------------------------------------------------------------------------

class TestFillAccuracy:
    def test_all_correct(self):
        r = _make_result(
            expected={"type": "COMPLAINT", "category": "ROADS", "priority": "HIGH"},
            llm_cat="ROADS", llm_type="COMPLAINT", llm_pri="HIGH",
        )
        assert r.llm_category_match is True
        assert r.llm_type_match is True
        assert r.llm_priority_match is True
        assert r.llm_full_match is True
        assert r.final_category_match is True
        assert r.final_full_match is True

    def test_category_wrong(self):
        r = _make_result(
            expected={"type": "COMPLAINT", "category": "ROADS", "priority": "HIGH"},
            llm_cat="SANITATION",
        )
        assert r.llm_category_match is False
        assert r.llm_full_match is False

    def test_override_helped(self):
        r = _make_result(
            expected={"type": "COMPLAINT", "category": "ROADS", "priority": "HIGH"},
            llm_cat="OTHER",       # LLM was wrong
            final_cat="ROADS",     # Override corrected it
            has_cat_override=True,
        )
        assert r.override_helped_category is True
        assert r.override_hurt_category is False

    def test_override_hurt(self):
        r = _make_result(
            expected={"type": "COMPLAINT", "category": "ROADS", "priority": "HIGH"},
            llm_cat="ROADS",       # LLM was right
            final_cat="ELECTRICITY",  # Override broke it (known failure case)
            has_cat_override=True,
        )
        assert r.override_hurt_category is True
        assert r.override_helped_category is False

    def test_priority_distance_zero(self):
        r = _make_result(
            expected={"type": "COMPLAINT", "category": "ROADS", "priority": "HIGH"},
            llm_pri="HIGH", final_pri="HIGH",
        )
        assert r.priority_distance == 0

    def test_priority_distance_one(self):
        r = _make_result(
            expected={"type": "COMPLAINT", "category": "ROADS", "priority": "HIGH"},
            llm_pri="MEDIUM", final_pri="MEDIUM",
        )
        assert r.priority_distance == 1

    def test_priority_distance_two(self):
        r = _make_result(
            expected={"type": "COMPLAINT", "category": "ROADS", "priority": "HIGH"},
            llm_pri="LOW", final_pri="LOW",
        )
        assert r.priority_distance == 2


# ---------------------------------------------------------------------------
# Metrics computation tests
# ---------------------------------------------------------------------------

class TestComputeMetrics:

    def _all_correct(self, n: int = 10) -> list[EntryResult]:
        return [
            _make_result(
                entry_id=f"CXP-{i:04d}",
                language="english" if i % 2 == 0 else "hinglish",
                difficulty="easy",
            )
            for i in range(n)
        ]

    def _half_correct(self) -> list[EntryResult]:
        results = []
        for i in range(10):
            is_correct = i < 5
            results.append(_make_result(
                entry_id=f"CXP-{i:04d}",
                language="english",
                difficulty="easy",
                llm_cat="ROADS" if is_correct else "OTHER",
                final_cat="ROADS" if is_correct else "OTHER",
            ))
        return results

    def test_perfect_accuracy(self):
        metrics = _compute_metrics(self._all_correct())
        assert metrics["final_accuracy"]["category"] == 1.0
        assert metrics["final_accuracy"]["full"] == 1.0
        assert metrics["totals"]["fallback_rate"] == 0.0

    def test_half_accuracy(self):
        metrics = _compute_metrics(self._half_correct())
        assert metrics["final_accuracy"]["category"] == 0.5

    def test_emergency_recall(self):
        results = [
            _make_result(
                entry_id="EMG-001",
                expected={"type": "EMERGENCY", "category": "ELECTRICITY", "priority": "HIGH"},
                llm_type="EMERGENCY", llm_cat="ELECTRICITY", llm_pri="HIGH",
            ),
            _make_result(
                entry_id="EMG-002",
                expected={"type": "EMERGENCY", "category": "ELECTRICITY", "priority": "HIGH"},
                llm_type="COMPLAINT",  # Missed emergency
                llm_cat="ELECTRICITY", llm_pri="HIGH",
                final_type="COMPLAINT",
            ),
        ]
        for r in results:
            _fill_accuracy(r)
        metrics = _compute_metrics(results)
        # 1/2 emergencies detected
        assert metrics["emergency"]["recall_llm"] == 0.5
        assert metrics["emergency"]["total"] == 2

    def test_fallback_rate(self):
        results = [
            _make_result(used_fallback=True),
            _make_result(used_fallback=True),
            _make_result(used_fallback=False),
        ]
        metrics = _compute_metrics(results)
        assert abs(metrics["totals"]["fallback_rate"] - 2/3) < 0.01

    def test_hinglish_gap(self):
        results = [
            _make_result(language="english", llm_cat="ROADS", final_cat="ROADS"),
            _make_result(language="english", llm_cat="ROADS", final_cat="ROADS"),
            _make_result(language="hinglish", llm_cat="ROADS", final_cat="ROADS"),
            _make_result(language="hinglish", llm_cat="OTHER", final_cat="OTHER"),
        ]
        metrics = _compute_metrics(results)
        # English: 100% correct, Hinglish: 50% correct, gap = 50%
        assert metrics["by_language"]["english"]["final_accuracy"]["category"] == 1.0
        assert metrics["by_language"]["hinglish"]["final_accuracy"]["category"] == 0.5
        assert metrics["hinglish_gap"] == pytest.approx(0.5, abs=0.01)

    def test_confusion_matrix_shape(self):
        results = self._all_correct()
        metrics = _compute_metrics(results)
        conf = metrics["category_confusion"]
        cats = ["ELECTRICITY", "OTHER", "PUBLIC_SAFETY", "ROADS", "SANITATION", "WATER"]
        for c in cats:
            assert c in conf
            assert set(conf[c].keys()) == set(cats)

    def test_override_impact_tracking(self):
        results = [
            _make_result(has_cat_override=True, llm_cat="OTHER", final_cat="ROADS"),  # helped
            _make_result(has_cat_override=True, llm_cat="ROADS", final_cat="OTHER"),  # hurt
            _make_result(has_cat_override=False),                                       # llm-only
        ]
        metrics = _compute_metrics(results)
        ov = metrics["override_entries"]["override_impact"]
        assert ov["helped"] == 1
        assert ov["hurt"] == 1
        assert metrics["override_entries"]["total"] == 2
        assert metrics["llm_only_entries"]["total"] == 1

    def test_latency_stats(self):
        results = [
            _make_result(latency_ms=1000.0),
            _make_result(latency_ms=2000.0),
            _make_result(latency_ms=3000.0),
        ]
        metrics = _compute_metrics(results)
        assert metrics["latency"]["avg_ms"] == pytest.approx(2000.0, abs=1)
        assert metrics["latency"]["min_ms"] == 1000.0
        assert metrics["latency"]["max_ms"] == 3000.0


# ---------------------------------------------------------------------------
# Recommendation tests
# ---------------------------------------------------------------------------

class TestRecommendation:

    def _mock_metrics(self, cat: float, emg: float, hinglish: float, pri: float, lat_ms: float) -> dict:
        """Build a minimal metrics dict for recommendation scoring."""
        return {
            "final_accuracy": {"category": cat, "priority": pri, "full": cat * 0.9},
            "emergency": {"recall_final": emg, "total": 10},
            "by_language": {
                "hinglish": {"final_accuracy": {"category": hinglish}},
                "english":  {"final_accuracy": {"category": cat}},
            },
            "latency": {"avg_ms": lat_ms},
            "hinglish_gap": abs(cat - hinglish),
            "totals": {"fallback_rate": 0.0},
        }

    def test_higher_emergency_recall_wins(self):
        m1 = self._mock_metrics(cat=0.9, emg=0.7, hinglish=0.8, pri=0.8, lat_ms=1000)
        m2 = self._mock_metrics(cat=0.8, emg=1.0, hinglish=0.8, pri=0.8, lat_ms=1000)
        # m2 has lower category but much higher emergency recall — should win
        assert _recommendation_score(m2) > _recommendation_score(m1)

    def test_recommend_picks_highest_score(self):
        model_metrics = {
            "model_a": self._mock_metrics(0.7, 0.8, 0.6, 0.7, 2000),
            "model_b": self._mock_metrics(0.9, 1.0, 0.88, 0.85, 1500),
            "model_c": self._mock_metrics(0.5, 0.5, 0.4, 0.5, 500),
        }
        rec_model, justification = _recommend(model_metrics)
        assert rec_model == "model_b"
        assert "Score" in justification

    def test_recommend_single_model(self):
        model_metrics = {
            "only_model": self._mock_metrics(0.8, 0.9, 0.75, 0.8, 1200),
        }
        rec_model, _ = _recommend(model_metrics)
        assert rec_model == "only_model"

    def test_recommend_empty(self):
        rec_model, justification = _recommend({})
        assert rec_model == ""

    def test_low_score_warning(self):
        m = self._mock_metrics(cat=0.3, emg=0.2, hinglish=0.2, pri=0.3, lat_ms=4000)
        _, justification = _recommend({"weak_model": m})
        assert "WARNING" in justification or "threshold" in justification


# ---------------------------------------------------------------------------
# Dataset filtering tests
# ---------------------------------------------------------------------------

class TestDatasetFilter:

    def test_no_filter_returns_all(self, golden_dataset):
        result = _load_dataset(
            _repo_root / "eval" / "golden_dataset.json", subset=[]
        )
        assert len(result) == len(golden_dataset)

    def test_filter_by_difficulty(self, golden_dataset):
        result = _load_dataset(
            _repo_root / "eval" / "golden_dataset.json", subset=["easy"]
        )
        easy_count = sum(1 for e in golden_dataset if e["difficulty"] == "easy")
        assert len(result) == easy_count

    def test_filter_by_language(self, golden_dataset):
        result = _load_dataset(
            _repo_root / "eval" / "golden_dataset.json", subset=["hinglish"]
        )
        hinglish_count = sum(1 for e in golden_dataset if e["language"] == "hinglish")
        assert len(result) == hinglish_count

    def test_filter_by_tag(self, golden_dataset):
        result = _load_dataset(
            _repo_root / "eval" / "golden_dataset.json", subset=["emergency"]
        )
        assert len(result) > 0
        # All results should have "emergency" in tags or be EMERGENCY type
        for entry in result:
            has_emergency = (
                "emergency" in entry["tags"]
                or entry["expected"]["type"] == "EMERGENCY"
            )
            assert has_emergency

    def test_filter_multiple_returns_union(self, golden_dataset):
        result_easy = _load_dataset(
            _repo_root / "eval" / "golden_dataset.json", subset=["easy"]
        )
        result_hard = _load_dataset(
            _repo_root / "eval" / "golden_dataset.json", subset=["hard"]
        )
        result_both = _load_dataset(
            _repo_root / "eval" / "golden_dataset.json", subset=["easy", "hard"]
        )
        assert len(result_both) == len(result_easy) + len(result_hard)


# ---------------------------------------------------------------------------
# Sanitize tests
# ---------------------------------------------------------------------------

class TestSanitize:
    def test_strips_whitespace(self):
        assert _sanitize("  hello  ") == "hello"

    def test_truncates_to_1000(self):
        long_text = "a" * 1500
        assert len(_sanitize(long_text)) == 1000

    def test_preserves_short_text(self):
        text = "Pothole on main road"
        assert _sanitize(text) == text


# ---------------------------------------------------------------------------
# Report generation smoke test
# ---------------------------------------------------------------------------

class TestReportGeneration:

    def _minimal_run(self) -> dict:
        """Build a minimal benchmark_run dict for report generation."""
        results = [
            _make_result("CXP-0001", "english", "easy",
                         expected={"type": "COMPLAINT", "category": "ROADS", "priority": "HIGH"}),
            _make_result("CXP-0002", "hinglish", "medium",
                         expected={"type": "COMPLAINT", "category": "WATER", "priority": "MEDIUM"},
                         llm_cat="WATER", final_cat="WATER", llm_pri="MEDIUM", final_pri="MEDIUM"),
        ]
        metrics = _compute_metrics(results)
        return {
            "benchmark_id": "bench_test",
            "timestamp": "2026-05-30T00:00:00Z",
            "prompt_version": "civic_classifier_v2",
            "ollama_config": {},
            "hardware": {"platform": "test"},
            "dataset_size": 2,
            "models_evaluated": ["test_model"],
            "model_results": {
                "test_model": {
                    "model": "test_model",
                    "metrics": metrics,
                    "entries": [r.to_dict() for r in results],
                }
            },
            "recommendation": {
                "model": "test_model",
                "score": 0.75,
                "justification": "Only model evaluated.",
                "weights_used": {},
            },
        }

    def test_markdown_generates_without_error(self):
        run = self._minimal_run()
        md = _generate_markdown(run)
        assert isinstance(md, str)
        assert len(md) > 100

    def test_markdown_contains_model_name(self):
        run = self._minimal_run()
        md = _generate_markdown(run)
        assert "test_model" in md

    def test_markdown_contains_recommendation(self):
        run = self._minimal_run()
        md = _generate_markdown(run)
        assert "Recommendation" in md

    def test_to_dict_serializable(self):
        r = _make_result()
        d = r.to_dict()
        serialized = json.dumps(d)  # Should not raise
        assert "accuracy" in json.loads(serialized)


# ---------------------------------------------------------------------------
# EntryResult.to_dict completeness
# ---------------------------------------------------------------------------

class TestEntryResultToDict:

    def test_all_required_keys_present(self):
        r = _make_result()
        d = r.to_dict()
        required = [
            "id", "language", "difficulty", "tags", "expected",
            "latency_ms", "llm_output", "final_output", "overrides_applied",
            "error", "error_type", "used_fallback", "parse_failed",
            "validation_failed", "has_category_override", "has_priority_override",
            "accuracy", "override_impact",
        ]
        for key in required:
            assert key in d, f"Missing key: {key}"

    def test_accuracy_nested_keys(self):
        r = _make_result()
        acc = r.to_dict()["accuracy"]
        assert "llm" in acc and "final" in acc
        for tier in ("llm", "final"):
            assert set(acc[tier].keys()) == {"category", "type", "priority", "full"}

"""
Deterministic civic complaint override engine for the CIRM classification service.

Replaces naive substring matching (``"drain" in text``) with:

- Word-boundary-safe regex matching — ``\\bdrain\\b`` never matches "drainage"
- Priority-ordered evaluation — highest-priority rule wins when multiple match
- Structured match provenance — every decision is logged with rule id, keyword,
  and reason for full auditability
- Hindi/Hinglish civic vocabulary — bijli, pani, kachra, nali, gadda
- Independent testability — ``OverrideEngine.evaluate(text)`` can be called
  directly in unit tests with no FastAPI or Ollama dependency

Rule types
----------
CATEGORY_OVERRIDE  Changes the classified category only.
PRIORITY_OVERRIDE  Changes the classified priority only.
EMERGENCY_OVERRIDE Forces both category AND HIGH priority simultaneously.
                   Reserved for immediate life-safety situations (live wire,
                   active fire, structural collapse with people at risk).

Conflict resolution
-------------------
When multiple rules of the same type match, the rule with the highest
``priority`` integer wins. Rules with equal priority are resolved by
definition order (first defined wins) — in practice priority values should
be chosen to avoid ties.

Known limitations
-----------------
- Multi-issue complaints where three or more categories have equal weight
  (e.g. CXP-0066, CXP-0072) cannot be resolved by keyword matching alone.
  The LLM classification is a better signal for those cases. Keeping single-
  word Hindi hints (bijli, pani) at low priority (≤70) minimises over-riding
  the LLM's correct multi-issue judgement.

- Hindi morphological variation ("toot gayi" vs "tuti hui") is not normalised.
  Phrase-level Hindi hints use the most stable forms. Inflected variants are
  left to the LLM.
"""

import re
import logging
from dataclasses import dataclass
from typing import Literal, Optional

logger = logging.getLogger("cxp.override_engine")

MatchType = Literal["CATEGORY_OVERRIDE", "PRIORITY_OVERRIDE", "EMERGENCY_OVERRIDE"]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OverrideRule:
    """
    A single deterministic override rule.

    Attributes
    ----------
    id : str
        Unique, human-readable identifier used in logs and test assertions.
    match_type : MatchType
        Controls which field is overridden (category, priority, or both).
    target_value : str
        The value to set when this rule fires. For CATEGORY_OVERRIDE /
        EMERGENCY_OVERRIDE this is a category literal; for PRIORITY_OVERRIDE
        it is a priority literal.
    priority : int
        When multiple rules of the same match_type fire, the one with the
        highest priority integer wins. Use the following bands:
          90–100  EMERGENCY_OVERRIDE rules — immediate life-safety
          80–89   High-confidence single-domain overrides
          70–79   Standard civic keyword overrides
          60–69   Hinglish single-word hints (lower confidence)
          50–59   Very weak signals — last resort only
    keywords : tuple[str, ...]
        Each string is matched with ``\\b<escaped_keyword>\\b`` (word
        boundaries). Multi-word phrases work correctly: "live wire" matches
        "live wire in road" but not "lively wireless network".
    patterns : tuple[str, ...]
        Raw regex patterns, compiled as-is with re.IGNORECASE. Use when
        keyword format is insufficient — e.g. numeric threshold capture
        groups for duration rules.
    min_capture_int : int, optional
        When set, a pattern match is only accepted if capture group 1 parses
        to an integer >= this value. Designed for duration threshold rules
        ("4 or more days").
    description : str
        Human-readable explanation of why this rule fires. Emitted in logs.
    """
    id: str
    match_type: MatchType
    target_value: str
    priority: int
    keywords: tuple[str, ...] = ()
    patterns: tuple[str, ...] = ()
    min_capture_int: Optional[int] = None
    description: str = ""

    def __post_init__(self) -> None:
        if not self.keywords and not self.patterns:
            raise ValueError(
                f"Rule '{self.id}' must define at least one keyword or pattern."
            )


@dataclass
class MatchResult:
    """Full provenance record for a single override match — emitted to logs."""
    rule_id: str
    matched_keyword: str    # The specific keyword/pattern string that matched
    match_type: MatchType
    target_value: str
    rule_priority: int
    override_reason: str


@dataclass
class OverrideDecision:
    """Combined result of evaluating the full rule set against one input text."""
    category_override: Optional[MatchResult] = None
    priority_override: Optional[MatchResult] = None

    @property
    def has_overrides(self) -> bool:
        return self.category_override is not None or self.priority_override is not None

    def to_log_dict(self) -> dict:
        """Serialise for structured JSON logging. Always returns a plain dict."""
        out: dict = {}
        if self.category_override:
            c = self.category_override
            out["category_override"] = {
                "rule_id": c.rule_id,
                "matched_keyword": c.matched_keyword,
                "target_value": c.target_value,
                "rule_priority": c.rule_priority,
                "reason": c.override_reason,
            }
        if self.priority_override:
            p = self.priority_override
            out["priority_override"] = {
                "rule_id": p.rule_id,
                "matched_keyword": p.matched_keyword,
                "target_value": p.target_value,
                "rule_priority": p.rule_priority,
                "reason": p.override_reason,
            }
        return out


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _word_boundary_pattern(keyword: str) -> re.Pattern:
    """
    Compile a word-boundary-anchored regex for a keyword or multi-word phrase.

    re.escape() neutralises any regex metacharacters in the keyword string.
    \\b anchors are placed at the outer edges only, which is correct for both
    single words and multi-word phrases.

    Examples
    --------
    >>> _word_boundary_pattern("drain").search("drainage")   # None  ← bug fixed
    >>> _word_boundary_pattern("drain").search("drain")      # match
    >>> _word_boundary_pattern("live wire").search("live wire on road")  # match
    """
    return re.compile(r"\b" + re.escape(keyword.lower()) + r"\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Rule definitions
# ---------------------------------------------------------------------------

EMERGENCY_RULES: list[OverrideRule] = [
    # Live / exposed wire — electrocution risk
    OverrideRule(
        id="EMG_ELECTRICITY_LIVE_WIRE",
        match_type="EMERGENCY_OVERRIDE",
        target_value="ELECTRICITY",
        priority=100,
        keywords=(
            "live wire", "open wire", "exposed wire", "fallen wire",
            "taar gira", "khula wire", "khula taar",
        ),
        description="Live or exposed electrical wire — immediate electrocution risk",
    ),
    # Electric shock incident
    OverrideRule(
        id="EMG_ELECTRICITY_SHOCK",
        match_type="EMERGENCY_OVERRIDE",
        target_value="ELECTRICITY",
        priority=98,
        keywords=(
            "electric shock", "bijli ka jhatka", "current laga",
            "jhatka laga", "bijli lagi",
        ),
        description="Electric shock incident — electrical hazard with injury",
    ),
    # Active fire
    OverrideRule(
        id="EMG_PUBLIC_SAFETY_FIRE",
        match_type="EMERGENCY_OVERRIDE",
        target_value="PUBLIC_SAFETY",
        priority=96,
        keywords=(
            "fire", "aag lagi", "aag lag gayi", "catching fire", "on fire",
        ),
        description="Active fire — immediate life-safety emergency",
    ),
    # Structural collapse
    OverrideRule(
        id="EMG_PUBLIC_SAFETY_COLLAPSE",
        match_type="EMERGENCY_OVERRIDE",
        target_value="PUBLIC_SAFETY",
        priority=94,
        keywords=(
            "collapse", "collapsed", "building fell", "wall fell",
            "dheha gaya", "deewar giri",
        ),
        description="Structural collapse — immediate life-safety emergency",
    ),
]


CATEGORY_RULES: list[OverrideRule] = [
    # ── ELECTRICITY ──────────────────────────────────────────────────────────
    OverrideRule(
        id="CAT_ELECTRICITY_TRANSFORMER",
        match_type="CATEGORY_OVERRIDE",
        target_value="ELECTRICITY",
        priority=92,
        keywords=("transformer",),
        description="Transformer fault or reference → ELECTRICITY",
    ),
    OverrideRule(
        id="CAT_ELECTRICITY_INFRASTRUCTURE",
        match_type="CATEGORY_OVERRIDE",
        target_value="ELECTRICITY",
        priority=88,
        keywords=(
            # Both singular and plural / compound forms are listed explicitly because
            # \bstreet light\b does not match "street lighting" (no word boundary
            # before the "ing" suffix).
            "street light", "street lights", "street lighting",
            "streetlight", "streetlights",
            "power line", "power lines", "powerline",
            "electric pole", "electricity",
        ),
        description="Electrical infrastructure keyword → ELECTRICITY",
    ),
    OverrideRule(
        id="CAT_ELECTRICITY_HINGLISH_PHRASE",
        match_type="CATEGORY_OVERRIDE",
        target_value="ELECTRICITY",
        priority=85,
        keywords=(
            "bijli nahi", "bijli gayi", "bijli band", "current nahi",
            "light nahi jal", "roshni nahi",
        ),
        description="Hindi/Hinglish power-outage phrase → ELECTRICITY",
    ),
    # Single-word Hinglish hint — lower priority to avoid overriding multi-issue LLM judgement
    OverrideRule(
        id="CAT_ELECTRICITY_BIJLI",
        match_type="CATEGORY_OVERRIDE",
        target_value="ELECTRICITY",
        priority=65,
        keywords=("bijli",),
        description="Hindi 'bijli' (electricity) weak hint — only fires if nothing stronger matches",
    ),

    # ── PUBLIC_SAFETY ─────────────────────────────────────────────────────────
    OverrideRule(
        id="CAT_PUBLIC_SAFETY",
        match_type="CATEGORY_OVERRIDE",
        target_value="PUBLIC_SAFETY",
        priority=82,
        keywords=(
            "fight", "harassment", "theft", "unsafe", "crime",
            "robbery", "assault", "violence", "attack",
        ),
        description="Public safety keyword → PUBLIC_SAFETY",
    ),

    # ── WATER ────────────────────────────────────────────────────────────────
    OverrideRule(
        id="CAT_WATER_SUPPLY_EN",
        match_type="CATEGORY_OVERRIDE",
        target_value="WATER",
        priority=78,
        keywords=(
            "water supply", "no water", "tap water", "water leakage",
            "pipeline", "water contamination",
        ),
        description="English water supply/infrastructure keyword → WATER",
    ),
    OverrideRule(
        id="CAT_WATER_HINGLISH_PHRASE",
        match_type="CATEGORY_OVERRIDE",
        target_value="WATER",
        priority=75,
        keywords=(
            "pani nahi", "pani band", "nal band", "pani ki samasya",
            "pani nahi milta", "pani supply",
        ),
        description="Hindi/Hinglish water-absence phrase → WATER",
    ),
    # Single-word Hinglish hint
    OverrideRule(
        id="CAT_WATER_PANI",
        match_type="CATEGORY_OVERRIDE",
        target_value="WATER",
        priority=55,
        keywords=("pani",),
        description="Hindi 'pani' (water) weak hint — only fires if nothing stronger matches",
    ),

    # ── SANITATION ───────────────────────────────────────────────────────────
    # More-specific overflow phrases before generic single keywords
    OverrideRule(
        id="CAT_SANITATION_OVERFLOW",
        match_type="CATEGORY_OVERRIDE",
        target_value="SANITATION",
        priority=80,
        keywords=(
            "sewage overflow", "drain overflow", "sewer overflow", "nali overflow",
        ),
        description="Overflow phrase → SANITATION (high-confidence specific match)",
    ),
    OverrideRule(
        id="CAT_SANITATION_EN",
        match_type="CATEGORY_OVERRIDE",
        target_value="SANITATION",
        priority=75,
        # NOTE: "drain" uses \b — will NOT match "drainage" (bug fix vs old engine)
        keywords=("garbage", "trash", "waste", "sewage", "drain", "overflow"),
        description="English sanitation keyword → SANITATION",
    ),
    OverrideRule(
        id="CAT_SANITATION_HINGLISH_PHRASE",
        match_type="CATEGORY_OVERRIDE",
        target_value="SANITATION",
        priority=73,
        keywords=(
            "kachra nahi utha", "safai nahi", "nali jam",
            "nali bhari", "nali choki",
        ),
        description="Hindi/Hinglish sanitation phrase → SANITATION",
    ),
    OverrideRule(
        id="CAT_SANITATION_KACHRA",
        match_type="CATEGORY_OVERRIDE",
        target_value="SANITATION",
        priority=68,
        keywords=("kachra",),
        description="Hindi 'kachra' (garbage) → SANITATION",
    ),
    OverrideRule(
        id="CAT_SANITATION_NALI",
        match_type="CATEGORY_OVERRIDE",
        target_value="SANITATION",
        priority=62,
        # \bnali\b correctly matches "nali choki" but not "Naliwood" (hypothetical)
        keywords=("nali",),
        description="Hindi 'nali' (drain/gutter) → SANITATION",
    ),

    # ── ROADS ────────────────────────────────────────────────────────────────
    OverrideRule(
        id="CAT_ROADS_EN",
        match_type="CATEGORY_OVERRIDE",
        target_value="ROADS",
        priority=76,
        keywords=("pothole", "road damage", "road crack", "road collapsed"),
        description="English roads keyword → ROADS",
    ),
    OverrideRule(
        id="CAT_ROADS_HINGLISH",
        match_type="CATEGORY_OVERRIDE",
        target_value="ROADS",
        priority=68,
        # gadda/khadda are nouns (stable forms), not inflected verbs — safe to match
        keywords=("gadda", "khadda"),
        description="Hindi/Hinglish pothole words → ROADS",
    ),
]


PRIORITY_RULES: list[OverrideRule] = [
    # Accident or injury in progress
    OverrideRule(
        id="PRI_HIGH_ACCIDENT",
        match_type="PRIORITY_OVERRIDE",
        target_value="HIGH",
        priority=88,
        keywords=("accident", "hadsa"),
        description="Accident/injury event → HIGH priority",
    ),
    # Duration-based: 4+ days in English
    OverrideRule(
        id="PRI_HIGH_DURATION_EN",
        match_type="PRIORITY_OVERRIDE",
        target_value="HIGH",
        priority=85,
        patterns=(r"(\d+)\s*days?",),
        min_capture_int=4,
        description="Issue ongoing 4+ days (English 'days') → HIGH per civic rubric",
    ),
    # Duration-based: 4+ din in Hindi — fixes the existing regex blind spot
    OverrideRule(
        id="PRI_HIGH_DURATION_HI",
        match_type="PRIORITY_OVERRIDE",
        target_value="HIGH",
        priority=84,
        patterns=(r"(\d+)\s*din\b",),
        min_capture_int=4,
        description="Issue ongoing 4+ din (Hindi 'din') → HIGH per civic rubric",
    ),
    # Week-based expressions in Hindi/Hinglish
    OverrideRule(
        id="PRI_HIGH_DURATION_WEEK",
        match_type="PRIORITY_OVERRIDE",
        target_value="HIGH",
        priority=83,
        keywords=(
            # "se" forms — since X week(s) — most common in written complaints
            "ek hafte se", "1 hafte se", "do hafte se", "2 hafte se",
            "ek week se", "1 week se",
            # "ho gaya / ho gayi" forms — X week has passed
            "ek hafte ho gaya", "1 hafte ho gaya",
            "do hafte ho gaye", "2 hafte ho gaye",
            # "bhar se" — for a full week
            "hafte bhar se",
        ),
        description="Week-based Hindi/Hinglish duration expression → HIGH priority",
    ),
]


# ---------------------------------------------------------------------------
# Engine class
# ---------------------------------------------------------------------------

class OverrideEngine:
    """
    Evaluates a fixed rule set against complaint text.

    Instantiate once at module load time to amortise regex compilation.
    The instance is thread-safe after construction — all internal state is
    read-only.

    Parameters
    ----------
    rules : list[OverrideRule]
        The complete rule set. Typically ``EMERGENCY_RULES + CATEGORY_RULES +
        PRIORITY_RULES``. Pass a custom list in unit tests to isolate rules.

    Examples
    --------
    >>> engine = OverrideEngine(EMERGENCY_RULES + CATEGORY_RULES + PRIORITY_RULES)
    >>> d = engine.evaluate("3 din se pani nahi aa raha")
    >>> d.category_override.target_value
    'WATER'
    >>> d.priority_override  # 3 < 4 threshold, no priority override
    None
    """

    def __init__(self, rules: list[OverrideRule]) -> None:
        self._rules = rules
        # Pre-compile every keyword and raw pattern once at construction.
        # Structure: rule_id → [(display_string, compiled_pattern), ...]
        self._compiled: dict[str, list[tuple[str, re.Pattern]]] = {}
        for rule in rules:
            pairs: list[tuple[str, re.Pattern]] = []
            for kw in rule.keywords:
                pairs.append((kw, _word_boundary_pattern(kw)))
            for raw in rule.patterns:
                pairs.append((raw, re.compile(raw, re.IGNORECASE)))
            self._compiled[rule.id] = pairs

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, text: str) -> OverrideDecision:
        """
        Evaluate all rules against *text* and return the highest-priority
        match for each override type.

        The input text is NOT modified; normalisation (lowercase, strip) is
        applied internally only for matching.

        Parameters
        ----------
        text : str
            The sanitised civic complaint string (post-``sanitize_input``).

        Returns
        -------
        OverrideDecision
            Contains the winning MatchResult per override type, or None when
            no rule fires.
        """
        best_category: Optional[MatchResult] = None
        best_priority: Optional[MatchResult] = None

        for rule in self._rules:
            result = self._match_rule(rule, text)
            if result is None:
                continue

            if rule.match_type in ("CATEGORY_OVERRIDE", "EMERGENCY_OVERRIDE"):
                if best_category is None or rule.priority > best_category.rule_priority:
                    best_category = result

            if rule.match_type == "PRIORITY_OVERRIDE":
                if best_priority is None or rule.priority > best_priority.rule_priority:
                    best_priority = result
            elif rule.match_type == "EMERGENCY_OVERRIDE":
                # EMERGENCY_OVERRIDE unconditionally forces HIGH — synthesise a
                # priority MatchResult so the caller gets full provenance.
                emergency_pri = MatchResult(
                    rule_id=result.rule_id,
                    matched_keyword=result.matched_keyword,
                    match_type="EMERGENCY_OVERRIDE",
                    target_value="HIGH",
                    rule_priority=rule.priority,
                    override_reason=f"Emergency rule forces HIGH priority ({result.override_reason})",
                )
                if best_priority is None or rule.priority > best_priority.rule_priority:
                    best_priority = emergency_pri

        decision = OverrideDecision(
            category_override=best_category,
            priority_override=best_priority,
        )

        if decision.has_overrides:
            logger.debug({
                "event": "override_evaluated",
                "text_preview": text[:120],
                "overrides": decision.to_log_dict(),
            })

        return decision

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _match_rule(self, rule: OverrideRule, text: str) -> Optional[MatchResult]:
        """
        Return the first keyword/pattern in *rule* that matches *text*, or None.

        For rules with ``min_capture_int``, the captured integer in group 1 must
        meet the threshold; otherwise the match is skipped.
        """
        for keyword_repr, pattern in self._compiled[rule.id]:
            m = pattern.search(text)
            if m is None:
                continue
            if rule.min_capture_int is not None:
                try:
                    if int(m.group(1)) < rule.min_capture_int:
                        continue
                except (IndexError, ValueError):
                    continue
            return MatchResult(
                rule_id=rule.id,
                matched_keyword=keyword_repr,
                match_type=rule.match_type,
                target_value=rule.target_value,
                rule_priority=rule.priority,
                override_reason=rule.description or f"Matched '{keyword_repr}' via rule {rule.id}",
            )
        return None


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

#: Default engine instance loaded at module import.
#: classifier.py imports this directly so pattern compilation happens once at
#: startup, not per request.
default_engine = OverrideEngine(EMERGENCY_RULES + CATEGORY_RULES + PRIORITY_RULES)

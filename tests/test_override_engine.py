"""
Unit tests for the override engine.

Tests are organised in three groups:

1. Word-boundary bug fixes — every known substring collision from the old engine
2. Golden dataset regression — spot-checks from the golden evaluation dataset
3. Rule coverage — at least one positive and one negative test per rule id

Run with:
    python -m pytest tests/ -v
"""

import pytest
from override_engine import (
    OverrideEngine,
    OverrideRule,
    EMERGENCY_RULES,
    CATEGORY_RULES,
    PRIORITY_RULES,
    default_engine,
)


# ---------------------------------------------------------------------------
# Fixture — isolated engine using the full production rule set
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def engine() -> OverrideEngine:
    return default_engine


# ===========================================================================
# 1. Word-boundary bug fixes
#    Every case that the old `keyword in text.lower()` engine got wrong.
# ===========================================================================

class TestWordBoundaryFixes:
    """The core regression suite for PR-5. All of these were False Positives
    or False Negatives in the old substring-matching engine."""

    def test_drainage_does_not_trigger_drain_rule(self, engine):
        """'drainage' must NOT fire the SANITATION drain rule — old engine bug."""
        d = engine.evaluate("The drainage system in our colony is broken.")
        # No override should fire for SANITATION via drain keyword
        if d.category_override:
            assert d.category_override.rule_id != "CAT_SANITATION_EN", (
                "drainage matched the 'drain' keyword — word boundary fix failed"
            )

    def test_drain_word_fires_sanitation(self, engine):
        """'drain' as a standalone word must still fire SANITATION."""
        d = engine.evaluate("The drain near the bus stop is overflowing with sewage.")
        assert d.category_override is not None
        assert d.category_override.target_value == "SANITATION"

    def test_wireless_does_not_trigger_wire_rule(self, engine):
        """'wireless' must not match 'wire' — hypothetical collision check."""
        d = engine.evaluate("We need wireless internet in our area.")
        # No ELECTRICITY override should fire here
        assert d.category_override is None or d.category_override.target_value != "ELECTRICITY"

    def test_live_wire_triggers_emergency(self, engine):
        """'live wire' must fire EMERGENCY_OVERRIDE → ELECTRICITY + HIGH."""
        d = engine.evaluate("A live wire is hanging on the road near the school.")
        assert d.category_override is not None
        assert d.category_override.target_value == "ELECTRICITY"
        assert d.category_override.match_type == "EMERGENCY_OVERRIDE"
        assert d.priority_override is not None
        assert d.priority_override.target_value == "HIGH"

    def test_broad_road_does_not_trigger_road_rule(self, engine):
        """'broad' must not match a ROADS rule — guard against future rules."""
        d = engine.evaluate("The broad street near our house is clean.")
        # Only check that pothole/road-damage ROADS rules didn't fire incorrectly
        if d.category_override:
            assert d.category_override.rule_id not in (
                "CAT_ROADS_EN", "CAT_ROADS_HINGLISH"
            )

    def test_streetlighting_triggers_electricity(self, engine):
        """'street lighting' contains 'street light' as substring — should match."""
        d = engine.evaluate("There is no street lighting in Sector 12.")
        assert d.category_override is not None
        assert d.category_override.target_value == "ELECTRICITY"

    def test_4_din_triggers_high_priority(self, engine):
        """Hindi '4 din' (4 days) must now trigger HIGH priority — old engine missed this."""
        d = engine.evaluate("4 din se pani nahi aa raha hai.")
        assert d.priority_override is not None
        assert d.priority_override.target_value == "HIGH"
        assert d.priority_override.rule_id == "PRI_HIGH_DURATION_HI"

    def test_3_din_does_not_trigger_high_priority(self, engine):
        """'3 din' is below the 4-day threshold — must NOT fire HIGH."""
        d = engine.evaluate("3 din se kachra nahi utha hai.")
        # Priority override should not fire for 3 din
        if d.priority_override:
            assert d.priority_override.rule_id not in (
                "PRI_HIGH_DURATION_HI", "PRI_HIGH_DURATION_EN"
            )

    def test_7_days_triggers_high_priority(self, engine):
        """English '7 days' — must trigger HIGH via duration rule."""
        d = engine.evaluate("No water supply for 7 days now.")
        assert d.priority_override is not None
        assert d.priority_override.target_value == "HIGH"
        assert d.priority_override.rule_id == "PRI_HIGH_DURATION_EN"

    def test_2_days_does_not_trigger_high_priority(self, engine):
        """'2 days' is below threshold — must NOT trigger HIGH."""
        d = engine.evaluate("Street light broken for 2 days.")
        if d.priority_override:
            assert d.priority_override.rule_id not in (
                "PRI_HIGH_DURATION_EN", "PRI_HIGH_DURATION_HI"
            )


# ===========================================================================
# 2. Golden dataset regression tests
#    One test per CXP entry that exercises a known override path.
#    Only tests the override decision, not the full LLM pipeline.
# ===========================================================================

class TestGoldenDatasetOverrides:

    def test_cxp_0001_pothole_fires_roads(self, engine):
        """CXP-0001: pothole near ISBT → ROADS override."""
        d = engine.evaluate(
            "There is a huge pothole on the main road near ISBT bus stand. "
            "Two-wheelers have already fallen. This has been here for 14 days."
        )
        assert d.category_override.target_value == "ROADS"
        assert d.priority_override.target_value == "HIGH"  # 14 days

    def test_cxp_0012_transformer_beats_road_crack(self, engine):
        """CXP-0012: 'transformer' (priority 92) beats 'road crack' (priority 76)."""
        d = engine.evaluate(
            "There is a road crack near the transformer at the main chowk. "
            "The transformer is leaning dangerously."
        )
        assert d.category_override is not None
        assert d.category_override.target_value == "ELECTRICITY"
        assert d.category_override.rule_id == "CAT_ELECTRICITY_TRANSFORMER"

    def test_cxp_0014_water_supply_pipeline(self, engine):
        """CXP-0014: 'water supply' + '5 days' → WATER + HIGH."""
        d = engine.evaluate(
            "The water supply pipeline near Lal Bagh has burst. "
            "Water is flowing on the road for the past 5 days."
        )
        assert d.category_override.target_value == "WATER"
        assert d.priority_override.target_value == "HIGH"

    def test_cxp_0017_no_water_7_days(self, engine):
        """CXP-0017: 'no water' + '7 days' → WATER + HIGH."""
        d = engine.evaluate("No water in our taps for 7 days now!")
        assert d.category_override.target_value == "WATER"
        assert d.priority_override.target_value == "HIGH"

    def test_cxp_0023_pani_nahi_4_din(self, engine):
        """CXP-0023: 'pani nahi' + '4 din' → WATER + HIGH (Hindi duration fix)."""
        d = engine.evaluate("4 din se no water supply aa rahi hai hamare area mein.")
        assert d.category_override.target_value == "WATER"
        assert d.priority_override is not None
        assert d.priority_override.target_value == "HIGH"

    def test_cxp_0038_live_wire_emergency(self, engine):
        """CXP-0038: 'live wire' → EMERGENCY_OVERRIDE → ELECTRICITY + HIGH."""
        d = engine.evaluate(
            "A live wire has fallen on the street near the children's playground! "
            "Someone could get electrocuted!"
        )
        assert d.category_override.target_value == "ELECTRICITY"
        assert d.category_override.match_type == "EMERGENCY_OVERRIDE"
        assert d.priority_override.target_value == "HIGH"
        assert d.priority_override.match_type == "EMERGENCY_OVERRIDE"

    def test_cxp_0046_electric_shock(self, engine):
        """CXP-0046: 'electric shock' → EMERGENCY → ELECTRICITY + HIGH."""
        d = engine.evaluate(
            "Mere bete ko subah bahar khelte waqt electric shock laga. Khula hua wire tha gali mein."
        )
        assert d.category_override.target_value == "ELECTRICITY"
        assert d.priority_override.target_value == "HIGH"
        assert d.category_override.match_type == "EMERGENCY_OVERRIDE"

    def test_cxp_0052_collapse_fires_high(self, engine):
        """CXP-0052: 'collapse' → EMG_PUBLIC_SAFETY_COLLAPSE → HIGH priority."""
        d = engine.evaluate(
            "The scaffolding looks like it could collapse any moment. "
            "Children from the school walk there daily."
        )
        assert d.priority_override is not None
        assert d.priority_override.target_value == "HIGH"

    def test_cxp_0055_fight_plus_accident(self, engine):
        """CXP-0055: 'fight' → PUBLIC_SAFETY, 'accident' → HIGH."""
        d = engine.evaluate(
            "Ganesh Mandir ke paas do groups mein fight chal rahi hai. "
            "Ek bande ko accident ho gaya. Ambulance aur police dono bhejo."
        )
        assert d.category_override.target_value == "PUBLIC_SAFETY"
        assert d.priority_override.target_value == "HIGH"

    def test_cxp_0068_streetlight_6_din(self, engine):
        """CXP-0068: 'streetlight' + '6 din' → ELECTRICITY + HIGH."""
        d = engine.evaluate(
            "Old age home ke paas ka streetlight kharab hai 6 din se. "
            "Elderly log bahut darr rahe hain."
        )
        assert d.category_override.target_value == "ELECTRICITY"
        assert d.priority_override is not None
        assert d.priority_override.target_value == "HIGH"

    def test_cxp_0078_fire_emergency(self, engine):
        """CXP-0078: 'fire' → EMERGENCY_OVERRIDE → PUBLIC_SAFETY + HIGH."""
        d = engine.evaluate(
            "Fire in a house at Railway Colony! Please send the fire brigade immediately!"
        )
        assert d.category_override.target_value == "PUBLIC_SAFETY"
        assert d.priority_override.target_value == "HIGH"
        assert d.category_override.match_type == "EMERGENCY_OVERRIDE"

    def test_cxp_0079_drainage_does_not_fire_drain_rule(self, engine):
        """CXP-0079: 'drainage' must NOT fire \\bdrain\\b — the PR-5 core bug fix."""
        text = "Sadak pe paani bhar gaya hai 4 din se. Barish nahi thi lekin drainage system kaam nahi kar raha."
        d = engine.evaluate(text)
        # After the fix, 'drainage' no longer matches '\bdrain\b'
        if d.category_override:
            assert d.category_override.rule_id != "CAT_SANITATION_EN", (
                "drainage still matches 'drain' — word boundary fix has a bug"
            )
        # Priority: 4 din → HIGH (new Hindi duration rule)
        assert d.priority_override is not None
        assert d.priority_override.target_value == "HIGH"

    def test_cxp_0037_ek_hafte_se_week_rule(self, engine):
        """CXP-0037: 'ek hafte se' → HIGH via week duration rule."""
        d = engine.evaluate(
            "Bijli ka transformer gaya hai aur puri colony andhere mein hai. 1 hafte ho gaya hai."
        )
        assert d.priority_override is not None
        assert d.priority_override.target_value == "HIGH"

    def test_cxp_0029_nali_fires_sanitation(self, engine):
        """CXP-0029: 'nali choki' (blocked drain) → SANITATION.

        'nali choki' is an exact phrase in CAT_SANITATION_HINGLISH_PHRASE (priority 73)
        which correctly outranks the bare 'nali' single-word rule (priority 62).
        The civic routing is correct — SANITATION via the more specific phrase.
        """
        d = engine.evaluate("Nali choki hai aur paani baahar nikal raha hai.")
        assert d.category_override is not None
        assert d.category_override.target_value == "SANITATION"
        assert d.category_override.rule_id == "CAT_SANITATION_HINGLISH_PHRASE"

    def test_cxp_0013_pani_nahi_phrase(self, engine):
        """CXP-0013: 'pani nahi' phrase → WATER (higher priority than bare 'pani')."""
        d = engine.evaluate("3 din se pani nahi aa raha hai hamare ward mein.")
        assert d.category_override is not None
        assert d.category_override.target_value == "WATER"
        # Should match the phrase rule, not the weak single-word rule
        assert d.category_override.rule_id == "CAT_WATER_HINGLISH_PHRASE"


# ===========================================================================
# 3. Rule coverage — positive and negative per rule id
# ===========================================================================

class TestRuleCoverage:

    # ── EMERGENCY rules ──────────────────────────────────────────────────────

    def test_emg_electricity_live_wire_positive(self, engine):
        d = engine.evaluate("There is a live wire on the ground near the market.")
        assert d.category_override.rule_id == "EMG_ELECTRICITY_LIVE_WIRE"

    def test_emg_electricity_live_wire_negative(self, engine):
        d = engine.evaluate("The transformer in our area has stopped working.")
        assert d.category_override.rule_id != "EMG_ELECTRICITY_LIVE_WIRE"

    def test_emg_electricity_shock_positive(self, engine):
        # Deliberately avoids any wire/open-wire phrase so EMG_ELECTRICITY_LIVE_WIRE
        # (priority 100) does not outrank EMG_ELECTRICITY_SHOCK (priority 98).
        d = engine.evaluate("My child received an electric shock near the community tubewell.")
        assert d.category_override.rule_id == "EMG_ELECTRICITY_SHOCK"

    def test_emg_public_safety_fire_positive(self, engine):
        d = engine.evaluate("There is a fire at the house on Main Street!")
        assert d.category_override.rule_id == "EMG_PUBLIC_SAFETY_FIRE"
        assert d.priority_override.target_value == "HIGH"

    def test_emg_public_safety_collapse_positive(self, engine):
        d = engine.evaluate("The old building wall has collapsed on the road.")
        assert d.category_override.rule_id == "EMG_PUBLIC_SAFETY_COLLAPSE"

    # ── CATEGORY rules ───────────────────────────────────────────────────────

    def test_cat_electricity_transformer_positive(self, engine):
        d = engine.evaluate("The transformer has been making loud noises for 3 days.")
        assert d.category_override.target_value == "ELECTRICITY"
        assert d.category_override.rule_id == "CAT_ELECTRICITY_TRANSFORMER"

    def test_cat_electricity_infrastructure_streetlight(self, engine):
        d = engine.evaluate("Street light near our house has been broken for a week.")
        assert d.category_override.rule_id == "CAT_ELECTRICITY_INFRASTRUCTURE"
        assert d.category_override.target_value == "ELECTRICITY"

    def test_cat_electricity_hinglish_bijli_nahi(self, engine):
        d = engine.evaluate("Hamare mohalle mein bijli nahi aa rahi 2 dino se.")
        assert d.category_override.rule_id == "CAT_ELECTRICITY_HINGLISH_PHRASE"

    def test_cat_electricity_bijli_single_word(self, engine):
        d = engine.evaluate("Bijli ka bill galat aaya hai.")
        # Should still fire ELECTRICITY via the weak bijli rule
        assert d.category_override is not None
        assert d.category_override.target_value == "ELECTRICITY"

    def test_cat_public_safety_harassment(self, engine):
        d = engine.evaluate("Women face harassment at the bus stop every evening.")
        assert d.category_override.target_value == "PUBLIC_SAFETY"
        assert d.category_override.rule_id == "CAT_PUBLIC_SAFETY"

    def test_cat_public_safety_theft(self, engine):
        d = engine.evaluate("There was a theft in my area last night.")
        assert d.category_override.target_value == "PUBLIC_SAFETY"

    def test_cat_water_supply_en_positive(self, engine):
        d = engine.evaluate("Water supply has been cut in our area for 3 days.")
        assert d.category_override.target_value == "WATER"
        assert d.category_override.rule_id == "CAT_WATER_SUPPLY_EN"

    def test_cat_water_no_water_phrase(self, engine):
        d = engine.evaluate("No water has come for 5 days. We are suffering.")
        assert d.category_override.target_value == "WATER"

    def test_cat_water_hinglish_pani_nahi(self, engine):
        d = engine.evaluate("Pani nahi aa raha 3 din se.")
        assert d.category_override.rule_id == "CAT_WATER_HINGLISH_PHRASE"

    def test_cat_sanitation_overflow_phrase_beats_single_word(self, engine):
        """'drain overflow' phrase rule (priority 80) beats bare 'drain' rule (75)."""
        d = engine.evaluate("There is a drain overflow near the bus stand causing flooding.")
        assert d.category_override.rule_id == "CAT_SANITATION_OVERFLOW"

    def test_cat_sanitation_garbage(self, engine):
        d = engine.evaluate("Garbage has not been collected for a week.")
        assert d.category_override.target_value == "SANITATION"

    def test_cat_sanitation_kachra(self, engine):
        d = engine.evaluate("Kachra uthane wale 5 din se nahi aaye.")
        assert d.category_override.target_value == "SANITATION"
        assert d.category_override.rule_id == "CAT_SANITATION_KACHRA"

    def test_cat_sanitation_nali_positive(self, engine):
        d = engine.evaluate("Nali jam ho gayi hai aur ganda paani baahar nikal raha hai.")
        assert d.category_override.target_value == "SANITATION"

    def test_cat_sanitation_drain_not_drainage(self, engine):
        """Explicit boundary check: 'drainage' must NOT trigger SANITATION via 'drain'."""
        text = "The drainage network in our ward was built 40 years ago."
        d = engine.evaluate(text)
        if d.category_override:
            assert "drain" not in d.category_override.matched_keyword.lower() or \
                   d.category_override.matched_keyword.lower() != "drain"

    def test_cat_roads_pothole(self, engine):
        d = engine.evaluate("There is a pothole on the main road causing accidents.")
        assert d.category_override.target_value == "ROADS"
        assert d.category_override.rule_id == "CAT_ROADS_EN"

    def test_cat_roads_hinglish_gadda(self, engine):
        d = engine.evaluate("Sadak mein bada sa gadda hai, log gir rahe hain.")
        assert d.category_override.target_value == "ROADS"
        assert d.category_override.rule_id == "CAT_ROADS_HINGLISH"

    # ── PRIORITY rules ───────────────────────────────────────────────────────

    def test_pri_high_accident(self, engine):
        d = engine.evaluate("There was an accident near the school gate today.")
        assert d.priority_override is not None
        assert d.priority_override.target_value == "HIGH"
        assert d.priority_override.rule_id == "PRI_HIGH_ACCIDENT"

    def test_pri_high_duration_en_4_days(self, engine):
        d = engine.evaluate("The road has been broken for 4 days.")
        assert d.priority_override is not None
        assert d.priority_override.rule_id == "PRI_HIGH_DURATION_EN"

    def test_pri_high_duration_en_exactly_3_days_no_fire(self, engine):
        d = engine.evaluate("Street light not working for 3 days.")
        if d.priority_override:
            assert d.priority_override.rule_id not in (
                "PRI_HIGH_DURATION_EN", "PRI_HIGH_DURATION_HI"
            )

    def test_pri_high_duration_hi_4_din(self, engine):
        d = engine.evaluate("4 din se bijli nahi aa rahi puri colony mein.")
        assert d.priority_override is not None
        assert d.priority_override.rule_id == "PRI_HIGH_DURATION_HI"

    def test_pri_high_duration_hi_10_din(self, engine):
        d = engine.evaluate("10 din se kachra nahi utha.")
        assert d.priority_override is not None
        assert d.priority_override.target_value == "HIGH"

    def test_pri_high_duration_week_ek_hafte(self, engine):
        d = engine.evaluate("Ek hafte se bijli ka transformer gaya hua hai.")
        assert d.priority_override is not None
        assert d.priority_override.rule_id == "PRI_HIGH_DURATION_WEEK"

    def test_pri_high_duration_week_1_hafte_se(self, engine):
        d = engine.evaluate("1 hafte se road repair band ho gayi hai.")
        assert d.priority_override is not None
        assert d.priority_override.rule_id == "PRI_HIGH_DURATION_WEEK"


# ===========================================================================
# 4. Priority conflict resolution
#    When two rules of the same type match, higher priority wins.
# ===========================================================================

class TestPriorityConflictResolution:

    def test_transformer_beats_pothole(self, engine):
        """transformer (priority 92) > pothole (priority 76) — ELECTRICITY wins."""
        d = engine.evaluate(
            "There is a pothole near the transformer which is leaning over the road."
        )
        assert d.category_override.target_value == "ELECTRICITY"
        assert d.category_override.rule_id == "CAT_ELECTRICITY_TRANSFORMER"

    def test_live_wire_beats_transformer(self, engine):
        """EMG_ELECTRICITY_LIVE_WIRE (priority 100) > CAT_ELECTRICITY_TRANSFORMER (92)."""
        d = engine.evaluate("A live wire is dangling from the transformer on the road.")
        assert d.category_override.rule_id == "EMG_ELECTRICITY_LIVE_WIRE"
        assert d.category_override.match_type == "EMERGENCY_OVERRIDE"

    def test_drain_overflow_phrase_beats_drain_single(self, engine):
        """CAT_SANITATION_OVERFLOW (priority 80) > CAT_SANITATION_EN drain (priority 75)."""
        d = engine.evaluate("There is a drain overflow outside our building.")
        assert d.category_override.rule_id == "CAT_SANITATION_OVERFLOW"

    def test_pani_nahi_phrase_beats_bare_pani(self, engine):
        """CAT_WATER_HINGLISH_PHRASE (priority 75) > CAT_WATER_PANI (priority 55)."""
        d = engine.evaluate("Pani nahi aa raha kal se.")
        assert d.category_override.rule_id == "CAT_WATER_HINGLISH_PHRASE"

    def test_emergency_priority_beats_duration_priority(self, engine):
        """EMG_ELECTRICITY_SHOCK (priority 98) > PRI_HIGH_DURATION_EN (priority 85)."""
        d = engine.evaluate("My son got an electric shock. This happened 4 days ago.")
        assert d.priority_override.rule_id == "EMG_ELECTRICITY_SHOCK" or \
               d.priority_override.match_type == "EMERGENCY_OVERRIDE"
        assert d.priority_override.target_value == "HIGH"

    def test_no_override_when_no_keywords(self, engine):
        """Complaint with no civic keywords must return empty decision."""
        d = engine.evaluate(
            "I want to know the process to apply for a birth certificate."
        )
        assert d.category_override is None
        assert d.priority_override is None
        assert not d.has_overrides

    def test_multiple_category_keywords_highest_priority_wins(self, engine):
        """CXP-0072 style: pothole + streetlight + garbage — ELECTRICITY wins."""
        d = engine.evaluate(
            "Ward 7 has three problems: pothole on main road, streetlight not working, "
            "and garbage dump on the corner."
        )
        # ELECTRICITY infrastructure rule (priority 88) beats ROADS (76) and SANITATION (75)
        assert d.category_override.target_value == "ELECTRICITY"


# ===========================================================================
# 5. OverrideDecision serialisation
# ===========================================================================

class TestOverrideDecisionSerialization:

    def test_to_log_dict_no_overrides(self, engine):
        d = engine.evaluate("The birth certificate office is closed today.")
        assert d.to_log_dict() == {}

    def test_to_log_dict_category_only(self, engine):
        d = engine.evaluate("The garbage has not been collected for 2 days.")
        log = d.to_log_dict()
        assert "category_override" in log
        assert log["category_override"]["target_value"] == "SANITATION"
        assert "rule_id" in log["category_override"]
        assert "matched_keyword" in log["category_override"]
        assert "reason" in log["category_override"]

    def test_to_log_dict_both_overrides(self, engine):
        d = engine.evaluate(
            "No water in our taps for 7 days. We are suffering badly."
        )
        log = d.to_log_dict()
        assert "category_override" in log
        assert "priority_override" in log
        assert log["category_override"]["target_value"] == "WATER"
        assert log["priority_override"]["target_value"] == "HIGH"

    def test_match_result_fields_present(self, engine):
        d = engine.evaluate("The transformer near our house is making sparks.")
        assert d.category_override is not None
        mr = d.category_override
        assert mr.rule_id
        assert mr.matched_keyword
        assert mr.match_type in ("CATEGORY_OVERRIDE", "PRIORITY_OVERRIDE", "EMERGENCY_OVERRIDE")
        assert mr.target_value
        assert isinstance(mr.rule_priority, int)
        assert mr.override_reason


# ===========================================================================
# 6. Custom rule isolation — verifying engine works with a subset of rules
# ===========================================================================

class TestCustomRuleIsolation:

    def test_single_rule_engine(self):
        """Engine with one rule only fires on exact keyword."""
        single = OverrideEngine([
            OverrideRule(
                id="TEST_ONLY",
                match_type="CATEGORY_OVERRIDE",
                target_value="WATER",
                priority=99,
                keywords=("pipe burst",),
                description="Test rule",
            )
        ])
        d = single.evaluate("There is a pipe burst on the main road.")
        assert d.category_override.target_value == "WATER"
        assert d.category_override.rule_id == "TEST_ONLY"

    def test_single_rule_engine_no_match(self):
        single = OverrideEngine([
            OverrideRule(
                id="TEST_ONLY",
                match_type="CATEGORY_OVERRIDE",
                target_value="WATER",
                priority=99,
                keywords=("pipe burst",),
                description="Test rule",
            )
        ])
        d = single.evaluate("There is a garbage problem in our area.")
        assert d.category_override is None

    def test_rule_missing_keywords_raises(self):
        with pytest.raises(ValueError, match="must define at least one keyword or pattern"):
            OverrideRule(
                id="INVALID",
                match_type="CATEGORY_OVERRIDE",
                target_value="WATER",
                priority=50,
            )

    def test_duration_pattern_with_threshold(self):
        dur_rule = OverrideRule(
            id="DUR_TEST",
            match_type="PRIORITY_OVERRIDE",
            target_value="HIGH",
            priority=80,
            patterns=(r"(\d+)\s*days?",),
            min_capture_int=4,
        )
        eng = OverrideEngine([dur_rule])

        # 4 days → fires
        assert eng.evaluate("Issue for 4 days").priority_override is not None
        # 10 days → fires
        assert eng.evaluate("10 days without water").priority_override is not None
        # 3 days → does not fire
        assert eng.evaluate("3 days since complaint").priority_override is None
        # 0 days → does not fire
        assert eng.evaluate("0 days only").priority_override is None

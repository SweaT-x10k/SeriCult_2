import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict as P

GOOD = dict(temperature=25, humidity=68, leaf_quality=8,
            feeding_frequency=4, larval_density=3, instar_duration=5, breed="hybrid")


def test_returns_three_targets():
    r = P.predict_one(**GOOD)
    assert set(r["predictions"]) == {"cocoon_weight", "shell_ratio", "filament_length"}
    assert r["warnings"] == []


def test_prediction_values_are_realistic():
    p = P.predict_one(**GOOD)["predictions"]
    assert 0.9 < p["cocoon_weight"] < 2.5
    assert 0.15 <= p["shell_ratio"] <= 0.25
    assert 550 <= p["filament_length"] <= 960


def test_sweet_spot_beats_extremes():
    best = P.predict_one(**GOOD)["predictions"]["cocoon_weight"]
    hot = P.predict_one(**{**GOOD, "temperature": 36})["predictions"]["cocoon_weight"]
    dry = P.predict_one(**{**GOOD, "humidity": 45})["predictions"]["cocoon_weight"]
    assert best > hot and best > dry


def test_better_leaf_and_lower_density_help():
    base = P.predict_one(**{**GOOD, "leaf_quality": 3, "larval_density": 8})["predictions"]["cocoon_weight"]
    better = P.predict_one(**{**GOOD, "leaf_quality": 9, "larval_density": 2})["predictions"]["cocoon_weight"]
    assert better > base


def test_batch_matches_single():
    rows = pd.DataFrame([GOOD, {**GOOD, "temperature": 30, "breed": "bivoltine"}])
    batch = P.predict_batch(rows)
    for i, row in rows.iterrows():
        single = P.predict_one(**row.to_dict())["predictions"]
        assert batch.loc[i, "predicted_cocoon_weight"] == pytest.approx(single["cocoon_weight"])


def test_outside_training_range_warns_but_predicts():
    r = P.predict_one(**{**GOOD, "temperature": 5})
    assert r["warnings"] and "temperature" in r["warnings"][0]


@pytest.mark.parametrize("bad", [
    {"temperature": 80}, {"humidity": 120}, {"leaf_quality": 0},
    {"breed": "mulberry"}, {"temperature": "hot"},
])
def test_impossible_input_raises(bad):
    with pytest.raises(ValueError):
        P.predict_one(**{**GOOD, **bad})


def test_missing_field_raises():
    g = dict(GOOD); g.pop("humidity")
    with pytest.raises(ValueError, match="humidity"):
        P.predict_one(**g)


def test_csv_missing_column_and_bad_row_number():
    with pytest.raises(ValueError, match="missing columns"):
        P.predict_batch(pd.DataFrame([GOOD]).drop(columns=["breed"]))
    rows = pd.DataFrame([GOOD, {**GOOD, "humidity": 150}])
    with pytest.raises(ValueError, match="Row 2"):
        P.predict_batch(rows)


def test_what_if_curve_peaks_near_ideal_temperature():
    vals, preds = P.what_if_curve("temperature", 15, 38, GOOD)
    assert abs(vals[preds.argmax()] - 25) < 4


def test_explanation_adds_up_to_prediction():
    ex = P.explain_one(**GOOD)
    direct = P.predict_one(**GOOD)["predictions"]["cocoon_weight"]
    assert ex["prediction"] == pytest.approx(direct, abs=1e-6)
    assert {r["feature"] for r in ex["contributions"]} == set(P.HARD_LIMITS) | {"breed"}


def test_explanation_shows_bad_humidity_hurts():
    ex = P.explain_one(**{**GOOD, "humidity": 45})
    hum = next(r for r in ex["contributions"] if r["feature"] == "humidity")
    assert hum["effect"] < 0


def test_grade_cutoffs():
    assert P.grade(1.7) == "Good" and P.grade(1.5) == "Good"
    assert P.grade(1.3) == "Average" and P.grade(1.2) == "Average"
    assert P.grade(1.0) == "Poor"


def test_prediction_includes_grade_and_ordered_ranges():
    r = P.predict_one(**GOOD)
    assert r["grade"] == P.grade(r["predictions"]["cocoon_weight"])
    assert r["ranges"] is not None
    for t, (lo, hi) in r["ranges"].items():
        assert lo <= r["predictions"][t] <= hi


def test_ranges_stay_inside_possible_values():
    r = P.predict_one(**GOOD)
    lo, hi = r["ranges"]["shell_ratio"]
    assert 0.15 <= lo and hi <= 0.25


def test_find_best_improves_and_stays_in_range():
    base = {**GOOD, "temperature": 31, "humidity": 55, "leaf_quality": 5, "larval_density": 7}
    res = P.find_best(base, ["humidity", "leaf_quality", "larval_density"])
    assert res["best_value"] >= res["current_value"]
    assert res["best_value"] > res["current_value"] + 0.1
    for f, v in res["best"].items():
        lo, hi = P.TRAIN_RANGES[f]
        assert lo <= v <= hi


def test_find_best_respects_fixed_conditions_and_finds_sweet_spot():
    res = P.find_best({**GOOD, "temperature": 18, "humidity": 50}, ["temperature", "humidity"])
    assert 22 <= res["best"]["temperature"] <= 28
    assert 60 <= res["best"]["humidity"] <= 76
    fixed = P.find_best({**GOOD, "temperature": 31}, ["humidity"])
    assert set(fixed["best"]) == {"humidity"}


def test_find_best_rejects_unsearchable_condition():
    with pytest.raises(ValueError):
        P.find_best(GOOD, ["breed"])


def test_balanced_search_compares_outcomes_on_a_common_scale(monkeypatch):
    candidates = pd.DataFrame({
        "temperature": [25., 24., 26., 27.],
        "predicted_cocoon_weight": [1.0, 1.65, 2.0, 1.5],
        "predicted_shell_ratio": [.15, .23, .20, .25],
        "predicted_filament_length": [600., 900., 650., 850.],
    })
    monkeypatch.setattr(P, "_search_predictions", lambda *args: candidates)
    result = P.find_tradeoffs(GOOD, ["temperature"])
    assert result["current"] == dict(zip(P.TARGET_BOUNDS, (1.0, .15, 600.)))
    assert [(option["label"], option["settings"]["temperature"]) for option in result["options"]] == [
        ("Equal priority", 24.), ("Weight priority", 26.), ("Shell ratio priority", 27.),
    ]


def test_saleable_yield_converts_grams_to_kilograms():
    assert P.estimate_saleable_yield(10_000, 85, 1.8) == pytest.approx(15.3)
    assert P.estimate_saleable_yield(10_000, 0, 1.8) == 0
    assert P.estimate_saleable_yield(10_000, 100, 1.8) == 18


def test_results_tables_load():
    res = P.load_results()
    assert "comparison" in res and "R2" in res["comparison"].columns

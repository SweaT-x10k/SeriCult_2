import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import notebook_runtime as ML


BASE = dict(temperature=25, humidity=68, leaf_quality=7, feeding_frequency=4,
            larval_density=4, instar_duration=5, breed="hybrid")


def test_simulator_reproduces_training_dataset_with_original_seeds():
    pd.testing.assert_frame_equal(ML.simulate_batches(), pd.read_csv(ML.DATA_PATH))


def test_climate_grid_uses_model_predictions_at_current_setting():
    grid = ML.climate_grid(BASE)
    assert grid["predictions"].shape == (57, 57)
    row = list(grid["humidity"]).index(BASE["humidity"])
    col = list(grid["temperature"]).index(BASE["temperature"])
    prediction = ML.predict_one(**BASE)["predictions"]["cocoon_weight"]
    assert grid["predictions"][row, col] == pytest.approx(prediction)
    assert grid["peak"][2] == grid["predictions"].max()


def test_similarity_count_only_uses_rows_close_on_every_driver():
    training = ML.training_conditions()
    assert len(training) == 2_000
    assert ML.count_similar_batches(BASE, training) >= ML.SPARSE_MATCH_COUNT
    assert ML.count_similar_batches({**BASE, "temperature": 40, "humidity": 98}, training) == 0


def test_range_audit_uses_independent_batches_and_accounts_for_all_outcomes():
    audit = ML.evaluate_prediction_ranges()
    assert audit["total"] == ML.AUDIT_BATCHES
    assert {row["target"] for row in audit["metrics"]} == set(ML.TARGET_BOUNDS)
    for row in audit["metrics"]:
        assert row["covered"] + row["below"] + row["above"] == audit["total"]
        assert 0.7 < row["covered"] / audit["total"] < 0.9
        groups = [group for group in audit["by_support"] if group["target"] == row["target"]]
        assert {group["support"] for group in groups} == {"Sparse", "Supported"}
        assert sum(group["batches"] for group in groups) == audit["total"]
        assert sum(group["covered"] for group in groups) == row["covered"]
        assert all(group["mae"] > 0 for group in groups)


def test_search_checks_the_entire_small_grid_and_keeps_off_grid_base(monkeypatch):
    monkeypatch.setattr(ML, "_predict_frame", lambda rows: rows)
    base = {**BASE, "temperature": 24.75}
    free = ["temperature", "humidity"]
    rows = ML._search_predictions(base, free, n=6000, seed=42)
    assert rows.iloc[0].to_dict() == base
    grid = rows.iloc[1:]
    assert len(grid) == 57 * 57 and not grid.duplicated(free).any()
    assert set(grid.temperature) == {12 + i / 2 for i in range(57)}
    assert set(grid.humidity) == set(range(43, 100))
    assert rows.drop(columns=free).drop_duplicates().shape[0] == 1


def test_large_search_samples_distinct_settings_reproducibly(monkeypatch):
    monkeypatch.setattr(ML, "_predict_frame", lambda rows: rows)
    base = {**BASE, "temperature": 24.75}
    free = list(ML.SEARCH_STEPS)
    rows = ML._search_predictions(base, free, n=6000, seed=7)
    assert len(rows) == 6001 and not rows.duplicated(free).any()
    pd.testing.assert_frame_equal(rows, ML._search_predictions(base, free, n=6000, seed=7))


def test_similarity_counts_include_threshold_and_require_all_drivers():
    training = pd.DataFrame([BASE, {**BASE, "temperature": 27, "humidity": 73},
                             {**BASE, "temperature": 27.01}, {**BASE, "larval_density": 6}])
    queries = pd.DataFrame([BASE, {**BASE, "temperature": 40}])
    assert ML._similarity_counts(queries, training).tolist() == [2, 0]

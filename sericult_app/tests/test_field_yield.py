import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import field_yield as F


@pytest.fixture
def batches(tmp_path):
    # Fabricated records check the pipeline. They are never used as farm evidence.
    rows = []
    for farm in range(3):
        for season in range(3):
            for breed in ("bivoltine", "hybrid"):
                larvae = 2000 + season * 100 + farm * 1000
                rows.append({
                    "batch_id": len(rows), "farm_id": f"F{farm}", "season_id": f"2025-S{season}",
                    "breed": breed, "season": f"S{season}", "starting_larvae": larvae,
                    "temperature": 24 + farm, "humidity": 66 + season, "leaf_quality": 7,
                    "larval_density": 4, "saleable_yield_kg": larvae * (1.3 + farm * .1 + season * .05) / 1000,
                })
    path = tmp_path / "batches.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("group", F.GROUP_OPTIONS)
def test_field_validation_holds_out_whole_groups_and_reports_errors(batches, group):
    data = F.read_field_batches(batches)
    bundle, comparison, predictions, groups = F.evaluate_and_fit(data, group, "Test fixture")
    assert predictions.groupby(group)["fold"].nunique().eq(1).all()
    assert bundle["folds"] == groups.shape[0] == 3
    assert len(predictions) == len(data)
    assert comparison.set_index("model").loc["Full model", "mae_kg"] == pytest.approx(
        predictions["absolute_error_kg"].mean()
    )
    assert np.isfinite(F.predict_yield_kg(bundle["model"], data.assign(breed="unseen", season="unseen"))).all()


def test_field_validation_rejects_one_group(batches):
    data = F.read_field_batches(batches).assign(farm_id="one")
    with pytest.raises(ValueError, match="At least two"):
        F.evaluate_and_fit(data, "farm_id", "Test fixture")

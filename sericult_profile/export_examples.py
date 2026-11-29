"""Export the site's three presets from the existing SeriCult model."""

import json
from pathlib import Path
import sys

SITE = Path(__file__).resolve().parent
sys.path.insert(0, str(SITE.parent / "sericult_app"))
from notebook_runtime import predict_one


def main():
    baseline = {
        "temperature": 25, "humidity": 68, "leaf_quality": 7,
        "feeding_frequency": 4, "larval_density": 4, "instar_duration": 5, "breed": "hybrid",
    }
    common_note = "All scenarios use a hybrid breed, four feedings per day, and a five-day instar duration."
    examples = {
        "baseline": (baseline, "Baseline for the dashboard demo. " + common_note),
        "cool": ({**baseline, "temperature": 17}, "Only temperature changes from the baseline. " + common_note),
        "hot": (
            {**baseline, "temperature": 34, "humidity": 50, "leaf_quality": 5, "larval_density": 7},
            "This scenario changes multiple inputs. Training coverage is sparse at 34 °C.",
        ),
    }
    scenarios = {
        name: {"inputs": conditions, "predictions": predict_one(**conditions)["predictions"], "note": note}
        for name, (conditions, note) in examples.items()
    }
    encoded = json.dumps(scenarios, ensure_ascii=False, indent=2)
    (SITE / "assets" / "model-data.js").write_text(f"const SERICULT_SCENARIOS = {encoded};\n", encoding="utf-8")


if __name__ == "__main__":
    main()

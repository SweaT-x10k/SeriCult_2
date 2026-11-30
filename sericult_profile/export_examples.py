"""Export the site's three presets from the existing SeriCult model."""

import json
from pathlib import Path
import sys

SITE = Path(__file__).resolve().parent
sys.path.insert(0, str(SITE.parent / "sericult_app"))
from notebook_runtime import predict_one


def main():
    examples = json.loads((SITE.parent / "data" / "profile_presets.json").read_text(encoding="utf-8"))
    scenarios = {
        name: {"inputs": preset["inputs"], "predictions": predict_one(**preset["inputs"])["predictions"],
               "note": preset["note"]}
        for name, preset in examples.items()
    }
    encoded = json.dumps(scenarios, ensure_ascii=False, indent=2)
    (SITE / "assets" / "model-data.js").write_text(f"const SERICULT_SCENARIOS = {encoded};\n", encoding="utf-8")


if __name__ == "__main__":
    main()

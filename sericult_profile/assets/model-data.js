const SERICULT_SCENARIOS = {
  "baseline": {
    "inputs": {
      "temperature": 25,
      "humidity": 68,
      "leaf_quality": 7,
      "feeding_frequency": 4,
      "larval_density": 4,
      "instar_duration": 5,
      "breed": "hybrid"
    },
    "predictions": {
      "cocoon_weight": 1.821060460143785,
      "shell_ratio": 0.23457635747345912,
      "filament_length": 880.3643841755285
    },
    "note": "Baseline for the dashboard demo. All scenarios use a hybrid breed, four feedings per day, and a five-day instar duration."
  },
  "cool": {
    "inputs": {
      "temperature": 17,
      "humidity": 68,
      "leaf_quality": 7,
      "feeding_frequency": 4,
      "larval_density": 4,
      "instar_duration": 5,
      "breed": "hybrid"
    },
    "predictions": {
      "cocoon_weight": 1.4381909457081776,
      "shell_ratio": 0.21861657228015569,
      "filament_length": 817.8470271290806
    },
    "note": "Only temperature changes from the baseline. All scenarios use a hybrid breed, four feedings per day, and a five-day instar duration."
  },
  "hot": {
    "inputs": {
      "temperature": 34,
      "humidity": 50,
      "leaf_quality": 5,
      "feeding_frequency": 4,
      "larval_density": 7,
      "instar_duration": 5,
      "breed": "hybrid"
    },
    "predictions": {
      "cocoon_weight": 1.0010269732390205,
      "shell_ratio": 0.19020135870589344,
      "filament_length": 722.1983053797478
    },
    "note": "This scenario changes multiple inputs. Training coverage is sparse at 34 °C."
  }
};

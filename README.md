# SeriCult

Predict silkworm cocoon quality (weight, shell ratio, filament length) from rearing conditions, before a batch is started.

The data is **synthetic**: 2,500 simulated batches built from published sericulture findings (best results near 25 °C and 68-70% humidity). The results show that the method works. They are not evidence of accuracy on real farms.

## Results (held-out test batches)

| Model | Cocoon weight R² |
|---|---|
| Linear / Ridge | 0.40 |
| Decision tree | 0.74 |
| Random forest (tuned) | 0.86 |
| Quadratic regression | 0.88 |

A single multi-output random forest predicts all three targets: cocoon weight R² 0.85, filament length 0.73, shell ratio 0.53.

## What the app does

- **Predict:** the three predictions with a likely range for each, a Good / Average / Poor batch grade, quick advice, and a chart of how much each condition adds or removes.
- **Best settings:** pick the conditions you can change, and the app searches for the settings that give the heaviest cocoons.
- **What-if:** vary one condition and see how a prediction changes with the others held fixed.
- **CSV upload:** one batch per row, with a grade for each, downloadable results and clear errors that name the bad row.
- **Model results:** the model comparison, the three-target scores and a learning curve.

## Project structure

```
SeriCult/
  SeriCult.ipynb      training notebook (run top to bottom)
  data/
    cocoon_dataset.csv      created by the notebook
  models/                   created by the notebook
    sericult_bundle.joblib  the trained model (about 28 MB, not stored on GitHub)
    model_comparison.csv, target_metrics.csv, learning_curve.csv
  sericult_app/
    predict.py              loads the model, validates inputs, predicts, explains, searches
    streamlit_app.py        the web app
    train.py                rebuilds the model file from data/cocoon_dataset.csv
    requirements.txt
    tests/test_predict.py   23 automated tests
  README.md
  LICENSE
  .gitignore
```

## Setup

Python 3.11 was used. From the project folder:

```
pip install -r sericult_app/requirements.txt
```

## How to run

1. **Train.** Open `SeriCult.ipynb`, choose *Restart* then *Run All*. It creates the dataset, the model file and the result tables. The last cell prints `Saved models/sericult_bundle.joblib`. The learning-curve cell makes the run take a few minutes.
2. **Test.** Run `python -m pytest`. All 23 tests should pass.
3. **Start the app.** Run `python -m streamlit run sericult_app/streamlit_app.py`. It opens in the browser.

The app finds the model file in either `models/` or `sericult_app/models/`, so nothing needs copying.

### After cloning from GitHub

The model file is not stored in the repository (it is large and can be rebuilt). The dataset and result tables are stored. Either run `python sericult_app/train.py` (about 3 seconds) or just start the app, which builds the model on its first run.

## CSV format

One batch per row, with these columns spelled exactly: `temperature, humidity, leaf_quality, feeding_frequency, larval_density, instar_duration, breed`. Breed is `bivoltine`, `multivoltine` or `hybrid`. A template can be downloaded in the app. Extra columns are ignored.

## Design notes

- Preprocessing: breed one-hot encoded, six numeric inputs standardized. The scaler is fitted on the training rows only, so no test information leaks into training.
- The likely range is the 10th to 90th percentile of the model's errors on held-out batches, added to the prediction. About 80% of outcomes should fall inside it.
- Grades use predicted cocoon weight: Good 1.5 g or more, Average 1.2 to 1.5 g, Poor under 1.2 g.
- Values the model was not trained on (for example 5 °C) still get a prediction with a warning. Impossible values (humidity above 100%, an unknown breed) are rejected.
- No separate backend: the app calls `predict.py` directly.
- Feeding frequency, instar duration and breed have no effect in the simulator, so the models finding no effect from them is expected and is not a biological result.

## Limitations

- Synthetic data, no real-farm validation.
- Shell ratio and filament length are built from the same condition index as weight, so they are more related than real measurements might be.
- The next step is to retrain on real batch records.

## License

MIT. See `LICENSE`.

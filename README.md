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

- **Predict:** three forecasts with likely ranges, the count of similar training batches, and a batch yield calculator based on your assumed saleable rate.
- **Best case and Best settings:** optimize for cocoon weight, shell ratio, or filament length, or compare combinations under Balanced. Best settings also lets you select which inputs can change. The search keeps the chosen breed fixed.
- **What-if:** vary one condition or map temperature and humidity together. Rotate the 3D tray to explore outcomes across all 2,500 simulated batches.
- **CSV upload:** one batch per row, with a grade for each, downloadable results and clear errors that name the bad row.
- **Model results:** model comparisons, target scores, a learning curve, and a range coverage audit on newly simulated batches.
- **Trading:** estimate the raw silk a batch could produce, compare buying and selling totals in your chosen currency, and see the dated market references.
- **About:** the simulator assumptions, grade thresholds and limits of the model.

## Project palette

Use the blue-gray palette for SeriCult screens, figures and project materials. The supplied swatches are `#F3F5F8`, `#E9EDF1`, `#D8E0E7`, `#CAD5DF`, `#B7C6D4`, `#9AAFC2`, `#8EA7BB`, and `#7D9AB3`. Use darker shades of the same blue for legible text, controls, and chart marks. Keep status names and chart legends visible.

## Project structure

```
SeriCult/
  SeriCult.ipynb            simulation, training, evaluation, inference and export
  data/
    cocoon_dataset.csv      active synthetic training dataset
    archive/                earlier dataset kept for reference
  models/
    sericult_bundle.joblib  generated locally (about 28 MB, ignored by Git)
    results.json            saved model comparisons, target metrics and learning curve
  sericult_app/             dashboard and its Python entry points
    run.py                  launches the local profile website and dashboard
    streamlit_app.py        dashboard
    .streamlit/             light and dark theme settings
    assets/                 dashboard HTML, CSS, JavaScript and graphics
    screenshots/
    notebook_runtime.py     loads the tagged ML definitions from the notebook
    predict.py, train.py  compatibility entry points
    requirements.txt
    tests/                  automated model and runtime checks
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

1. **Train.** Open `SeriCult.ipynb`, choose *Restart* then *Run All*. It creates the training CSV, the model bundle and the results JSON. The learning-curve cell makes the run take a few minutes.
2. **Test.** Run `python -m pytest`.
3. **Start SeriCult.** Run `python sericult_app/run.py` and open the [project website](http://localhost:8088/). **Open dashboard** takes you to the live app at `http://localhost:8501/`. From the website demo, **Open this scenario in the dashboard** loads the selected preset for editing and live predictions. Use **Project website** in the dashboard to return.

For the dashboard alone, run `python -m streamlit run streamlit_app.py` from inside `sericult_app/`. The default website return link expects the profile to be served on port 8088.

### After cloning from GitHub

The dataset and result tables are stored in the repository. Either run `python sericult_app/train.py` or start the dashboard to build the model from the saved dataset. The tagged cells in `SeriCult.ipynb` define the functions for both paths.

## CSV format

One batch per row, with these columns spelled exactly: `temperature, humidity, leaf_quality, feeding_frequency, larval_density, instar_duration, breed`. Breed is `bivoltine`, `multivoltine` or `hybrid`. A template can be downloaded in the app. Extra columns are ignored.

## Design notes

- Preprocessing: breed one-hot encoded, six numeric inputs standardized. The scaler is fitted on the training rows only, so no test information leaks into training.
- The likely range is the 10th to 90th percentile of the model's errors on held-out batches, added to the prediction. About 80% of outcomes should fall inside it.
- Grades use predicted cocoon weight: Good 1.5 g or more, Average 1.2 to 1.5 g, Poor under 1.2 g.
- Values the model was not trained on (for example 5 °C) still get a prediction with a warning. Impossible values (humidity above 100%, an unknown breed) are rejected.
- The dashboard calls the notebook's ML functions through `notebook_runtime.py`. The loader executes the tagged definitions and skips the experiment and plotting cells.
- Best Settings checks every selectable combination when the grid has at most 6,000 entries. For larger grids it samples 6,000 distinct combinations with a fixed seed. It also evaluates the current settings, including off-grid values, and prefers the current settings on a tie for best.
- The independent range audit reports coverage and mean absolute error separately for settings with fewer than ten similar training batches and settings with ten or more. Matches must satisfy all four tolerances used in Predict.
- Feeding frequency, instar duration and breed have no effect in the simulator, so the models finding no effect from them is expected and is not a biological result.

## Limitations

- Synthetic data, no real-farm validation.
- Only 47 of 2,000 training batches reached 33 °C. Differences of a few hundredths of a gram at high temperatures are too small to guide the demo. The settings-search example uses 31 °C.
- The simulator adds random noise with a standard deviation of 0.08 g. This gives an approximate weight R² ceiling of 0.92 on the test split. The tuned weight-only forest reached 0.8591 and the three-output forest reached 0.8540 for weight.
- Shell ratio and filament length are built from the same condition index as weight, so they are more related than real measurements might be.
- The next step is to retrain on real batch records.

## License

MIT. See `LICENSE`.

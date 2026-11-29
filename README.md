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
- **About:** the simulator assumptions, grade thresholds and limits of the model.

## Project palette

Use the blue-gray palette for SeriCult screens, figures and project materials. The supplied swatches are `#F3F5F8`, `#E9EDF1`, `#D8E0E7`, `#CAD5DF`, `#B7C6D4`, `#9AAFC2`, `#8EA7BB`, and `#7D9AB3`. Use darker shades of the same blue for legible text, controls, and chart marks. Keep status names and chart legends visible.

## Project structure

```
SeriCult/
  SeriCult.ipynb            simulation, training, evaluation, inference and export
  data/
    cocoon_dataset.csv      active synthetic training dataset
    examples/               sample field-yield batches
    archive/                earlier dataset kept for reference
  models/
    sericult_bundle.joblib  generated locally (about 28 MB, ignored by Git)
    results.json            saved model comparisons, target metrics and learning curve
  sericult_app/             dashboard and its Python entry points
    run.py                  launches the dashboard with its theme settings
    streamlit_app.py        dashboard
    .streamlit/             light and dark theme settings
    assets/                 dashboard HTML, CSS, JavaScript and graphics
    screenshots/
    notebook_runtime.py     loads the tagged ML definitions from the notebook
    predict.py, train.py, field_yield.py  compatibility entry points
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

1. **Train.** Open `SeriCult.ipynb`, choose *Restart* then *Run All*. It creates the training CSV, the sample field CSV, the model bundle and the results JSON. The learning-curve cell makes the run take a few minutes.
2. **Test.** Run `python -m pytest`.
3. **Start the app.** Run `python sericult_app/run.py`. The launcher finds the dashboard's Streamlit theme settings and opens it in the browser.

From inside `sericult_app/`, you can also run `python -m streamlit run streamlit_app.py`.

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

## Field yield evaluation

The field model needs batch-level records with measured saleable weight and farm or season IDs. For example, [Tassoni et al. (2024), Table 5](https://www.research.unipd.it/retrieve/ec9bafc5-8efd-4b6f-a7bb-83df842f71e1/2024_Animal_Tassoni_etal.pdf) reports first-quality cocoon yield per batch averaged by farm. Those averages are useful for context. Individual batch records are needed for this evaluation.

In **Field yield**, click **Download blank template** to get the column headers for measured batches. Use anonymous farm and batch IDs, a recurring season label such as `monsoon`, and a season ID that identifies the year and season together, such as `2026-monsoon`. Record intended temperature (°C), relative humidity (%), leaf quality and larval density (both on the app's 1-10 scales) before the batch starts. Enter the measured kilograms of saleable cocoons after grading. Use the same grading criteria across batches.

In **Field yield**, upload your measured CSV, enter its source, choose the holdout groups, and select **Train and validate field model**. The page compares errors, lets you download held-out predictions, and estimates yield for a planned batch using the uploaded data.

To try the workflow immediately, select **Use demo data**. You can also download [field_batch_demo.csv](data/examples/field_batch_demo.csv) to see 48 filled-in example rows across four fictional farms and four season periods. The notebook regenerates this synthetic CSV.

The command-line workflow also saves a model and CSV reports. It keeps each farm together in a held-out fold. Set `--group-by season_id` to hold out whole seasons.

```
python sericult_app/field_yield.py data/measured_batches.csv --source "Name of farm log or study" --group-by farm_id --output-dir models/field-yield
```

The script compares a median-yield baseline and three model variants on the same held-out groups. The difference in mean absolute error (MAE) tells you how much including breed or season helped prediction for that split. It saves per-batch forecasts, group errors in kilograms, and a field model fitted after evaluation. The supplied template is empty and a measured-data run requires actual batch records.

## Post-harvest evaluation

- **Reeling forecast** accepts measured lots with cocoon weight, shell ratio, filament length, and reeling measurements. It compares predictions for reelability and raw silk recovery against a median baseline on held-out reelers. Download the CSV template in the app or use the 48 synthetic demo lots to try the workflow.
- **Renditta calculator** divides fresh cocoon mass by recovered raw silk mass. The reeling forecast also estimates Renditta using shell ratio and predicted raw silk recovery. Recovery uses shell mass as its denominator. See [IGNOU, Testing of Cocoons](https://egyankosh.ac.in/bitstream/123456789/9083/1/Unit-4.pdf).
- **Photo grading** learns from your labeled ZIP. Organize images as `grade/batch_id/filename.jpg`. Use a shared batch ID across grade folders when photos come from the same batch. Include at least two grades and two batches per grade. Take one centered cocoon per photo under consistent lighting against a plain, contrasting background. The app reports held-out balanced accuracy and a confusion matrix before grading new photos.

## License

MIT. See `LICENSE`.

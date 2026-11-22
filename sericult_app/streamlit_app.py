"""SeriCult web app. Run from the project folder with:
    python -m streamlit run sericult_app/streamlit_app.py
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import predict as P

st.set_page_config(page_title="SeriCult", layout="wide")

TARGET_LABELS = {
    "cocoon_weight": ("Cocoon weight", "g"),
    "shell_ratio": ("Shell ratio", ""),
    "filament_length": ("Filament length", "m"),
}
FEATURE_LABELS = {
    "temperature": "Temperature (°C)",
    "humidity": "Humidity (%)",
    "leaf_quality": "Leaf quality (1-10)",
    "feeding_frequency": "Feedings per day",
    "larval_density": "Larval density (1-10)",
    "instar_duration": "Instar duration (days)",
}
GRADE_COLORS = {"Good": "green", "Average": "orange", "Poor": "red"}

st.title("SeriCult")
st.caption("Predict silkworm cocoon quality from rearing conditions before you start a batch. "
           "The model is trained on synthetic data built from published sericulture research, "
           "so results show the method works, not real-farm accuracy.")

# Load the model. On a fresh clone (no model file yet) build it from the saved dataset.
try:
    P.load_bundle()
except FileNotFoundError:
    import train
    if train.DATA_PATH.exists():
        with st.spinner("First run: building the model from data/cocoon_dataset.csv (a few seconds)..."):
            train.train(verbose=False)
        P.load_bundle()
    else:
        st.error("No model file and no dataset found. Run the notebook first to create them.")
        st.stop()


def status(value, lo, hi, text, kind):
    """Small coloured note under a slider."""
    if lo <= value <= hi:
        st.caption(f":green[{kind} ({text})]")
    else:
        st.caption(f":orange[Away from the ideal ({text})]")


with st.sidebar:
    st.header("Rearing conditions")
    conditions = {}
    conditions["temperature"] = st.slider(
        FEATURE_LABELS["temperature"], 12.0, 40.0, 25.0, 0.5,
        help="Silkworms do best between 22 and 28 °C, with the peak near 25 °C. Both colder and hotter lower cocoon weight.")
    status(conditions["temperature"], 22, 28, "22-28 °C", "In the ideal range")
    conditions["humidity"] = st.slider(
        FEATURE_LABELS["humidity"], 43.0, 99.0, 68.0, 1.0,
        help="Relative humidity. The best results are near 68-70%. Very dry or very damp air lowers cocoon weight.")
    status(conditions["humidity"], 63, 73, "about 68-70%", "Near the ideal")
    conditions["leaf_quality"] = st.slider(
        FEATURE_LABELS["leaf_quality"], 1.0, 10.0, 7.0, 0.5,
        help="Quality of the mulberry leaf fed to the larvae. Higher is better.")
    st.caption("Higher is better.")
    conditions["feeding_frequency"] = st.select_slider(
        FEATURE_LABELS["feeding_frequency"], [2, 3, 4, 5], value=4,
        help="Number of feedings per day. In this data it has almost no effect on the result.")
    conditions["larval_density"] = st.slider(
        FEATURE_LABELS["larval_density"], 1.0, 10.0, 4.0, 0.5,
        help="How crowded the larvae are. Lower is better.")
    st.caption("Lower is better.")
    conditions["instar_duration"] = st.slider(
        FEATURE_LABELS["instar_duration"], 3.0, 7.0, 5.0, 0.5,
        help="Days spent in each growth stage. In this data it has almost no effect on the result.")
    conditions["breed"] = st.selectbox(
        "Breed", P.BREEDS, index=2,
        help="Silkworm breed. In this data it has almost no effect on the result.")
    st.caption("Sliders cover the range the model was trained on.")

(tab_predict, tab_best, tab_whatif, tab_csv, tab_results, tab_about) = st.tabs(
    ["Predict", "Best settings", "What-if", "CSV upload", "Model results", "About"])

# ---------------------------------------------------------------- Predict
with tab_predict:
    result = P.predict_one(**conditions)
    pred, ranges = result["predictions"], result["ranges"]

    st.markdown(f"### Batch grade: :{GRADE_COLORS[result['grade']]}[{result['grade']}]")
    st.caption("Based on predicted cocoon weight. Good: 1.5 g or more. Average: 1.2 to 1.5 g. Poor: under 1.2 g.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Cocoon weight", f"{pred['cocoon_weight']:.2f} g")
    c2.metric("Shell ratio", f"{pred['shell_ratio']:.3f}")
    c3.metric("Filament length", f"{pred['filament_length']:.0f} m")
    if ranges:
        c1.caption(f"Likely range: {ranges['cocoon_weight'][0]:.2f} to {ranges['cocoon_weight'][1]:.2f} g")
        c2.caption(f"Likely range: {ranges['shell_ratio'][0]:.3f} to {ranges['shell_ratio'][1]:.3f}")
        c3.caption(f"Likely range: {ranges['filament_length'][0]:.0f} to {ranges['filament_length'][1]:.0f} m")
        st.caption("The likely range comes from the model's errors on batches it had not seen: "
                   "about 80% of outcomes should land inside it.")
    else:
        st.caption("Likely ranges are not available for this model file. Re-run the notebook's last cell to add them.")
    for w in result["warnings"]:
        st.warning(w)

    tips = []
    if abs(conditions["temperature"] - 25) > 3:
        tips.append(f"Temperature is {conditions['temperature']:.1f} °C. Moving toward about 25 °C should raise cocoon weight.")
    if abs(conditions["humidity"] - 68) > 6:
        tips.append(f"Humidity is {conditions['humidity']:.0f}%. Moving toward about 68-70% should raise cocoon weight.")
    if conditions["leaf_quality"] < 6:
        tips.append("Leaf quality is low. Better leaf is one of the strongest levers in this model.")
    if conditions["larval_density"] > 6:
        tips.append("Larval density is high. Less crowding should raise cocoon weight.")
    st.subheader("Quick advice")
    if tips:
        for t in tips:
            st.write("- " + t)
    else:
        st.write("These conditions are close to the best the model knows.")

    st.subheader("Why this cocoon weight?")
    ex = P.explain_one(**conditions)
    rows = list(reversed(ex["contributions"]))
    labels = [f"{r['feature'].replace('_', ' ')} = {r['value']:g}" if r["feature"] != "breed"
              else f"breed = {r['value']}" for r in rows]
    effects = [r["effect"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(labels, effects, color=["#3B6D11" if e >= 0 else "#A32D2D" for e in effects])
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Effect on cocoon weight (g)")
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"The average batch weighs {ex['base']:.2f} g. Each bar shows how much one condition "
               f"adds to or removes from that average for this batch, ending at {ex['prediction']:.2f} g.")

# ---------------------------------------------------------------- Best settings
with tab_best:
    st.write("Pick the conditions you are able to change. Everything else stays as set in the sidebar, "
             "and the app searches for the settings that give the heaviest cocoons.")
    free = st.multiselect("Conditions you can change", list(P.SEARCH_STEPS),
                          default=list(P.SEARCH_STEPS), format_func=lambda f: FEATURE_LABELS[f])
    if not free:
        st.info("Choose at least one condition to search over.")
    else:
        res = P.find_best(conditions, free)
        gain = res["best_value"] - res["current_value"]
        a, b_ = st.columns(2)
        a.metric("Current plan", f"{res['current_value']:.2f} g", P.grade(res["current_value"]), delta_color="off")
        b_.metric("Best found", f"{res['best_value']:.2f} g", f"{gain:+.2f} g", delta_color="normal")

        if gain < 0.01:
            st.success("Your current settings are already about as good as this search can find.")
        else:
            st.subheader("What to change")
            changes = pd.DataFrame({
                "Condition": [FEATURE_LABELS[f] for f in free],
                "Now": [res["current"][f] for f in free],
                "Suggested": [res["best"][f] for f in free],
            })
            changes["Change"] = (changes["Suggested"] - changes["Now"]).map(lambda d: f"{d:+g}" if d else "keep")
            st.dataframe(changes, hide_index=True)

        st.subheader("Top 5 alternatives")
        top = res["top"].rename(columns={**{f: FEATURE_LABELS[f] for f in free}, "predicted_cocoon_weight": "Predicted weight (g)"})
        st.dataframe(top.round(2), hide_index=True)
        st.caption("The search covers the range the model was trained on, in practical steps (0.5 °C, 1% humidity, "
                   "half a point of leaf quality or density). Feeding frequency, instar duration and breed have almost "
                   "no effect in this data, so they are left as you set them.")

# ---------------------------------------------------------------- What-if
with tab_whatif:
    st.write("Change one condition and see how the prediction moves, with everything else held at the sidebar values.")
    left, right = st.columns([1, 2])
    with left:
        feature = st.selectbox("Condition to vary", list(P.HARD_LIMITS), format_func=lambda f: FEATURE_LABELS[f])
        target = st.selectbox("Prediction to plot", list(TARGET_LABELS), format_func=lambda t: TARGET_LABELS[t][0])
        tlo, thi = P.TRAIN_RANGES[feature]
        lo, hi = st.slider("Range", float(tlo), float(thi), (float(tlo), float(thi)))
    with right:
        vals, preds = P.what_if_curve(feature, lo, hi, conditions, target=target)
        fig2, ax2 = plt.subplots(figsize=(7, 3.8))
        ax2.plot(vals, preds)
        ax2.axvline(conditions[feature], color="gray", linestyle=":", label="current setting")
        ideal = {"temperature": 25, "humidity": 68}.get(feature)
        if ideal is not None:
            ax2.axvline(ideal, color="#A32D2D", linestyle="--", label=f"ideal ({ideal})")
        ax2.set_xlabel(FEATURE_LABELS[feature])
        unit = TARGET_LABELS[target][1]
        ax2.set_ylabel(f"Predicted {TARGET_LABELS[target][0].lower()}" + (f" ({unit})" if unit else ""))
        ax2.legend()
        st.pyplot(fig2)
        plt.close(fig2)

# ---------------------------------------------------------------- CSV upload
with tab_csv:
    st.write("Upload a CSV with one batch per row. Required columns: " + ", ".join(P.INPUT_COLUMNS) + ".")
    template = pd.DataFrame([
        {"temperature": 25, "humidity": 68, "leaf_quality": 8, "feeding_frequency": 4,
         "larval_density": 3, "instar_duration": 5, "breed": "hybrid"},
        {"temperature": 31, "humidity": 55, "leaf_quality": 5, "feeding_frequency": 3,
         "larval_density": 7, "instar_duration": 4, "breed": "bivoltine"},
    ])
    st.download_button("Download a template CSV", template.to_csv(index=False), "sericult_template.csv", "text/csv")
    up = st.file_uploader("Your CSV", type="csv")
    if up is not None:
        try:
            df = pd.read_csv(up)
            out = P.predict_batch(df)
            out["grade"] = out["predicted_cocoon_weight"].map(P.grade)
            st.success(f"Predicted {len(out)} batches.")
            counts = out["grade"].value_counts().reindex(["Good", "Average", "Poor"], fill_value=0)
            st.write("Grades: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
            st.dataframe(out.round(3))
            st.download_button("Download predictions", out.to_csv(index=False), "sericult_predictions.csv", "text/csv")
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Could not read that file: {e}")

# ---------------------------------------------------------------- Model results
with tab_results:
    results = P.load_results()
    if not results:
        st.info("No saved results found. Run the notebook to create them.")
    else:
        if "comparison" in results:
            comp = results["comparison"]
            st.subheader("Cocoon weight: model comparison")
            st.caption("Scores on 500 batches the models never saw. R2 is the share of variation explained "
                       "(1.0 is perfect); MAE and RMSE are average errors in grams (lower is better).")
            st.dataframe(comp, hide_index=True)
            fig3, ax3 = plt.subplots(figsize=(7, 3.8))
            order = comp.sort_values("R2")
            ax3.barh(order["Model"], order["R2"], color="#3B6D11")
            ax3.set_xlabel("Test R2")
            ax3.set_xlim(0, 1)
            st.pyplot(fig3)
            plt.close(fig3)
            st.caption("Straight-line models stall near 0.40 because the real effect of temperature and humidity "
                       "is a peak. Tree-based and quadratic models can bend and reach about 0.86 to 0.88.")
        if "targets" in results:
            st.subheader("Predicting all three outputs together")
            st.dataframe(results["targets"], hide_index=True)
        if "learning" in results:
            st.subheader("Would more data help?")
            lc = results["learning"]
            fig4, ax4 = plt.subplots(figsize=(7, 3.8))
            ax4.plot(lc["training_batches"], lc["train_R2"], marker="o", label="Training R2")
            ax4.plot(lc["training_batches"], lc["validation_R2"], marker="o", label="Cross-validated R2")
            ax4.set_xlabel("Number of training batches")
            ax4.set_ylabel("R2")
            ax4.legend()
            st.pyplot(fig4)
            plt.close(fig4)
            st.caption("The cross-validated score rises quickly and then flattens, so more simulated data would add "
                       "little. The remaining gap comes from the noise built into the data.")

# ---------------------------------------------------------------- About
with tab_about:
    st.markdown("""
**What this is.** A regression model that predicts cocoon weight, shell ratio and filament length
from seven rearing conditions, so a rearer can compare plans before committing weeks of work to a batch.

**Data.** 2,500 simulated batches built from published sericulture findings: best results near 25 °C
and about 68-70% humidity, with a falling-off on both sides, plus effects of leaf quality and crowding.

**Model.** A tuned Random Forest predicting all three outputs together. On held-out batches it explains
about 85% of the variation in cocoon weight, 73% of filament length and 53% of shell ratio.

**Likely range and grade.** The range comes from the model's errors on held-out batches. The grade is
based on predicted cocoon weight (Good 1.5 g or more, Average 1.2 to 1.5 g, Poor below 1.2 g).

**What matters most.** Humidity, leaf quality, temperature and larval density. Feeding frequency,
instar duration and breed have no effect in this simulated data by construction.

**Limits.** The data is synthetic, so treat the numbers as a demonstration of the method. Real batch
records are the next step before using it for real decisions.
""")

"""SeriCult web app. Run from the project folder with:
    streamlit run sericult_app/streamlit_app.py
"""
import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import predict as P

st.set_page_config(page_title="SeriCult", page_icon=None, layout="wide")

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

st.title("SeriCult")
st.caption("Predict silkworm cocoon quality from rearing conditions before you start a batch. "
           "The model is trained on synthetic data built from published sericulture research, "
           "so results show the method works, not real-farm accuracy.")

try:
    P.load_bundle()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.header("Rearing conditions")
    conditions = {
        "temperature": st.slider(FEATURE_LABELS["temperature"], 12.0, 40.0, 25.0, 0.5),
        "humidity": st.slider(FEATURE_LABELS["humidity"], 43.0, 99.0, 68.0, 1.0),
        "leaf_quality": st.slider(FEATURE_LABELS["leaf_quality"], 1.0, 10.0, 7.0, 0.5),
        "feeding_frequency": st.select_slider(FEATURE_LABELS["feeding_frequency"], [2, 3, 4, 5], value=4),
        "larval_density": st.slider(FEATURE_LABELS["larval_density"], 1.0, 10.0, 4.0, 0.5),
        "instar_duration": st.slider(FEATURE_LABELS["instar_duration"], 3.0, 7.0, 5.0, 0.5),
        "breed": st.selectbox("Breed", P.BREEDS, index=2),
    }
    st.caption("Sliders cover the range the model was trained on.")

tab_predict, tab_whatif, tab_csv, tab_about = st.tabs(["Predict", "What-if", "CSV upload", "About"])

with tab_predict:
    result = P.predict_one(**conditions)
    pred = result["predictions"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Cocoon weight", f"{pred['cocoon_weight']:.2f} g")
    c2.metric("Shell ratio", f"{pred['shell_ratio']:.3f}")
    c3.metric("Filament length", f"{pred['filament_length']:.0f} m")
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
    st.caption(f"The average batch weighs {ex['base']:.2f} g. Each bar shows how much one condition "
               f"adds to or removes from that average for this batch, ending at {ex['prediction']:.2f} g.")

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
            st.success(f"Predicted {len(out)} batches.")
            st.dataframe(out.round(3), use_container_width=True)
            st.download_button("Download predictions", out.to_csv(index=False), "sericult_predictions.csv", "text/csv")
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Could not read that file: {e}")

with tab_about:
    st.markdown("""
**What this is.** A regression model that predicts cocoon weight, shell ratio and filament length
from seven rearing conditions, so a rearer can compare plans before committing weeks of work to a batch.

**Data.** 2,500 simulated batches built from published sericulture findings: best results near 25 °C
and about 68-70% humidity, with a falling-off on both sides, plus effects of leaf quality and crowding.

**Model.** A tuned Random Forest predicting all three outputs together. On held-out batches it explains
about 85% of the variation in cocoon weight, 73% of filament length and 53% of shell ratio.

**What matters most.** Humidity, leaf quality, temperature and larval density. Feeding frequency,
instar duration and breed had almost no effect in this simulated data.

**Limits.** The data is synthetic, so treat the numbers as a demonstration of the method. Real batch
records are the next step before using it for real decisions.
""")

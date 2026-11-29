"""Streamlit workflows for reeling and photo-based cocoon grading."""
from hashlib import sha256
from io import BytesIO
from zipfile import BadZipFile

import pandas as pd
import streamlit as st
from PIL import Image

import notebook_runtime as ML


def reeling_panel():
    st.write("Estimate reelability and raw silk recovery from cocoon quality measurements. "
             "The model is checked on lots from reelers held out of training.")
    st.download_button("Download reeling CSV template", ",".join(ML.REELING_COLUMNS) + "\n",
                       "reeling_lots_template.csv", "text/csv")
    with st.expander("How to fill in the reeling CSV"):
        st.write("Use one row per lot and a consistent ID for each reeler. Enter shell ratio as a percentage, "
                 "such as 23 for 23%. Record fresh cocoon, shell, and recovered raw silk weights in kilograms "
                 "for the same lot, followed by the number of cocoons reeled and total castings.")
    demo = st.checkbox("Use synthetic reeling demo")
    if demo:
        payload = ML.reeling_demo()
        st.info("Using 48 synthetic lots from four fictional reelers.")
        st.download_button("Download sample reeling CSV", payload, "reeling_lots_demo.csv", "text/csv")
        with st.expander("Preview demo lots"):
            st.dataframe(pd.read_csv(BytesIO(payload), nrows=5), width="stretch", hide_index=True)
    else:
        uploaded = st.file_uploader("Measured reeling lots", type="csv", key="reeling_lots")
        payload = uploaded.getvalue() if uploaded else None
    signature = (demo, sha256(payload).digest()) if payload is not None else None
    if st.button("Train and validate reeling model", disabled=signature is None, type="primary"):
        st.session_state.pop("reeling_evaluation", None)
        try:
            with st.spinner("Evaluating held-out reelers."):
                lots = ML.read_lots(BytesIO(payload))
                model, metrics = ML.fit_reeling(lots)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            ranges = lots[ML.REELING_FEATURES].agg(["min", "median", "max"])
            st.session_state.reeling_evaluation = (signature, model, metrics, ranges)

    saved = st.session_state.get("reeling_evaluation")
    if not saved or saved[0] != signature:
        return
    _, model, metrics, ranges = saved
    st.subheader("Holdout errors by outcome")
    st.caption("MAE is the average absolute error in percentage points. "
               "The baseline uses the median of each outcome in the training fold.")
    st.dataframe(metrics.round(2), width="stretch", hide_index=True)
    st.subheader("Forecast a reeling lot")
    inputs = st.columns(3)
    settings = {}
    for column, (feature, label, step) in zip(inputs, [
        ("cocoon_weight_g", "Cocoon weight (g)", .05),
        ("shell_ratio_pct", "Shell ratio (%)", .5),
        ("filament_length_m", "Filament length (m)", 1.),
    ]):
        low, median, high = map(float, ranges[feature])
        settings[feature] = column.number_input(
            label, min_value=low, max_value=high,
            value=median, step=step, key=f"reeling_{signature[1].hex()}_{feature}")
    reelability, recovery, ratio = ML.predict_reeling_lot(model, settings)
    result = st.columns(3)
    result[0].metric("Predicted reelability", f"{reelability:.1f}%")
    result[1].metric("Predicted raw silk recovery", f"{recovery:.1f}%")
    result[2].metric("Estimated Renditta", f"{ratio:.2f} kg/kg" if ratio is not None else "Unavailable")
    st.caption("Renditta uses the entered shell ratio and predicted recovery. "
               "Recovery is raw silk weight as a share of shell weight.")


def renditta_panel():
    st.write("Renditta measures kilograms of fresh cocoons used per kilogram of raw silk. A smaller value uses fewer cocoons.")
    left, right = st.columns(2)
    fresh = left.number_input("Fresh cocoon weight (kg)", min_value=.01, value=10., step=.5)
    silk = right.number_input("Raw silk obtained (kg)", min_value=0., value=1.5, step=.1)
    try:
        ratio = ML.renditta(fresh, silk)
    except ValueError as exc:
        st.error(str(exc))
        return
    if ratio is None:
        st.info("Renditta is undefined when no silk was recovered.")
    else:
        ratio_col, yield_col = st.columns(2)
        ratio_col.metric("Renditta", f"{ratio:.2f} kg/kg")
        yield_col.metric("Raw silk yield from fresh cocoons", f"{100 * silk / fresh:.1f}%")


def grading_panel():
    st.write("Train a classifier with your own labeled photos, then use it to suggest a grade for a new cocoon.")
    st.caption("Inside the ZIP, use grade/batch_id/photo.jpg, such as clean/B01/cocoon-1.jpg "
               "or stained/B02/cocoon-2.jpg. Use the same batch ID across grades for photos taken from the same batch.")
    st.caption("Include at least two grades and two batches per grade. Photograph one cocoon per image "
               "against a plain, contrasting background under consistent lighting.")
    archive = st.file_uploader("Labeled photo dataset", type="zip")
    payload = archive.getvalue() if archive else None
    signature = sha256(payload).digest() if payload is not None else None
    if st.button("Train and validate photo grader", disabled=signature is None, type="primary"):
        st.session_state.pop("grading_evaluation", None)
        try:
            with st.spinner("Extracting photo features and evaluating held-out batches."):
                evaluation = ML.fit_photo_grader(BytesIO(payload))
        except (BadZipFile, Image.DecompressionBombError, OSError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.session_state.grading_evaluation = (signature, evaluation)
    saved = st.session_state.get("grading_evaluation")
    if not saved or saved[0] != signature:
        return
    model, accuracy, matrix, count, batches = saved[1]
    st.metric("Held-out balanced accuracy", f"{accuracy:.1%}")
    st.caption(f"Evaluated {count:,} photos from {batches:,} batches. "
               "Balanced accuracy averages the percentage correctly identified within each grade.")
    st.caption("Confusion matrix · Rows are actual grades. Columns are predicted grades.")
    st.dataframe(matrix, width="stretch")
    photo = st.file_uploader("Grade a new cocoon photo", type=sorted(ext[1:] for ext in ML.IMAGE_TYPES))
    if photo:
        try:
            grade = ML.predict_photo_grade(model, photo.getvalue())
        except (Image.DecompressionBombError, OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.image(photo.getvalue(), width=220)
            st.metric("Suggested visual grade", grade)


def show():
    section = st.radio("Post-harvest tool", ["Reeling forecast", "Renditta calculator", "Photo grading"], horizontal=True)
    panels = {"Reeling forecast": reeling_panel, "Renditta calculator": renditta_panel, "Photo grading": grading_panel}
    panels[section]()

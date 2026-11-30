"""SeriCult's batch planning console. ML definitions live in SeriCult.ipynb."""
from html import escape
from io import StringIO
import json
from os import environ
from pathlib import Path

import streamlit as st

from loading_screen import startup_script


HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
st.set_page_config(page_title="SeriCult", page_icon="S", layout="wide",
                   initial_sidebar_state="expanded")

console_style = (HERE / "console.css").read_text(encoding="utf-8")
palette_style = (ASSETS / "theme.css").read_text(encoding="utf-8")
theme_toggle = (ASSETS / "theme_toggle.js").read_text(encoding="utf-8")
loading_style = (ASSETS / "loading_screen.css").read_text(encoding="utf-8")
with st.container(key="theme_bootstrap"):
    st.html(f"<style>{console_style}\n{palette_style}\n{loading_style}</style>"
            f"<script>{startup_script()}</script><script>{theme_toggle}</script>",
            unsafe_allow_javascript=True)

# Send the loading screen before importing the plotting and ML dependencies.
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

import notebook_runtime as ML
from embedded_panels import batch_tray_html, forecast_console_html

FEATURE_LABELS = {
    "temperature": "Temperature", "humidity": "Humidity", "leaf_quality": "Leaf quality",
    "feeding_frequency": "Feedings / day", "larval_density": "Larval density",
    "instar_duration": "Instar duration", "breed": "Breed",
}
TARGET_LABELS = {
    "cocoon_weight": ("Cocoon weight", "g", 2),
    "shell_ratio": ("Shell ratio", "", 3),
    "filament_length": ("Filament length", "m", 0),
}
BEST_CASE_GOALS = {
    "cocoon_weight": "Heaviest cocoon",
    "shell_ratio": "Highest shell ratio",
    "filament_length": "Longest filament",
    "balanced": "Balanced",
}
ACCENT, SECONDARY, FILL = "#36536C", "#526E86", "#B7C6D4"
INK, MUTED, PANEL, LINE = "#203548", "#455D73", "#E9EDF1", "#B7C6D4"


@st.cache_resource
def load_model():
    try:
        return ML.load_bundle()
    except FileNotFoundError:
        if not ML.DATA_PATH.exists():
            return None
        return ML.load_bundle(ML.train(verbose=False))


@st.cache_data(show_spinner=False)
def load_simulated_batch_outputs():
    data = pd.read_csv(ML.DATA_PATH, usecols=list(TARGET_LABELS))
    if len(data) != 2500:
        raise ValueError(f"The tray expects 2,500 simulated batches, found {len(data)}.")
    return data.to_dict(orient="list")


@st.cache_data(show_spinner=False)
def load_training_conditions():
    return ML.training_conditions()


def section(label):
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)


def climate_note(value, low, high, unit):
    near = low <= value <= high
    style = "good" if near else "average"
    label = "Near" if near else "Outside"
    st.markdown(f'<div class="note {style}">{label} ideal band · {low}–{high}{unit}</div>',
                unsafe_allow_html=True)


def heading(title, grade=None, *, subtitle=None):
    badge = ""
    if grade:
        badge = (f'<span class="chip {grade.lower()}"><i class="dot"></i>'
                 f'{grade.upper()} GRADE</span>')
    details = f'<p>{escape(subtitle)}</p>' if subtitle else ""
    classes = "heading-row heading-banner" if subtitle or grade else "heading-row"
    st.markdown(f'<div class="{classes}"><div><h1>{escape(title)}</h1>{details}</div>{badge}</div>',
                unsafe_allow_html=True)


def chart(width, height, background=PANEL):
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    fig.set_facecolor(background)
    ax.set_facecolor(background)
    ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=6)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    for side, spine in ax.spines.items():
        spine.set_color(LINE)
        spine.set_linewidth(.6)
        spine.set_visible(side == "bottom")
    ax.set_axisbelow(True)
    return fig, ax


def themed_frame(content):
    script = (ASSETS / "frame_theme.js").read_text(encoding="utf-8")
    return f'<!doctype html><meta charset="utf-8"><style>{palette_style}</style><script>{script}</script>{content}'


def display_chart(fig, ax, title, *, bars=(), traces=()):
    # Tag only the plotted data so the grid, axes and legend stay fixed.
    for index, bar in enumerate(reversed(list(bars))):
        direction = "negative" if bar.get_width() < 0 else "positive"
        bar.set_gid(f"chart-bar-{direction}-{index}")
    for index, artist in enumerate(traces):
        artist.set_gid(f"chart-trace-{index}")

    try:
        with StringIO() as output, mpl.rc_context({"svg.hashsalt": "sericult-charts", "svg.fonttype": "none"}):
            fig.savefig(output, format="svg", metadata={"Date": None})
            svg = output.getvalue()
        # Matplotlib's SVG coordinates use 72 points per inch.
        width = fig.get_figwidth() * 72
        left, _, plot_width, _ = ax.get_position().bounds
        animation = (HERE / "assets" / "chart_animation.html").read_text(encoding="utf-8")
        animation = (animation.replace("__PLOT_LEFT__", str(left * width))
                     .replace("__PLOT_WIDTH__", str(plot_width * width)))
        svg = svg[svg.index("<svg"):].replace("<svg ", '<svg role="img" aria-labelledby="chart-title" ', 1)
        start = svg.index(">") + 1
        svg = svg[:start] + f'<title id="chart-title">{escape(title)}</title>' + svg[start:]
        colors = {ACCENT: "accent", SECONDARY: "chart-secondary", INK: "ink", MUTED: "muted", PANEL: "panel"}
        for color, token in colors.items():
            svg = svg.replace(color.lower(), f"var(--{token})")
        svg = svg.replace(f"fill: {FILL.lower()}", "fill: var(--chart-fill)")
        svg = svg.replace(f"stroke: {LINE.lower()}", "stroke: var(--chart-grid)")
        st.iframe(themed_frame(svg + animation), height="content")
    finally:
        plt.close(fig)


def predict_page(conditions):
    result = ML.predict_one(**conditions)
    predictions, ranges, grade = result["predictions"], result["ranges"], result["grade"]
    heading("Batch forecast", grade, subtitle="Predicted cocoon weight, shell ratio, and filament length for your batch.")
    cards = []
    for target, (label, unit, digits) in TARGET_LABELS.items():
        interval = "Likely range unavailable"
        if ranges:
            low, high = ranges[target]
            interval = f"Likely {low:.{digits}f}–{high:.{digits}f} {unit}".rstrip()
        cards.append(
            f'<div class="metric-card"><div class="metric-label">{label.upper().replace(" ", "_")}</div>'
            f'<div class="metric-value">{predictions[target]:.{digits}f} '
            f'<span class="metric-unit">{unit}</span></div>'
            f'<div class="metric-range">{interval}</div></div>'
        )
    st.markdown('<div class="metric-grid">' + "".join(cards) + '</div>', unsafe_allow_html=True)
    for message in result["warnings"]:
        st.warning(message)
    if conditions["temperature"] >= 33:
        st.warning("Only 47 of 2,000 training batches reached 33 °C. Forecasts here are less reliable.")
    pending = st.session_state.get("best_case_tradeoffs")
    if pending and pending[0] == conditions and st.session_state.best_case_goal == "balanced":
        show_tradeoffs(conditions, pending[1], "sidebar")
    applied = st.session_state.get("best_case_applied")
    if applied and applied[0] == conditions:
        _, goal, previous = applied
        st.subheader(f"Best case · {goal}")
        st.table(pd.DataFrame([
            {"Scenario": "Before", **display_outcomes(previous)},
            {"Scenario": "Applied", **display_outcomes(predictions)},
        ]))
    with st.expander("Batch yield calculator"):
        st.caption("Enter your planned batch size and assumed share of starting larvae that produce saleable cocoons.")
        count, rate = st.columns(2)
        larvae = count.number_input("Starting larvae", min_value=1, value=10_000, step=1)
        saleable_rate = rate.number_input("Assumed saleable rate (%)", min_value=0.0,
                                          max_value=100.0, value=85.0, step=1.0)
        saleable_cocoons = larvae * saleable_rate / 100
        kilograms = ML.estimate_saleable_yield(larvae, saleable_rate, predictions["cocoon_weight"])
        st.metric("Estimated saleable cocoon yield", f"{kilograms:,.2f} kg")
        st.caption(f"About {saleable_cocoons:,.0f} saleable cocoons × predicted weight per cocoon. "
                   "This estimate uses your saleable rate, which the model does not predict.")
    training = load_training_conditions()
    matches = ML.count_similar_batches(conditions, training)
    coverage = f"{matches:,} of {len(training):,} simulated training batches had similar settings."
    if matches < ML.SPARSE_MATCH_COUNT:
        st.warning(f"Sparse training coverage. {coverage}")
    else:
        st.caption(coverage)
    with st.expander("How similar batches are counted"):
        st.write("A match is within 2 °C, 5 humidity percentage points, 1.5 leaf quality points, "
                 "and 1.5 larval density points at the same time. The count uses all breeds. "
                 f"Fewer than {ML.SPARSE_MATCH_COUNT} matches triggers a coverage warning.")
    main, detail = st.columns([1.55, 1], gap="medium")
    with main:
        st.iframe(themed_frame(forecast_console_html(conditions, predictions, grade)), height=370)
        st.markdown(f'<div class="log">&gt; forecast complete · grade {grade.upper()}</div>',
                    unsafe_allow_html=True)
        st.caption("Likely ranges use the middle 80% of errors on held-out simulated batches.")
    with detail, st.container(border=True, key="batch_details"):
        st.markdown("### Why this weight?")
        ex = ML.explain_one(**conditions)
        st.caption(f"Starting from the model average of {ex['base']:.2f} g, each bar shows one condition’s contribution.")
        rows = ex["contributions"][::-1]
        fig, ax = chart(5, 2.9)
        effects = [row["effect"] for row in rows]
        bars = ax.barh([FEATURE_LABELS[row["feature"]] for row in rows], effects,
                       color=[ACCENT if effect >= 0 else SECONDARY for effect in effects], height=.55)
        ax.axvline(0, color=MUTED, linewidth=.7)
        ax.set_xlabel("Change in cocoon weight (g)")
        display_chart(fig, ax, "Condition contributions to cocoon weight", bars=bars)
        section("BATCH_ADVICE")
        tips = []
        if abs(conditions["temperature"] - 25) > 3:
            tips.append("Move temperature toward 25 °C.")
        if abs(conditions["humidity"] - 68) > 6:
            tips.append("Move humidity toward 68–70%.")
        if conditions["leaf_quality"] < 6:
            tips.append("Improve mulberry leaf quality.")
        if conditions["larval_density"] > 6:
            tips.append("Reduce larval crowding.")
        if not tips:
            tips.append("Conditions are close to the simulator’s preferred range.")
        st.markdown('<ul class="advice">' + "".join(f"<li>{tip}</li>" for tip in tips)
                    + "</ul>", unsafe_allow_html=True)


def best_settings_page(conditions):
    heading("Best settings", subtitle="Find rearing settings for the outcome you want to improve.")
    with st.container(border=True, key="settings_controls"):
        objective, inputs = st.columns([1, 2])
        goal = objective.selectbox("Goal", list(BEST_CASE_GOALS),
                                   format_func=BEST_CASE_GOALS.get, key="search_goal")
        free = inputs.multiselect("Conditions to change", list(ML.SEARCH_STEPS), default=list(ML.SEARCH_STEPS),
                                  format_func=FEATURE_LABELS.get)
        fixed = [FEATURE_LABELS[name] for name in conditions if name not in free]
        st.caption("Kept fixed · " + " · ".join(fixed))
        search = st.button("Find best settings", type="primary", disabled=not free)
    if not free:
        st.info("Select at least one condition to search.")
        return
    if conditions["temperature"] >= 33:
        st.warning("Only about 2% of training batches reached 33 °C. Predictions near this temperature are less reliable.")
    # A result belongs to this exact input scenario, including the order of search dimensions.
    scenario = (tuple(conditions.items()), tuple(free), goal)
    if search:
        with st.spinner("Comparing candidate settings for the selected breed…"):
            result = (ML.find_tradeoffs(conditions, free) if goal == "balanced"
                      else ML.find_best(conditions, free, target=goal))
            st.session_state.search_result = (scenario, result)
    saved = st.session_state.get("search_result")
    if saved is None or saved[0] != scenario:
        return
    result = saved[1]
    if goal == "balanced":
        with st.container(border=True):
            show_tradeoffs(conditions, result, "search")
        return
    label, unit, digits = TARGET_LABELS[goal]
    suffix = f" {unit}" if unit else ""
    with st.container(border=True, key="settings_result"):
        st.subheader("Recommended settings")
        current, best = st.columns(2)
        current.metric(f"Current {label.lower()}", f"{result['current_value']:.{digits}f}{suffix}")
        best.metric(f"Best {label.lower()} found", f"{result['best_value']:.{digits}f}{suffix}",
                    delta=f"{result['best_value'] - result['current_value']:+.{digits}f}{suffix}")
        st.dataframe(pd.DataFrame([{"Condition": FEATURE_LABELS[f], "Current": result["current"][f],
                                    "Suggested": result["best"][f]} for f in free]),
                     width="stretch", hide_index=True)
        st.button("Apply best settings", type="primary", on_click=apply_settings,
                  args=(conditions, result["best"], BEST_CASE_GOALS[goal]))
        with st.expander("See other top settings"):
            outcome_column = f"{label} ({unit})" if unit else label
            st.dataframe(result["top"].rename(columns={**FEATURE_LABELS, f"predicted_{goal}": outcome_column}),
                         width="stretch", hide_index=True)


def display_outcomes(predictions):
    return {label: f"{predictions[target]:.{digits}f} {unit}".rstrip()
            for target, (label, unit, digits) in TARGET_LABELS.items()}


def show_tradeoffs(conditions, result, source):
    st.subheader("Compare balanced settings")
    st.caption("Each outcome is put on the same scale. Equal priority gives them the same weight. "
               "The other options give one outcome more weight.")
    options = result["options"]
    settings = options[0]["settings"]
    rows = [{"Scenario": "Current", **display_outcomes(result["current"]),
             **{FEATURE_LABELS[key]: conditions[key] for key in settings}}]
    for option in options:
        rows.append({"Scenario": option["label"], **display_outcomes(option["predictions"]),
                     **{FEATURE_LABELS[key]: value for key, value in option["settings"].items()}})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if len(options) == 1:
        st.caption("The priorities led to the same displayed outcomes in this search.")
    for column, option in zip(st.columns(len(options)), options):
        column.button(f"Apply {option['label'].lower()}", key=f"apply_{source}_{option['label']}",
                      on_click=apply_settings, args=(conditions, option["settings"], option["label"]))


def apply_settings(conditions, settings, goal):
    state = st.session_state
    previous = ML.predict_one(**conditions)["predictions"]
    state.update(settings)
    state.best_case_applied = ({**conditions, **settings}, goal, previous)
    state.pop("best_case_tradeoffs", None)
    state.workspace_nav = "Predict"


def run_best_case():
    state = st.session_state
    conditions = {name: state[name] for name in ML.INPUT_COLUMNS}
    goal = state.best_case_goal
    free = list(ML.SEARCH_STEPS)
    if goal == "balanced":
        state.best_case_tradeoffs = (conditions, ML.find_tradeoffs(conditions, free))
        state.pop("best_case_applied", None)
        state.workspace_nav = "Predict"
        return
    result = ML.find_best(conditions, free, target=goal)
    apply_settings(conditions, result["best"], BEST_CASE_GOALS[goal])


def what_if_page(conditions):
    heading("What-if analysis", subtitle="Change one rearing condition and see how the forecast responds.")
    with st.container(border=True, key="what_if_controls"):
        a, b = st.columns(2)
        feature = a.selectbox("Condition to vary", list(ML.HARD_LIMITS), format_func=FEATURE_LABELS.get)
        target = b.selectbox("Outcome to compare", list(TARGET_LABELS), format_func=lambda t: TARGET_LABELS[t][0])
        lo, hi = map(float, ML.TRAIN_RANGES[feature])
        low, high = st.slider("Range to explore", lo, hi, (lo, hi), key=f"range_{feature}")
        st.caption("The curve keeps the other sidebar settings fixed.")
    values, preds = ML.what_if_curve(feature, low, high, conditions, target=target)
    label, unit, digits = TARGET_LABELS[target]
    current = conditions[feature]
    prediction = ML.predict_one(**conditions)["predictions"][target]
    peak = int(preds.argmax())
    suffix = f" {unit}" if unit else ""
    baseline, peak_metric = st.columns(2)
    baseline.metric(f"Current {label.lower()}", f"{prediction:.{digits}f}{suffix}",
                    border=True, help="Prediction from the current sidebar settings.")
    peak_metric.metric("Highest prediction on the curve", f"{preds[peak]:.{digits}f}{suffix}",
                       f"{FEATURE_LABELS[feature]} at {values[peak]:.2f}".rstrip("0").rstrip("."),
                       delta_color="off", border=True)
    left, right = st.columns([1.1, 1], gap="medium")
    with left, st.container(border=True):
        st.subheader("Sensitivity curve")
        fig, ax = chart(7, 3.7)
        line, = ax.plot(values, preds, color=ACCENT, linewidth=2)
        area = ax.fill_between(values, preds, min(preds), color=FILL, alpha=.6)
        ideal = {"temperature": 25, "humidity": 68}.get(feature)
        if low <= current <= high:
            ax.axvline(current, color=INK, linestyle=":", label="Current setting")
        if ideal is not None and low <= ideal <= high:
            ax.axvline(ideal, color=SECONDARY, linestyle="--", linewidth=1, label="Simulator ideal")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, labelcolor=INK, fontsize=9)
        ax.grid(axis="y", color=LINE, linewidth=.5)
        ax.set_xlabel(FEATURE_LABELS[feature])
        ax.set_ylabel(f"{label} ({unit})" if unit else label)
        display_chart(fig, ax, "Sensitivity curve", traces=(line, area))
    with right, st.container(border=True):
        st.subheader("Simulated batch tray")
        tray = batch_tray_html(load_simulated_batch_outputs(), FEATURE_LABELS[feature],
                               current, target, prediction, label, unit)
        st.iframe(themed_frame(tray), height=370)
        st.caption("Each cell is one simulated batch. Drag to rotate, Shift-drag to roll, or scroll to zoom.")
    if st.checkbox("Show temperature × humidity map"):
        show_climate_map(conditions, target)


def show_climate_map(conditions, target):
    st.subheader("Temperature × humidity map")
    st.caption("Only temperature and humidity vary. The other sidebar inputs stay fixed.")
    grid = ML.climate_grid(conditions, target)
    t, h = grid["temperature"], grid["humidity"]
    peak_t, peak_h, peak_value = grid["peak"]
    label, unit, digits = TARGET_LABELS[target]
    unit_suffix = f" {unit}" if unit else ""
    st.write(f"Highest grid prediction for {label.lower()} is **{peak_value:.{digits}f}{unit_suffix}** "
             f"at **{peak_t:g} °C** and **{peak_h:g}% humidity**.")
    fraction = ML.NEAR_PEAK_FRACTION
    st.caption(f"The pale outline marks settings within {(1 - fraction):.0%} of the highest prediction. "
               "These are model estimates for the selected inputs.")
    fig, ax = chart(8, 4)
    palette = LinearSegmentedColormap.from_list("sericult_climate", ["#F3F5F8", "#CAD5DF", "#7D9AB3", ACCENT])
    surface = ax.imshow(grid["predictions"], extent=(t[0] - .25, t[-1] + .25, h[0] - .5, h[-1] + .5),
                        origin="lower", interpolation="nearest", aspect="auto", cmap=palette)
    near_peak = grid["near_peak"]
    if not near_peak.all():
        ax.contour(t, h, near_peak.astype(int), levels=[.5], colors=["#F3F5F8"], linewidths=1)
    ax.scatter(peak_t, peak_h, marker="*", color=PANEL, edgecolor=INK, zorder=4, label="Highest grid prediction")
    ax.scatter(conditions["temperature"], conditions["humidity"], facecolors="none", edgecolors=INK,
               zorder=4, label="Current settings")
    ax.legend(facecolor=PANEL, labelcolor=INK, fontsize=8)
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Relative humidity (%)")
    scale = fig.colorbar(surface, ax=ax, pad=.02)
    scale.set_label(f"{label}{f' ({unit})' if unit else ''}", color=INK)
    scale.ax.tick_params(colors=MUTED, labelsize=9)
    display_chart(fig, ax, f"Temperature and humidity map for {label.lower()}", traces=(surface,))


def about_page():
    heading("About SeriCult", subtitle="A planning tool for comparing silkworm rearing conditions and their estimated outcomes.")
    batches, training, testing = st.columns(3)
    batches.metric("Simulated batches", "2,500", border=True)
    training.metric("Training batches", "2,000", border=True)
    testing.metric("Held-out test batches", "500", border=True)

    forecast, workflow = st.columns(2, gap="medium")
    with forecast, st.container(border=True):
        st.subheader("What the forecast measures")
        st.markdown("""
- **Cocoon weight** is the predicted weight of one whole cocoon in grams.
- **Shell ratio** is the share of cocoon weight that comes from the shell. A ratio of 0.235 means 23.5%.
- **Filament length** is the predicted length in metres from one cocoon.
""")
    with workflow, st.container(border=True):
        st.subheader("How to use the dashboard")
        st.markdown("""
- **Predict** gives a forecast for the sidebar settings. Use its batch yield calculator to estimate kilograms of saleable cocoons.
- **Best Settings** searches for a better combination of settings you can change.
- **What-if** shows how changing one input affects an outcome.
- **Trading** estimates raw silk output and compares buying and selling totals.
""")

    with st.container(border=True):
        st.subheader("How the model was built and tested")
        st.write("SeriCult uses a 300-tree random forest to estimate all three outcomes. Each tree makes a prediction, "
                 "and the forest averages them. On the test batches, the app's forest scored 0.8540 R² for weight. "
                 "Model Results shows the other outcomes, the separate weight-only model comparison, and how scores "
                 "change with training size.")
        with st.expander("What drives the simulation?"):
            st.write("The simulator favors conditions near 25 °C and 68% humidity. It assumes better mulberry leaves "
                     "increase weight and crowding reduces it. Feeding frequency, instar duration, and breed are recorded "
                     "inputs. The simulator assigns them no direct effect, though the fitted model can show small variations.")
            st.caption("Only 47 of the 2,000 training batches reached 33 °C. Treat estimates there with extra care.")
        with st.expander("How do I read grades and likely ranges?"):
            st.write("Grades are based on predicted cocoon weight. Good is 1.50 g or more, Average is 1.20 g up to "
                     "1.50 g, and Poor is below 1.20 g.")
            st.write("The likely range uses the model's errors on the held-out batches to show where about 80% of "
                     "comparable simulated outcomes are expected to fall.")
        st.info("The training and test batches are simulated. Use forecasts to compare scenarios. "
                "Accuracy on real farms still needs to be measured against farm records.")


def csv_page():
    heading("Batch CSV")
    st.write("Upload one row per rearing plan to calculate predictions and grades.")
    template = pd.DataFrame([
        [25, 68, 8, 4, 3, 5, "hybrid"], [31, 55, 5, 3, 7, 4, "bivoltine"],
    ], columns=ML.INPUT_COLUMNS)
    st.download_button("Download template", template.to_csv(index=False), "sericult_template.csv", "text/csv")
    uploaded = st.file_uploader("CSV file", type="csv")
    if uploaded is None:
        return
    try:
        out = ML.predict_batch(pd.read_csv(uploaded))
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Could not read that file: {exc}")
        return
    out["grade"] = out["predicted_cocoon_weight"].map(ML.grade)
    counts = out["grade"].value_counts()
    total, *grades = st.columns(4)
    total.metric("Batches", len(out))
    for column, grade in zip(grades, ["Good", "Average", "Poor"]):
        column.metric(grade, int(counts.get(grade, 0)))
    st.dataframe(out.round(3), width="stretch", hide_index=True)
    st.download_button("Download predictions", out.to_csv(index=False), "sericult_predictions.csv", "text/csv")


def results_page():
    heading("Model results")
    st.caption("2,000 training batches · 500 held-out batches · synthetic data")
    results = ML.load_results()
    comparison, performance, validation = st.tabs(["Compare models", "App performance", "Range validation"])
    with comparison:
        show_model_comparison(results.get("comparison", pd.DataFrame()))
    with performance:
        show_app_performance(results)
    with validation:
        show_range_validation()


def show_model_comparison(models):
    import altair as alt

    if models.empty:
        st.info("No saved model comparison found.")
        return

    title, setting = st.columns([2, 1.3], vertical_alignment="center")
    title.subheader("Cocoon weight prediction")
    simple, ranked = "Simple to advanced", "Best to worst"
    sort = setting.segmented_control("Order models", [simple, ranked], default=simple,
                                     required=True, key="model_sort", width="stretch")
    st.caption("Higher held-out R² means the model predicted cocoon weight better on the test batches.")
    # Start with linear models, add quadratic terms, then move to a tree and ensembles.
    model_order = ["Linear", "Ridge", "Lasso (0.01)", "Quadratic OLS", "Decision Tree",
                   "Random Forest", "Random Forest (tuned)"]
    ordered = models.sort_values("Model", key=lambda names: names.map(
        {name: i for i, name in enumerate(model_order)}), kind="stable")
    if sort == ranked:
        ordered = ordered.sort_values("R2", ascending=False, kind="stable")
    ordered = ordered.assign(Model=ordered["Model"].replace({"Linear": "Linear regression"}))

    with st.container(border=True):
        base = alt.Chart(ordered).encode(
            y=alt.Y("Model:N", sort=ordered["Model"].tolist(), title=None, axis=alt.Axis(labelLimit=195)),
            x=alt.X("R2:Q", title="Held-out R²", scale=alt.Scale(domainMin=min(0, ordered["R2"].min()), domainMax=1.08),
                    axis=alt.Axis(values=[0, .2, .4, .6, .8, 1], format=".1f")),
        )
        bars = base.mark_bar(size=18, opacity=.9).encode(
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("R2:Q", title="Held-out R²", format=".4f"),
                alt.Tooltip("MAE:Q", title="Average error (g)", format=".4f"),
            ],
        )
        labels = base.mark_text(align="left", dx=6, fontSize=12).encode(text=alt.Text("R2:Q", format=".4f"))
        st.altair_chart((bars + labels).properties(height=alt.Step(36)), width="stretch",
                        key="model_comparison_chart")
    with st.expander("View all model scores"):
        st.dataframe(ordered, width="stretch", hide_index=True, column_config={
            "R2": st.column_config.NumberColumn("Held-out R²", format="%.4f"),
            "MAE": st.column_config.NumberColumn("MAE (g)", format="%.4f"),
            "RMSE": st.column_config.NumberColumn("RMSE (g)", format="%.4f"),
            "CV R2": st.column_config.NumberColumn("Cross-validation R²", format="%.4f"),
        })


def show_app_performance(results):
    st.subheader("How the app's model performs")
    if "targets" in results:
        targets = results["targets"].assign(Target=lambda frame: frame["Target"].map(
            {key: label for key, (label, _, _) in TARGET_LABELS.items()}).fillna(frame["Target"]))
        st.caption("The app uses one random forest to predict all three outcomes.")
        st.dataframe(targets, width="stretch", hide_index=True, column_config={
            "R2": st.column_config.NumberColumn("Held-out R²", format="%.4f"),
            "MAE": st.column_config.NumberColumn("Average error", format="%.4f"),
        })
    if "learning" in results:
        st.subheader("Learning curve")
        lc = results["learning"]
        fig, ax = chart(9, 3)
        traces = []
        for col, name, color, marker in [("train_R2", "Training", ACCENT, "o"),
                                          ("validation_R2", "Cross-validation", SECONDARY, "s")]:
            line, = ax.plot(lc["training_batches"], lc[col], marker=marker, color=color, label=name)
            traces.append(line)
        ax.legend(frameon=False, labelcolor=INK)
        ax.set_xlabel("Training batches")
        ax.set_ylabel("R²")
        ax.grid(axis="y", color=LINE, linewidth=.5)
        display_chart(fig, ax, "Training and cross-validation learning curves", traces=traces)
    if "targets" not in results and "learning" not in results:
        st.info("No saved app performance results found.")


def show_range_validation():
    st.subheader("Prediction range validation")
    st.caption(f"Test the app's nominal 80% ranges on {ML.AUDIT_BATCHES:,} newly simulated batches. "
               "These batches were generated with independent seeds and were held apart from model fitting and range calibration.")
    if st.button("Run range validation"):
        with st.spinner("Evaluating prediction ranges…"):
            st.session_state.range_audit = ML.evaluate_prediction_ranges()
        if st.session_state.range_audit is None:
            st.info("This model bundle has no saved prediction ranges to validate.")
    audit = st.session_state.get("range_audit")
    if audit:
        total = audit["total"]
        rows = []
        for result in audit["metrics"]:
            label, unit, digits = TARGET_LABELS[result["target"]]
            width = f"{result['mean_width']:.{digits + 1}f} {unit}".rstrip()
            rows.append({
                "Outcome": label, "Coverage": f"{result['covered'] / total:.1%}",
                "Inside range": result["covered"], "Below range": result["below"],
                "Above range": result["above"], "Average interval width": width,
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(f"Evaluated {total:,} batches with valid inputs. Coverage describes this simulator.")
        if audit.get("by_support"):
            st.subheader("Accuracy by training support")
            st.caption(f"Sparse batches have fewer than {ML.SPARSE_MATCH_COUNT} similar training batches. "
                       "Coverage is the share of simulated outcomes inside their forecast range.")
            support_rows = []
            for result in audit["by_support"]:
                label, unit, digits = TARGET_LABELS[result["target"]]
                support_rows.append({
                    "Outcome": label, "Training support": result["support"], "Batches": result["batches"],
                    "Coverage": f"{result['covered'] / result['batches']:.1%}",
                    "Mean absolute error": f"{result['mae']:.{digits + 1}f} {unit}".rstrip(),
                })
            st.dataframe(pd.DataFrame(support_rows), width="stretch", hide_index=True)


if load_model() is None:
    st.error("Model files are unavailable. Run the notebook or python sericult_app/train.py.")
    st.html('<span hidden data-sericult-startup="error"></span>')
    st.stop()

# A profile link seeds the controls once. Widget reruns retain any later edits.
if "profile_preset" not in st.session_state:
    scenario = st.query_params.get("scenario", "")
    preset = {}
    if scenario:
        examples = json.loads((ML.DATA_DIR / "profile_presets.json").read_text(encoding="utf-8"))
        preset = examples.get(scenario, {}).get("inputs", {})
    st.session_state.profile_preset = preset
preset = st.session_state.profile_preset

# Best case updates the same controls.
st.session_state.setdefault("temperature", float(preset.get("temperature", 25)))
st.session_state.setdefault("humidity", float(preset.get("humidity", 68)))
st.session_state.setdefault("leaf_quality", float(preset.get("leaf_quality", 7)))
st.session_state.setdefault("larval_density", float(preset.get("larval_density", 4)))

with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-mark">S</span>SeriCult</div>', unsafe_allow_html=True)
    section("REARING_CONDITIONS")
    temperature = st.slider("Temperature (°C)", 12.0, 40.0, step=.5, key="temperature",
                            help="Temperature in the rearing room.")
    climate_note(temperature, 22, 28, " °C")
    humidity = st.slider("Humidity (%)", 43.0, 99.0, step=1.0, key="humidity",
                         help="Relative humidity in the rearing room.")
    climate_note(humidity, 68, 70, "%")
    section("GROWTH_AND_FEEDING")
    leaf = st.slider("Leaf quality", 1.0, 10.0, step=.5, key="leaf_quality",
                     help="Mulberry leaf quality, from 1 (lowest) to 10 (highest).")
    feeding = st.select_slider("Feedings / day", [2, 3, 4, 5], value=preset.get("feeding_frequency", 4),
                               key="feeding_frequency",
                               help="Number of daily feedings.")
    density = st.slider("Larval density", 1.0, 10.0, step=.5, key="larval_density",
                        help="Crowding, from 1 (lowest) to 10 (highest).")
    instar = st.slider("Instar duration (days)", 3.0, 7.0, float(preset.get("instar_duration", 5)), .5,
                       key="instar_duration",
                       help="Duration of the larval stage in days.")
    breed = st.selectbox("Breed", ML.BREEDS, index=ML.BREEDS.index(preset.get("breed", "hybrid")), key="breed",
                         help="Silkworm breed recorded for this batch.")
    st.selectbox("Best case goal", list(BEST_CASE_GOALS), format_func=BEST_CASE_GOALS.get, key="best_case_goal")
    st.button("Best case", key="apply_best_case", type="primary", width="stretch", on_click=run_best_case,
              help="Searches temperature, humidity, leaf quality and larval density for the selected goal.")

conditions = dict(temperature=temperature, humidity=humidity, leaf_quality=leaf,
                  feeding_frequency=feeding, larval_density=density, instar_duration=instar, breed=breed)
profile_url = escape(environ.get("SERICULT_PROFILE_URL", "http://localhost:8088/"), quote=True)
st.markdown('<div class="status-bar"><span class="micro">SERICULT / REARING CONSOLE</span>'
            f'<div class="status-links"><a href="{profile_url}" target="_self">Project website</a>'
            '<span class="chip good"><i class="dot"></i>MODEL ONLINE</span></div></div>', unsafe_allow_html=True)
st.markdown('<div class="ops-nav">OPS_NAV</div>', unsafe_allow_html=True)
pages = ["Predict", "Best settings", "What-if", "CSV upload", "Model results", "Trading", "About"]
if st.session_state.get("workspace_nav") not in pages:
    requested_page = st.query_params.get("page", "")
    page_by_slug = {name.lower().replace(" ", "-"): name for name in pages}
    st.session_state.workspace_nav = page_by_slug.get(requested_page, "Predict")
page = st.radio("Workspace", pages, key="workspace_nav", horizontal=True, label_visibility="collapsed",
                format_func=lambda name: "[ " + name.upper().replace(" ", "_").replace("-", "_") + " ]")

if page == "Predict":
    predict_page(conditions)
elif page == "Best settings":
    best_settings_page(conditions)
elif page == "What-if":
    what_if_page(conditions)
elif page == "CSV upload":
    csv_page()
elif page == "Model results":
    results_page()
elif page == "Trading":
    import trading

    heading("Trading")
    trading.show(conditions)
else:
    about_page()

st.html('<span hidden data-sericult-startup="ready"></span>')

"""Interactive forecast and tray views embedded in the Streamlit console."""
import json
from pathlib import Path

ASSETS = Path(__file__).with_name("assets")


def batch_tray_html(batch_outputs, feature_label, current_value, target, prediction, target_label, unit):
    values = batch_outputs[target]
    low, high = min(values), max(values)
    palette = [(54, 83, 108), (82, 110, 134), (125, 154, 179), (183, 198, 212), (233, 237, 241)]

    def batch_color(value):
        position = 0 if high == low else (value - low) / (high - low) * (len(palette) - 1)
        lower = min(int(position), len(palette) - 2)
        blend = position - lower
        rgb = tuple(round(palette[lower][i] * (1 - blend) + palette[lower + 1][i] * blend)
                    for i in range(3))
        return "#%02x%02x%02x" % rgb

    batch_colors = json.dumps([batch_color(value) for value in values])
    legend = "".join(f'<i style="background:#{r:02x}{g:02x}{b:02x}"></i>' for r, g, b in palette)
    unit_text = f" {unit}" if unit else ""
    feature_value = f"{float(current_value):g}"
    template = (ASSETS / "batch_tray.html").read_text(encoding="utf-8")
    return (
        template.replace("__BATCH_COLORS__", batch_colors)
        .replace("__TRAY_LEGEND__", legend)
        .replace("__TARGET_LABEL__", target_label)
        .replace("__PREDICTION__", f"{prediction:.2f}{unit_text}")
        .replace("__FEATURE_LABEL__", feature_label)
        .replace("__FEATURE_VALUE__", feature_value)
    )


def forecast_console_html(conditions, pred, grade):
    temp = conditions["temperature"]
    humidity = conditions["humidity"]
    temp_status = "SPARSE DATA" if temp >= 33 else ("NEAR IDEAL" if 22 <= temp <= 28 else "OFF IDEAL")
    humidity_status = "NEAR IDEAL" if 68 <= humidity <= 70 else "OFF IDEAL"
    forecast_rows = "".join(
        f"<tr><td>{label}</td><td>{value}</td><td><span class='reading-status {tone}'>{status}</span></td></tr>"
        for label, value, status, tone in (
            ("Temperature", f"{temp:.1f} °C", temp_status, "ok" if temp_status == "NEAR IDEAL" else "warn"),
            ("Humidity", f"{humidity:.0f}%", humidity_status, "ok" if humidity_status == "NEAR IDEAL" else "warn"),
            ("Leaf quality", f"{conditions['leaf_quality']:.1f} / 10", "IN RANGE", "ok"),
            ("Larval density", f"{conditions['larval_density']:.1f} / 10", "IN RANGE", "ok"),
        )
    )
    condition_rows = "".join(
        f"<tr><td>{label}</td><td>{value}</td></tr>"
        for label, value in (
            ("Temperature", f"{conditions['temperature']:.1f} C"),
            ("Humidity", f"{conditions['humidity']:.0f}%"),
            ("Leaf quality", f"{conditions['leaf_quality']:.1f} / 10"),
            ("Feedings / day", f"{conditions['feeding_frequency']}"),
            ("Larval density", f"{conditions['larval_density']:.1f} / 10"),
            ("Instar duration", f"{conditions['instar_duration']:.1f} days"),
            ("Breed", conditions["breed"].title()),
        )
    )
    summary = (
        f"<div class='forecast-number'>{pred['cocoon_weight']:.2f}<small> g</small></div>"
        f"<div class='forecast-grade {grade.lower()}'>{grade.upper()} BATCH</div>"
    )
    overview = (
        f"<div class='overview-grid'>"
        f"<div class='overview-card'><span>COCOON WEIGHT</span><strong>{pred['cocoon_weight']:.2f} g</strong></div>"
        f"<div class='overview-card'><span>SHELL RATIO</span><strong>{pred['shell_ratio']:.3f}</strong></div>"
        f"<div class='overview-card'><span>FILAMENT</span><strong>{pred['filament_length']:.0f} m</strong></div>"
        f"</div><div class='insight-note'>Current forecast: <b>{grade}</b>. Adjust rearing conditions in the left panel to update these predictions.</div>"
    )
    template = (ASSETS / "batch_detail.html").read_text(encoding="utf-8")
    return (
        template.replace("__FORECAST_ROWS__", forecast_rows)
        .replace("__CONDITION_ROWS__", condition_rows)
        .replace("__SUMMARY__", summary)
        .replace("__OVERVIEW__", overview)
        .replace("__FORECAST_GAS__", Path(__file__).with_name("forecast_gas.js").read_text(encoding="utf-8"))
    )

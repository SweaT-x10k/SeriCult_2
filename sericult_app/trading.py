"""Simple raw silk and price estimates from the current batch forecast."""

import altair as alt
import pandas as pd
import streamlit as st

import notebook_runtime as ML
from silk_market import (
    DAILY_SNAPSHOT, DAILY_SOURCE, MONTHLY, MONTHLY_SOURCE, MONTHLY_START,
    fetch_daily_prices, price_history,
)


FILATURE_PRICE = 4_248.0
CHARAKA_PRICE = 4_309.0
FX_SOURCE = "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html"
# ECB reference snapshot, 30 November 2026. Values are currency units per euro.
PER_EUR = {
    "INR": 100.5595, "USD": 1.0894, "EUR": 1.0, "GBP": 0.83490,
    "CNY": 7.2472, "JPY": 173.91, "AUD": 1.6479, "CAD": 1.5554,
}
WEIGHT_UNITS = {
    "Kilograms (kg)": (1.0, "kg"),
    "Grams (g)": (1_000.0, "g"),
    "Milligrams (mg)": (1_000_000.0, "mg"),
    "Pounds (lb)": (1 / 0.45359237, "lb"),
    "Ounces (oz)": (16 / 0.45359237, "oz"),
    "Metric tonnes (t)": (0.001, "t"),
}


def format_weight(kg, unit):
    multiplier, symbol = WEIGHT_UNITS[unit]
    value = kg * multiplier
    if 0 < value < 0.01:
        return f"<0.01 {symbol}"
    return f"{value:,.2f} {symbol}"


def adjustable_input(container, label, key, default, upper, exact):
    value = st.session_state.get(key, default)
    if exact:
        value = container.number_input(label, min_value=type(default)(0), value=value, key=f"{key}_exact")
    else:
        value = container.slider(label, min_value=type(default)(0), max_value=max(upper, value),
                                 value=value, step=1 if isinstance(default, int) else .01,
                                 key=f"{key}_slider")
    st.session_state[key] = value
    return value


def comparison_chart(rows, axis_title):
    data = pd.DataFrame(rows, columns=["item", "value"])
    chart = alt.Chart(data).mark_bar(cornerRadiusEnd=4, size=19).encode(
        x=alt.X("value:Q", title=axis_title, axis=alt.Axis(format=",.2~f", tickCount=5)),
        y=alt.Y("item:N", title=None, sort=None, axis=alt.Axis(labelLimit=165)),
        tooltip=[
            alt.Tooltip("item:N", title="Item"),
            alt.Tooltip("value:Q", title=axis_title, format=",.4~f"),
        ],
    )
    st.altair_chart(chart.properties(height=alt.Step(36)), width="stretch")


def market_chart(frame, daily):
    date_tooltip = "%d %b %Y" if daily else "%b %Y"
    base = alt.Chart(frame).encode(x=alt.X("date:T", title=None, axis=alt.Axis(format="%d %b" if daily else "%b %Y")))
    price = alt.Y("price:Q", title="INR/kg", scale=alt.Scale(zero=False), axis=alt.Axis(format=",.0f"))
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", clear="pointerout", empty=False)
    area = base.mark_area(opacity=.14, clip=True).encode(y=price)
    line = base.mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=40)).encode(y=price)
    rule = base.mark_rule(opacity=0.32).encode(
        opacity=alt.when(hover).then(alt.value(.55)).otherwise(alt.value(0)),
        tooltip=[
            alt.Tooltip("date:T", title="Market date" if daily else "Month", format=date_tooltip),
            alt.Tooltip("price:Q", title="Average INR/kg", format=",.0f"),
        ],
    ).add_params(hover)
    point = base.mark_point(filled=True, size=85).encode(y=price).transform_filter(hover)
    st.altair_chart((area + line + rule + point).properties(height=300), width="stretch")


@st.fragment(run_every="15m")
def show_market():
    st.subheader("3. Benchmarks · Karnataka raw silk")
    frequency, choice = st.columns(2)
    daily = frequency.radio("Price series", ["Daily reports", "Monthly averages"], horizontal=True) == "Daily reports"
    with st.container(border=True):
        headline = st.container()
        if daily:
            product = "Filature"
            if choice.button("Refresh prices", width="stretch"):
                fetch_daily_prices.clear()
            prices = fetch_daily_prices()
            if prices:
                st.session_state["silk_daily_prices"] = {**st.session_state.get("silk_daily_prices", {}), **prices}
            history = {**DAILY_SNAPSHOT, **st.session_state.get("silk_daily_prices", {})}
            st.caption("Published daily reports · Checks every 15 minutes while this page is open."
                       if prices else "Source unavailable · Showing the last available daily reports.")
            ranges = {"7D": 7, "1M": 30, "All": None}
            window = st.radio("Daily chart range", list(ranges), index=1, horizontal=True)
            frame = price_history(history, days=ranges[window])
            previous, latest = sorted(history.items())[-2:]
        else:
            product = choice.selectbox("Raw silk type", list(MONTHLY))
            dates = pd.date_range(MONTHLY_START, periods=len(MONTHLY[product]), freq="MS")
            history = dict(zip(dates, MONTHLY[product]))
            st.caption("Central Silk Board monthly averages · September 2026 is provisional.")
            ranges = {"3M": 3, "6M": 6, "1Y": 12, "All": None}
            window = st.radio("Monthly chart range", list(ranges), index=2, horizontal=True)
            frame = price_history(history, months=ranges[window])
            previous, latest = list(history.items())[-2:]

        last_date, last_price = latest
        change = last_price - previous[1]
        period = last_date.strftime("%d %b %Y" if daily else "%b %Y")
        headline.metric(f"{product} raw silk · {period}", f"₹{last_price:,.0f}/kg",
                        f"{change:+,.0f} INR/kg vs previous {'report' if daily else 'month'}")
        market_chart(frame, daily)
        if daily:
            st.caption(f"[Reported Karnataka Silk Exchange prices]({DAILY_SOURCE})")
        else:
            st.caption(f"[Central Silk Board monthly price report]({MONTHLY_SOURCE})")


def show(conditions):
    forecast = ML.predict_one(**conditions)
    predictions = forecast["predictions"]

    st.subheader("1. How much silk can I make?")
    st.write("Set your rearing conditions in the sidebar, then enter your batch size.")
    for warning in forecast["warnings"]:
        st.warning(warning)
    exact = st.checkbox("Enter exact batch size and prices")
    size, saleable, recovery = st.columns(3)
    larvae = adjustable_input(size, "Starting silkworms", "trade_larvae", 100_000, 1_000_000, exact)
    saleable_percent = saleable.slider(
        "Silkworms that give saleable cocoons (%)", 0.0, 100.0, 85.0, step=.1,
    )
    recovery_percent = recovery.slider(
        "Cocoon shell recovered as raw silk (%)", 0.0, 100.0, 70.0, step=.1,
    )
    cocoon_kg = ML.estimate_saleable_yield(larvae, saleable_percent, predictions["cocoon_weight"])
    silk_kg = cocoon_kg * predictions["shell_ratio"] * recovery_percent / 100
    weight_unit = st.selectbox("Show weights in", list(WEIGHT_UNITS))
    silk, cocoons = st.columns(2)
    silk.metric("Estimated raw silk", format_weight(silk_kg, weight_unit))
    cocoons.metric("Estimated saleable cocoons", format_weight(cocoon_kg, weight_unit))
    st.caption("The cocoon estimate comes from the simulated-data model. The two percentages are editable examples.")
    multiplier, symbol = WEIGHT_UNITS[weight_unit]
    comparison_chart(
        [("Saleable cocoons", cocoon_kg * multiplier), ("Raw silk", silk_kg * multiplier)],
        f"Weight ({symbol})",
    )

    st.subheader("2. What could I sell it for or buy it for?")
    st.write("Enter the price per kg you expect to receive and the price a supplier quoted.")
    sell, buy = st.columns(2)
    sell_price = adjustable_input(sell, "Your selling price (INR/kg)", "trade_sell", FILATURE_PRICE, 10_000.0, exact)
    buy_price = adjustable_input(buy, "Supplier's price (INR/kg)", "trade_buy", FILATURE_PRICE, 10_000.0, exact)
    currency = st.selectbox("Show totals in", list(PER_EUR))
    rate = PER_EUR[currency] / PER_EUR["INR"]
    sell_total, buy_total = silk_kg * sell_price * rate, silk_kg * buy_price * rate
    revenue, purchase = st.columns(2)
    revenue.metric("What you could receive", f"{currency} {sell_total:,.2f}")
    purchase.metric("Cost to buy the same amount", f"{currency} {buy_total:,.2f}")
    st.caption("These are totals for the batch, before fees and production costs. Currency conversion uses the reference rates below.")
    comparison_chart([("Sell the batch", sell_total), ("Buy the same amount", buy_total)], f"Total ({currency})")

    show_market()
    st.markdown(
        f"**Karnataka raw silk, August 2026** · Filature ₹{FILATURE_PRICE:,.0f}/kg · "
        f"Charaka ₹{CHARAKA_PRICE:,.0f}/kg. Both price boxes start at the filature average. "
        f"[Central Silk Board price report]({MONTHLY_SOURCE})"
    )
    st.markdown(
        f"**Exchange rates, 30 November 2026** · The amounts above convert the same INR price "
        f"into the selected currency. [European Central Bank reference rates]({FX_SOURCE})"
    )

"""Published Karnataka raw-silk market prices, in INR per kilogram."""

from datetime import date, datetime
from html import unescape
import re
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st


DAILY_SOURCE = "https://kannadatopnews.com/category/announcement/sericulture/raw-silk/"
MONTHLY_SOURCE = "https://www.texmin.gov.in/static/uploads/2025/07/b174117b3c7395c553808ee78bd98e2f.pdf"
DAILY_SNAPSHOT = {
    date(2026, 11, 13): 4600,
    date(2026, 11, 17): 5100,
    date(2026, 11, 19): 5200,
    date(2026, 11, 21): 4440,
    date(2026, 11, 24): 4460,
    date(2026, 11, 25): 3834,
    date(2026, 11, 26): 5325,
}
# Central Silk Board monthly averages, September 2025 through September 2026.
# September 2026 is provisional. The monthly series and daily reports stay separate.
MONTHLY_START = "2025-09-01"
MONTHLY = {
    "Filature": (4077, 3922, 4076, 4233, 4280, 4384, 4632, 4449, 4421, 4305, 4299, 4248, 4445),
    "Charaka": (4111, 3598, 4501, 4207, 4081, 4090, 5023, 4425, 3714, 4287, 3657, 4309, 4305),
    "Dupion": (2729, 2249, 2780, 2772, 2837, 2545, 3010, 2024, 2149, 2178, 2129, 2149, 2703),
}


def parse_daily_prices(html):
    """Read only the publisher's Date / Low / High / Average table."""
    for table in re.findall(r"<table\b[^>]*>(.*?)</table>", html, flags=re.I | re.S):
        rows = []
        for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", table, flags=re.I | re.S):
            cells = re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row, flags=re.I | re.S)
            rows.append([unescape(re.sub(r"<[^>]*>", "", cell)).strip() for cell in cells])
        if not rows or [cell.casefold() for cell in rows[0]] != ["date", "low", "high", "average"]:
            continue
        prices = {}
        for row in rows[1:]:
            if len(row) != 4:
                continue
            try:
                day = datetime.strptime(row[0], "%d %b %Y").date()
                low, high, average = (float(re.sub(r"[₹,\s]", "", cell)) for cell in row[1:])
            except ValueError:
                continue
            if 0 < low <= average <= high < float("inf"):
                prices[day] = average
        if prices:
            return prices
    raise ValueError("No usable raw silk market price table was found.")


@st.cache_data(ttl=900, show_spinner=False)
def fetch_daily_prices():
    """Fetch published observations, retaining the packaged chart if the source is unavailable."""
    request = Request(DAILY_SOURCE, headers={"User-Agent": "SeriCult/1.0 (market reference)"})
    try:
        with urlopen(request, timeout=4) as response:
            return parse_daily_prices(response.read(2_000_000).decode("utf-8"))
    except (OSError, ValueError):
        return None


def price_history(prices, months=None, days=None):
    frame = pd.Series(prices, name="price", dtype=float).sort_index().rename_axis("date").reset_index()
    frame["date"] = pd.to_datetime(frame["date"])
    latest = frame["date"].iloc[-1]
    if months is not None:
        return frame[frame["date"] > latest - pd.DateOffset(months=months)]
    if days is not None:
        return frame[frame["date"] >= latest - pd.Timedelta(days=days - 1)]
    return frame

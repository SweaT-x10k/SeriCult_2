"""Package the loading screen for Streamlit's HTML renderer."""

from json import dumps
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"


def startup_script():
    art = (ASSETS / "loading_art.svg").read_text(encoding="utf-8")
    markup = (ASSETS / "loading_screen.html").read_text(encoding="utf-8")
    script = (ASSETS / "loading_screen.js").read_text(encoding="utf-8")
    markup = markup.replace("__LOADING_ART__", art)
    # Streamlit strips HTML-looking text inside scripts. Decode the markup
    # as a JavaScript string only after the browser runs the script.
    return script.replace("__LOADING_MARKUP__", dumps(markup).replace("<", "\\u003c"))

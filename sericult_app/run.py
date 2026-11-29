"""Launch SeriCult from the directory that owns its Streamlit configuration."""

from pathlib import Path
import os
import sys


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    from streamlit.web.cli import main

    main(args=["run", "streamlit_app.py", *sys.argv[1:]])

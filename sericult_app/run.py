"""Launch the local project website and the Streamlit dashboard together."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os
import sys
from threading import Thread


HERE = Path(__file__).resolve().parent
PROFILE = HERE.parent / "sericult_profile"


def launch():
    args = sys.argv[1:]
    os.chdir(HERE)
    handler = partial(SimpleHTTPRequestHandler, directory=str(PROFILE))
    try:
        site = ThreadingHTTPServer(("127.0.0.1", 8088), handler)
    except OSError as error:
        raise SystemExit(f"Could not serve the SeriCult website at http://localhost:8088/: {error}") from None

    with site:
        print("SeriCult project website: http://localhost:8088/", flush=True)
        if args == ["--profile-only"]:
            try:
                site.serve_forever()
            except KeyboardInterrupt:
                pass
            return

        from streamlit.web.cli import main as run_streamlit

        thread = Thread(target=site.serve_forever, daemon=True)
        thread.start()
        try:
            run_streamlit(args=["run", "streamlit_app.py", "--server.port=8501", *args])
        finally:
            site.shutdown()
            thread.join()


if __name__ == "__main__":
    launch()

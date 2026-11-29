import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loading_screen import startup_script


def test_startup_script_survives_streamlits_html_filter():
    script = startup_script()
    assert not re.search(r"<[/\w!]", script)
    encoded = re.search(r"screen\.innerHTML = (.+);", script)
    assert encoded
    markup = json.loads(encoded[1])
    assert '<svg class="silk-scene"' in markup
    assert 'id="silk-return"' in markup

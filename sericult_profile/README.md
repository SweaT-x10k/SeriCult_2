# SeriCult project profile

Open `index.html` in a browser, or serve this folder with `python -m http.server 8088`.

The site is static and uses local artwork and a small set of predictions exported from the current trained SeriCult model. It can be hosted independently of the Streamlit dashboard. After training a new model in the parent project, run `python sericult_profile/export_examples.py` from the project root to update the interactive presets.

The science and history sections link to UNESCO, the FAO and India’s Central Silk Board. Model scores come from `models/results.json` in the parent project. The Silk Roads, cocoon imagery and research examples are presented in separate sections with their own context.

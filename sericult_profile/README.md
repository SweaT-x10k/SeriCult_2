# SeriCult project profile

From the project root, run `python sericult_app/run.py` and visit [the project website](http://localhost:8088/). The launcher also starts the dashboard on port 8501. **Open dashboard** goes straight to live predictions. Select a scenario in the demo and use **Open forecast in dashboard** or **Estimate raw silk** to start with its inputs. The dashboard has a **Project website** link.

If the dashboard is already running on port 8501, start just the website with `python sericult_app/run.py --profile-only`.

You can also open `index.html` directly or serve this folder with `python -m http.server 8088 --bind 127.0.0.1`. The live links expect the dashboard to be running at `http://localhost:8501/`. When hosting the two separately, point the dashboard links in `index.html` to the hosted dashboard and set `SERICULT_PROFILE_URL` for the dashboard's return link.

The site is static and uses local artwork and a small set of predictions exported from the trained SeriCult model. The site exporter and dashboard share the preset inputs in `data/profile_presets.json`. After editing a preset or training a new model, run `python sericult_profile/export_examples.py` from the project root to update the website demo.

The project guide links directly to each dashboard tool. A demo scenario can open either Predict or Trading with its rearing inputs already filled in.

The science and history sections link to UNESCO, the FAO and India’s Central Silk Board. Model scores come from `models/results.json` in the parent project. The Silk Roads, cocoon imagery and research examples are presented in separate sections with their own context.

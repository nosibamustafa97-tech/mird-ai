# MIRD AI — Patient-Specific Dosimetry

Machine-learning prediction of organ absorbed doses (kidneys, liver, spleen, red marrow)
in 177Lu-DOTATATE and 131I radionuclide therapy, based on the MIRD schema.

**Live app:** https://nosibamustafa97-tech.github.io/mird-ai/
(runs entirely in the browser; the first visit can take 1–2 minutes to load)

Graduation project — School of Electrical & Nuclear Engineering,
Sudan University of Science and Technology, 2026.
Research prototype — not for clinical use.

## Run locally
```
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Files
| File | Purpose |
|---|---|
| mird_engine.py | MIRD physics engine |
| generate_dataset.py | 10,000-patient synthetic cohort |
| validate_dataset.py | Validation against published dosimetry |
| train_models.py / analyze_models.py | Machine-learning training and analysis |
| app.py / app_core.py | Interactive dashboard |

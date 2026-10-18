MIRD AI - Patient-specific dosimetry (graduation project)

Start the dashboard:  double-click Start_MIRD_AI.bat
           or run:    .\.venv\Scripts\python.exe -m streamlit run app.py
then open http://localhost:8501 in the browser.

Files
  app.py               dashboard (user interface)
  app_core.py          calculation logic behind the dashboard
  mird_engine.py       MIRD physics engine (Stage 1)
  generate_dataset.py  10,000-patient synthetic cohort (Stage 1)
  validate_dataset.py  validation against published dosimetry (Stage 1)
  train_models.py      machine-learning training (Stage 2)
  analyze_models.py    model analysis and figures (Stage 2)
  data/ models/ results/ figures/

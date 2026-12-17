"""
app_core.py
===========
MIRD AI - Stage 3: calculation logic behind the clinical dashboard.

Kept separate from the user interface (app.py) so it can be tested on its own.

  * loads the trained Gradient Boosting models (retrains them automatically from
    the dataset if the saved files cannot be opened, e.g. different library version)
  * chooses the information scenario from what the user entered
  * predicts organ dose coefficients, cumulative doses, Maximum Tolerated Activity
  * attaches the expected prediction error measured on the test set
  * draws the dashboard charts and builds a printable HTML report
"""

import os
import json
import datetime
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
import mird_engine as me

BASE = os.path.dirname(os.path.abspath(__file__))
ORGANS = ["kidneys", "liver", "spleen", "red_marrow"]
ORGAN_LABEL = {"kidneys": "Kidneys", "liver": "Liver", "spleen": "Spleen", "red_marrow": "Red marrow"}
LIMITS = me.DOSE_LIMITS_GY                      # kidneys 23, red marrow 2, liver 30 Gy
SCENARIO_NAME = {"A": "Biometric data only",
                 "B": "Biometric + CT organ volumes",
                 "C": "Biometric + CT + 24 h SPECT/CT"}
STANDARD_ACTIVITY = {"Lu-177": (7.4, 4), "I-131": (5.55, 1)}   # GBq per cycle, cycles

# Status thresholds (fraction of the organ limit)
WARN_FRACTION = 0.80

with open(os.path.join(BASE, "models", "model_info.json")) as f:
    INFO = json.load(f)
FEATURES = {"A": INFO["features_A"], "B": INFO["features_B"], "C": INFO["features_C"]}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def _retrain_all():
    """Re-create the 12 Gradient Boosting models from the dataset (about 1 minute)."""
    df = pd.read_csv(os.path.join(BASE, "data", "mird_dosimetry_dataset.csv"))
    df["is_lu177"] = (df["isotope"] == "Lu-177").astype(int)
    df["is_male"] = (df["sex"] == "male").astype(int)
    train, _ = train_test_split(df, test_size=0.2, random_state=42, stratify=df["isotope"])
    models = {}
    for scen, feats in FEATURES.items():
        for organ in ORGANS:
            m = TransformedTargetRegressor(
                regressor=HistGradientBoostingRegressor(random_state=42, **INFO["gb_params"]),
                func=np.log, inverse_func=np.exp)
            m.fit(train[feats], train[f"dose_{organ}_mGy_per_MBq"])
            models[(scen, organ)] = m
    return models


def load_models():
    """Returns (models, source) where source is 'saved' or 'retrained'."""
    import sklearn
    # Browser version (stlite / Pyodide): use the copies saved with Pyodide's scikit-learn
    web_info_path = os.path.join(BASE, "models", "web", "web_info.json")
    if os.path.exists(web_info_path):
        with open(web_info_path) as f:
            web_info = json.load(f)
        if sklearn.__version__ == web_info.get("sklearn_version"):
            try:
                models = {}
                for scen in FEATURES:
                    for organ in ORGANS:
                        m = joblib.load(os.path.join(BASE, "models", "web", f"gb_{scen}_{organ}.joblib"))
                        probe = pd.DataFrame([np.ones(len(FEATURES[scen]))], columns=FEATURES[scen])
                        m.predict(probe)
                        models[(scen, organ)] = m
                return models, "saved"
            except Exception:
                pass
    if INFO.get("sklearn_version") and sklearn.__version__ != INFO["sklearn_version"]:
        # Saved models were made with another scikit-learn version: rebuild them here
        return _retrain_all(), "retrained"
    try:
        models = {}
        for scen in FEATURES:
            for organ in ORGANS:
                m = joblib.load(os.path.join(BASE, "models", f"gb_{scen}_{organ}.joblib"))
                probe = pd.DataFrame([np.ones(len(FEATURES[scen]))], columns=FEATURES[scen])
                m.predict(probe)               # make sure the model really works here
                models[(scen, organ)] = m
        return models, "saved"
    except Exception:
        return _retrain_all(), "retrained"


def load_expected_errors():
    """Typical error (MAPE, %) of the Gradient Boosting model on the test set."""
    acc = pd.read_csv(os.path.join(BASE, "results", "accuracy_by_isotope.csv"))
    acc = acc[acc.method == "Gradient Boosting"]
    label_to_key = {v: k for k, v in ORGAN_LABEL.items()}
    return {(r.isotope, label_to_key[r.organ], r.scenario): r["MAPE_%"] for _, r in acc.iterrows()}


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def build_features(p):
    """
    p: dict with isotope, sex, age, weight_kg, height_cm, egfr and optionally
       mass_<organ>_g (CT) and uptake24_<organ>_pct, wb_retention24_pct (SPECT).
    Returns (feature row, scenario, notes).
    """
    notes = []
    row = {
        "is_lu177": int(p["isotope"] == "Lu-177"),
        "is_male": int(p["sex"] == "male"),
        "age": p["age"], "weight_kg": p["weight_kg"], "height_cm": p["height_cm"],
        "bmi": p["weight_kg"] / (p["height_cm"] / 100) ** 2,
        "bsa_m2": me.body_surface_area(p["weight_kg"], p["height_cm"]),
        "egfr": p["egfr"],
    }
    has_ct = all(p.get(f"mass_{o}_g") for o in ("kidneys", "liver", "spleen"))
    has_spect = all(p.get(k) for k in ("uptake24_kidneys_pct", "uptake24_liver_pct",
                                         "uptake24_spleen_pct", "wb_retention24_pct"))
    if has_ct or has_spect:
        est = me.organ_masses(p["weight_kg"], p["height_cm"], p["age"], p["sex"])
        for o in ("kidneys", "liver", "spleen"):
            row[f"mass_{o}_g"] = p.get(f"mass_{o}_g") or est[o] * 1000
        if has_spect and not has_ct:
            notes.append("CT organ volumes were not entered; organ masses were estimated from body size.")
    if has_spect:
        for k in ("uptake24_kidneys_pct", "uptake24_liver_pct", "uptake24_spleen_pct", "wb_retention24_pct"):
            row[k] = p[k]
        scen = "C"
    elif has_ct:
        scen = "B"
    else:
        scen = "A"

    # Warn when the patient is outside the range the models were trained on
    for key, lo, hi, label in (("age", 20, 80, "Age"), ("weight_kg", 45, 120, "Weight"),
                               ("height_cm", 140, 200, "Height"), ("egfr", 30, 130, "eGFR")):
        if not lo <= p[key] <= hi:
            notes.append(f"{label} ({p[key]}) is outside the training range ({lo}-{hi}); "
                         "the prediction is an extrapolation and less reliable.")
    return row, scen, notes


def predict(models, errors, p, activity_gbq, cycles):
    row, scen, notes = build_features(p)
    X = pd.DataFrame([row])[FEATURES[scen]]
    total_activity = activity_gbq * cycles
    organs = {}
    for organ in ORGANS:
        coef = float(models[(scen, organ)].predict(X)[0])        # mGy/MBq = Gy/GBq
        dose = coef * total_activity                              # Gy, whole course
        err = errors.get((p["isotope"], organ, scen), np.nan)
        limit = LIMITS.get(organ)
        frac = dose / limit if limit else None
        if frac is None:
            status = "No limit"
        elif frac >= 1:
            status = "Toxicity risk"
        elif frac >= WARN_FRACTION:
            status = "Warning"
        else:
            status = "Safe"
        organs[organ] = {"coef": coef, "dose": dose, "dose_per_cycle": coef * activity_gbq,
                         "error_pct": err, "limit": limit, "fraction": frac, "status": status,
                         "mta": limit / coef if limit else None}

    mta_organ = min((o for o in organs if organs[o]["mta"]), key=lambda o: organs[o]["mta"])
    mta = organs[mta_organ]["mta"]
    # Conservative MTA: assumes the model under-predicts dose by its typical error
    err = organs[mta_organ]["error_pct"]
    mta_safe = mta / (1 + err / 100) if np.isfinite(err) else mta

    # Physics reference: standard MIRD with population-average kinetics
    masses = me.organ_masses(p["weight_kg"], p["height_cm"], p["age"], p["sex"])
    for o in ("kidneys", "liver", "spleen"):
        if p.get(f"mass_{o}_g"):
            masses[o] = p[f"mass_{o}_g"] / 1000
    ref = me.calculate_patient_dose(p["isotope"], p["weight_kg"], p["height_cm"], p["age"], p["sex"],
                                    p["egfr"], masses=masses)
    for organ in ORGANS:
        organs[organ]["standard_mird"] = ref[f"dose_{organ}"]

    return {"scenario": scen, "scenario_name": SCENARIO_NAME[scen], "notes": notes,
            "features": row, "organs": organs, "activity_gbq": activity_gbq, "cycles": cycles,
            "total_activity": total_activity, "mta": mta, "mta_safe": mta_safe,
            "limiting_organ": mta_organ,
            "max_activity_per_cycle": mta_safe / cycles}


# ---------------------------------------------------------------------------
# Charts (validated categorical palette; status colours always paired with labels)
# ---------------------------------------------------------------------------
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STATUS_COLOR = {"Safe": "#1baf7a", "Warning": "#eda100", "Toxicity risk": "#e34948", "No limit": "#a3a29c"}
SERIES = {"kidneys": "#2a78d6", "red_marrow": "#eb6834", "liver": "#1baf7a"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_dose_vs_limit(res):
    """Horizontal bars: whole-course dose as % of each organ's limit."""
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=130)
    names, vals, colors, labels = [], [], [], []
    for organ in ORGANS:
        o = res["organs"][organ]
        if o["limit"] is None:
            continue
        names.append(ORGAN_LABEL[organ])
        vals.append(100 * o["fraction"])
        colors.append(STATUS_COLOR[o["status"]])
        labels.append(f"{o['dose']:.2f} Gy of {o['limit']:.0f} Gy  ({100 * o['fraction']:.0f} %, {o['status']})")
    y = np.arange(len(names))
    ax.barh(y, vals, color=colors, height=0.55)
    ax.axvline(100, color=INK, linewidth=1.4)
    ax.axvline(100 * WARN_FRACTION, color=MUTED, linewidth=1, linestyle="--")
    xmax = max(130, max(vals) * 1.15)
    for yi, v, lab in zip(y, vals, labels):
        ax.text(max(min(v, xmax), 100) + xmax * 0.02, yi, lab, va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, names)
    ax.set_xlim(0, xmax * 1.55)
    ax.set_xlabel("Whole-course absorbed dose (% of organ limit)")
    ax.text(100, len(names) - 0.35, " limit", fontsize=8, color=INK)
    ax.text(100 * WARN_FRACTION, len(names) - 0.35, "80 % ", fontsize=8, color=MUTED, ha="right")
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def chart_cycles(res, max_cycles=8):
    """Cumulative dose (% of limit) for each critical organ versus number of cycles."""
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=130)
    n = np.arange(1, max_cycles + 1)
    for organ in ("kidneys", "red_marrow", "liver"):
        o = res["organs"][organ]
        pct = 100 * o["dose_per_cycle"] * n / o["limit"]
        ax.plot(n, pct, marker="o", markersize=5, linewidth=2, color=SERIES[organ], label=ORGAN_LABEL[organ])
    ax.axhline(100, color=INK, linewidth=1.4)
    ax.axvline(res["cycles"], color=MUTED, linewidth=1, linestyle="--")
    ax.text(res["cycles"], ax.get_ylim()[1] * 0.95, " planned", fontsize=8, color=MUTED)
    ax.set_xticks(n)
    ax.set_xlabel(f"Number of cycles of {res['activity_gbq']:.2f} GBq")
    ax.set_ylabel("Cumulative dose (% of limit)")
    ax.legend(frameon=False, fontsize=8.5)
    _style(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Printable report
# ---------------------------------------------------------------------------
def html_report(p, res):
    rows = ""
    for organ in ORGANS:
        o = res["organs"][organ]
        lim = f"{o['limit']:.0f}" if o["limit"] else "—"
        frac = f"{100 * o['fraction']:.0f} %" if o["fraction"] is not None else "—"
        rows += (f"<tr><td>{ORGAN_LABEL[organ]}</td><td>{o['coef']:.3f}</td><td>±{o['error_pct']:.0f} %</td>"
                 f"<td>{o['dose']:.2f}</td><td>{lim}</td><td>{frac}</td><td>{o['status']}</td></tr>")
    notes = "".join(f"<li>{n}</li>" for n in res["notes"]) or "<li>None</li>"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>MIRD AI dosimetry report</title>
<style>body{{font-family:Arial,sans-serif;margin:32px;color:#111}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #bbb;padding:6px 8px;text-align:left}}th{{background:#1F4E79;color:#fff}}
h1{{color:#1F4E79;margin-bottom:4px}}.small{{color:#555;font-size:12px}}</style></head><body>
<h1>MIRD AI — Patient-specific dosimetry report</h1>
<p class="small">Generated {datetime.datetime.now():%Y-%m-%d %H:%M}. Research prototype — not for clinical use.</p>
<h3>Patient</h3>
<p>Radiopharmaceutical: <b>{p['isotope']}</b> &nbsp; Sex: {p['sex']} &nbsp; Age: {p['age']} y &nbsp;
Weight: {p['weight_kg']} kg &nbsp; Height: {p['height_cm']} cm &nbsp; eGFR: {p['egfr']} mL/min/1.73 m²</p>
<p>Information level: <b>{res['scenario']} — {res['scenario_name']}</b></p>
<h3>Treatment plan</h3>
<p>{res['cycles']} cycle(s) × {res['activity_gbq']:.2f} GBq = <b>{res['total_activity']:.2f} GBq</b></p>
<h3>Predicted absorbed doses</h3>
<table><tr><th>Organ</th><th>Gy/GBq</th><th>Typical error</th><th>Course dose (Gy)</th>
<th>Limit (Gy)</th><th>% of limit</th><th>Status</th></tr>{rows}</table>
<h3>Maximum tolerated activity</h3>
<p>MTA: <b>{res['mta']:.1f} GBq</b> (limiting organ: {ORGAN_LABEL[res['limiting_organ']]}).
Conservative MTA allowing for model error: <b>{res['mta_safe']:.1f} GBq</b>,
i.e. up to {res['max_activity_per_cycle']:.2f} GBq per cycle for {res['cycles']} cycle(s).</p>
<h3>Notes</h3><ul>{notes}</ul>
<p class="small">Model: Gradient Boosting trained on a 10,000-patient MIRD-based synthetic cohort.
Dose limits: kidneys 23 Gy, red marrow 2 Gy, liver 30 Gy.</p></body></html>"""

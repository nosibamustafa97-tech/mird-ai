"""
analyze_models.py
=================
MIRD AI - Stage 2: analysis of the trained models

  * per-radionuclide accuracy tables for every method and scenario
  * feature importance (permutation importance)
  * error analysis across BMI and renal-function groups
  * Maximum Tolerated Activity prediction and safety classification
  * Figures 6-11 for the thesis
"""

import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from sklearn.metrics import r2_score
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
import mird_engine as me

SEED = 42
ORGANS = ["kidneys", "liver", "spleen", "red_marrow"]
OL = {"kidneys": "Kidneys", "liver": "Liver", "spleen": "Spleen", "red_marrow": "Red marrow"}
ISO = {"Lu-177": "177Lu-DOTATATE", "I-131": "131I-NaI"}
INFO = json.load(open("models/model_info.json"))
FEATS = {"A": INFO["features_A"], "B": INFO["features_B"], "C": INFO["features_C"]}
FEATURE_LABEL = {
    "is_lu177": "Radionuclide", "is_male": "Sex", "age": "Age", "weight_kg": "Weight", "height_cm": "Height",
    "bmi": "BMI", "bsa_m2": "BSA", "egfr": "eGFR", "mass_kidneys_g": "Kidney mass (CT)",
    "mass_liver_g": "Liver mass (CT)", "mass_spleen_g": "Spleen mass (CT)",
    "uptake24_kidneys_pct": "Kidney uptake 24 h", "uptake24_liver_pct": "Liver uptake 24 h",
    "uptake24_spleen_pct": "Spleen uptake 24 h", "wb_retention24_pct": "Whole-body retention 24 h",
}

# --- styling (validated categorical palette, recessive grid) ---
C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
GREY, INK, MUTED, GRID = "#a3a29c", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})

pred = pd.read_csv("results/test_predictions.csv")
ML = ["Linear Regression", "Random Forest", "Gradient Boosting", "Neural Network (MLP)"]
SCEN = {"A": "Biometric", "B": "Biometric + CT", "C": "Biometric + CT + 24 h SPECT"}


def col(scen, method, organ):
    return f"pred_{scen}_{method}_{organ}"


def mape(y, p):
    return float(np.mean(np.abs(p - y) / y) * 100)


# ---------------------------------------------------------------------------
# 1. Per-radionuclide accuracy table
# ---------------------------------------------------------------------------
rows = []
for iso in ISO:
    s = pred[pred.isotope == iso]
    for organ in ORGANS:
        y = s[f"dose_{organ}_mGy_per_MBq"].values
        for scen in "ABC":
            methods = ML + ["Fixed reference value"] + (
                ["Standard MIRD (population kinetics)"] if scen in "AB" else ["Hanscheid single-time-point formula"])
            for m in methods:
                p = s[col(scen, m, organ)].values
                rows.append({"isotope": iso, "organ": OL[organ], "scenario": scen, "method": m,
                             "R2": r2_score(y, p), "MAPE_%": mape(y, p),
                             "within_20%": float(np.mean(np.abs(p - y) / y <= 0.20) * 100)})
acc = pd.DataFrame(rows)
acc.to_csv("results/accuracy_by_isotope.csv", index=False)
print(acc[acc.method == "Gradient Boosting"].pivot_table(index=["isotope", "organ"], columns="scenario",
                                                          values="R2").round(3))

# ---------------------------------------------------------------------------
# Figure 6 - accuracy gained with each level of patient information
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
x = np.arange(len(ORGANS))
w = 0.2
for ax, iso in zip(axes, ISO):
    a = acc[acc.isotope == iso]
    series = [("Fixed reference value", "A", GREY, "Fixed value (one-size-fits-all)"),
              ("Gradient Boosting", "A", C1, "ML: Biometric"),
              ("Gradient Boosting", "B", C2, "ML: + CT organ volumes"),
              ("Gradient Boosting", "C", C3, "ML: + one 24 h SPECT scan")]
    for i, (m, sc, color, label) in enumerate(series):
        vals = [a[(a.method == m) & (a.scenario == sc) & (a.organ == OL[o])]["MAPE_%"].iloc[0] for o in ORGANS]
        bars = ax.bar(x + (i - 1.5) * w, vals, w * 0.92, color=color, label=label)
    ax.set_xticks(x, [OL[o] for o in ORGANS])
    ax.set_title(ISO[iso], loc="left", fontsize=10)
    ax.set_ylabel("Mean absolute percentage error (%)")
axes[0].legend(frameon=False, fontsize=9, loc="upper right")
fig.suptitle("Figure 6. Prediction error falls as more patient information is available (test set, Gradient Boosting)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig6_information_levels.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 7 - algorithm comparison in scenario C
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
w = 0.16
methods = [("Hanscheid single-time-point formula", GREY, "Hänscheid STP formula (physics)"),
           ("Linear Regression", C1, "Linear Regression"), ("Random Forest", C2, "Random Forest"),
           ("Gradient Boosting", C3, "Gradient Boosting"), ("Neural Network (MLP)", C4, "Neural Network (MLP)")]
for ax, iso in zip(axes, ISO):
    a = acc[(acc.isotope == iso) & (acc.scenario == "C")]
    for i, (m, color, label) in enumerate(methods):
        vals = [max(a[(a.method == m) & (a.organ == OL[o])]["R2"].iloc[0], 0) for o in ORGANS]
        ax.bar(x + (i - 2) * w, vals, w * 0.92, color=color, label=label)
    ax.set_xticks(x, [OL[o] for o in ORGANS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("R² on test set (negative values shown as 0)")
    ax.set_title(ISO[iso], loc="left", fontsize=10)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Figure 7. Algorithm comparison with one 24 h SPECT/CT scan (scenario C)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig7_algorithm_comparison.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 8 - predicted vs true doses, Gradient Boosting scenario C
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.5))
for ax, organ in zip(axes.flat, ORGANS):
    for iso, color in (("Lu-177", C1), ("I-131", C2)):
        s = pred[pred.isotope == iso]
        y, p = s[f"dose_{organ}_mGy_per_MBq"], s[col("C", "Gradient Boosting", organ)]
        ax.scatter(y, p, s=8, alpha=0.4, color=color, linewidths=0,
                   label=f"{ISO[iso]} (R² = {r2_score(y, p):.2f})")
    lo = min(pred[f"dose_{organ}_mGy_per_MBq"].min(), pred[col("C", "Gradient Boosting", organ)].min()) * 0.8
    hi = max(pred[f"dose_{organ}_mGy_per_MBq"].max(), pred[col("C", "Gradient Boosting", organ)].max()) * 1.2
    ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1.2, linestyle="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("True dose (mGy/MBq)"); ax.set_ylabel("Predicted dose (mGy/MBq)")
    ax.set_title(OL[organ], loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left", markerscale=2)
fig.suptitle("Figure 8. Predicted vs. true organ doses (Gradient Boosting, scenario C, test set)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig8_predicted_vs_true.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 2. Permutation feature importance (Gradient Boosting)
# ---------------------------------------------------------------------------
df = pd.read_csv("data/mird_dosimetry_dataset.csv")
df["is_lu177"] = (df["isotope"] == "Lu-177").astype(int)
df["is_male"] = (df["sex"] == "male").astype(int)
_, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["isotope"])
test = test[test.isotope == "Lu-177"]   # importance within one radionuclide (177Lu patients)
imp_rows = []
for scen in ("A", "C"):
    for organ in ORGANS:
        model = joblib.load(f"models/gb_{scen}_{organ}.joblib")
        r = permutation_importance(model, test[FEATS[scen]], test[f"dose_{organ}_mGy_per_MBq"],
                                   n_repeats=5, random_state=SEED, scoring="r2", n_jobs=-1)
        for f, m, sd in zip(FEATS[scen], r.importances_mean, r.importances_std):
            imp_rows.append({"scenario": scen, "organ": OL[organ], "feature": FEATURE_LABEL[f],
                             "importance": m, "sd": sd})
imp = pd.DataFrame(imp_rows)
imp.to_csv("results/feature_importance.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, (scen, organ) in zip(axes.flat, [("A", "kidneys"), ("A", "red_marrow"), ("C", "kidneys"), ("C", "red_marrow")]):
    s = imp[(imp.scenario == scen) & (imp.organ == OL[organ]) & (imp.feature != "Radionuclide")]
    s = s.sort_values("importance").tail(8)
    ax.barh(s.feature, s.importance, xerr=s.sd, color=C1 if scen == "A" else C3, height=0.6,
            error_kw=dict(ecolor=MUTED, lw=1))
    ax.set_xlabel("Drop in R² when feature is shuffled")
    ax.set_title(f"{OL[organ]} - scenario {scen} ({SCEN[scen]})", loc="left", fontsize=10)
fig.suptitle("Figure 9. Permutation feature importance for 177Lu-DOTATATE patients (Gradient Boosting, test set)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig9_feature_importance.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. Error analysis across patient groups (scenario C, Gradient Boosting)
# ---------------------------------------------------------------------------
pred["bmi_group"] = pd.cut(pred.bmi, [0, 18.5, 25, 30, 100],
                           labels=["Underweight (<18.5)", "Normal (18.5-25)", "Overweight (25-30)", "Obese (≥30)"])
pred["egfr_group"] = pd.cut(pred.egfr, [0, 60, 90, 200],
                            labels=["Reduced (<60)", "Mild decrease (60-90)", "Normal (≥90)"])
grp_rows = []
for gcol in ("bmi_group", "egfr_group"):
    for g, s in pred.groupby(gcol, observed=True):
        row = {"grouping": "BMI" if gcol == "bmi_group" else "eGFR", "group": str(g), "n": len(s)}
        for organ in ORGANS:
            y = s[f"dose_{organ}_mGy_per_MBq"]
            row[f"MAPE_{organ}_C"] = mape(y.values, s[col("C", "Gradient Boosting", organ)].values)
            row[f"MAPE_{organ}_A"] = mape(y.values, s[col("A", "Gradient Boosting", organ)].values)
        grp_rows.append(row)
grp = pd.DataFrame(grp_rows)
grp.to_csv("results/error_by_group.csv", index=False)
print(grp.round(1).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for ax, gname in zip(axes, ("BMI", "eGFR")):
    g = grp[grp.grouping == gname]
    xx = np.arange(len(g))
    for i, (organ, color) in enumerate(zip(ORGANS, (C1, C2, C3, C4))):
        ax.bar(xx + (i - 1.5) * 0.2, g[f"MAPE_{organ}_C"], 0.18, color=color, label=OL[organ])
    ax.set_xticks(xx, [f"{a}\nn = {n}" for a, n in zip(g.group, g.n)], fontsize=8.5)
    ax.set_ylabel("Mean absolute percentage error (%)")
    ax.set_title(f"By {gname} group", loc="left", fontsize=10)
axes[0].legend(frameon=False, fontsize=9, ncol=2)
fig.suptitle("Figure 10. Prediction error across patient groups (Gradient Boosting, scenario C)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig10_error_by_group.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 4. Maximum Tolerated Activity and safety classification (177Lu)
# ---------------------------------------------------------------------------
def mta_from(s, scen, method):
    vals = []
    for organ, limit in me.DOSE_LIMITS_GY.items():
        vals.append(limit / s[col(scen, method, organ)].values)
    return np.min(np.vstack(vals), axis=0)


lu = pred[pred.isotope == "Lu-177"].copy()
STANDARD = 29.6     # 4 x 7.4 GBq
truth_unsafe = lu.mta_GBq.values < STANDARD
cls_rows = []
mta_preds = {}
for label, scen, method, margin in (("Fixed protocol (no dosimetry)", None, None, 1.0),
                                    ("ML scenario A (biometric)", "A", "Gradient Boosting", 1.0),
                                    ("ML scenario B (+ CT)", "B", "Gradient Boosting", 1.0),
                                    ("ML scenario C (+ 24 h SPECT)", "C", "Gradient Boosting", 1.0),
                                    ("ML scenario C + 20 % safety margin", "C", "Gradient Boosting", 1.2),
                                    ("Hänscheid STP formula", "C", "Hanscheid single-time-point formula", 1.0)):
    if scen is None:
        flagged = np.zeros(len(lu), bool)
        m_mta = np.full(len(lu), np.nan)
    else:
        m_mta = mta_from(lu, scen, method)
        mta_preds[label] = m_mta
        flagged = m_mta < STANDARD * margin
    tp = int(np.sum(flagged & truth_unsafe)); fn = int(np.sum(~flagged & truth_unsafe))
    tn = int(np.sum(~flagged & ~truth_unsafe)); fp = int(np.sum(flagged & ~truth_unsafe))
    cls_rows.append({"method": label, "unsafe_patients": int(truth_unsafe.sum()),
                     "correctly_flagged": tp, "missed": fn, "false_alarms": fp,
                     "sensitivity_%": 100 * tp / max(tp + fn, 1), "specificity_%": 100 * tn / max(tn + fp, 1),
                     "MTA_MAPE_%": mape(lu.mta_GBq.values, m_mta) if scen else np.nan})
cls = pd.DataFrame(cls_rows)
cls.to_csv("results/mta_safety_classification.csv", index=False)
print(cls.round(1).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, label, color in ((axes[0], "ML scenario A (biometric)", C1), (axes[1], "ML scenario C (+ 24 h SPECT)", C3)):
    p = mta_preds[label]
    ax.scatter(lu.mta_GBq, p, s=8, alpha=0.45, color=color, linewidths=0)
    ax.plot([5, 110], [5, 110], color=MUTED, linestyle="--", linewidth=1.2)
    ax.axvline(STANDARD, color=C2, linewidth=1.2)
    ax.axhline(STANDARD, color=C2, linewidth=1.2)
    ax.text(STANDARD * 1.03, 6.5, "standard 29.6 GBq", color=INK, fontsize=8.5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(5, 110); ax.set_ylim(5, 110)
    ax.set_xlabel("True MTA (GBq)"); ax.set_ylabel("Predicted MTA (GBq)")
    r = cls[cls.method == label].iloc[0]
    ax.set_title(f"{label}\nsensitivity {r['sensitivity_%']:.0f} %, specificity {r['specificity_%']:.0f} %",
                 loc="left", fontsize=10)
fig.suptitle("Figure 11. Predicted vs. true Maximum Tolerated Activity, 177Lu-DOTATATE (test set)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig11_mta_prediction.png")
plt.close(fig)
print("\nFigures 6-11 saved.")

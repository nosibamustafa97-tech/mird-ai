"""
validate_dataset.py
===================
MIRD AI - Stage 1: Validation of the synthetic cohort against published
clinical dosimetry, plus descriptive figures for the thesis.

Outputs:
  results/validation_table.csv
  results/dataset_summary.csv
  figures/fig1_demographics.png ... figures/fig5_mta.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Chart styling (validated categorical palette, recessive grid)
LU, I131 = "#2a78d6", "#eb6834"
REF = "#52514e"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})

ORGANS = ["kidneys", "liver", "spleen", "red_marrow"]
ORGAN_LABEL = {"kidneys": "Kidneys", "liver": "Liver", "spleen": "Spleen", "red_marrow": "Red marrow"}

df = pd.read_csv("data/mird_dosimetry_dataset.csv")
lu = df[df.isotope == "Lu-177"]
io = df[df.isotope == "I-131"]

# ---------------------------------------------------------------------------
# Published reference values (mGy/MBq = Gy/GBq): median and range
# ---------------------------------------------------------------------------
LITERATURE = [
    # isotope, organ, median, low, high, source
    ("Lu-177", "kidneys", 0.64, 0.47, 0.90, "Systematic review of 177Lu-DOTATATE dosimetry (Univ. of Southampton)"),
    ("Lu-177", "liver", 0.54, 0.23, 0.62, "Systematic review of 177Lu-DOTATATE dosimetry (Univ. of Southampton)"),
    ("Lu-177", "spleen", 1.23, 0.53, 1.59, "Systematic review of 177Lu-DOTATATE dosimetry (Univ. of Southampton)"),
    ("Lu-177", "red_marrow", 0.04, 0.02, 0.06, "Systematic review of 177Lu-DOTATATE dosimetry (Univ. of Southampton)"),
    ("I-131", "red_marrow", 0.16, 0.09, 0.23, "de Keizer et al., J Nucl Med 2004;45:1549 (mean +/- SD)"),
]

rows = []
for iso, organ, med, lo, hi, src in LITERATURE:
    sub = df[df.isotope == iso][f"dose_{organ}_mGy_per_MBq"]
    q1, q2, q3 = sub.quantile([0.25, 0.5, 0.75])
    rows.append({
        "isotope": iso, "organ": ORGAN_LABEL[organ],
        "model_median": round(q2, 3), "model_IQR": f"{q1:.3f}-{q3:.3f}",
        "literature_value": med, "literature_range": f"{lo}-{hi}",
        "difference_%": round(100 * (q2 - med) / med, 1),
        "within_literature_range": lo <= q2 <= hi,
        "source": src,
    })
val = pd.DataFrame(rows)
val.to_csv("results/validation_table.csv", index=False)
print(val.to_string(index=False))

# Descriptive summary table
summary = []
for iso, g in df.groupby("isotope"):
    for organ in ORGANS:
        s = g[f"dose_{organ}_mGy_per_MBq"]
        summary.append({"isotope": iso, "organ": ORGAN_LABEL[organ],
                        "mean": s.mean(), "sd": s.std(), "median": s.median(),
                        "p5": s.quantile(.05), "p95": s.quantile(.95)})
    s = g["mta_GBq"]
    summary.append({"isotope": iso, "organ": "MTA (GBq)", "mean": s.mean(), "sd": s.std(),
                    "median": s.median(), "p5": s.quantile(.05), "p95": s.quantile(.95)})
pd.DataFrame(summary).round(3).to_csv("results/dataset_summary.csv", index=False)

# ---------------------------------------------------------------------------
# Figure 1 - demographics of the virtual cohort
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(9, 6))
for ax, col, label in zip(axes.flat,
                          ["age", "weight_kg", "height_cm", "egfr"],
                          ["Age (years)", "Body weight (kg)", "Height (cm)", "eGFR (mL/min/1.73 m²)"]):
    ax.hist(df[col], bins=40, color=LU, edgecolor="white", linewidth=0.6)
    ax.set_xlabel(label)
    ax.set_ylabel("Patients")
fig.suptitle("Figure 1. Demographics of the 10,000-patient virtual cohort", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig1_demographics.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2 - organ dose coefficient distributions
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, g, color, title in [(axes[0], lu, LU, "177Lu-DOTATATE"), (axes[1], io, I131, "131I-NaI")]:
    data = [g[f"dose_{o}_mGy_per_MBq"] for o in ORGANS]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, linewidth=1.6),
                    whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
                    whis=(5, 95))
    for box in bp["boxes"]:
        box.set(facecolor=color, alpha=0.75, edgecolor=color)
    ax.set_xticks(range(1, 5), [ORGAN_LABEL[o] for o in ORGANS])
    ax.set_ylabel("Absorbed dose coefficient (mGy/MBq)")
    ax.set_title(title, loc="left", fontsize=10)
fig.suptitle("Figure 2. Organ dose coefficients (box = IQR, whiskers = 5th-95th percentile)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig2_dose_distributions.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 3 - validation against published data
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 4.2))
labels = []
for i, (iso, organ, med, lo, hi, _) in enumerate(LITERATURE):
    sub = df[df.isotope == iso][f"dose_{organ}_mGy_per_MBq"]
    q1, q2, q3 = sub.quantile([0.25, 0.5, 0.75])
    color = LU if iso == "Lu-177" else I131
    ax.errorbar(i - 0.12, med, yerr=[[med - lo], [hi - med]], fmt="s", color=REF,
                markersize=8, capsize=4, linewidth=2, label="Published (median, range)" if i == 0 else None)
    ax.errorbar(i + 0.12, q2, yerr=[[q2 - q1], [q3 - q2]], fmt="o", color=color,
                markersize=8, capsize=4, linewidth=2,
                label=("This model, 177Lu (median, IQR)" if iso == "Lu-177" and i == 0 else
                       "This model, 131I (median, IQR)" if iso == "I-131" else None))
    labels.append(f"{ORGAN_LABEL[organ]}\n({iso})")
ax.set_xticks(range(len(LITERATURE)), labels)
ax.set_ylabel("Absorbed dose coefficient (mGy/MBq)")
ax.legend(frameon=False, loc="upper right")
ax.set_title("Figure 3. Synthetic cohort vs. published clinical dosimetry", loc="left", fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig3_validation.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 4 - physics of patient-specific dose (177Lu kidneys)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
samp = lu.sample(2000, random_state=1)
axes[0].scatter(samp["mass_kidneys_g"], samp["dose_kidneys_mGy_per_MBq"], s=9, alpha=0.45, color=LU, linewidths=0)
axes[0].set_xlabel("Kidney mass (g)")
axes[0].set_ylabel("Kidney dose (mGy/MBq)")
axes[0].set_title("Smaller kidneys receive higher dose (D ∝ 1/m)", loc="left", fontsize=10)
axes[1].scatter(samp["egfr"], samp["dose_kidneys_mGy_per_MBq"], s=9, alpha=0.45, color=LU, linewidths=0)
axes[1].set_xlabel("eGFR (mL/min/1.73 m²)")
axes[1].set_ylabel("Kidney dose (mGy/MBq)")
axes[1].set_title("Poorer renal function increases kidney dose", loc="left", fontsize=10)
fig.suptitle("Figure 4. Patient factors driving 177Lu kidney dose (2,000-patient sample)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig4_kidney_physics.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 5 - Maximum Tolerated Activity
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
axes[0].hist(lu["mta_GBq"].clip(upper=90), bins=50, color=LU, alpha=0.85, edgecolor="white", linewidth=0.5, label="177Lu-DOTATATE")
axes[0].hist(io["mta_GBq"], bins=50, color=I131, alpha=0.85, edgecolor="white", linewidth=0.5, label="131I-NaI")
axes[0].set_xlabel("Maximum tolerated activity (GBq)")
axes[0].set_ylabel("Patients")
axes[0].legend(frameon=False)
axes[0].set_title("Distribution of patient-specific MTA", loc="left", fontsize=10)

share = (lu["limiting_organ"].value_counts(normalize=True) * 100).reindex(["kidneys", "red_marrow", "liver"]).fillna(0)
bars = axes[1].bar([ORGAN_LABEL[o] for o in share.index], share.values, color=LU, width=0.55)
for b, v in zip(bars, share.values):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", color=INK)
axes[1].set_ylabel("Share of 177Lu patients (%)")
axes[1].set_ylim(0, 80)
axes[1].set_title("Dose-limiting organ for 177Lu (131I: red marrow in 100%)", loc="left", fontsize=10)
fig.suptitle("Figure 5. Maximum tolerated activity and limiting organ", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig5_mta.png")
plt.close(fig)

print("\nFigures saved to figures/")

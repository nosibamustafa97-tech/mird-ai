"""
generate_dataset.py
===================
MIRD AI - Stage 1: Synthetic patient cohort generator

Creates 10,000 virtual patients with realistic inter-patient variability in:
  * demographics (sex, age, height, weight)
  * renal function (eGFR)
  * organ masses (biological variation around the BSA-scaled ICRP 89 value)
  * biokinetics (organ uptake, biological half-lives)
  * a simulated single-time-point SPECT/CT measurement 24 h after injection

For every patient the MIRD engine computes the "ground-truth" organ dose
coefficients (mGy/MBq), absolute doses and the Maximum Tolerated Activity.

Output: data/mird_dosimetry_dataset.csv
"""

import os
import numpy as np
import pandas as pd
import mird_engine as me

N_PATIENTS = 10_000
SEED = 42

# Inter-patient variability (coefficient of variation of a log-normal factor)
CV_ORGAN_MASS = 0.15    # organ mass at a given body size
CV_UPTAKE = 0.30        # fractional organ uptake
CV_HALF_LIFE = 0.25     # biological half-lives
CV_RMBLR = 0.15         # marrow-to-blood concentration ratio

# Single-time-point imaging measurement at 24 h after injection
T_MEASURE_H = 24.0
CV_SPECT = 0.10         # quantitative SPECT/CT organ-activity uncertainty
CV_WB_PROBE = 0.05      # whole-body retention measurement uncertainty


def lognormal_factor(rng, cv):
    """Random multiplier with median ~1 and the given coefficient of variation."""
    sigma = np.sqrt(np.log(1 + cv**2))
    return rng.lognormal(-sigma**2 / 2, sigma)


def sample_demographics(rng):
    sex = rng.choice(["male", "female"])
    age = rng.uniform(20, 80)
    if sex == "male":
        height = np.clip(rng.normal(175, 8), 150, 200)
    else:
        height = np.clip(rng.normal(162, 7), 140, 190)
    # Weight from a log-normal BMI distribution (median 26 kg/m2), limited to 45-120 kg
    while True:
        bmi = rng.lognormal(np.log(26), 0.18)
        weight = bmi * (height / 100) ** 2
        if 45 <= weight <= 120:
            break
    # Renal function declines with age (~0.9 mL/min per year)
    egfr = np.clip(rng.normal(115 - 0.9 * (age - 25), 15), 30, 130)
    return sex, age, height, weight, egfr


def sample_kinetics(rng, isotope, egfr):
    """Patient-specific kinetics = population median (renal-adjusted) x random factors."""
    kin = me.default_patient_kinetics(isotope, egfr)
    for organ in me.SOURCE_ORGANS:
        kin[organ]["f"] *= lognormal_factor(rng, CV_UPTAKE)
        kin[organ]["Tb"] *= lognormal_factor(rng, CV_HALF_LIFE)
    for comp in ("blood", "whole_body"):
        g = lognormal_factor(rng, CV_HALF_LIFE)
        kin[comp]["Tb_fast"] *= g
        kin[comp]["Tb_slow"] *= g
    kin["rmblr"] *= lognormal_factor(rng, CV_RMBLR)
    return kin


def measurement_24h(rng_meas, isotope, kin):
    """
    Simulated quantitative SPECT/CT measurement 24 h after injection:
    fraction of injected activity in each organ (%) and whole-body retention (%).
    A(t)/A0 = f * exp(-ln2 * t / Teff), with measurement noise.
    """
    tp = me.RADIONUCLIDES[isotope]["half_life_h"]
    t = T_MEASURE_H
    out = {}
    for organ in me.SOURCE_ORGANS:
        te = me.effective_half_life(tp, kin[organ]["Tb"])
        a_t = kin[organ]["f"] * np.exp(-np.log(2) * t / te)
        out[f"uptake24_{organ}_pct"] = 100 * a_t * lognormal_factor(rng_meas, CV_SPECT)
    wb = kin["whole_body"]
    te_f = me.effective_half_life(tp, wb["Tb_fast"])
    te_s = me.effective_half_life(tp, wb["Tb_slow"])
    r_t = wb["fast_frac"] * np.exp(-np.log(2) * t / te_f) + (1 - wb["fast_frac"]) * np.exp(-np.log(2) * t / te_s)
    out["wb_retention24_pct"] = 100 * r_t * lognormal_factor(rng_meas, CV_WB_PROBE)
    return out


def generate(n=N_PATIENTS, seed=SEED):
    rng = np.random.default_rng(seed)
    rng_meas = np.random.default_rng(seed + 1)   # separate stream for imaging noise
    rows = []
    for i in range(n):
        isotope = "Lu-177" if i % 2 == 0 else "I-131"
        sex, age, height, weight, egfr = sample_demographics(rng)
        masses = me.organ_masses(weight, height, age, sex, rng=rng, cv=CV_ORGAN_MASS)
        kin = sample_kinetics(rng, isotope, egfr)
        res = me.calculate_patient_dose(isotope, weight, height, age, sex, egfr,
                                        masses=masses, kinetics=kin)

        # Typical administered activity for one treatment
        activity = 7.4 if isotope == "Lu-177" else rng.choice([3.7, 5.55, 7.4])

        row = {
            "patient_id": f"P{i + 1:05d}",
            "isotope": isotope,
            "sex": sex,
            "age": round(age, 1),
            "weight_kg": round(weight, 1),
            "height_cm": round(height, 1),
            "bmi": round(weight / (height / 100) ** 2, 1),
            "bsa_m2": round(me.body_surface_area(weight, height), 3),
            "egfr": round(egfr, 1),
            "blood_volume_L": round(me.blood_volume_litres(weight, height, sex), 2),
        }
        for organ in me.ALL_ORGANS:
            row[f"mass_{organ}_g"] = round(masses[organ] * 1000, 1)
        for key, val in measurement_24h(rng_meas, isotope, kin).items():
            row[key] = round(val, 4)
        for key in ("tiac_kidneys_h", "tiac_liver_h", "tiac_spleen_h",
                    "tiac_blood_h", "tiac_whole_body_h"):
            row[key] = round(res[key], 3)
        for organ in me.ALL_ORGANS:
            row[f"dose_{organ}_mGy_per_MBq"] = round(res[f"dose_{organ}"], 4)
        row["administered_activity_GBq"] = activity
        for organ in me.ALL_ORGANS:
            row[f"abs_dose_{organ}_Gy"] = round(res[f"dose_{organ}"] * activity, 3)
        for organ in me.DOSE_LIMITS_GY:
            row[f"mta_{organ}_GBq"] = round(res[f"mta_{organ}_GBq"], 2)
        row["mta_GBq"] = round(res["mta_GBq"], 2)
        row["limiting_organ"] = res["limiting_organ"]
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate()
    out = "data/mird_dosimetry_dataset.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} patients x {df.shape[1]} columns -> {out}")
    print(df.groupby("isotope")[[c for c in df.columns if c.startswith("dose_")]].median().round(3))

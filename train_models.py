"""
train_models.py
===============
MIRD AI - Stage 2: Machine-learning surrogate models

Trains and compares four regression algorithms that predict the organ
absorbed-dose coefficients (mGy/MBq) from patient information:

  1. Linear Regression            (baseline)
  2. Random Forest                (bagged decision trees)
  3. Gradient Boosting            (scikit-learn HistGradientBoostingRegressor,
                                   histogram-based boosted trees, same family as XGBoost)
  4. Multi-Layer Perceptron (MLP) (feed-forward neural network)

Three input scenarios are compared:
  A. Biometric model   : sex, age, weight, height, BMI, BSA, eGFR, radionuclide
                         (information available at the first clinic visit)
  B. Biometric + CT    : A + kidney, liver and spleen masses measured from CT
  C. Biometric + CT +  : B + one quantitative SPECT/CT scan 24 h after injection
     single-time-point   (organ uptake %) and whole-body retention at 24 h

Physics-based reference methods are also evaluated:
  * Fixed reference value: one population median per radionuclide
                           (the "one-size-fits-all" approach)
  * Standard MIRD       : the MIRD engine with population-average kinetics (A, B)
  * Hanscheid STP method: analytical single-time-point dosimetry
                          (Hanscheid et al., J Nucl Med 2018) for scenario C

Outputs: results/*.csv, models/*.joblib
"""

import os
import time
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, KFold, cross_val_score, RandomizedSearchCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import mird_engine as me

SEED = 42
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

ORGANS = ["kidneys", "liver", "spleen", "red_marrow"]
TARGETS = {o: f"dose_{o}_mGy_per_MBq" for o in ORGANS}

FEATURES_A = ["is_lu177", "is_male", "age", "weight_kg", "height_cm", "bmi", "bsa_m2", "egfr"]
FEATURES_B = FEATURES_A + ["mass_kidneys_g", "mass_liver_g", "mass_spleen_g"]
FEATURES_C = FEATURES_B + ["uptake24_kidneys_pct", "uptake24_liver_pct", "uptake24_spleen_pct",
                           "wb_retention24_pct"]
SCENARIOS = {"A": ("A: Biometric", FEATURES_A),
             "B": ("B: Biometric + CT", FEATURES_B),
             "C": ("C: Biometric + CT + 24 h SPECT", FEATURES_C)}

# Gradient boosting hyper-parameters found by RandomizedSearchCV (see tune_gradient_boosting)
GB_PARAMS = None


def load_data():
    df = pd.read_csv("data/mird_dosimetry_dataset.csv")
    df["is_lu177"] = (df["isotope"] == "Lu-177").astype(int)
    df["is_male"] = (df["sex"] == "male").astype(int)
    return df


def log_target(model):
    """Train on log(dose): doses are positive and right-skewed, errors become relative."""
    return TransformedTargetRegressor(regressor=model, func=np.log, inverse_func=np.exp)


def make_models(gb_params):
    return {
        "Linear Regression": log_target(make_pipeline(StandardScaler(), LinearRegression())),
        "Random Forest": log_target(RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features=0.6, n_jobs=-1, random_state=SEED)),
        "Gradient Boosting": log_target(HistGradientBoostingRegressor(random_state=SEED, **gb_params)),
        "Neural Network (MLP)": log_target(make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3, learning_rate_init=1e-3,
            max_iter=2000, early_stopping=True, validation_fraction=0.15, n_iter_no_change=30,
            random_state=SEED))),
    }


def metrics(y_true, y_pred):
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_%": float(np.mean(np.abs(y_pred - y_true) / y_true) * 100),
    }


def tune_gradient_boosting(X, y):
    """Small randomised hyper-parameter search (3-fold CV) on the kidney target."""
    space = {
        "learning_rate": [0.03, 0.05, 0.08, 0.1],
        "max_iter": [300, 500, 800],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [10, 20, 40],
        "l2_regularization": [0.0, 0.1, 1.0],
    }
    search = RandomizedSearchCV(
        HistGradientBoostingRegressor(random_state=SEED), space, n_iter=15, cv=3,
        scoring="r2", random_state=SEED, n_jobs=-1)
    search.fit(X, np.log(y))
    return search.best_params_


def hanscheid_dose(r, masses_ct):
    """
    Single-time-point (STP) dosimetry, Hanscheid et al. 2018:
        A_tilde ~ A(t) * 2t / ln 2        (exact when Teff = t, robust for 0.5 t < Teff < 2 t)
    Organ dose = STP residence time x mass-corrected S + whole-body photon cross-dose.
    Red marrow: population blood kinetics scaled by measured / expected whole-body retention.
    """
    t = 24.0
    nuc = me.RADIONUCLIDES[r.isotope]
    tiac_wb = (r.wb_retention24_pct / 100) * 2 * t / np.log(2)
    cross = nuc["c_tb"] * tiac_wb / r.weight_kg ** (2 / 3)
    out = {}
    for organ in ("kidneys", "liver", "spleen"):
        tiac = (r[f"uptake24_{organ}_pct"] / 100) * 2 * t / np.log(2)
        e = me.mass_corrected_s_self(r.isotope, organ, masses_ct[organ], r.sex)
        out[organ] = me.dose_from_tiac(tiac, e, masses_ct[organ]) + cross
    pop = me.calculate_patient_dose(r.isotope, r.weight_kg, r.height_cm, r.age, r.sex, r.egfr,
                                    masses=masses_ct)
    kin = me.default_patient_kinetics(r.isotope, r.egfr)
    wb = kin["whole_body"]
    tp = nuc["half_life_h"]
    expected = (wb["fast_frac"] * np.exp(-np.log(2) * t / me.effective_half_life(tp, wb["Tb_fast"]))
                + (1 - wb["fast_frac"]) * np.exp(-np.log(2) * t / me.effective_half_life(tp, wb["Tb_slow"])))
    ratio = (r.wb_retention24_pct / 100) / expected
    blood_mass = me.blood_volume_litres(r.weight_kg, r.height_cm, r.sex) * 1.06
    out["red_marrow"] = me.dose_from_tiac(pop["tiac_blood_h"] * ratio, nuc["delta_e"], blood_mass) + cross
    return out


def physics_baselines(df_test, df_train):
    """Predictions of the non-ML reference methods for the test patients."""
    fixed, mird = {o: [] for o in ORGANS}, {o: [] for o in ORGANS}
    mird_ct, stp = {o: [] for o in ORGANS}, {o: [] for o in ORGANS}
    medians = df_train.groupby("isotope")[[TARGETS[o] for o in ORGANS]].median()
    for _, r in df_test.iterrows():
        res = me.calculate_patient_dose(r.isotope, r.weight_kg, r.height_cm, r.age, r.sex, r.egfr)
        masses_ct = me.organ_masses(r.weight_kg, r.height_cm, r.age, r.sex)
        for organ in ("kidneys", "liver", "spleen"):
            masses_ct[organ] = r[f"mass_{organ}_g"] / 1000
        res_ct = me.calculate_patient_dose(r.isotope, r.weight_kg, r.height_cm, r.age, r.sex, r.egfr,
                                           masses=masses_ct)
        res_stp = hanscheid_dose(r, masses_ct)
        for o in ORGANS:
            fixed[o].append(medians.loc[r.isotope, TARGETS[o]])
            mird[o].append(res[f"dose_{o}"])
            mird_ct[o].append(res_ct[f"dose_{o}"])
            stp[o].append(res_stp[o])
    arr = lambda d: {o: np.array(v) for o, v in d.items()}
    return arr(fixed), arr(mird), arr(mird_ct), arr(stp)


def main():
    df = load_data()
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["isotope"])
    print(f"Train: {len(train):,}  Test: {len(test):,}")

    t0 = time.time()
    gb_params = tune_gradient_boosting(train[FEATURES_A], train[TARGETS["kidneys"]])
    print("Tuned gradient boosting:", gb_params, f"({time.time() - t0:.0f} s)")
    with open("results/gradient_boosting_params.json", "w") as f:
        json.dump(gb_params, f, indent=2)

    rows, predictions = [], {}
    for tag, (scenario, feats) in SCENARIOS.items():
        for organ in ORGANS:
            y_tr, y_te = train[TARGETS[organ]].values, test[TARGETS[organ]].values
            for name, model in make_models(gb_params).items():
                t0 = time.time()
                model.fit(train[feats], y_tr)
                fit_s = time.time() - t0
                t0 = time.time()
                pred = model.predict(test[feats])
                pred_ms = (time.time() - t0) / len(test) * 1000
                m = metrics(y_te, pred)
                rows.append({"scenario": scenario, "organ": organ, "model": name, **m,
                             "train_time_s": fit_s, "predict_ms_per_patient": pred_ms})
                predictions[(scenario, organ, name)] = pred
                if name == "Gradient Boosting":
                    joblib.dump(model, f"models/gb_{tag}_{organ}.joblib", compress=3)
                print(f"{scenario:<18} {organ:<11} {name:<22} R2={m['R2']:.3f} MAPE={m['MAPE_%']:.1f}%")

    # Physics-based reference methods
    fixed, mird, mird_ct, stp = physics_baselines(test, train)
    sa, sb, sc = (SCENARIOS[k][0] for k in "ABC")
    for organ in ORGANS:
        y_te = test[TARGETS[organ]].values
        for scen, name, pred in ((sa, "Fixed reference value", fixed[organ]),
                                 (sa, "Standard MIRD (population kinetics)", mird[organ]),
                                 (sb, "Fixed reference value", fixed[organ]),
                                 (sb, "Standard MIRD (population kinetics)", mird_ct[organ]),
                                 (sc, "Fixed reference value", fixed[organ]),
                                 (sc, "Hanscheid single-time-point formula", stp[organ])):
            rows.append({"scenario": scen, "organ": organ, "model": name, **metrics(y_te, pred)})
            predictions[(scen, organ, name)] = pred

    res = pd.DataFrame(rows)
    res.to_csv("results/model_comparison.csv", index=False)

    # 5-fold cross-validation (scenarios A and C) for the four ML models
    cv_rows = []
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for tag in ("A", "C"):
        feats = SCENARIOS[tag][1]
        for organ in ORGANS:
            for name, model in make_models(gb_params).items():
                s = cross_val_score(model, train[feats], train[TARGETS[organ]], cv=kf, scoring="r2", n_jobs=1)
                cv_rows.append({"scenario": tag, "organ": organ, "model": name,
                                "cv_R2_mean": s.mean(), "cv_R2_sd": s.std()})
                print(f"CV {tag} {organ:<11} {name:<22} R2={s.mean():.3f} ± {s.std():.3f}")
    pd.DataFrame(cv_rows).to_csv("results/cross_validation.csv", index=False)

    # Save test-set predictions for the analysis script
    out = test[["patient_id", "isotope", "sex", "age", "weight_kg", "height_cm", "bmi", "egfr"]
               + [TARGETS[o] for o in ORGANS] + ["mta_GBq", "limiting_organ"]].copy()
    for (scen, organ, name), pred in predictions.items():
        tag = scen[0]
        out[f"pred_{tag}_{name}_{organ}"] = pred
    out.to_csv("results/test_predictions.csv", index=False)

    # Model metadata used by the dashboard
    meta = {"features_A": FEATURES_A, "features_B": FEATURES_B, "features_C": FEATURES_C, "organs": ORGANS,
            "gb_params": gb_params, "n_train": len(train), "n_test": len(test)}
    with open("models/model_info.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("\nDone.")


if __name__ == "__main__":
    main()

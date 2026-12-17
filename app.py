"""
app.py
======
MIRD AI - Stage 3: interactive clinical dashboard (Streamlit)

Run on your computer with:   streamlit run app.py
"""

import os
import streamlit as st
import pandas as pd
import mird_engine as me
import app_core as ac

st.set_page_config(page_title="MIRD AI Dosimetry", page_icon="☢️", layout="wide")


@st.cache_resource(show_spinner="Preparing the dosimetry models (the first time this can take up to a minute) ...")
def get_models():
    return ac.load_models()


@st.cache_data
def get_errors():
    return ac.load_expected_errors()


models, model_source = get_models()
errors = get_errors()

TYPICAL_SPECT = {   # typical (median) 24 h values in the training cohort
    "Lu-177": {"uptake24_kidneys_pct": 2.02, "uptake24_liver_pct": 3.55,
               "uptake24_spleen_pct": 1.33, "wb_retention24_pct": 33.0},
    "I-131": {"uptake24_kidneys_pct": 0.28, "uptake24_liver_pct": 0.81,
              "uptake24_spleen_pct": 0.08, "wb_retention24_pct": 33.1},
}
ISOTOPE_LABEL = {"Lu-177": "177Lu-DOTATATE (neuroendocrine tumours)",
                 "I-131": "131I sodium iodide (thyroid cancer)"}
STATUS_ICON = {"Safe": "🟢", "Warning": "🟡", "Toxicity risk": "🔴", "No limit": "⚪"}

# ---------------------------------------------------------------------------
# Sidebar: patient data and treatment plan
# ---------------------------------------------------------------------------
st.sidebar.title("Patient data")
isotope = st.sidebar.radio("Radiopharmaceutical", list(ISOTOPE_LABEL), format_func=lambda k: ISOTOPE_LABEL[k])
sex = st.sidebar.radio("Sex", ["male", "female"], horizontal=True, format_func=str.capitalize)
age = st.sidebar.slider("Age (years)", 18, 90, 55)
weight = st.sidebar.number_input("Body weight (kg)", 30.0, 160.0, 72.0, step=1.0)
height = st.sidebar.number_input("Height (cm)", 130.0, 210.0, 170.0, step=1.0)
egfr = st.sidebar.number_input("eGFR (mL/min/1.73 m²)", 15.0, 150.0, 90.0, step=1.0,
                               help="Estimated glomerular filtration rate (kidney function).")

st.sidebar.markdown("---")
st.sidebar.subheader("Treatment plan")
std_act, std_cyc = ac.STANDARD_ACTIVITY[isotope]
activity = st.sidebar.number_input("Activity per cycle (GBq)", 0.5, 20.0, float(std_act), step=0.1)
cycles = int(st.sidebar.number_input("Number of cycles", 1, 8, int(std_cyc), step=1))

patient = {"isotope": isotope, "sex": sex, "age": age, "weight_kg": weight, "height_cm": height, "egfr": egfr}

st.sidebar.markdown("---")
est = me.organ_masses(weight, height, age, sex)
with st.sidebar.expander("CT organ volumes (optional)"):
    use_ct = st.checkbox("I have organ masses from CT", value=False)
    if use_ct:
        patient["mass_kidneys_g"] = st.number_input("Kidneys, both (g)", 100.0, 700.0,
                                                    float(round(est["kidneys"] * 1000)), step=5.0)
        patient["mass_liver_g"] = st.number_input("Liver (g)", 600.0, 3500.0,
                                                  float(round(est["liver"] * 1000)), step=10.0)
        patient["mass_spleen_g"] = st.number_input("Spleen (g)", 50.0, 600.0,
                                                   float(round(est["spleen"] * 1000)), step=5.0)

with st.sidebar.expander("24 h SPECT/CT measurement (optional)"):
    use_spect = st.checkbox("I have a quantitative scan 24 h after injection", value=False)
    if use_spect:
        t = TYPICAL_SPECT[isotope]
        patient["uptake24_kidneys_pct"] = st.number_input("Kidney uptake (% of injected)", 0.01, 20.0,
                                                          t["uptake24_kidneys_pct"], step=0.01, format="%.2f")
        patient["uptake24_liver_pct"] = st.number_input("Liver uptake (% of injected)", 0.01, 30.0,
                                                        t["uptake24_liver_pct"], step=0.01, format="%.2f")
        patient["uptake24_spleen_pct"] = st.number_input("Spleen uptake (% of injected)", 0.01, 20.0,
                                                         t["uptake24_spleen_pct"], step=0.01, format="%.2f")
        patient["wb_retention24_pct"] = st.number_input("Whole-body retention (%)", 1.0, 100.0,
                                                        t["wb_retention24_pct"], step=0.5, format="%.1f")

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("☢️ MIRD AI — Patient-Specific Dosimetry")
st.caption("Machine-learning prediction of organ absorbed doses in 177Lu and 131I radionuclide therapy, "
           "based on the MIRD schema. Research prototype — not for clinical decisions.")
st.caption("🔒 Your data stays in your browser. Nothing you enter is sent anywhere or stored.")

res = ac.predict(models, errors, patient, activity, cycles)

tab_calc, tab_perf, tab_about = st.tabs(["Dose calculation", "Model performance", "About the method"])

with tab_calc:
    tip = ("" if res["scenario"] == "C" else
           " Add CT organ volumes and a 24 h SPECT/CT measurement in the sidebar for a more accurate prediction.")
    st.info(f"**Information level {res['scenario']}: {res['scenario_name']}.**{tip}")
    for note in res["notes"]:
        st.warning(note)
    if model_source == "retrained":
        st.caption("The models were prepared for this environment from the training dataset "
                   "(same method and settings as the saved models).")

    # Headline numbers
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Planned activity", f"{res['total_activity']:.2f} GBq", f"{cycles} × {activity:.2f} GBq",
              delta_color="off")
    c2.metric("Maximum tolerated activity", f"{res['mta']:.1f} GBq")
    c3.metric("Conservative MTA (allows for model error)", f"{res['mta_safe']:.1f} GBq")
    c4.metric("Dose-limiting organ", ac.ORGAN_LABEL[res["limiting_organ"]])

    if res["total_activity"] > res["mta"]:
        st.error(f"🔴 Toxicity risk: the planned {res['total_activity']:.1f} GBq exceeds the predicted MTA "
                 f"({res['mta']:.1f} GBq). Suggested maximum: **{res['max_activity_per_cycle']:.2f} GBq per cycle** "
                 f"for {cycles} cycle(s).")
    elif res["total_activity"] > res["mta_safe"]:
        st.warning(f"🟡 Caution: the planned {res['total_activity']:.1f} GBq is below the predicted MTA but inside "
                   f"the model's error margin. For full safety margin use up to "
                   f"**{res['max_activity_per_cycle']:.2f} GBq per cycle**, or add CT / SPECT data to reduce the uncertainty.")
    else:
        st.success(f"🟢 The planned course stays within all organ limits, including the model's error margin. "
                   f"Up to **{res['max_activity_per_cycle']:.2f} GBq per cycle** could be given for {cycles} cycle(s).")

    # Organ cards
    st.subheader("Organ absorbed doses for the whole course")
    cols = st.columns(4)
    for col, organ in zip(cols, ac.ORGANS):
        o = res["organs"][organ]
        limit_txt = f"limit {o['limit']:.0f} Gy" if o["limit"] else "no dose limit"
        col.metric(ac.ORGAN_LABEL[organ], f"{o['dose']:.2f} Gy",
                   f"{STATUS_ICON[o['status']]} {o['status']}", delta_color="off")
        col.caption(f"{o['coef']:.3f} Gy/GBq ± {o['error_pct']:.0f} % · {limit_txt}")

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Dose compared with organ limits**")
        st.pyplot(ac.chart_dose_vs_limit(res))
    with g2:
        st.markdown("**How the dose builds up over cycles**")
        st.pyplot(ac.chart_cycles(res))

    # Detailed table
    st.subheader("Detailed results")
    table = pd.DataFrame([{
        "Organ": ac.ORGAN_LABEL[o],
        "ML prediction (Gy/GBq)": round(v["coef"], 3),
        "Typical error": f"± {v['error_pct']:.0f} %",
        "Standard MIRD, population kinetics (Gy/GBq)": round(v["standard_mird"], 3),
        "Dose per cycle (Gy)": round(v["dose_per_cycle"], 2),
        "Course dose (Gy)": round(v["dose"], 2),
        "Limit (Gy)": v["limit"] if v["limit"] else "—",
        "Status": f"{STATUS_ICON[v['status']]} {v['status']}",
    } for o, v in res["organs"].items()])
    st.dataframe(table, hide_index=True)

    st.download_button("⬇️ Download patient report (HTML, printable to PDF)",
                       data=ac.html_report(patient, res), file_name="MIRD_AI_report.html", mime="text/html")

with tab_perf:
    st.subheader("How accurate is the model?")
    acc = pd.read_csv(os.path.join(ac.BASE, "results", "accuracy_by_isotope.csv"))
    gb = acc[acc.method == "Gradient Boosting"].pivot_table(index=["isotope", "organ"], columns="scenario",
                                                             values="MAPE_%").round(1)
    gb.columns = [f"Scenario {c}: error %" for c in gb.columns]
    st.markdown("Mean absolute percentage error on 2,000 test patients the model never saw:")
    st.dataframe(gb)
    for fig, cap in (("fig6_information_levels.png", "Error falls as more patient information is available."),
                     ("fig7_algorithm_comparison.png", "Comparison of algorithms with one 24 h SPECT/CT scan."),
                     ("fig8_predicted_vs_true.png", "Predicted versus true doses (scenario C)."),
                     ("fig3_validation.png", "The training cohort agrees with published clinical dosimetry.")):
        path = os.path.join(ac.BASE, "figures", fig)
        if os.path.exists(path):
            st.image(path, caption=cap)

with tab_about:
    st.subheader("Method")
    st.markdown("""
**MIRD schema.** The absorbed dose to an organ is D = Ã · S, where Ã is the number of decays in the
source organ and S is the dose per decay, corrected for the patient's organ mass.

**Training data.** 10,000 virtual patients (177Lu-DOTATATE and 131I) were generated with a MIRD physics
engine whose kinetics were calibrated to published clinical dosimetry.

**Model.** Gradient Boosting regression (histogram-based boosted decision trees), one model per organ
and information level, trained on 8,000 patients and tested on 2,000 unseen patients.

**Information levels.**
- **A** — biometric data available at the first visit
- **B** — plus organ volumes from CT
- **C** — plus one quantitative SPECT/CT scan 24 h after injection

**Organ limits.** Kidneys 23 Gy, red marrow 2 Gy, liver 30 Gy.
The conservative MTA divides the MTA by (1 + typical model error) of the limiting organ.

**Limitations.** Trained on a synthetic cohort; must be validated on real patient dosimetry before any
clinical use. Red marrow prediction is limited without blood sampling.
""")
    st.caption("MIRD AI — Graduation project, School of Electrical & Nuclear Engineering, "
               "Sudan University of Science and Technology, 2026.")

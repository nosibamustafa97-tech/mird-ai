"""
mird_engine.py
==============
MIRD AI - Stage 1: MIRD Physics Engine

This module implements the MIRD (Medical Internal Radiation Dose) schema
for calculating absorbed doses to organs from radiopharmaceutical therapy
with Lutetium-177 (177Lu-DOTATATE) and Iodine-131 (131I-NaI).

Core MIRD equation:
    D(target) = sum over sources [ A_tilde(source) * S(target <- source) ]

All dose coefficients are returned in mGy/MBq (numerically equal to Gy/GBq).
"""

import numpy as np

# ---------------------------------------------------------------------------
# 1. Physical constants
# ---------------------------------------------------------------------------
MEV_TO_J = 1.602176634e-13      # 1 MeV in joules
LN2 = np.log(2)                 # natural log of 2 (0.693)
SEC_PER_HOUR = 3600.0

# ---------------------------------------------------------------------------
# 2. Radionuclide decay data (ICRP Publication 107)
#    delta_e : mean energy of electrons (beta + conversion + Auger) per decay [MeV]
#    delta_p : mean energy of photons (gamma + X-rays) per decay [MeV]
#    c_tb    : whole-body photon cross-dose constant [Gy*kg^(2/3) / (GBq*h)]
#              (EANM blood dosimetry SOP, Lassmann et al. 2008: 0.0188 for 131I;
#               scaled for 177Lu by photon energy and absorption)
# ---------------------------------------------------------------------------
RADIONUCLIDES = {
    "Lu-177": {
        "name": "Lutetium-177 (177Lu-DOTATATE)",
        "half_life_h": 6.647 * 24,   # 159.5 h
        "delta_e": 0.1479,
        "delta_p": 0.0353,
        "c_tb": 0.0022,
    },
    "I-131": {
        "name": "Iodine-131 (131I sodium iodide)",
        "half_life_h": 8.0252 * 24,  # 192.6 h
        "delta_e": 0.1916,
        "delta_p": 0.3816,
        "c_tb": 0.0188,
    },
}

# ---------------------------------------------------------------------------
# 3. ICRP Publication 89 reference adult anatomy
# ---------------------------------------------------------------------------
REFERENCE_ADULT = {
    "male":   {"weight": 73.0, "height": 176.0,
               "kidneys": 0.310, "liver": 1.800, "spleen": 0.150, "red_marrow": 1.170},
    "female": {"weight": 60.0, "height": 163.0,
               "kidneys": 0.275, "liver": 1.400, "spleen": 0.130, "red_marrow": 0.900},
}

SOURCE_ORGANS = ["kidneys", "liver", "spleen"]
ALL_ORGANS = ["kidneys", "liver", "spleen", "red_marrow"]

# Self-absorbed fraction of photon energy in the reference-size organ
# (approximate, from MIRD sphere/organ absorbed-fraction data).
# Scaled with organ size as (m / m_ref)^(1/3).
PHOTON_ABSORBED_FRACTION_REF = {
    "Lu-177": {"kidneys": 0.060, "liver": 0.120, "spleen": 0.050},
    "I-131":  {"kidneys": 0.050, "liver": 0.100, "spleen": 0.040},
}

# ---------------------------------------------------------------------------
# 4. Population-median biokinetic parameters (calibrated to published data)
#    f   : fractional uptake of injected activity in the organ
#    Tb  : biological half-life in the organ [h]
#    Blood and whole body are described by bi-exponential clearance:
#    fast fraction + slow fraction, each with its own biological half-life.
# ---------------------------------------------------------------------------
KINETICS = {
    "Lu-177": {
        "kidneys": {"f": 0.030, "Tb": 73.0},
        "liver":   {"f": 0.045, "Tb": 240.0},
        "spleen":  {"f": 0.018, "Tb": 125.0},
        "blood":       {"fast_frac": 0.85, "Tb_fast": 1.2,  "Tb_slow": 4.5},
        "whole_body":  {"fast_frac": 0.55, "Tb_fast": 2.0,  "Tb_slow": 85.0},
        "rmblr": 1.0,   # red-marrow-to-blood activity concentration ratio
    },
    "I-131": {
        "kidneys": {"f": 0.010, "Tb": 15.0},
        "liver":   {"f": 0.030, "Tb": 15.0},
        "spleen":  {"f": 0.003, "Tb": 15.0},
        "blood":       {"fast_frac": 0.80, "Tb_fast": 2.5,  "Tb_slow": 10.0},
        "whole_body":  {"fast_frac": 0.70, "Tb_fast": 12.0, "Tb_slow": 40.0},
        "rmblr": 1.0,
    },
}

# ---------------------------------------------------------------------------
# 5. Organ toxicity limits used for the Maximum Tolerated Activity (MTA)
# ---------------------------------------------------------------------------
DOSE_LIMITS_GY = {
    "kidneys": 23.0,     # EBRT-derived renal tolerance used in PRRT (Emami/QUANTEC)
    "red_marrow": 2.0,   # classic bone-marrow / blood limit (Benua 1962)
    "liver": 30.0,       # EBRT-derived whole-liver tolerance
}


# ===========================================================================
# Basic physics functions
# ===========================================================================
def effective_half_life(t_phys, t_bio):
    """Effective half-life: 1/Teff = 1/Tphys + 1/Tbio."""
    return (t_phys * t_bio) / (t_phys + t_bio)


def tiac_hours(f, t_eff_h):
    """
    Time-integrated activity coefficient (residence time) in hours.
    For mono-exponential clearance with instant uptake:
        A_tilde / A0 = f * Teff / ln(2) = 1.443 * f * Teff
    """
    return f * t_eff_h / LN2


def biexp_tiac_hours(fast_frac, tb_fast, tb_slow, t_phys):
    """Residence time (h) for a bi-exponential clearance curve."""
    te_fast = effective_half_life(t_phys, tb_fast)
    te_slow = effective_half_life(t_phys, tb_slow)
    return (fast_frac * te_fast + (1 - fast_frac) * te_slow) / LN2


def dose_from_tiac(tiac_h, energy_mev, mass_kg):
    """
    Absorbed dose per unit administered activity [mGy/MBq].
    tiac_h      : residence time in hours (decays per MBq = tiac * 3600 * 1e6)
    energy_mev  : energy deposited per decay [MeV]
    mass_kg     : target mass [kg]
    """
    decays_per_mbq = tiac_h * SEC_PER_HOUR * 1e6
    dose_gy = decays_per_mbq * energy_mev * MEV_TO_J / mass_kg
    return dose_gy * 1e3   # Gy -> mGy


# ===========================================================================
# Patient anatomy
# ===========================================================================
def body_surface_area(weight_kg, height_cm):
    """Mosteller formula: BSA (m^2) = sqrt(height[cm] * weight[kg] / 3600)."""
    return np.sqrt(height_cm * weight_kg / 3600.0)


def blood_volume_litres(weight_kg, height_cm, sex):
    """Nadler formula for total blood volume (litres)."""
    h = height_cm / 100.0
    if sex == "male":
        return 0.3669 * h**3 + 0.03219 * weight_kg + 0.6041
    return 0.3561 * h**3 + 0.03308 * weight_kg + 0.1833


def organ_masses(weight_kg, height_cm, age, sex, rng=None, cv=0.0):
    """
    Patient-specific organ masses (kg), scaled from ICRP 89 reference values.

    - Scaled with body surface area (BSA) relative to the reference adult.
    - Kidneys and liver shrink ~0.5 % per year after age 40 (ageing atrophy).
    - Optional random biological variation (log-normal, coefficient of variation cv).
    """
    ref = REFERENCE_ADULT[sex]
    bsa_ratio = body_surface_area(weight_kg, height_cm) / body_surface_area(ref["weight"], ref["height"])
    age_factor = 1.0 - 0.005 * max(age - 40, 0)

    masses = {}
    for organ in ALL_ORGANS:
        m = ref[organ] * bsa_ratio
        if organ in ("kidneys", "liver"):
            m *= age_factor
        if rng is not None and cv > 0:
            sigma = np.sqrt(np.log(1 + cv**2))
            m *= rng.lognormal(-sigma**2 / 2, sigma)
        masses[organ] = m
    return masses


def mass_corrected_s_self(isotope, organ, mass_kg, sex):
    """
    Self-dose S value (energy-based) corrected for the patient's organ mass.

        S_patient = [delta_e + phi_p(m) * delta_p] / m
        phi_p(m)  = phi_ref * (m / m_ref)^(1/3)

    Electrons (non-penetrating): S scales as 1/m  (classic MIRD mass correction).
    Photons (penetrating):       S scales approx. as m^(-2/3).
    Returns the energy absorbed per decay (MeV) and the mass, for use in dose_from_tiac.
    """
    nuc = RADIONUCLIDES[isotope]
    m_ref = REFERENCE_ADULT[sex][organ]
    phi = PHOTON_ABSORBED_FRACTION_REF[isotope][organ] * (mass_kg / m_ref) ** (1.0 / 3.0)
    energy = nuc["delta_e"] + phi * nuc["delta_p"]
    return energy


# ===========================================================================
# Full patient dose calculation
# ===========================================================================
def calculate_patient_dose(isotope, weight_kg, height_cm, age, sex, egfr,
                           masses=None, kinetics=None):
    """
    Compute organ absorbed dose coefficients (mGy/MBq) for one patient.

    Parameters
    ----------
    isotope  : "Lu-177" or "I-131"
    weight_kg, height_cm, age, sex : patient biometrics
    egfr     : estimated glomerular filtration rate (mL/min/1.73m^2)
    masses   : optional dict of organ masses (kg); computed if None
    kinetics : optional dict of patient-specific kinetics; population median if None

    Returns dict with dose coefficients, residence times and MTA.
    """
    nuc = RADIONUCLIDES[isotope]
    tp = nuc["half_life_h"]
    kin = kinetics if kinetics is not None else default_patient_kinetics(isotope, egfr)
    if masses is None:
        masses = organ_masses(weight_kg, height_cm, age, sex)

    # --- Whole-body residence time -> photon cross-dose to every organ ---
    wb = kin["whole_body"]
    tiac_wb = biexp_tiac_hours(wb["fast_frac"], wb["Tb_fast"], wb["Tb_slow"], tp)
    # EANM-type penetrating term: c * tau_TB / weight^(2/3)  [Gy/GBq = mGy/MBq]
    cross_dose = nuc["c_tb"] * tiac_wb / weight_kg ** (2.0 / 3.0)

    result = {"tiac_whole_body_h": tiac_wb}

    # --- Source organs: self-dose (MIRD) + whole-body photon cross-dose ---
    for organ in SOURCE_ORGANS:
        p = kin[organ]
        t_eff = effective_half_life(tp, p["Tb"])
        tiac = tiac_hours(p["f"], t_eff)
        energy = mass_corrected_s_self(isotope, organ, masses[organ], sex)
        d_self = dose_from_tiac(tiac, energy, masses[organ])
        result[f"tiac_{organ}_h"] = tiac
        result[f"dose_{organ}"] = d_self + cross_dose

    # --- Red marrow: blood-based method (Sgouros 1993 / EANM 2008) ---
    bl = kin["blood"]
    tiac_blood = biexp_tiac_hours(bl["fast_frac"], bl["Tb_fast"], bl["Tb_slow"], tp)
    blood_mass = blood_volume_litres(weight_kg, height_cm, sex) * 1.06   # kg
    # Marrow concentration = RMBLR * blood concentration -> electron self-dose:
    d_rm_self = dose_from_tiac(tiac_blood * kin["rmblr"], nuc["delta_e"], blood_mass)
    result["tiac_blood_h"] = tiac_blood
    result["dose_red_marrow"] = d_rm_self + cross_dose

    # --- Maximum tolerated activity (MTA, GBq) ---
    mta = maximum_tolerated_activity(result)
    result.update(mta)
    return result


def default_patient_kinetics(isotope, egfr):
    """
    Population-median kinetics adjusted for renal function.
    Reduced eGFR slows renal clearance: longer blood and whole-body retention,
    longer kidney retention.  Scaling factor = (90 / eGFR)^0.5
    """
    base = KINETICS[isotope]
    renal = (90.0 / egfr) ** 0.5
    kin = {"rmblr": base["rmblr"]}
    for organ in SOURCE_ORGANS:
        tb = base[organ]["Tb"] * (renal if organ == "kidneys" else 1.0)
        kin[organ] = {"f": base[organ]["f"], "Tb": tb}
    for comp in ("blood", "whole_body"):
        b = base[comp]
        kin[comp] = {"fast_frac": b["fast_frac"],
                     "Tb_fast": b["Tb_fast"] * renal,
                     "Tb_slow": b["Tb_slow"] * renal}
    return kin


def maximum_tolerated_activity(doses):
    """
    MTA (GBq) = dose limit (Gy) / dose coefficient (Gy/GBq), for each critical organ.
    The patient's MTA is the smallest value; that organ is the 'limiting organ'.
    """
    out = {}
    best_organ, best = None, np.inf
    for organ, limit in DOSE_LIMITS_GY.items():
        coef = doses[f"dose_{organ}"]       # mGy/MBq == Gy/GBq
        a_max = limit / coef
        out[f"mta_{organ}_GBq"] = a_max
        if a_max < best:
            best, best_organ = a_max, organ
    out["mta_GBq"] = best
    out["limiting_organ"] = best_organ
    return out


if __name__ == "__main__":
    # Quick self-test: ICRP reference adult male, normal renal function
    for iso in RADIONUCLIDES:
        r = calculate_patient_dose(iso, 73, 176, 40, "male", egfr=90)
        print(f"\n{RADIONUCLIDES[iso]['name']} - reference adult male")
        for organ in ALL_ORGANS:
            print(f"  {organ:<11s}: {r['dose_' + organ]:.3f} mGy/MBq")
        print(f"  MTA        : {r['mta_GBq']:.1f} GBq (limited by {r['limiting_organ']})")

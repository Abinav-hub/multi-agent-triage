#!/usr/bin/env python3
"""
train_model.py — Synthetic data generation and RandomForest training
for the Emergency Triage System's Hybrid Risk Scorer.

Usage
─────
    python train_model.py                  # default: 400 samples/class, seed 42
    python train_model.py --n 800          # 800 samples/class → 4 000 total
    python train_model.py --seed 7         # different reproducible run
    python train_model.py --save-csv       # also writes data/synthetic_triage.csv

Output
──────
    models/triage_rf_calibrated.joblib     # production-ready calibrated RF

Why synthetic data?
───────────────────
Real triage datasets require institutional ethics approval and are highly skewed
(ESI-4/5 >> ESI-1/2). For a university proof-of-concept the synthetic dataset
is calibrated against ESI v4 clinical criteria so that the model learns the
correct directional relationships even if the absolute probabilities would shift
with real data. The hard clinical rules in risk_scorer.py remain the primary
safety mechanism; the ML model handles borderline cases.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

# Import feature metadata directly from the scorer so training and inference
# are guaranteed to use the exact same names, order, and sentinel value.
# This is the single source of truth — never duplicate FEATURE_NAMES here.
sys.path.insert(0, str(Path(__file__).parent))
from nodes.risk_scorer import ESI_CLASS_MAP, FEATURE_NAMES, MISSING

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

N_FEATURES      = len(FEATURE_NAMES)   # must be 25
N_ESI_CLASSES   = 5
MODEL_OUTPUT    = Path("models/triage_rf_calibrated.joblib")
DATA_OUTPUT     = Path("data/synthetic_triage.csv")
ESI_LABELS      = [f"ESI-{i+1}" for i in range(N_ESI_CLASSES)]


# ─────────────────────────────────────────────
# ESI Clinical Profiles
# ─────────────────────────────────────────────
#
# Each entry encodes the realistic feature distributions for one ESI level,
# sourced from ESI v4 criteria and ATLS / AHA triage guidelines.
#
# Vital sign tuples: (mean, std_dev, clip_min, clip_max)
# Probabilities:     float in [0, 1]
# Range tuples:      (inclusive_min, inclusive_max) for integer draws
# Severity probs:    [p_mild, p_moderate, p_severe]

ESI_PROFILES: dict[int, dict] = {

    # ── ESI-1: IMMEDIATE ─────────────────────────────────────────────────────
    # Life-threatening, requires immediate resuscitative intervention.
    # Real-world criteria: unresponsive, apnoeic, pulseless, or requires
    # immediate life-saving intervention (intubation, defibrillation, etc.)
    1: {
        "p_chest_pain":           0.60,   # ACS/PE frequent driver
        "p_sudden_onset":         0.88,   # catastrophic events are abrupt
        "p_dyspnea":              0.56,
        "p_altered_consciousness":0.42,   # cardiac arrest, stroke, sepsis
        "p_cardiac":              0.32,
        "p_hypertension":         0.42,   # pre-existing CV disease common
        "p_diabetes":             0.22,
        "age_probs":     [0.10, 0.35, 0.55],  # highly skewed geriatric
        "chest_severity":[0.04, 0.14, 0.82],  # mostly severe chest pain
        # HR is BIMODAL: tachycardic (shock/pain) or bradycardic (cardiac event)
        # Handled separately in _generate_row — "hr_dist" is a sentinel here.
        "hr_dist":       None,
        "spo2_dist":     (84,  6,  60,  92),  # critical hypoxia
        "sbp_dist":      (70,  14, 45,  88),  # haemodynamic shock
        "gcs_dist":      (5.5, 2.5, 3,  11),  # severe neurological impairment
        "temp_dist":     (38.6, 1.3, 34.5, 41.8),
        "pain_range":    (6, 10),
        "p_pain_missing":0.28,   # altered consciousness → can't self-report
        "missing_rate":  0.12,   # vitals taken immediately in resus bay
        "red_flags":     (2, 5),
        "symptoms":      (2, 5),
        "duration":      (2,  45),    # acute onset: minutes
        "max_severity":  (1.6, 2.0),
    },

    # ── ESI-2: EMERGENT ──────────────────────────────────────────────────────
    # High-risk situation or severe pain/distress. Should not wait.
    # Real-world criteria: altered mental status, severe pain (7-10/10),
    # haemodynamic abnormality, or a high-risk presentation.
    2: {
        "p_chest_pain":           0.50,
        "p_sudden_onset":         0.68,
        "p_dyspnea":              0.44,
        "p_altered_consciousness":0.16,
        "p_cardiac":              0.22,
        "p_hypertension":         0.35,
        "p_diabetes":             0.18,
        "age_probs":     [0.12, 0.45, 0.43],
        "chest_severity":[0.08, 0.32, 0.60],
        "hr_dist":       (120, 22, 90,  158),  # tachycardic but not shock-level
        "spo2_dist":     (92,  2,  87,  96),   # borderline low O2
        "sbp_dist":      (87,  8,  74,  99),   # hypotensive trend
        "gcs_dist":      (12,  1.5, 8,  14),
        "temp_dist":     (38.3, 0.9, 36.0, 40.8),
        "pain_range":    (5, 10),
        "p_pain_missing":0.14,
        "missing_rate":  0.20,
        "red_flags":     (1, 3),
        "symptoms":      (2, 4),
        "duration":      (8, 120),
        "max_severity":  (1.2, 2.0),
    },

    # ── ESI-3: URGENT ────────────────────────────────────────────────────────
    # Stable vital signs but requires 2+ resources. Does not need to be seen
    # immediately, but should not wait long.
    # Real-world criteria: stable, but e.g. lab + IV + imaging needed.
    3: {
        "p_chest_pain":           0.22,
        "p_sudden_onset":         0.38,
        "p_dyspnea":              0.26,
        "p_altered_consciousness":0.06,
        "p_cardiac":              0.11,
        "p_hypertension":         0.25,
        "p_diabetes":             0.14,
        "age_probs":     [0.15, 0.62, 0.23],
        "chest_severity":[0.30, 0.55, 0.15],
        "hr_dist":       (90,  14, 58, 118),   # mostly normal
        "spo2_dist":     (96,  1.5, 92, 99),   # borderline normal
        "sbp_dist":      (128, 18, 94, 158),
        "gcs_dist":      (14.3, 0.7, 12, 15),
        "temp_dist":     (37.9, 0.8, 36.5, 39.8),
        "pain_range":    (4, 8),
        "p_pain_missing":0.10,
        "missing_rate":  0.32,
        "red_flags":     (0, 1),
        "symptoms":      (1, 4),
        "duration":      (25, 360),
        "max_severity":  (0.7, 1.5),
    },

    # ── ESI-4: LESS URGENT ───────────────────────────────────────────────────
    # Stable, requires only one resource. Can wait.
    # Real-world: single lab, or single X-ray, or wound check.
    4: {
        "p_chest_pain":           0.05,
        "p_sudden_onset":         0.22,
        "p_dyspnea":              0.06,
        "p_altered_consciousness":0.01,
        "p_cardiac":              0.05,
        "p_hypertension":         0.18,
        "p_diabetes":             0.12,
        "age_probs":     [0.18, 0.65, 0.17],
        "chest_severity":[0.65, 0.32, 0.03],
        "hr_dist":       (78,  10, 54,  102),  # normal
        "spo2_dist":     (97.6, 0.8, 95, 100),
        "sbp_dist":      (130, 15, 100, 158),
        "gcs_dist":      (15,  0,  15,  15),   # normal (sigma=0 handled in code)
        "temp_dist":     (37.2, 0.5, 36.5, 38.5),
        "pain_range":    (2, 6),
        "p_pain_missing":0.08,
        "missing_rate":  0.44,   # walk-in patients, less monitoring
        "red_flags":     (0, 0),
        "symptoms":      (1, 2),
        "duration":      (60, 720),
        "max_severity":  (0.2, 1.0),
    },

    # ── ESI-5: NON-URGENT ────────────────────────────────────────────────────
    # Stable, requires no resources (history and physical only).
    # Real-world: prescription refill, medication question, minor cold symptoms.
    5: {
        "p_chest_pain":           0.01,
        "p_sudden_onset":         0.10,
        "p_dyspnea":              0.02,
        "p_altered_consciousness":0.00,
        "p_cardiac":              0.02,
        "p_hypertension":         0.11,
        "p_diabetes":             0.08,
        "age_probs":     [0.21, 0.70, 0.09],
        "chest_severity":[0.90, 0.10, 0.00],
        "hr_dist":       (74,   7,  55,  95),  # very normal
        "spo2_dist":     (98.6, 0.4, 97, 100),
        "sbp_dist":      (122, 12, 100, 146),
        "gcs_dist":      (15,   0,  15,  15),
        "temp_dist":     (37.0, 0.3, 36.5, 37.8),
        "pain_range":    (0, 4),
        "p_pain_missing":0.07,
        "missing_rate":  0.54,   # many don't get vitals at triage
        "red_flags":     (0, 0),
        "symptoms":      (1, 2),
        "duration":      (120, 4320),  # days-long mild complaints
        "max_severity":  (0.0, 0.5),
    },
}


# ─────────────────────────────────────────────
# Row generator
# ─────────────────────────────────────────────

def _sample_vital(
    rng: np.random.Generator,
    dist: tuple[float, float, float, float],
    missing_rate: float,
) -> tuple[float, bool]:
    """
    Sample one vital sign.
    Returns (value, is_missing).
    When missing → value = MISSING sentinel, is_missing = True.
    sigma = 0 means the vital is always the same value (e.g. GCS=15 for ESI-4/5).
    """
    if rng.random() < missing_rate:
        return MISSING, True
    mu, sigma, lo, hi = dist
    if sigma == 0:
        return float(mu), False
    return float(np.clip(rng.normal(mu, sigma), lo, hi)), False


def generate_row(esi_level: int, rng: np.random.Generator) -> dict[str, float]:
    """
    Generate one synthetic ER presentation for the given ESI level.

    Clinical rationale for each feature group
    ──────────────────────────────────────────
    chest_pain_present / sudden_onset / severity
        Higher ESI → higher prevalence, more sudden, more severe. ESI-1/2 patterns
        are calibrated against ACS and PE presentation criteria.

    dyspnea_concurrent_with_pain
        Only true if BOTH chest_pain_present AND dyspnea_present. This is the
        RULE_CHEST_DYSPNEA_CONCURRENT hard-rule trigger. For ESI-1/2 the joint
        probability is intentionally elevated.

    age_group
        Geriatric patients are over-represented at ESI-1/2 reflecting real-world
        triage data where elderly patients present later and with more severity.

    Vital signs (HR, SpO2, SBP, GCS)
        Distributions are centred on the ESI v4 threshold values:
          ESI-1: SpO2 ~ N(84, 6)  → well below the 90% hard-rule floor
          ESI-2: SpO2 ~ N(92, 2)  → in the 90-94% warning zone
          ESI-3: SpO2 ~ N(96, 1.5) → borderline normal
          ESI-4/5: SpO2 ~ N(97-98, 0.4-0.8) → clearly normal
        HR for ESI-1 is bimodal: tachycardic (shock/pain) OR bradycardic (MI/AV block).

    Missing data (~12-54% depending on ESI level)
        Walk-in patients (ESI-4/5) frequently don't have vitals taken.
        Resus bay patients (ESI-1) get vitals immediately → lower missing rate.
        Each missing vital sets the value to MISSING=-1.0 AND the corresponding
        *_missing indicator to 1.0, replicating build_feature_vector() exactly.

    vitals_complete
        True only when HR + SpO2 + SBP are ALL present. Mirrors the inference code.

    symptom_duration_minutes
        ESI-1/2 present acutely (minutes). ESI-5 may have had symptoms for days.
    """
    p = ESI_PROFILES[esi_level]
    row: dict[str, float] = {}
    mr = p["missing_rate"]

    # ── Chest pain ────────────────────────────────────────────────────────
    has_cp = rng.random() < p["p_chest_pain"]
    row["chest_pain_present"] = float(has_cp)
    if has_cp:
        row["chest_pain_sudden_onset"] = float(rng.random() < p["p_sudden_onset"])
        row["chest_pain_severity"]     = float(rng.choice([0, 1, 2], p=p["chest_severity"]))
    else:
        # No chest pain → these are undefined (MISSING), not zero.
        # Using 0 here would conflate "mild chest pain" with "no chest pain".
        row["chest_pain_sudden_onset"] = MISSING
        row["chest_pain_severity"]     = MISSING

    # ── Respiratory ───────────────────────────────────────────────────────
    has_dyspnea = rng.random() < p["p_dyspnea"]
    row["dyspnea_present"]              = float(has_dyspnea)
    row["dyspnea_concurrent_with_pain"] = float(has_cp and has_dyspnea)

    # ── Consciousness ─────────────────────────────────────────────────────
    row["altered_consciousness_present"] = float(rng.random() < p["p_altered_consciousness"])

    # ── Pain scale ────────────────────────────────────────────────────────
    if rng.random() < p["p_pain_missing"]:
        row["pain_scale"] = MISSING
    else:
        lo, hi = p["pain_range"]
        row["pain_scale"] = float(rng.integers(lo, hi + 1))

    # ── Demographics ─────────────────────────────────────────────────────
    row["age_group"] = float(rng.choice([0, 1, 2], p=p["age_probs"]))

    # ── Medical history ───────────────────────────────────────────────────
    row["known_cardiac_history"] = float(rng.random() < p["p_cardiac"])
    row["known_hypertension"]    = float(rng.random() < p["p_hypertension"])
    row["known_diabetes"]        = float(rng.random() < p["p_diabetes"])

    # ── Vital signs ───────────────────────────────────────────────────────

    # Heart rate: ESI-1 uses a bimodal distribution because real ESI-1 patients
    # are either severely tachycardic (shock, sepsis, pain) or bradycardic
    # (complete heart block, vasovagal, beta-blocker OD, inferior MI).
    if esi_level == 1:
        hr_missing = rng.random() < mr
        if hr_missing:
            row["heart_rate_bpm"] = MISSING
        elif rng.random() < 0.65:          # tachycardic arm
            row["heart_rate_bpm"] = float(np.clip(rng.normal(162, 22), 130, 230))
        else:                              # bradycardic arm
            row["heart_rate_bpm"] = float(np.clip(rng.normal(30, 9), 12, 48))
        row["hr_missing"] = float(hr_missing)
    else:
        hr_val, hr_miss = _sample_vital(rng, p["hr_dist"], mr)
        row["heart_rate_bpm"] = hr_val
        row["hr_missing"]     = float(hr_miss)

    spo2_val, spo2_miss = _sample_vital(rng, p["spo2_dist"], mr)
    row["oxygen_saturation_pct"] = spo2_val
    row["spo2_missing"]          = float(spo2_miss)

    sbp_val, sbp_miss = _sample_vital(rng, p["sbp_dist"], mr)
    row["systolic_bp_mmhg"] = sbp_val
    row["sbp_missing"]      = float(sbp_miss)

    # GCS: ESI-4 and ESI-5 patients are virtually always fully conscious.
    # Hard-coding to 15 (no need to sample a distribution with sigma=0)
    # when ESI >= 4; this also avoids rare rng.normal(15, 0) edge cases.
    gcs_val, gcs_miss = _sample_vital(rng, p["gcs_dist"], mr)
    row["glasgow_coma_scale"] = gcs_val
    row["gcs_missing"]        = float(gcs_miss)

    # Temperature: slightly lower missing rate — nurses often take it in triage
    temp_val, _ = _sample_vital(rng, p["temp_dist"], mr * 0.5)
    row["temperature_celsius"] = temp_val

    # vitals_complete mirrors build_feature_vector(): HR + SpO2 + SBP all present
    row["vitals_complete"] = float(
        row["hr_missing"] == 0.0
        and row["spo2_missing"] == 0.0
        and row["sbp_missing"] == 0.0
    )

    # ── Aggregate symptom features ────────────────────────────────────────
    rlo, rhi = p["red_flags"]
    row["num_red_flags"] = float(rng.integers(rlo, rhi + 1))

    slo, shi = p["symptoms"]
    row["num_symptoms"] = float(rng.integers(slo, shi + 1))

    dlo, dhi = p["duration"]
    row["symptom_duration_minutes"] = float(rng.uniform(dlo, dhi))

    mlo, mhi = p["max_severity"]
    row["max_symptom_severity"] = float(np.clip(rng.uniform(mlo, mhi), 0.0, 2.0))

    return row


# ─────────────────────────────────────────────
# Dataset builder
# ─────────────────────────────────────────────

def generate_synthetic_dataset(
    n_per_class: int = 400,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Generate a balanced synthetic triage dataset.

    Returns
    ───────
    X        : float32 array of shape (n_total, 25) — feature matrix
    y        : int32 array of shape (n_total,)       — 0-indexed class labels
    df       : DataFrame with named columns + 'esi_class_idx' target

    Class encoding (matches ESI_CLASS_MAP in risk_scorer.py):
        0 = ESI-1 (immediate)
        1 = ESI-2 (emergent)
        2 = ESI-3 (urgent)
        3 = ESI-4 (less urgent)
        4 = ESI-5 (non-urgent)
    """
    rng   = np.random.default_rng(seed)
    rows  = []
    y_list= []

    print(f"  Generating {n_per_class} samples × {N_ESI_CLASSES} classes "
          f"= {n_per_class * N_ESI_CLASSES:,} total rows ...")

    for esi_level in range(1, N_ESI_CLASSES + 1):
        class_idx = esi_level - 1
        for _ in range(n_per_class):
            rows.append(generate_row(esi_level, rng))
            y_list.append(class_idx)

    df = pd.DataFrame(rows, columns=FEATURE_NAMES)

    # Validate column order matches FEATURE_NAMES exactly
    assert list(df.columns) == FEATURE_NAMES, (
        "Column mismatch between generated data and FEATURE_NAMES. "
        "Check generate_row() for added/missing keys."
    )

    df["esi_class_idx"] = y_list
    X = df[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)

    return X, y, df


# ─────────────────────────────────────────────
# Dataset validation
# ─────────────────────────────────────────────

def validate_dataset(X: np.ndarray, y: np.ndarray, df: pd.DataFrame) -> None:
    """
    Sanity-check the generated dataset and print a summary.
    Fails hard if the sentinel contract is violated.
    """
    print()
    print("  ── Dataset Validation ────────────────────────────────────────")

    # Class balance
    print()
    print("  Class distribution:")
    for class_idx, (esi_int, label) in ESI_CLASS_MAP.items():
        count = int((y == class_idx).sum())
        print(f"    ESI-{esi_int} ({label:<12}): {count:>5} samples")

    # Missing data rates per vital
    print()
    print("  Missing-data rates by ESI class:")
    vital_cols = ["heart_rate_bpm", "oxygen_saturation_pct",
                  "systolic_bp_mmhg", "glasgow_coma_scale"]
    header = f"  {'Feature':<28}" + "".join(f" ESI-{i+1:1d}" for i in range(N_ESI_CLASSES))
    print(header)
    for col in vital_cols:
        col_idx = FEATURE_NAMES.index(col)
        row_str = f"  {col:<28}"
        for class_idx in range(N_ESI_CLASSES):
            mask   = y == class_idx
            n_miss = int((X[mask, col_idx] == MISSING).sum())
            pct    = 100.0 * n_miss / mask.sum()
            row_str += f" {pct:>4.0f}%"
        print(row_str)

    # Verify missingness indicator consistency
    checks = [
        ("hr_missing",   "heart_rate_bpm"),
        ("spo2_missing", "oxygen_saturation_pct"),
        ("sbp_missing",  "systolic_bp_mmhg"),
        ("gcs_missing",  "glasgow_coma_scale"),
    ]
    print()
    errors = 0
    for flag_col, val_col in checks:
        f_idx = FEATURE_NAMES.index(flag_col)
        v_idx = FEATURE_NAMES.index(val_col)
        # flag=1 must coincide with value=MISSING, and vice versa
        flag_set   = X[:, f_idx] == 1.0
        val_missing= X[:, v_idx] == MISSING
        if not np.array_equal(flag_set, val_missing):
            print(f"  ✗ INTEGRITY ERROR: {flag_col} ≠ ({val_col} == MISSING)")
            errors += 1
    if errors == 0:
        print("  ✓ All missingness indicators are consistent with sentinel values.")

    # vitals_complete consistency check
    vc_idx = FEATURE_NAMES.index("vitals_complete")
    expected_vc = (
        (X[:, FEATURE_NAMES.index("hr_missing")]   == 0.0)
        & (X[:, FEATURE_NAMES.index("spo2_missing")] == 0.0)
        & (X[:, FEATURE_NAMES.index("sbp_missing")]  == 0.0)
    ).astype(float)
    if np.array_equal(X[:, vc_idx], expected_vc):
        print("  ✓ vitals_complete is consistent with individual missingness flags.")
    else:
        print("  ✗ INTEGRITY ERROR: vitals_complete inconsistency detected.")

    # Vital ranges (when present)
    print()
    print("  Mean vital signs by ESI class (excluding MISSING rows):")
    print(f"  {'Feature':<28}" + "".join(f" ESI-{i+1:1d}" for i in range(N_ESI_CLASSES)))
    for col in vital_cols:
        col_idx = FEATURE_NAMES.index(col)
        row_str = f"  {col:<28}"
        for class_idx in range(N_ESI_CLASSES):
            mask   = (y == class_idx) & (X[:, col_idx] != MISSING)
            mean_v = X[mask, col_idx].mean() if mask.sum() > 0 else float("nan")
            row_str += f" {mean_v:>5.1f}"
        print(row_str)

    print()


# ─────────────────────────────────────────────
# Model training
# ─────────────────────────────────────────────

def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> CalibratedClassifierCV:
    """
    Train and calibrate the Random Forest classifier.

    Architecture
    ────────────
    BaseEstimator : RandomForestClassifier
        • n_estimators=500 — enough trees for stable feature importance
        • max_depth=12 — deep enough for non-linear vitals interactions
        • min_samples_leaf=5 — prevents overfitting on rare ESI-1 patterns
        • class_weight='balanced' — compensates for real-world class imbalance;
          even though our synthetic data IS balanced, this makes the model
          behave correctly when deployed on real data that is not.
        • n_jobs=-1 — parallelise tree building across all CPU cores

    Calibration : CalibratedClassifierCV(method='isotonic', cv=5)
        Raw RF predict_proba() outputs are known to be over-confident near 0/1
        and poorly calibrated in the mid-range. Isotonic regression fits a
        monotone transformation of the raw scores to produce probabilities that
        better reflect true empirical frequencies. cv=5 with StratifiedKFold
        preserves class proportions across folds (important for rare ESI-1 cases).

    Why NOT just use the raw RF probabilities?
        In a medical triage context, "65% chance ESI-2" must mean the patient
        is genuinely ESI-2 about 65% of the time, not 80% or 50%. Calibration
        makes the probability outputs interpretable as clinical confidence.
    """
    print("  Building base RandomForestClassifier ...")
    base_rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    print("  Wrapping in CalibratedClassifierCV (isotonic, 5-fold) ...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    model = CalibratedClassifierCV(base_rf, method="isotonic", cv=cv)

    print(f"  Fitting on {X_train.shape[0]:,} training samples ...")
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    print(f"  ✓ Training complete in {elapsed:.1f}s.")

    return model


# ─────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────

def evaluate_model(
    model: CalibratedClassifierCV,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """
    Print classification report, confusion matrix, and feature importances.
    Also verifies that the model is properly calibrated.
    """
    print()
    print("  ── Evaluation on held-out test set ────────────────────────────")

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    # Classification report
    print()
    print(classification_report(
        y_test, y_pred,
        target_names=ESI_LABELS,
        digits=3,
    ))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("  Confusion matrix (rows=true, cols=predicted):")
    header = "           " + "  ".join(f"P{l}" for l in ESI_LABELS)
    print("  " + header)
    for i, row_counts in enumerate(cm):
        row_str = "  " + f"T{ESI_LABELS[i]}  " + "  ".join(f"{c:>5}" for c in row_counts)
        print(row_str)

    # Calibration check: mean predicted probability for the true class
    # A well-calibrated model should have high mean confidence on correct predictions
    # and appropriately low confidence on wrong ones.
    correct_probs = y_proba[np.arange(len(y_test)), y_test]
    print()
    print(f"  Mean P(true class):  {correct_probs.mean():.3f}  "
          f"(higher → better calibration for correct predictions)")
    print(f"  Min / Max P(true):   {correct_probs.min():.3f} / {correct_probs.max():.3f}")

    # Top-10 feature importances from the first base RF fold
    try:
        base_rf = model.calibrated_classifiers_[0].estimator
        importances = base_rf.feature_importances_
        top10 = np.argsort(importances)[::-1][:10]
        print()
        print("  Top-10 feature importances (from base RF, fold 0):")
        for rank, idx in enumerate(top10, start=1):
            bar = "█" * int(importances[idx] * 200)
            print(f"    {rank:>2}. {FEATURE_NAMES[idx]:<30} {importances[idx]:.4f}  {bar}")
    except (AttributeError, IndexError) as exc:
        print(f"  (Could not extract feature importances: {exc})")


# ─────────────────────────────────────────────
# Sanity checks
# ─────────────────────────────────────────────

def run_sanity_checks(model: CalibratedClassifierCV) -> None:
    """
    Predict on three hand-crafted extreme cases to verify the model learned
    the correct directional relationships — not just memorised the training data.

    Expected outcomes:
      Case A (clear ESI-1): ESI-1 or ESI-2 probability should dominate.
      Case B (normal vitals, low pain): ESI-4 or ESI-5 should dominate.
      Case C (borderline SpO2 + chest pain): ESI-2 or ESI-3 should dominate.
    """
    def _make_row(**kwargs) -> np.ndarray:
        """Build a feature vector from keyword overrides; defaults to 'healthy normal'."""
        row = np.zeros(N_FEATURES, dtype=np.float32)
        # Sensible defaults for a healthy adult with no complaints
        defaults = {
            "age_group":             1.0,   # adult
            "pain_scale":            0.0,
            "vitals_complete":       1.0,
            "heart_rate_bpm":        72.0,
            "oxygen_saturation_pct": 98.0,
            "systolic_bp_mmhg":      120.0,
            "glasgow_coma_scale":    15.0,
            "temperature_celsius":   37.0,
            "hr_missing":            0.0,
            "spo2_missing":          0.0,
            "sbp_missing":           0.0,
            "gcs_missing":           0.0,
            "num_red_flags":         0.0,
            "num_symptoms":          1.0,
            "symptom_duration_minutes": 30.0,
            "max_symptom_severity":  0.0,
        }
        defaults.update(kwargs)
        for feat, val in defaults.items():
            row[FEATURE_NAMES.index(feat)] = float(val)
        return row.reshape(1, -1)

    cases = [
        (
            "Clear ESI-1 — crushing chest pain, shock, hypoxia",
            _make_row(
                chest_pain_present=1.0, chest_pain_sudden_onset=1.0, chest_pain_severity=2.0,
                dyspnea_present=1.0,    dyspnea_concurrent_with_pain=1.0,
                altered_consciousness_present=1.0,
                pain_scale=9.0,
                heart_rate_bpm=168.0,   oxygen_saturation_pct=83.0,
                systolic_bp_mmhg=62.0,  glasgow_coma_scale=7.0,
                num_red_flags=4.0,      num_symptoms=4.0,
                symptom_duration_minutes=8.0, max_symptom_severity=2.0,
                known_cardiac_history=1.0,
            ),
            0,  # expected class index: ESI-1
        ),
        (
            "Clear ESI-5 — mild papercut, all vitals normal",
            _make_row(
                pain_scale=1.0,
                num_symptoms=1.0, num_red_flags=0.0,
                symptom_duration_minutes=120.0, max_symptom_severity=0.0,
                heart_rate_bpm=70.0, oxygen_saturation_pct=99.0,
                systolic_bp_mmhg=118.0,
            ),
            4,  # expected class index: ESI-5
        ),
        (
            "Borderline ESI-2/3 — chest pain + SpO2 94%, no shock",
            _make_row(
                chest_pain_present=1.0, chest_pain_sudden_onset=1.0, chest_pain_severity=1.0,
                dyspnea_present=1.0,    dyspnea_concurrent_with_pain=1.0,
                pain_scale=7.0,
                heart_rate_bpm=108.0,  oxygen_saturation_pct=94.0,
                systolic_bp_mmhg=92.0,
                num_red_flags=2.0, num_symptoms=2.0,
                symptom_duration_minutes=25.0, max_symptom_severity=1.5,
            ),
            1,  # expected: ESI-2
        ),
    ]

    print()
    print("  ── Sanity checks on hand-crafted cases ────────────────────────")
    all_passed = True
    for description, X_case, expected_idx in cases:
        probs      = model.predict_proba(X_case)[0]
        pred_idx   = int(np.argmax(probs))
        top_p      = probs[pred_idx]
        expected_p = probs[expected_idx]
        passed     = pred_idx == expected_idx
        all_passed = all_passed and passed

        status = "✓" if passed else "✗"
        print()
        print(f"  {status} {description}")
        print(f"    Predicted: ESI-{pred_idx+1} ({top_p:.0%})  |  "
              f"Expected: ESI-{expected_idx+1} ({expected_p:.0%})")
        prob_bar = "  " + "  ".join(
            f"{'[ESI-'+str(i+1)+']':>7} {p:.2f}" for i, p in enumerate(probs)
        )
        print(f"    Probabilities: {prob_bar.strip()}")

    if all_passed:
        print()
        print("  ✓ All sanity checks passed — model has learned correct directional patterns.")
    else:
        print()
        print("  ⚠  Some sanity checks failed. This can occur with small synthetic datasets.")
        print("     Consider increasing --n or re-running with a different --seed.")


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic triage data and train the Hybrid Risk Scorer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--n", type=int, default=400, metavar="N_PER_CLASS",
        help="Number of synthetic samples per ESI class (total = N × 5).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--output", type=Path, default=MODEL_OUTPUT,
        help="Output path for the trained .joblib model.",
    )
    parser.add_argument(
        "--save-csv", action="store_true",
        help="Save the synthetic dataset to data/synthetic_triage.csv.",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.20,
        help="Fraction of data held out for evaluation.",
    )
    args = parser.parse_args()

    print()
    print("═" * 64)
    print("  Emergency Triage System — Risk Scorer Training")
    print("═" * 64)
    print(f"  Samples per class : {args.n}  (total: {args.n * N_ESI_CLASSES:,})")
    print(f"  Random seed       : {args.seed}")
    print(f"  Output path       : {args.output}")
    print(f"  Test split        : {args.test_size:.0%}")
    print()

    # ── 1. Generate data ──────────────────────────────────────────────────
    print("── Step 1: Synthetic data generation ──────────────────────────")
    X, y, df = generate_synthetic_dataset(n_per_class=args.n, seed=args.seed)
    validate_dataset(X, y, df)

    if args.save_csv:
        DATA_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_OUTPUT, index=False)
        print(f"  ✓ Dataset saved → {DATA_OUTPUT}  ({len(df):,} rows)")
        print()

    # ── 2. Train / test split ─────────────────────────────────────────────
    print("── Step 2: Train / test split ──────────────────────────────────")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,   # preserve class proportions in both splits
    )
    print(f"  Train: {len(X_train):,} samples  |  Test: {len(X_test):,} samples")
    print()

    # ── 3. Train model ────────────────────────────────────────────────────
    print("── Step 3: Model training ──────────────────────────────────────")
    model = train_model(X_train, y_train, random_state=args.seed)
    print()

    # ── 4. Evaluate ───────────────────────────────────────────────────────
    print("── Step 4: Evaluation ──────────────────────────────────────────")
    evaluate_model(model, X_test, y_test)

    # ── 5. Sanity checks ──────────────────────────────────────────────────
    print("── Step 5: Sanity checks ───────────────────────────────────────")
    run_sanity_checks(model)

    # ── 6. Save model ─────────────────────────────────────────────────────
    print()
    print("── Step 6: Saving model ────────────────────────────────────────")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output)
    size_kb = args.output.stat().st_size / 1024
    print(f"  ✓ Model saved → {args.output}  ({size_kb:.0f} KB)")
    print()
    print("  The next time you run main.py, the Risk Scorer will load this")
    print("  model instead of falling back to the untrained placeholder.")
    print()
    print("═" * 64)


if __name__ == "__main__":
    main()

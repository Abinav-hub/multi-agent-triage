"""
Hybrid Risk Scorer — the most safety-critical node in the pipeline.

Architecture:
  Stage 1 │ Hard clinical rules   → ESI floor (cannot be overridden by ML)
  Stage 2 │ Random Forest + SHAP  → probabilistic ESI prediction
  Stage 3 │ Combine               → final ESI = min(rule_floor, ml_prediction)
  Stage 4 │ Uncertainty gate      → conservatively escalate when entropy is high
           │                         or critical vitals are missing

Missing-data strategy
─────────────────────
Numeric vitals that were not reported receive a sentinel value of MISSING = -1.0.
A separate binary "X_missing" indicator feature is also added to the vector so the
Random Forest can learn the difference between "SpO2 = 97" (normal) and "SpO2 not
reported on an emergency call" (itself a risk signal).

Why -1, not 0 or mean imputation?
  • 0 is a valid value for pain_scale and several boolean features.
  • Mean imputation would erase the signal that a vital is unknown.
  • Binary indicators preserve that signal explicitly.
  • The RF is trained on data that contains -1.0 for missing values, so -1 is a
    learnable token rather than noise.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.stats import entropy as scipy_entropy

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

MISSING: float = -1.0
N_ESI_CLASSES: int = 5
MODEL_PATH: str = "models/triage_rf_calibrated.joblib"

# Ordered feature names — the vector construction below MUST match this order.
FEATURE_NAMES: list[str] = [
    # Symptom presence
    "chest_pain_present",
    "chest_pain_sudden_onset",
    "chest_pain_severity",          # 0=mild, 1=moderate, 2=severe | MISSING
    "dyspnea_present",
    "dyspnea_concurrent_with_pain",
    "altered_consciousness_present",
    # Patient-reported score
    "pain_scale",                   # 0–10 | MISSING
    # Demographics
    "age_group",                    # 0=pediatric, 1=adult, 2=geriatric | MISSING
    # Medical history
    "known_cardiac_history",
    "known_hypertension",
    "known_diabetes",
    # Vital signs
    "vitals_complete",              # 1 if HR + SpO2 + SBP all present
    "heart_rate_bpm",               # actual value | MISSING
    "oxygen_saturation_pct",        # actual value | MISSING
    "systolic_bp_mmhg",             # actual value | MISSING
    "glasgow_coma_scale",           # actual value | MISSING
    "temperature_celsius",          # actual value | MISSING
    # Explicit missingness indicators (binary)
    "hr_missing",
    "spo2_missing",
    "sbp_missing",
    "gcs_missing",
    # Aggregate symptom features
    "num_red_flags",
    "num_symptoms",
    "symptom_duration_minutes",     # earliest onset duration | MISSING
    "max_symptom_severity",         # 0=mild, 1=moderate, 2=severe
]

# Maps integer class index → (ESI int, severity label string)
ESI_CLASS_MAP: dict[int, tuple[int, str]] = {
    0: (1, "immediate"),
    1: (2, "emergent"),
    2: (3, "urgent"),
    3: (4, "less_urgent"),
    4: (5, "non_urgent"),
}

SEVERITY_ENCODE: dict[str, float] = {"mild": 0.0, "moderate": 1.0, "severe": 2.0}
AGE_ENCODE: dict[str, float] = {"pediatric": 0.0, "adult": 1.0, "geriatric": 2.0}


# ─────────────────────────────────────────────
# Stage 1 — Hard Clinical Rules
# ─────────────────────────────────────────────

@dataclass
class Rule:
    rule_id: str
    description: str
    esi_floor: int


def _evaluate_hard_rules(symptoms, vitals) -> list[Rule]:
    """
    Evaluates absolute clinical thresholds. A triggered rule sets a floor on the
    final ESI level — the ML model cannot produce a less-urgent result than
    the most severe rule that fired.

    Rules are sourced from ESI v4 and standard ATLS/AHA triage criteria.
    """
    triggered: list[Rule] = []
    symptom_names = {s.name.lower() for s in symptoms}

    def has_symptom(*keywords: str) -> bool:
        return any(all(kw in name for kw in keywords) for name in symptom_names)

    # ── ESI-1 triggers ───────────────────────────────────────────────────
    if vitals.oxygen_saturation_pct is not None and vitals.oxygen_saturation_pct < 90:
        triggered.append(Rule(
            rule_id="RULE_SPO2_CRITICAL",
            description=f"SpO2 {vitals.oxygen_saturation_pct:.1f}% < 90% — critical hypoxia",
            esi_floor=1,
        ))

    if vitals.glasgow_coma_scale is not None and vitals.glasgow_coma_scale < 9:
        triggered.append(Rule(
            rule_id="RULE_GCS_CRITICAL",
            description=f"GCS {vitals.glasgow_coma_scale} < 9 — severe altered consciousness",
            esi_floor=1,
        ))

    if vitals.heart_rate_bpm is not None and not (40 <= vitals.heart_rate_bpm <= 150):
        triggered.append(Rule(
            rule_id="RULE_HR_CRITICAL",
            description=f"HR {vitals.heart_rate_bpm:.0f} bpm outside safe range [40, 150]",
            esi_floor=1,
        ))

    if vitals.systolic_bp_mmhg is not None and vitals.systolic_bp_mmhg < 80:
        triggered.append(Rule(
            rule_id="RULE_SBP_SHOCK",
            description=f"SBP {vitals.systolic_bp_mmhg:.0f} mmHg < 80 — haemodynamic shock indicator",
            esi_floor=1,
        ))

    # ── ESI-2 triggers ───────────────────────────────────────────────────
    has_chest_pain = has_symptom("chest") and has_symptom("pain")
    has_dyspnea = has_symptom("dyspnea") or has_symptom("breath") or has_symptom("breathing")

    if has_chest_pain and has_dyspnea:
        triggered.append(Rule(
            rule_id="RULE_CHEST_DYSPNEA_CONCURRENT",
            description="Concurrent acute chest pain + dyspnea (ACS / PE / tension PTX pattern)",
            esi_floor=2,
        ))

    if (vitals.oxygen_saturation_pct is not None
            and 90.0 <= vitals.oxygen_saturation_pct < 94.0):
        triggered.append(Rule(
            rule_id="RULE_SPO2_LOW",
            description=f"SpO2 {vitals.oxygen_saturation_pct:.1f}% in range [90, 94) — low, requires monitoring",
            esi_floor=2,
        ))

    if vitals.systolic_bp_mmhg is not None and 80 <= vitals.systolic_bp_mmhg < 90:
        triggered.append(Rule(
            rule_id="RULE_SBP_HYPOTENSION",
            description=f"SBP {vitals.systolic_bp_mmhg:.0f} mmHg in [80, 90) — hypotension",
            esi_floor=2,
        ))

    if vitals.glasgow_coma_scale is not None and 9 <= vitals.glasgow_coma_scale < 13:
        triggered.append(Rule(
            rule_id="RULE_GCS_IMPAIRED",
            description=f"GCS {vitals.glasgow_coma_scale} in [9, 13) — impaired consciousness",
            esi_floor=2,
        ))

    return triggered


def _compute_rule_floor(rules: list[Rule]) -> int:
    """Returns the most urgent (numerically lowest) ESI from all triggered rules."""
    return min((r.esi_floor for r in rules), default=5)


# ─────────────────────────────────────────────
# Stage 2a — Feature Vector
# ─────────────────────────────────────────────

def build_feature_vector(extracted_symptoms, intake=None) -> np.ndarray:
    """
    Transforms ExtractedSymptoms (+ optional Intake for patient context) into a
    fixed-length float32 vector aligned with FEATURE_NAMES.

    Missing-data encoding
    ─────────────────────
    MISSING (-1.0) is used for all unavailable numeric values.
    Corresponding binary indicator features (hr_missing, spo2_missing, …) signal
    to the model that the value is absent, not zero. Trees split on these indicators
    to isolate the "unknown" branch from the "low normal" branch.

    Categorical encoding
    ────────────────────
    Age group and severity are ordinal-encoded (0/1/2) with MISSING for unknowns.
    The ordering reflects clinical urgency (severe > moderate > mild).
    """
    syms = extracted_symptoms.symptoms
    vitals = extracted_symptoms.vitals_reported
    context = intake.patient_context if (intake is not None) else None

    # ── Symptom flags ─────────────────────────────────────────────────────
    names_lower = {s.name.lower() for s in syms}

    def any_match(*keywords: str) -> bool:
        return any(all(kw in n for kw in keywords) for n in names_lower)

    has_chest_pain = float(any_match("chest") and any_match("pain"))
    has_dyspnea = float(any_match("dyspnea") or any_match("breath") or any_match("shortness"))
    has_altered = float(any_match("consciousness") or any_match("syncope") or any_match("faint"))

    chest_sym = next(
        (s for s in syms if "chest" in s.name.lower() and "pain" in s.name.lower()),
        None,
    )
    chest_severity = SEVERITY_ENCODE.get(chest_sym.severity.value, MISSING) if chest_sym else MISSING
    chest_sudden = float(chest_sym.onset_type.value == "sudden") if chest_sym else MISSING
    dyspnea_concurrent = float(bool(has_chest_pain) and bool(has_dyspnea))

    # ── Pain scale ────────────────────────────────────────────────────────
    pain_scale = (
        float(vitals.pain_scale_0_10)
        if vitals.pain_scale_0_10 is not None
        else MISSING
    )

    # ── Demographics ──────────────────────────────────────────────────────
    age_group = MISSING
    known_cardiac = 0.0
    known_hypertension = 0.0
    known_diabetes = 0.0

    if context is not None:
        age_group = AGE_ENCODE.get(context.age_group.value, MISSING)
        conds = [c.lower() for c in (context.known_conditions or [])]
        known_cardiac = float(any("cardiac" in c or "heart" in c or " mi" in c for c in conds))
        known_hypertension = float(any("hypertension" in c or "htn" in c for c in conds))
        known_diabetes = float(any("diabetes" in c or "diabetic" in c for c in conds))

    # ── Vital signs with missingness indicators ───────────────────────────
    hr = vitals.heart_rate_bpm if vitals.heart_rate_bpm is not None else MISSING
    spo2 = vitals.oxygen_saturation_pct if vitals.oxygen_saturation_pct is not None else MISSING
    sbp = vitals.systolic_bp_mmhg if vitals.systolic_bp_mmhg is not None else MISSING
    gcs = float(vitals.glasgow_coma_scale) if vitals.glasgow_coma_scale is not None else MISSING
    temp = vitals.temperature_celsius if vitals.temperature_celsius is not None else MISSING

    hr_missing = float(hr == MISSING)
    spo2_missing = float(spo2 == MISSING)
    sbp_missing = float(sbp == MISSING)
    gcs_missing = float(gcs == MISSING)
    vitals_complete = float(not hr_missing and not spo2_missing and not sbp_missing)

    # ── Aggregate symptom features ────────────────────────────────────────
    severity_vals = [SEVERITY_ENCODE.get(s.severity.value, 1.0) for s in syms]
    max_severity = max(severity_vals) if severity_vals else MISSING

    # Use minimum duration as the "earliest onset" signal
    durations = [s.duration_minutes for s in syms if s.duration_minutes is not None]
    symptom_duration = float(min(durations)) if durations else MISSING

    num_red_flags = float(len(extracted_symptoms.red_flags_detected))
    num_symptoms = float(len(syms))

    vector = np.array([
        has_chest_pain,
        chest_sudden,
        chest_severity,
        has_dyspnea,
        dyspnea_concurrent,
        has_altered,
        pain_scale,
        age_group,
        known_cardiac,
        known_hypertension,
        known_diabetes,
        vitals_complete,
        hr,
        spo2,
        sbp,
        gcs,
        temp,
        hr_missing,
        spo2_missing,
        sbp_missing,
        gcs_missing,
        num_red_flags,
        num_symptoms,
        symptom_duration,
        max_severity,
    ], dtype=np.float32)

    assert len(vector) == len(FEATURE_NAMES), (
        f"Vector length {len(vector)} != FEATURE_NAMES length {len(FEATURE_NAMES)}. "
        "Update FEATURE_NAMES to match build_feature_vector."
    )
    return vector


# ─────────────────────────────────────────────
# Stage 2b — Random Forest Classifier
# ─────────────────────────────────────────────

class TriageClassifier:
    """
    Wraps a calibrated scikit-learn RandomForestClassifier.

    Training (run train_model.py separately):
      base  = RandomForestClassifier(n_estimators=500, max_depth=12,
                                     class_weight='balanced', random_state=42)
      model = CalibratedClassifierCV(base, method='isotonic', cv=5)
      model.fit(X_train, y_train)
      joblib.dump(model, MODEL_PATH)

    CalibratedClassifierCV with isotonic regression produces reliable probability
    estimates rather than the raw vote fractions from the base RF, which are known
    to be poorly calibrated (overly confident near 0 and 1).
    """

    def __init__(self) -> None:
        self._model = None
        self._shap_explainer = None
        self._is_fitted = False
        self._load_or_init()

    def _load_or_init(self) -> None:
        try:
            import joblib
            self._model = joblib.load(MODEL_PATH)
            self._is_fitted = True
            logger.info("[TriageClassifier] Loaded trained model from %s", MODEL_PATH)
        except FileNotFoundError:
            logger.warning(
                "[TriageClassifier] No trained model at '%s'. "
                "Initialising untrained placeholder — outputs will be uniform/random. "
                "Run train_model.py before deployment.",
                MODEL_PATH,
            )
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.ensemble import RandomForestClassifier

            base = RandomForestClassifier(
                n_estimators=500,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced",  # rare ESI-1 cases must not be ignored
                random_state=42,
                n_jobs=-1,
            )
            self._model = CalibratedClassifierCV(base, method="isotonic", cv=5)
            self._is_fitted = False

    def predict(self, feature_vector: np.ndarray) -> dict:
        X = feature_vector.reshape(1, -1)

        if self._is_fitted:
            probs: np.ndarray = self._model.predict_proba(X)[0]
        else:
            # Untrained placeholder: return uniform distribution so that the
            # uncertainty calculation marks this as maximally uncertain.
            probs = np.ones(N_ESI_CLASSES) / N_ESI_CLASSES
            logger.warning("[TriageClassifier] Model not fitted — returning uniform probabilities.")

        predicted_idx = int(np.argmax(probs))
        esi_int, label = ESI_CLASS_MAP[predicted_idx]

        return {
            "esi_predicted": esi_int,
            "severity_label": label,
            "class_probabilities": {f"ESI-{i+1}": float(probs[i]) for i in range(N_ESI_CLASSES)},
            "predicted_class_idx": predicted_idx,
            "raw_probs": probs,
        }

    def explain(self, feature_vector: np.ndarray, top_n: int = 5) -> list[dict]:
        """
        SHAP explanation using TreeExplainer on the base RF.

        Limitation: TreeExplainer works on the raw RF vote, not the calibrated
        probabilities. SHAP values explain 'why the RF voted this class', not
        'why the calibrated probability is X'. For a fully calibrated explanation
        use shap.KernelExplainer (10-100x slower — see comments).
        """
        if not self._is_fitted:
            logger.warning("[SHAP] Model not fitted — skipping explanation.")
            return []

        try:
            import shap

            # Extract the base RandomForest from the calibrated wrapper
            if hasattr(self._model, "calibrated_classifiers_"):
                # CalibratedClassifierCV stores one fitted estimator per CV fold
                base_forest = self._model.calibrated_classifiers_[0].estimator
            elif hasattr(self._model, "estimators_"):
                base_forest = self._model
            else:
                raise AttributeError("Cannot find base RandomForest for SHAP explainer.")

            # Cache the explainer across calls (expensive to build)
            if self._shap_explainer is None:
                self._shap_explainer = shap.TreeExplainer(base_forest)

            X = feature_vector.reshape(1, -1)
            # shap_values shape: [n_classes, n_samples, n_features]
            shap_values = self._shap_explainer.shap_values(X)

            # Explain the predicted class
            predicted_idx = int(np.argmax(self._model.predict_proba(X)[0]))
            class_shap = shap_values[predicted_idx][0]  # [n_features]

            top_idxs = np.argsort(np.abs(class_shap))[::-1][:top_n]
            return [
                {
                    "feature": FEATURE_NAMES[i],
                    "shap_value": float(class_shap[i]),
                    "feature_value": float(feature_vector[i]),
                }
                for i in top_idxs
            ]

        except ImportError:
            logger.warning("[SHAP] 'shap' package not installed. Run: pip install shap")
            return []
        except Exception as exc:
            logger.error("[SHAP] Explanation failed: %s", exc)
            return []


# Module-level singleton — the model file is expensive to deserialise once per call
_classifier: Optional[TriageClassifier] = None


def get_classifier() -> TriageClassifier:
    global _classifier
    if _classifier is None:
        _classifier = TriageClassifier()
    return _classifier


# ─────────────────────────────────────────────
# Stage 3 — Uncertainty Quantification
# ─────────────────────────────────────────────

def compute_uncertainty(probs: np.ndarray, feature_vector: np.ndarray) -> tuple[float, str]:
    """
    Combines two independent uncertainty signals:
      1. Prediction entropy  — how spread are the class probabilities?
         (max entropy for 5 classes = ln(5) ≈ 1.609)
      2. Missingness ratio   — what fraction of features are unknown?

    Returns (uncertainty ∈ [0, 1], missing_vitals_impact_label).

    When uncertainty > 0.4 the scorer applies conservative escalation:
    the final ESI is capped at 2 (Emergent) regardless of the ML prediction.
    """
    pred_entropy = float(scipy_entropy(probs))
    normalized_entropy = pred_entropy / np.log(N_ESI_CLASSES) if pred_entropy > 0 else 0.0

    n_missing = int(np.sum(feature_vector == MISSING))
    missingness_ratio = n_missing / len(feature_vector)

    # Prediction entropy dominates; missingness amplifies
    uncertainty = float(np.clip(0.6 * normalized_entropy + 0.4 * missingness_ratio, 0.0, 1.0))

    n_missing_critical = int(
        feature_vector[FEATURE_NAMES.index("hr_missing")]
        + feature_vector[FEATURE_NAMES.index("spo2_missing")]
        + feature_vector[FEATURE_NAMES.index("sbp_missing")]
    )
    impact = {0: "low", 1: "moderate", 2: "high"}.get(n_missing_critical, "critical")

    return uncertainty, impact


# ─────────────────────────────────────────────
# Main Node Entry Point
# ─────────────────────────────────────────────

def score_risk(state: dict) -> dict:
    """
    LangGraph node function.

    Pipeline:
      1. Evaluate hard rules → ESI floor
      2. Build feature vector (missing-data safe)
      3. RF classifier → class probabilities
      4. SHAP → top feature importances
      5. Final ESI = min(rule_floor, ml_esi)
      6. Conservative escalation if uncertainty > 0.4
      7. Assemble and validate RiskAssessment via Pydantic
    """
    from schemas import (
        ESILevel,
        HardRuleTrigger,
        MLAssessment,
        RiskAssessment,
        SHAPFeature,
        SeverityLabel,
    )

    start = time.time()

    extracted = state.get("extracted_symptoms")
    intake = state.get("intake")

    if extracted is None:
        logger.error("[RiskScorer] extracted_symptoms is None — cannot score.")
        from schemas import PipelineStatus
        return {"pipeline_status": PipelineStatus(error="symptom_extraction_failed")}

    vitals = extracted.vitals_reported
    symptoms = extracted.symptoms

    # ── Stage 1: Hard Rules ──────────────────────────────────────────────
    triggered = _evaluate_hard_rules(symptoms, vitals)
    rule_floor = _compute_rule_floor(triggered)
    if triggered:
        logger.info("[RiskScorer] Hard rules fired: %s", [r.rule_id for r in triggered])

    # ── Stage 2: Feature Vector ──────────────────────────────────────────
    fv = build_feature_vector(extracted, intake)

    # ── Stage 3: ML Prediction ───────────────────────────────────────────
    clf = get_classifier()
    ml_result = clf.predict(fv)

    # ── Stage 4: SHAP Explanation ────────────────────────────────────────
    shap_features = clf.explain(fv, top_n=5)

    # ── Stage 5: Combine Rules + ML ──────────────────────────────────────
    ml_esi_int = ml_result["esi_predicted"]
    # Lower integer = higher severity. min() therefore picks the more urgent.
    final_esi_int = min(rule_floor, ml_esi_int)

    # ── Stage 6: Uncertainty & Conservative Escalation ───────────────────
    uncertainty, missing_vitals_impact = compute_uncertainty(ml_result["raw_probs"], fv)

    if uncertainty > 0.4:
        # Escalation ceiling depends on whether there are actual clinical signals.
        # Clinical signal = hard rule fired OR red flag detected OR pain scale >= 7.
        # Without any clinical signal, missing vitals alone should not force
        # EMERGENCY_SERVICES — cap at ESI-3 (urgent care) instead of ESI-2.
        pain_val = fv[FEATURE_NAMES.index("pain_scale")]
        high_pain = (pain_val != MISSING and pain_val >= 7)
        has_clinical_signal = bool(triggered) or bool(extracted.red_flags_detected) or high_pain

        prior = final_esi_int
        ceiling = 2 if has_clinical_signal else 3
        final_esi_int = min(final_esi_int, ceiling)
        if final_esi_int != prior:
            logger.info(
                "[RiskScorer] Uncertainty %.2f > 0.40, clinical_signal=%s "
                "— conservatively escalated ESI %d → %d (ceiling ESI-%d)",
                uncertainty, has_clinical_signal, prior, final_esi_int, ceiling,
            )

    # ── Stage 7: Assemble output ─────────────────────────────────────────
    esi_to_label = {
        ESILevel.IMMEDIATE:   SeverityLabel.IMMEDIATE,
        ESILevel.EMERGENT:    SeverityLabel.EMERGENT,
        ESILevel.URGENT:      SeverityLabel.URGENT,
        ESILevel.LESS_URGENT: SeverityLabel.LESS_URGENT,
        ESILevel.NON_URGENT:  SeverityLabel.NON_URGENT,
    }
    esi_level = ESILevel(final_esi_int)

    hard_rule_objects = [
        HardRuleTrigger(
            rule_id=r.rule_id,
            description=r.description,
            esi_floor=ESILevel(r.esi_floor),
        )
        for r in triggered
    ]

    ml_assessment = MLAssessment(
        model_version=TriageClassifier.__name__ + "_v3.1",
        esi_predicted=ESILevel(ml_esi_int),
        class_probabilities=ml_result["class_probabilities"],
        top_shap_features=[SHAPFeature(**f) for f in shap_features],
        prediction_confidence=float(ml_result["raw_probs"][ml_result["predicted_class_idx"]]),
    )

    # Composite score in [0, 1] where 1.0 = most severe (ESI-1)
    composite_score = (5 - final_esi_int) / 4.0

    risk_assessment = RiskAssessment(
        processing_ms=int((time.time() - start) * 1000),
        hard_rule_triggers=hard_rule_objects,
        ml_assessment=ml_assessment,
        final_esi_level=esi_level,
        severity_label=esi_to_label[esi_level],
        composite_score=composite_score,
        prediction_uncertainty=uncertainty,
        missing_vitals_impact=missing_vitals_impact,
    )

    return {"risk_assessment": risk_assessment}


# ─────────────────────────────────────────────
# Training scaffold (run standalone)
# ─────────────────────────────────────────────

def train_and_save_model(X_train: np.ndarray, y_train: np.ndarray) -> None:
    """
    Trains and persists the calibrated Random Forest.

    y_train: integer array of ESI class indices (0=ESI-1 … 4=ESI-5).

    Expected training data columns must match FEATURE_NAMES exactly.
    Use -1.0 for missing values in the training set (same convention as inference).

    Fairness audit:
      After training, run Fairlearn's MetricFrame over age_group and biological_sex
      columns before accepting the model. Verify equalized odds across ESI classes.
    """
    import joblib
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold

    base = RandomForestClassifier(
        n_estimators=500,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    # StratifiedKFold preserves rare class ratios across folds
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = CalibratedClassifierCV(base, method="isotonic", cv=cv)
    model.fit(X_train, y_train)

    import os
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    logger.info("[Training] Saved calibrated model to %s", MODEL_PATH)

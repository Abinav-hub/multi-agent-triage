"""
Pydantic v2 schemas for the Emergency Triage System.
Every agent boundary enforces these schemas — a malformed output cannot propagate.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ─────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────

class AgeGroup(str, Enum):
    PEDIATRIC = "pediatric"
    ADULT = "adult"
    GERIATRIC = "geriatric"


class BiologicalSex(str, Enum):
    MALE = "male"
    FEMALE = "female"
    OTHER = "other"
    UNKNOWN = "unknown"


class Severity(str, Enum):
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"


class OnsetType(str, Enum):
    SUDDEN = "sudden"
    GRADUAL = "gradual"
    UNKNOWN = "unknown"


class ESILevel(int, Enum):
    IMMEDIATE = 1    # Life-threatening, immediate intervention
    EMERGENT = 2     # High-risk, should not wait
    URGENT = 3       # Stable but needs multiple resources
    LESS_URGENT = 4  # Stable, single resource
    NON_URGENT = 5   # Stable, no resources needed


class SeverityLabel(str, Enum):
    IMMEDIATE = "immediate"
    EMERGENT = "emergent"
    URGENT = "urgent"
    LESS_URGENT = "less_urgent"
    NON_URGENT = "non_urgent"


class VerificationStatus(str, Enum):
    CONSISTENT = "consistent"
    INCONSISTENT = "inconsistent"
    CRITICAL_CONTRADICTION = "critical_contradiction"
    NEEDS_CLARIFICATION = "needs_clarification"


class RecommendedAction(str, Enum):
    PROCEED = "proceed"
    QUERY_USER = "query_user"
    EMERGENCY_OVERRIDE = "emergency_override"


class EscalationLevel(str, Enum):
    EMERGENCY_SERVICES = "emergency_services"
    URGENT_CARE = "urgent_care"
    PRIMARY_CARE = "primary_care"
    SELF_CARE = "self_care"


# ─────────────────────────────────────────────
# Intake
# ─────────────────────────────────────────────

class PatientContext(BaseModel):
    age_group: AgeGroup = AgeGroup.ADULT
    biological_sex: BiologicalSex = BiologicalSex.UNKNOWN
    known_conditions: list[str] = Field(default_factory=list)
    current_medications: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)


class Intake(BaseModel):
    raw_input: str = Field(..., min_length=1, max_length=5000)
    patient_context: PatientContext = Field(default_factory=PatientContext)
    input_channel: str = "text"

    @field_validator("raw_input")
    @classmethod
    def sanitize_input(cls, v: str) -> str:
        return v.strip()


# ─────────────────────────────────────────────
# Symptom Extractor Output
# ─────────────────────────────────────────────

class SymptomDetail(BaseModel):
    name: str
    severity: Severity = Severity.MODERATE
    onset_type: OnsetType = OnsetType.UNKNOWN
    duration_minutes: Optional[float] = None
    location: Optional[str] = None
    radiation: Optional[str] = None
    aggravating_factors: list[str] = Field(default_factory=list)
    relieving_factors: list[str] = Field(default_factory=list)


class VitalsReported(BaseModel):
    heart_rate_bpm: Optional[float] = Field(None, ge=0, le=300)
    respiratory_rate_bpm: Optional[float] = Field(None, ge=0, le=60)
    systolic_bp_mmhg: Optional[float] = Field(None, ge=0, le=300)
    diastolic_bp_mmhg: Optional[float] = Field(None, ge=0, le=200)
    oxygen_saturation_pct: Optional[float] = Field(None, ge=0, le=100)
    temperature_celsius: Optional[float] = Field(None, ge=20.0, le=45.0)
    glasgow_coma_scale: Optional[int] = Field(None, ge=3, le=15)
    pain_scale_0_10: Optional[int] = Field(None, ge=0, le=10)

    @property
    def critical_vitals_complete(self) -> bool:
        return all(
            v is not None
            for v in [self.heart_rate_bpm, self.oxygen_saturation_pct, self.systolic_bp_mmhg]
        )

    @property
    def missing_critical_fields(self) -> list[str]:
        mapping = {
            "heart_rate_bpm": self.heart_rate_bpm,
            "oxygen_saturation_pct": self.oxygen_saturation_pct,
            "systolic_bp_mmhg": self.systolic_bp_mmhg,
            "glasgow_coma_scale": self.glasgow_coma_scale,
        }
        return [k for k, v in mapping.items() if v is None]


class ExtractedSymptoms(BaseModel):
    agent_id: str = "symptom_extractor_v1"
    processing_ms: Optional[int] = None
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    primary_complaint: str
    symptoms: list[SymptomDetail]
    vitals_reported: VitalsReported = Field(default_factory=VitalsReported)
    red_flags_detected: list[str] = Field(default_factory=list)
    extraction_gaps: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)


# ─────────────────────────────────────────────
# Knowledge Retriever Output
# ─────────────────────────────────────────────

class RetrievedProtocol(BaseModel):
    source: str
    source_tier: int = Field(..., ge=1, le=3)
    guideline_year: int
    protocol_id: str
    relevant_excerpt: str
    similarity_score: float = Field(..., ge=0.0, le=1.0)


class KnowledgeContext(BaseModel):
    agent_id: str = "knowledge_retriever_v1"
    processing_ms: Optional[int] = None
    retrieval_confidence: float = Field(..., ge=0.0, le=1.0)
    low_confidence_retrieval: bool = False
    sources_queried: list[str] = Field(default_factory=list)
    retrieved_protocols: list[RetrievedProtocol] = Field(default_factory=list)
    emergency_indicators_matched: list[str] = Field(default_factory=list)
    contraindicated_patterns: list[str] = Field(default_factory=list)


# ─────────────────────────────────────────────
# Risk Scorer Output
# ─────────────────────────────────────────────

class HardRuleTrigger(BaseModel):
    rule_id: str
    description: str
    esi_floor: ESILevel


class SHAPFeature(BaseModel):
    feature: str
    shap_value: float
    feature_value: Optional[float] = None


class MLAssessment(BaseModel):
    model_version: str
    esi_predicted: ESILevel
    class_probabilities: dict[str, float]
    top_shap_features: list[SHAPFeature]
    prediction_confidence: float = Field(..., ge=0.0, le=1.0)


class RiskAssessment(BaseModel):
    agent_id: str = "risk_scorer_v1"
    model_type: str = "hybrid_rule_ml"
    processing_ms: Optional[int] = None
    hard_rule_triggers: list[HardRuleTrigger] = Field(default_factory=list)
    ml_assessment: Optional[MLAssessment] = None
    final_esi_level: ESILevel
    severity_label: SeverityLabel
    composite_score: float = Field(..., ge=0.0, le=1.0)
    prediction_uncertainty: float = Field(..., ge=0.0, le=1.0)
    missing_vitals_impact: str = "none"

    @model_validator(mode="after")
    def severity_label_must_match_esi(self) -> "RiskAssessment":
        expected = {
            ESILevel.IMMEDIATE:   SeverityLabel.IMMEDIATE,
            ESILevel.EMERGENT:    SeverityLabel.EMERGENT,
            ESILevel.URGENT:      SeverityLabel.URGENT,
            ESILevel.LESS_URGENT: SeverityLabel.LESS_URGENT,
            ESILevel.NON_URGENT:  SeverityLabel.NON_URGENT,
        }[self.final_esi_level]
        if self.severity_label != expected:
            raise ValueError(
                f"severity_label '{self.severity_label}' does not match "
                f"final_esi_level {self.final_esi_level} (expected '{expected}')"
            )
        return self


# ─────────────────────────────────────────────
# Diagnosis Verifier Output
# ─────────────────────────────────────────────

class ContradictionDetail(BaseModel):
    contradiction_id: str
    description: str
    involved_fields: list[str]
    severity: str  # "critical" | "significant" | "minor"


class Verification(BaseModel):
    agent_id: str = "diagnosis_verifier_v1"
    processing_ms: Optional[int] = None
    verification_status: VerificationStatus
    contradiction_score: float = Field(..., ge=0.0, le=1.0)
    contradictions_found: list[ContradictionDetail] = Field(default_factory=list)
    consistency_checks_passed: list[str] = Field(default_factory=list)
    recommended_action: RecommendedAction
    clarification_questions: list[dict] = Field(default_factory=list)
    verifier_notes: str = ""


# ─────────────────────────────────────────────
# Treatment Recommendation Output
# ─────────────────────────────────────────────

class Recommendation(BaseModel):
    agent_id: str = "treatment_recommendation_v1"
    processing_ms: Optional[int] = None
    escalation_level: EscalationLevel
    immediate_actions: list[str]
    what_to_tell_responders: list[str] = Field(default_factory=list)
    do_not_do: list[str] = Field(default_factory=list)
    routing_rationale: str
    disclaimer: str = (
        "This system provides routing guidance only and is NOT a medical diagnosis. "
        "Always follow the instructions of qualified emergency medical personnel."
    )


# ─────────────────────────────────────────────
# System / Audit
# ─────────────────────────────────────────────

class AuditEntry(BaseModel):
    step: int
    agent: str
    input_hash: str
    output_hash: str
    timestamp_utc: datetime
    status: str
    warnings: list[str] = Field(default_factory=list)


class PipelineStatus(BaseModel):
    completed: bool = False
    interrupted_for_clarification: bool = False
    total_processing_ms: int = 0
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class SessionInfo(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp_utc: datetime = Field(default_factory=datetime.utcnow)
    schema_version: str = "1.2.0"
    environment: str = "development"

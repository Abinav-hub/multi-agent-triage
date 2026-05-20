"""
LangGraph TypedDict state for the Emergency Triage System.
This is the single shared object passed between all nodes.
Each agent reads its required fields and appends its own output block.
"""
from __future__ import annotations

from typing import Optional, TypedDict

from schemas import (
    AuditEntry,
    ExtractedSymptoms,
    Intake,
    KnowledgeContext,
    PipelineStatus,
    Recommendation,
    RiskAssessment,
    SessionInfo,
    Verification,
)


class TriageState(TypedDict):
    # ── Session metadata ──────────────────────────────────────────────────
    session: SessionInfo

    # ── Sequential agent outputs (None until the agent runs) ─────────────
    intake: Optional[Intake]
    extracted_symptoms: Optional[ExtractedSymptoms]
    knowledge_context: Optional[KnowledgeContext]
    risk_assessment: Optional[RiskAssessment]
    verification: Optional[Verification]
    recommendation: Optional[Recommendation]

    # ── Human-in-the-loop (query_user interrupt node) ─────────────────────
    clarification_responses: Optional[dict]
    # Tracks how many times we've asked the user to avoid infinite loops.
    clarification_attempt: int

    # ── System tracking ───────────────────────────────────────────────────
    audit_trail: list[AuditEntry]
    pipeline_status: PipelineStatus


def initial_state(raw_input: str, patient_context: dict | None = None) -> TriageState:
    """
    Factory that produces a clean, fully-initialized state from raw user input.
    Call this once at the start of each triage session.
    """
    from schemas import Intake, PatientContext

    context = PatientContext(**(patient_context or {}))
    intake = Intake(raw_input=raw_input, patient_context=context)

    return TriageState(
        session=SessionInfo(),
        intake=intake,
        extracted_symptoms=None,
        knowledge_context=None,
        risk_assessment=None,
        verification=None,
        recommendation=None,
        clarification_responses=None,
        clarification_attempt=0,
        audit_trail=[],
        pipeline_status=PipelineStatus(),
    )

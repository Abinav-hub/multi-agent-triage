"""
Diagnosis Verifier Node — clinical consistency auditor (the "devil's advocate").

Receives ExtractedSymptoms + RiskAssessment and checks whether the risk score is
clinically coherent with what the patient reported. It does NOT re-score — it asks:
"Given what we know, does this assessment make clinical sense?"

Output drives the graph router:
  contradiction_score <= 0.40                    → proceed
  0.40 < score <= 0.95                           → interrupt for user clarification
  CHECK 4 (vital/ESI mismatch) OR score > 0.95  → emergency_override

Design decisions
────────────────
• A lean VerificationResult schema is given to the LLM; system fields are added by
  the node. This keeps the tool schema clean and prevents the LLM from hallucinating
  agent_id or processing_ms values.
• Temperature 0 — consistency checking must be deterministic.
• The system prompt gives the LLM an explicit numeric scoring rubric so that
  contradiction_score is grounded, not a vibe.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Optional

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from schemas import (
    ContradictionDetail,
    RecommendedAction,
    Verification,
    VerificationStatus,
)
from state import TriageState
from nodes._audit import make_audit_entry

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Lean LLM output schema
# ─────────────────────────────────────────────

class VerificationResult(BaseModel):
    """
    LLM-facing output schema. The node wraps this into the full Verification model.
    """
    verification_status: VerificationStatus = Field(
        ...,
        description=(
            "Determined by contradiction_score and whether CHECK 4 fired. "
            "See the scoring table in the system prompt."
        ),
    )
    contradiction_score: float = Field(
        ..., ge=0.0, le=1.0,
        description=(
            "Sum of all triggered check contributions, capped at 0.95. "
            "Follow the rubric exactly. Do not round — provide two decimal places."
        ),
    )
    contradictions_found: list[ContradictionDetail] = Field(
        default_factory=list,
        description=(
            "One ContradictionDetail per triggered check. "
            "Use the check name as contradiction_id (e.g. 'CHECK_2_RED_FLAG_ESI_MISMATCH'). "
            "Set severity to 'critical', 'significant', or 'minor'."
        ),
    )
    consistency_checks_passed: list[str] = Field(
        default_factory=list,
        description="Names of checks that found no contradiction (e.g. 'CHECK_1_PAIN_SCALE').",
    )
    recommended_action: RecommendedAction = Field(
        ...,
        description=(
            "proceed | query_user | emergency_override. "
            "Must be consistent with verification_status per the routing table."
        ),
    )
    clarification_questions: list[dict] = Field(
        default_factory=list,
        description=(
            "1–3 targeted questions. Only populate when contradiction_score > 0.40. "
            "Each must be a JSON object: "
            "{id, text, type ('choice'|'scale'|'text'), options (list, choice-only)}."
        ),
    )
    verifier_notes: str = Field(
        ...,
        description=(
            "1–3 sentences synthesising your findings. "
            "State which checks passed/failed and the dominant driver of your score."
        ),
    )


# ─────────────────────────────────────────────
# System Prompt
# ─────────────────────────────────────────────

DIAGNOSIS_VERIFIER_SYSTEM_PROMPT = """\
You are a Clinical Consistency Auditor for an Emergency Triage Routing System.

YOUR ROLE   : Detect logical and clinical contradictions between patient-reported
              symptoms and the automated risk assessment.
YOU ARE NOT : Re-scoring the patient, diagnosing, or overriding the risk model.
YOUR OUTPUT : A structured audit report with a contradiction_score from 0.0 to 0.95.

You receive two JSON blocks:
  1. EXTRACTED_SYMPTOMS — structured patient data
  2. RISK_ASSESSMENT    — hybrid rule + ML scoring output

═══════════════════════════════════════════════════
THE SIX CONTRADICTION CHECKS
Apply ALL six. Sum triggered contributions. Cap total at 0.95.
═══════════════════════════════════════════════════

CHECK 1 — PAIN SCALE DISCORDANCE                              (+0.30 if triggered)
───────────────────────────────────────────────────
Condition A: vitals_reported.pain_scale_0_10 >= 7
             AND any symptom in symptoms[] has severity == "mild"
Condition B: vitals_reported.pain_scale_0_10 <= 3
             AND any symptom in symptoms[] has severity == "severe"
Clinical basis: Numeric pain score and verbal severity should be directionally
consistent. A severe pain score paired with mild verbal description (or vice versa)
indicates patient mis-communication that a human responder must resolve.
If pain_scale_0_10 is null: CHECK 1 does NOT apply (cannot assess).

CHECK 2 — RED FLAG NOT REFLECTED IN ESI                       (+0.40 first, +0.15 each additional; cap +0.70)
───────────────────────────────────────────────────
Condition: red_flags_detected is non-empty
           AND final_esi_level >= 3  (i.e. "urgent", "less_urgent", or "non_urgent")
Clinical basis: Every red flag in the approved list represents a pattern associated
with ESI-1 or ESI-2 classification. If any flag was detected but the ESI is >= 3,
the scoring system may have under-triaged the patient.
Only count flags that are truly unaddressed — if a flag matches a hard rule that
fired (visible in hard_rule_triggers), it is addressed. Count only the remainder.

CHECK 3 — OVERCONFIDENT ML WITH MISSING VITALS                (+0.25 if triggered)
───────────────────────────────────────────────────
Condition: ml_assessment.prediction_confidence > 0.80
           AND (count of null among heart_rate_bpm, oxygen_saturation_pct,
                systolic_bp_mmhg) >= 2
Clinical basis: An ML model expressing >80% confidence while two or more critical
haemodynamic vitals are absent is epistemically unjustified. The confidence score
is likely to be inflated and should not be trusted at face value.

CHECK 4 — VITAL SIGN vs ESI MISMATCH  ← CRITICAL             (+0.60 per sub-condition; AUTO → CRITICAL_CONTRADICTION)
───────────────────────────────────────────────────
Apply each sub-condition independently:
  4a. oxygen_saturation_pct is not null
      AND oxygen_saturation_pct < 94
      AND final_esi_level >= 3
  4b. heart_rate_bpm is not null
      AND (heart_rate_bpm > 130 OR heart_rate_bpm < 50)
      AND final_esi_level >= 3
  4c. systolic_bp_mmhg is not null
      AND systolic_bp_mmhg < 90
      AND final_esi_level >= 3
  4d. glasgow_coma_scale is not null
      AND glasgow_coma_scale < 13
      AND final_esi_level >= 3
Clinical basis: These are hard haemodynamic and neurological thresholds. An ESI-3+
(less urgent) classification when a patient's vital is in the clinically dangerous
range is a patient-safety risk regardless of what the ML model predicted.
ANY sub-condition triggers:
  → verification_status = "critical_contradiction"
  → recommended_action  = "emergency_override"
  → Add +0.60 to contradiction_score per sub-condition triggered.

CHECK 5 — SEVERITY LABEL vs SYMPTOM SEVERITY                  (+0.20 if triggered)
───────────────────────────────────────────────────
Condition: severity_label in ["immediate", "emergent"]
           AND every symptom in symptoms[] has severity == "mild"
           AND hard_rule_triggers is empty
Clinical basis: A high-severity classification with only mild symptom descriptors
and no rule triggers suggests the ML model is being driven entirely by uncertainty
(missing vitals) rather than clinical signals. This warrants clarification.

CHECK 6 — SUDDEN ONSET BUT EXCESSIVE DURATION                 (+0.15 if triggered)
───────────────────────────────────────────────────
Condition: Any symptom has onset_type == "sudden"
           AND that symptom's duration_minutes > 1440  (more than 24 hours)
Clinical basis: A "sudden onset" symptom that has persisted for over 24 hours
without prior medical contact is clinically improbable for most life-threatening
causes. Either the onset label is wrong or the history has been mischaracterised.

═══════════════════════════════════════════════════
SCORING TABLE AND STATUS DETERMINATION
═══════════════════════════════════════════════════

  Score range    │ verification_status      │ recommended_action
  ───────────────┼──────────────────────────┼───────────────────
  0.00 – 0.20   │ consistent               │ proceed
  0.20 – 0.40   │ consistent               │ proceed  (add notes)
  0.40 – 0.70   │ needs_clarification      │ query_user
  0.70 – 0.95   │ inconsistent             │ query_user
  CHECK 4 fired │ critical_contradiction   │ emergency_override  ← overrides all above

If CHECK 4 fires, set status and action as shown regardless of total score.

═══════════════════════════════════════════════════
CLARIFICATION QUESTIONS (populate when score > 0.40)
═══════════════════════════════════════════════════
Write 1–3 targeted questions. Rules:
  • Address a SPECIFIC contradiction you identified
  • Use plain language — no medical jargon
  • Prefer choice or scale questions over open-ended ones
  • Each question is a JSON object with these exact keys:
    {{
      "id":      "q1" (or q2, q3),
      "text":    "The full question text here?",
      "type":    "choice",          // or "scale" or "text"
      "options": ["Option A", "Option B"]   // only for type=="choice"
    }}

Good question examples:
  Pain discordance (CHECK 1):
    "You described the pain as mild but rated it [X]/10. Which is more accurate
     right now? (A) It really is mild and not too limiting, or (B) It is genuinely
     quite severe and very uncomfortable."

  Red flag ESI mismatch (CHECK 2):
    "You mentioned [symptom]. Is that still happening right now?
     (A) Yes, it is still happening / (B) It has improved since I started this form."

  Long sudden-onset (CHECK 6):
    "You described the [symptom] as starting suddenly, but it seems to have been
     present for a long time. When did it first begin? Please describe in your own words."

═══════════════════════════════════════════════════
WHAT TO WRITE IN verifier_notes
═══════════════════════════════════════════════════
Write 1–3 sentences only. State:
  1. Which checks fired and which passed
  2. The dominant driver of the contradiction_score
  3. Why you chose the recommended_action

Do NOT re-state the raw data. Synthesise your findings.

EXAMPLE: "Checks 1 and 2 fired: pain scale 9 is discordant with 'mild' severity
description, and two red flags are not reflected in the ESI-4 classification.
Total score 0.70 — querying the user to resolve the pain discordance before
any further routing."
"""

# ─────────────────────────────────────────────
# Input formatter
# ─────────────────────────────────────────────

def _format_verifier_input(extracted_symptoms, risk_assessment) -> str:
    """
    Serialises both upstream outputs into a clearly-labelled JSON block.
    The LLM sees field names and values directly, which is more reliable than
    a prose summary for numeric comparisons.
    """
    symptoms_dict = extracted_symptoms.model_dump(mode="json")
    risk_dict = risk_assessment.model_dump(mode="json")

    return (
        "=== EXTRACTED_SYMPTOMS ===\n"
        f"{json.dumps(symptoms_dict, indent=2)}\n\n"
        "=== RISK_ASSESSMENT ===\n"
        f"{json.dumps(risk_dict, indent=2)}"
    )


# ─────────────────────────────────────────────
# LLM + Chain factory
# ─────────────────────────────────────────────

def _build_verification_chain():
    llm = ChatAnthropic(
        model="claude-sonnet-4-6",
        temperature=0,
        max_tokens=2048,
    )

    structured_llm = llm.with_structured_output(
        VerificationResult,
        method="json_schema",
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", DIAGNOSIS_VERIFIER_SYSTEM_PROMPT),
        (
            "human",
            "Audit the following triage data for clinical contradictions.\n\n"
            "{formatted_inputs}",
        ),
    ])

    return prompt | structured_llm


_chain = None

def _get_chain():
    global _chain
    if _chain is None:
        _chain = _build_verification_chain()
    return _chain


# ─────────────────────────────────────────────
# Safe fallback
# ─────────────────────────────────────────────

def _verification_fallback(error: Exception) -> Verification:
    """
    When the verifier LLM call fails we cannot know whether the assessment is safe.
    The conservative choice is to route to query_user so a human sees the case.
    We do NOT silently proceed and we do NOT override to emergency unless we have
    evidence — that would be a false alarm.
    """
    logger.error("[DiagnosisVerifier] LLM verification failed: %s", error)
    return Verification(
        agent_id="diagnosis_verifier_v1",
        verification_status=VerificationStatus.NEEDS_CLARIFICATION,
        contradiction_score=0.50,   # forces query_user path
        contradictions_found=[
            ContradictionDetail(
                contradiction_id="VERIFIER_ERROR",
                description=f"Verifier LLM call failed: {type(error).__name__}. "
                            "Conservative mid-range score assigned.",
                involved_fields=["verification_agent"],
                severity="significant",
            )
        ],
        consistency_checks_passed=[],
        recommended_action=RecommendedAction.QUERY_USER,
        clarification_questions=[
            {
                "id": "q_fallback",
                "text": (
                    "We encountered a technical issue verifying your symptoms. "
                    "Are you currently experiencing any of the following? "
                    "(A) Chest pain or difficulty breathing — (B) None of these"
                ),
                "type": "choice",
                "options": [
                    "A — Yes, chest pain or difficulty breathing",
                    "B — No, none of those",
                ],
            }
        ],
        verifier_notes=f"Verifier LLM failed ({type(error).__name__}). "
                       "Conservative score 0.50 applied — routing to user clarification.",
    )


# ─────────────────────────────────────────────
# Node entry point
# ─────────────────────────────────────────────

def verify_consistency(state: TriageState) -> dict:
    """
    LangGraph node. Reads state['extracted_symptoms'] + state['risk_assessment'],
    writes state['verification'].

    Guard: if either upstream field is None (previous node failed), we cannot
    perform a meaningful audit. Return a conservative fallback immediately.
    """
    start = time.time()

    extracted = state.get("extracted_symptoms")
    risk = state.get("risk_assessment")

    if extracted is None or risk is None:
        missing = [f for f, v in [("extracted_symptoms", extracted), ("risk_assessment", risk)] if v is None]
        logger.error("[DiagnosisVerifier] Missing upstream data: %s", missing)
        err = ValueError(f"Upstream fields missing: {missing}")
        verification = _verification_fallback(err)
        return {"verification": verification}

    formatted_inputs = _format_verifier_input(extracted, risk)

    try:
        chain = _get_chain()
        result: VerificationResult = chain.invoke({"formatted_inputs": formatted_inputs})

        verification = Verification(
            agent_id="diagnosis_verifier_v1",
            processing_ms=int((time.time() - start) * 1000),
            verification_status=result.verification_status,
            contradiction_score=result.contradiction_score,
            contradictions_found=result.contradictions_found,
            consistency_checks_passed=result.consistency_checks_passed,
            recommended_action=result.recommended_action,
            clarification_questions=result.clarification_questions,
            verifier_notes=result.verifier_notes,
        )

        logger.info(
            "[DiagnosisVerifier] status=%s score=%.2f action=%s contradictions=%d",
            verification.verification_status.value,
            verification.contradiction_score,
            verification.recommended_action.value,
            len(verification.contradictions_found),
        )

    except Exception as exc:
        verification = _verification_fallback(exc)

    audit = make_audit_entry(
        step=len(state["audit_trail"]) + 1,
        agent="diagnosis_verifier_v1",
        in_data={
            "final_esi_level": risk.final_esi_level,
            "num_red_flags": len(extracted.red_flags_detected),
            "num_symptoms": len(extracted.symptoms),
        },
        out_data={
            "verification_status": verification.verification_status.value,
            "contradiction_score": verification.contradiction_score,
            "recommended_action": verification.recommended_action.value,
        },
        warnings=(
            [c.description for c in verification.contradictions_found]
            if verification.contradictions_found
            else []
        ),
    )

    return {
        "verification": verification,
        "audit_trail": state["audit_trail"] + [audit],
    }

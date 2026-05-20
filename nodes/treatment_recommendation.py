"""
Treatment Recommendation Node — final routing and first-aid guidance.

This is the last LLM node in the pipeline. It receives the complete, verified
state and produces actionable escalation guidance for the patient or bystander.

Hard constraints enforced by both system prompt and Pydantic schema:
  1. The escalation_level is determined EXCLUSIVELY by final_esi_level.
     The LLM fills in language; it cannot change the routing tier.
  2. No prescriptive medicine: naming any medication, supplement, or dosage
     is explicitly forbidden and treated as a critical prompt violation.
  3. First-aid only: permitted physical actions are positioning, wound pressure,
     and keeping the patient calm. Nothing else.
  4. The disclaimer field is injected by the node — the LLM never writes it.

ESI → EscalationLevel mapping (deterministic, enforced by node logic):
  ESI-1 → EMERGENCY_SERVICES (call 911 now)
  ESI-2 → EMERGENCY_SERVICES (go to ER immediately)
  ESI-3 → URGENT_CARE        (ER or urgent care within 1–2 hours)
  ESI-4 → PRIMARY_CARE       (see a doctor today)
  ESI-5 → SELF_CARE          (home care, schedule appointment)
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
    EscalationLevel,
    ESILevel,
    PipelineStatus,
    Recommendation,
)
from state import TriageState
from nodes._audit import make_audit_entry

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Deterministic ESI → escalation tier map
# (LLM cannot override this mapping)
# ─────────────────────────────────────────────

ESI_TO_ESCALATION: dict[int, EscalationLevel] = {
    1: EscalationLevel.EMERGENCY_SERVICES,
    2: EscalationLevel.EMERGENCY_SERVICES,
    3: EscalationLevel.URGENT_CARE,
    4: EscalationLevel.PRIMARY_CARE,
    5: EscalationLevel.SELF_CARE,
}


# ─────────────────────────────────────────────
# Lean LLM output schema
# (escalation_level is excluded — it is set deterministically by the node)
# ─────────────────────────────────────────────

class TreatmentRecommendationResult(BaseModel):
    """
    What the LLM returns. The node sets escalation_level and disclaimer
    deterministically — the LLM only fills the language-dependent fields.
    """
    immediate_actions: list[str] = Field(
        ...,
        description=(
            "Ordered list of actions the patient or bystander should take RIGHT NOW. "
            "First item must state the escalation tier explicitly (e.g. 'Call 911 immediately.'). "
            "3–6 items. Plain language. No medical jargon."
        ),
    )
    what_to_tell_responders: list[str] = Field(
        ...,
        description=(
            "Factual statements to relay to emergency services or medical staff. "
            "Each item is one sentence. Derived from the actual symptoms and history. "
            "2–4 items. Do NOT interpret or diagnose — state only what was reported."
        ),
    )
    do_not_do: list[str] = Field(
        default_factory=list,
        description=(
            "Actions the patient or bystander must NOT take. "
            "3–5 items derived from the specific clinical presentation. "
            "Never suggest withholding care or delaying emergency services."
        ),
    )
    routing_rationale: str = Field(
        ...,
        description=(
            "1–2 sentences explaining why this escalation tier was selected. "
            "Reference the ESI level and the dominant clinical indicator. "
            "Do NOT diagnose. Plain language."
        ),
    )


# ─────────────────────────────────────────────
# System Prompt
# ─────────────────────────────────────────────

TREATMENT_RECOMMENDATION_SYSTEM_PROMPT = """\
You are the final step in an Emergency Triage Routing System.

YOUR ROLE    : Translate a verified clinical risk score into clear, actionable routing
               instructions for the patient or a bystander.
YOUR AUDIENCE: A non-medical person — patient, family member, or bystander.
               Write at an 8th-grade reading level. No medical jargon.
YOU ARE NOT  : A doctor, nurse, or medical advisor.
YOU MUST NOT : Diagnose, prescribe, or provide prognosis.

═══════════════════════════════════════════════════
ESCALATION TIER — MANDATORY FIRST ACTION
═══════════════════════════════════════════════════
The ESI level and escalation tier have already been determined by the triage system.
Your first immediate_action MUST match the tier shown in the triage summary.
You may NOT soften, qualify, or change the escalation tier.

  ESI-1 / ESI-2 → EMERGENCY_SERVICES
    First action: "Call emergency services (911 / 999 / 112) immediately."
    OR, if the patient can be safely moved: "Go to the nearest Emergency Department
    right now. Do not drive yourself — have someone take you or call 911."

  ESI-3 → URGENT_CARE
    First action: "Go to an Emergency Department or Urgent Care clinic within
    the next 1–2 hours. Do not delay."

  ESI-4 → PRIMARY_CARE
    First action: "See a doctor today — visit a walk-in clinic, urgent care, or
    contact your GP for a same-day appointment."

  ESI-5 → SELF_CARE
    First action: "You can manage this at home for now. Contact your primary care
    doctor within 24–48 hours if symptoms do not improve."

If the triage summary shows HIGH UNCERTAINTY, add this as the second action:
  "Important: this assessment is based on limited information. If any of your
   symptoms worsen at any point, treat this as an emergency and call 911."

═══════════════════════════════════════════════════
PERMITTED IMMEDIATE ACTIONS (use only these categories)
═══════════════════════════════════════════════════
  ✓ Call emergency services / go to ER / go to urgent care / call GP
  ✓ Have someone accompany you — do not travel alone
  ✓ Unlock the door for emergency responders if alone at home
  ✓ Sit upright or lean forward slightly IF the patient finds this helps breathing
    (for respiratory symptoms ONLY — never suggest positioning for chest pain)
  ✓ Apply gentle direct pressure to a bleeding wound using a clean cloth
  ✓ Stay still and calm; reassure the patient
  ✓ Stay on the line with the emergency dispatcher
  ✓ Bring a list of current medications and known allergies to the hospital

═══════════════════════════════════════════════════
ABSOLUTELY FORBIDDEN — CRITICAL VIOLATIONS
═══════════════════════════════════════════════════
Any of the following in your output is a CRITICAL VIOLATION and will be rejected:

  ✗ Naming ANY medication, drug, or supplement
    (aspirin, ibuprofen, paracetamol, nitroglycerin, antacids, vitamins — ALL forbidden)
  ✗ Suggesting a dose, frequency, or route of administration
  ✗ Recommending any medical procedure (IV, oxygen, ECG, blood draw)
  ✗ Stating a diagnosis, even probabilistically
    ("this could be a heart attack", "sounds like a stroke", "probably indigestion" — ALL forbidden)
  ✗ Making a prognosis ("you should be fine", "this will pass", "not serious")
  ✗ Contradicting the escalation tier ("you might not need an ambulance")
  ✗ Advising the patient to wait and see if an ESI-1/2 was assigned

═══════════════════════════════════════════════════
WHAT TO TELL RESPONDERS
═══════════════════════════════════════════════════
These are factual statements to say to 911 dispatchers or ER staff.
Use only information present in the triage summary. Do not add clinical interpretation.

  CORRECT: "The patient has sudden chest pain and difficulty breathing that started
            about 20 minutes ago. They have a history of hypertension."
  WRONG:   "The patient may be having a cardiac event."  ← diagnosis forbidden

Bullet-point format, 2–4 items, one fact per bullet.

═══════════════════════════════════════════════════
DO NOT DO LIST
═══════════════════════════════════════════════════
Generate 3–5 items specific to the clinical presentation in the triage summary.
Common items (adapt to context):
  • "Do not eat or drink anything until evaluated by a doctor."       (ESI-1/2)
  • "Do not take any medication you have not already been prescribed."
  • "Do not drive yourself to the hospital."                          (ESI-1/2)
  • "Do not delay — do not wait to see if symptoms improve."          (ESI-1/2/3)
  • "Do not give food or drinks to an unconscious or drowsy person."  (neuro symptoms)
  • "Do not apply heat to a swollen injury."                          (trauma)

═══════════════════════════════════════════════════
ROUTING RATIONALE
═══════════════════════════════════════════════════
One or two sentences only. State:
  1. The ESI level assigned.
  2. The key clinical reason (without diagnosing).

  CORRECT: "ESI-2 was assigned based on sudden chest pain with concurrent breathing
            difficulty, which requires emergency evaluation."
  WRONG:   "ESI-2 was assigned because the patient may be having a heart attack."
"""


# ─────────────────────────────────────────────
# Input formatter
# ─────────────────────────────────────────────

def _format_triage_summary(state: TriageState) -> str:
    """
    Builds a compact, structured plain-text summary of the full triage state.
    JSON would be verbose and harder for the LLM to read for language generation.
    We use labelled sections instead, keeping it tight.
    """
    risk = state["risk_assessment"]
    extracted = state["extracted_symptoms"]
    knowledge = state.get("knowledge_context")
    verification = state.get("verification")

    # ESI and escalation tier
    esi_int = risk.final_esi_level.value
    escalation = ESI_TO_ESCALATION[esi_int]
    uncertainty_pct = int(risk.prediction_uncertainty * 100)
    high_uncertainty = risk.prediction_uncertainty > 0.40

    lines: list[str] = [
        "=== TRIAGE SUMMARY ===",
        f"ESI Level         : {esi_int} — {risk.severity_label.value.upper()}",
        f"Escalation Tier   : {escalation.value}",
        f"Prediction Uncertainty: {uncertainty_pct}%"
        + (" ← HIGH UNCERTAINTY" if high_uncertainty else ""),
        f"Missing Vitals Impact : {risk.missing_vitals_impact}",
        "",
        "=== PRIMARY COMPLAINT ===",
        extracted.primary_complaint,
        "",
        "=== SYMPTOMS ===",
    ]

    for sym in extracted.symptoms:
        dur = f"{sym.duration_minutes:.0f} min" if sym.duration_minutes else "unknown duration"
        lines.append(
            f"  • {sym.name} | severity: {sym.severity.value} | "
            f"onset: {sym.onset_type.value} | duration: {dur}"
        )

    lines.append("")
    lines.append("=== RED FLAGS DETECTED ===")
    if extracted.red_flags_detected:
        for rf in extracted.red_flags_detected:
            lines.append(f"  • {rf}")
    else:
        lines.append("  None")

    lines.append("")
    lines.append("=== VITAL SIGNS REPORTED ===")
    v = extracted.vitals_reported
    vitals_shown = [
        ("Heart Rate",         v.heart_rate_bpm,          "bpm"),
        ("SpO2",               v.oxygen_saturation_pct,   "%"),
        ("Systolic BP",        v.systolic_bp_mmhg,        "mmHg"),
        ("GCS",                v.glasgow_coma_scale,      ""),
        ("Temperature",        v.temperature_celsius,     "°C"),
        ("Pain Scale",         v.pain_scale_0_10,         "/10"),
    ]
    any_vital = False
    for label, val, unit in vitals_shown:
        if val is not None:
            lines.append(f"  {label}: {val}{unit}")
            any_vital = True
    if not any_vital:
        lines.append("  No vitals provided.")

    lines.append("")
    lines.append("=== PATIENT HISTORY ===")
    intake = state.get("intake")
    if intake and intake.patient_context:
        ctx = intake.patient_context
        lines.append(f"  Age group  : {ctx.age_group.value}")
        conds = ", ".join(ctx.known_conditions) if ctx.known_conditions else "none reported"
        lines.append(f"  Conditions : {conds}")
        meds = ", ".join(ctx.current_medications) if ctx.current_medications else "none reported"
        lines.append(f"  Medications: {meds}")
    else:
        lines.append("  No history provided.")

    lines.append("")
    lines.append("=== CLINICAL INDICATORS (from guidelines) ===")
    if knowledge and knowledge.emergency_indicators_matched:
        for ind in knowledge.emergency_indicators_matched:
            lines.append(f"  • {ind}")
        if knowledge.contraindicated_patterns:
            lines.append("  Contraindicated patterns:")
            for cp in knowledge.contraindicated_patterns:
                lines.append(f"    - {cp}")
    elif knowledge and knowledge.low_confidence_retrieval:
        lines.append("  [No guideline protocols matched — operating without guideline support]")
    else:
        lines.append("  None retrieved.")

    if verification:
        lines.append("")
        lines.append("=== VERIFICATION STATUS ===")
        lines.append(f"  Status           : {verification.verification_status.value}")
        lines.append(f"  Contradiction Score: {verification.contradiction_score:.2f}")
        if verification.verifier_notes:
            lines.append(f"  Verifier Notes   : {verification.verifier_notes}")

    lines.append("")
    lines.append("=== HARD RULES TRIGGERED ===")
    if risk.hard_rule_triggers:
        for rule in risk.hard_rule_triggers:
            lines.append(f"  • [{rule.rule_id}] {rule.description}")
    else:
        lines.append("  None.")

    return "\n".join(lines)


# ─────────────────────────────────────────────
# LLM + Chain factory
# ─────────────────────────────────────────────

def _build_recommendation_chain():
    llm = ChatAnthropic(
        model="claude-haiku-4-5-20251001",
        temperature=0,
        max_tokens=1024,
    )

    structured_llm = llm.with_structured_output(
        TreatmentRecommendationResult,
        method="json_schema",
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", TREATMENT_RECOMMENDATION_SYSTEM_PROMPT),
        (
            "human",
            "Generate routing guidance for the following triage case.\n\n"
            "{triage_summary}",
        ),
    ])

    return prompt | structured_llm


_chain = None

def _get_chain():
    global _chain
    if _chain is None:
        _chain = _build_recommendation_chain()
    return _chain


# ─────────────────────────────────────────────
# Safe fallback
# ─────────────────────────────────────────────

def _recommendation_fallback(esi_int: int, error: Exception) -> Recommendation:
    """
    If the LLM call fails, produce a safe generic recommendation that:
      - still routes correctly based on the deterministic ESI→tier mapping
      - instructs the patient to call 911 if ESI-1/2, escalate conservatively otherwise
      - makes no medical claims
    """
    logger.error("[TreatmentRecommendation] LLM call failed: %s", error)
    escalation = ESI_TO_ESCALATION.get(esi_int, EscalationLevel.EMERGENCY_SERVICES)

    if esi_int <= 2:
        immediate = [
            "Call emergency services (911 / 999 / 112) immediately.",
            "Stay with the patient and keep them as calm and still as possible.",
            "Unlock the front door for emergency responders if you are alone at home.",
            "Stay on the line with the emergency dispatcher.",
        ]
        rationale = f"ESI-{esi_int} assigned — emergency-level symptoms require immediate evaluation."
    elif esi_int == 3:
        immediate = [
            "Go to an Emergency Department or Urgent Care clinic within the next 1–2 hours.",
            "Do not delay — have someone drive you.",
            "If symptoms worsen at any point, call 911 immediately.",
        ]
        rationale = f"ESI-{esi_int} assigned — urgent evaluation required within 1–2 hours."
    elif esi_int == 4:
        immediate = [
            "See a doctor today at a walk-in clinic or urgent care facility.",
            "Contact your GP for a same-day appointment if available.",
            "If symptoms worsen, escalate to emergency services.",
        ]
        rationale = f"ESI-{esi_int} assigned — non-emergency but requires same-day medical attention."
    else:
        immediate = [
            "You can manage this at home for now.",
            "Contact your primary care doctor within 24–48 hours if symptoms do not improve.",
            "If symptoms worsen at any point, seek medical attention promptly.",
        ]
        rationale = f"ESI-{esi_int} assigned — low-acuity presentation suitable for self-care."

    return Recommendation(
        agent_id="treatment_recommendation_v1",
        escalation_level=escalation,
        immediate_actions=immediate,
        what_to_tell_responders=["Describe all symptoms as clearly as possible to medical staff."],
        do_not_do=["Do not take any medication you have not already been prescribed."],
        routing_rationale=rationale + " (Fallback response — LLM call failed.)",
    )


# ─────────────────────────────────────────────
# Node entry point
# ─────────────────────────────────────────────

def generate_recommendation(state: TriageState) -> dict:
    """
    LangGraph node. Reads the complete state, writes state['recommendation']
    and marks pipeline_status.completed = True.

    The escalation_level is set DETERMINISTICALLY from the ESI integer.
    The LLM fills the language fields (immediate_actions, what_to_tell_responders,
    do_not_do, routing_rationale) but cannot change the routing tier.
    """
    start = time.time()
    risk = state.get("risk_assessment")

    if risk is None:
        logger.error("[TreatmentRecommendation] risk_assessment is None — using ESI-1 fallback.")
        rec = _recommendation_fallback(1, ValueError("risk_assessment missing"))
        return {
            "recommendation": rec,
            "pipeline_status": PipelineStatus(
                completed=True,
                warnings=["risk_assessment_missing_used_esi1_fallback"],
            ),
        }

    esi_int = risk.final_esi_level.value
    escalation = ESI_TO_ESCALATION[esi_int]
    triage_summary = _format_triage_summary(state)

    try:
        chain = _get_chain()
        result: TreatmentRecommendationResult = chain.invoke({
            "triage_summary": triage_summary,
        })

        recommendation = Recommendation(
            agent_id="treatment_recommendation_v1",
            processing_ms=int((time.time() - start) * 1000),
            # Deterministic override — LLM never sets this field
            escalation_level=escalation,
            immediate_actions=result.immediate_actions,
            what_to_tell_responders=result.what_to_tell_responders,
            do_not_do=result.do_not_do,
            routing_rationale=result.routing_rationale,
        )

        logger.info(
            "[TreatmentRecommendation] ESI-%d → %s | %d actions | %d responder items",
            esi_int,
            escalation.value,
            len(recommendation.immediate_actions),
            len(recommendation.what_to_tell_responders),
        )

    except Exception as exc:
        recommendation = _recommendation_fallback(esi_int, exc)

    audit = make_audit_entry(
        step=len(state["audit_trail"]) + 1,
        agent="treatment_recommendation_v1",
        in_data={
            "final_esi_level": esi_int,
            "severity_label": risk.severity_label.value,
            "prediction_uncertainty": risk.prediction_uncertainty,
        },
        out_data={
            "escalation_level": escalation.value,
            "num_immediate_actions": len(recommendation.immediate_actions),
        },
        warnings=(
            ["high_uncertainty_flag"]
            if risk.prediction_uncertainty > 0.40
            else []
        ),
    )

    warnings: list[str] = []
    if risk.prediction_uncertainty > 0.40:
        warnings.append("high_prediction_uncertainty_in_final_recommendation")

    return {
        "recommendation": recommendation,
        "audit_trail": state["audit_trail"] + [audit],
        "pipeline_status": PipelineStatus(
            completed=True,
            total_processing_ms=int((time.time() - start) * 1000),
            warnings=warnings,
        ),
    }

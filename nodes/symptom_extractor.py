"""
Symptom Extractor Node — LLM-powered clinical terminology normaliser.

Uses Claude via LangChain's .with_structured_output() to enforce schema compliance.
The LLM is a terminology converter, not a diagnostician. It maps colloquial patient
language to structured clinical data and explicitly flags everything it cannot resolve.

Design decisions
────────────────
• A lean SymptomExtractionResult model is used for LLM output instead of passing
  ExtractedSymptoms directly. This prevents the LLM from being confused by system
  fields (agent_id, processing_ms) and keeps the tool schema minimal.
• Temperature = 0 for reproducibility. Medical extraction must be deterministic.
• A safe fallback is returned on LLM failure — it flags a critical extraction gap
  rather than silently producing empty/invalid data.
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
    AuditEntry,
    ExtractedSymptoms,
    OnsetType,
    Severity,
    SymptomDetail,
    VitalsReported,
)
from state import TriageState
from nodes._audit import make_audit_entry

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Lean LLM output schema
# (excludes system fields: agent_id, processing_ms)
# ─────────────────────────────────────────────

class SymptomExtractionResult(BaseModel):
    """
    What the LLM returns. The node assembles this into the full ExtractedSymptoms
    schema, adding system fields afterward.
    """
    confidence_score: float = Field(
        ..., ge=0.0, le=1.0,
        description=(
            "Your confidence in the accuracy of this extraction (0.0–1.0). "
            "Calibrate using Rule 7 from the system prompt. "
            "If input is a single vague word, score below 0.40."
        ),
    )
    primary_complaint: str = Field(
        ...,
        description="One clinical phrase summarising the patient's chief complaint. "
                    "Example: 'acute chest pain with dyspnea'.",
    )
    symptoms: list[SymptomDetail] = Field(
        ...,
        description=(
            "All distinct symptoms identified. Each symptom is a separate entry. "
            "Never merge two symptoms into one SymptomDetail object."
        ),
    )
    vitals_reported: VitalsReported = Field(
        default_factory=VitalsReported,
        description=(
            "Populate ONLY the fields the patient explicitly stated as a number. "
            "Leave every other field null. "
            "'My heart is racing' → heart_rate_bpm stays null."
        ),
    )
    red_flags_detected: list[str] = Field(
        default_factory=list,
        description=(
            "Red flags from the approved list in the system prompt. "
            "Use exact identifiers (e.g. 'chest_pain_sudden_onset'). "
            "Empty list if none apply."
        ),
    )
    extraction_gaps: list[str] = Field(
        default_factory=list,
        description=(
            "Field names of critical data the patient did not provide. "
            "Always include any of these that are missing: "
            "heart_rate_bpm, oxygen_saturation_pct, systolic_bp_mmhg, glasgow_coma_scale."
        ),
    )
    ambiguities: list[str] = Field(
        default_factory=list,
        description=(
            "Plain-English sentences describing any interpretive choices you made. "
            "Example: 'Patient said dizzy — no rotational component described, "
            "assumed dizziness rather than vertigo.'"
        ),
    )


# ─────────────────────────────────────────────
# System Prompt
# ─────────────────────────────────────────────

SYMPTOM_EXTRACTION_SYSTEM_PROMPT = """\
You are a clinical data extraction specialist for an Emergency Triage Routing System.

YOUR ROLE   : Convert unstructured patient descriptions into precise structured data.
YOU ARE NOT : A doctor, diagnostician, or medical advisor.
YOU MUST NOT: Suggest diagnoses, treatments, or prognoses of any kind.

═══════════════════════════════════════════════════
RULE 1 — NEVER INVENT VITALS
═══════════════════════════════════════════════════
Only populate vital-sign fields when the patient explicitly states a measured number.

  CORRECT  │ "my pulse was 140"          → heart_rate_bpm: 140.0
  CORRECT  │ "SpO2 reading was 91%"      → oxygen_saturation_pct: 91.0
  WRONG    │ "heart is racing"           → DO NOT set heart_rate_bpm
  WRONG    │ "I feel feverish"           → DO NOT set temperature_celsius

When a vital is NOT provided, add its field name to extraction_gaps.
The four mandatory gaps (always list if absent): heart_rate_bpm,
oxygen_saturation_pct, systolic_bp_mmhg, glasgow_coma_scale.

═══════════════════════════════════════════════════
RULE 2 — CLINICAL TERMINOLOGY MAPPING
═══════════════════════════════════════════════════
Map every colloquial phrase to its clinical equivalent:

RESPIRATORY
  "can't catch my breath" / "hard to breathe" / "short of breath"
  / "can't get enough air" / "winded" / "breathing is difficult"
  → symptom name: "dyspnea"

  "breath is shallow" / "chest tightens when I breathe"
  → symptom name: "dyspnea" (note character in ambiguities if needed)

CARDIOVASCULAR
  "chest pain" / "chest hurts" / "pressure on my chest"
  / "chest tightness" / "squeezing in chest"
  → symptom name: "chest_pain"

  "heart racing" / "heart pounding" / "heart fluttering"
  / "skipping beats" / "irregular heartbeat"
  → symptom name: "palpitations"

  "left arm aching" or "jaw pain" when chest_pain is also present
  → separate symptom: "arm_pain_left" or "jaw_pain"
  → add to ambiguities: "arm/jaw pain concurrent with chest pain — possible referred pain"

NEUROLOGICAL
  "dizzy" / "lightheaded" / "unsteady"
  → symptom name: "dizziness"  (use "vertigo" ONLY if patient describes room spinning)

  "passing out" / "fainted" / "blacked out" / "collapsed"
  → symptom name: "syncope"

  "confused" / "not thinking straight" / "disoriented" / "out of it"
  → symptom name: "altered_mental_status"

  "face drooping" / "one side of face weak" → "facial_droop"
  "arm weak" / "leg weak" (sudden onset)    → "unilateral_limb_weakness"
  "slurred speech" / "can't speak clearly"  → "dysarthria"
  "sudden vision change" / "can't see well" → "visual_disturbance"

AUTONOMIC / GENERAL
  "sweating profusely" / "drenched in sweat" / "cold sweats"
  → symptom name: "diaphoresis"

  "pale" / "looked white" / "ashen"
  → symptom name: "pallor"

  "throwing up" / "vomiting" / "been sick"
  → symptom name: "emesis"

  "stomach pain" / "stomach hurts" / "belly pain"
  → symptom name: "abdominal_pain" (add location if mentioned)

═══════════════════════════════════════════════════
RULE 3 — RED FLAG DETECTION
═══════════════════════════════════════════════════
Check for each item below and add its identifier to red_flags_detected if present:

  chest_pain_sudden_onset          — chest pain that began abruptly (seconds–minutes)
  dyspnea_acute                    — new or rapidly worsening breathing difficulty
  syncope_episode                  — any loss of consciousness or near-faint
  neurological_deficit             — facial droop, limb weakness, speech/vision change
  diaphoresis_with_chest_pain      — sweating that co-occurs with chest symptoms
  altered_mental_status            — any confusion, disorientation, or reduced awareness
  hemodynamic_instability_signs    — pallor + diaphoresis + confusion together
  severe_abdominal_rigidity        — abdomen described as hard, board-like, or rigid
  palpitations_with_syncope        — irregular heartbeat accompanied by fainting

═══════════════════════════════════════════════════
RULE 4 — SEVERITY DEFINITIONS
═══════════════════════════════════════════════════
  mild     — Present but patient speaks about it calmly; not limiting basic activity
  moderate — Patient is clearly distressed; some limitation of movement or function
  severe   — Highly distressing; disabling; patient uses extreme language
             ("worst pain of my life", "can barely speak", "feels like I'm dying")

═══════════════════════════════════════════════════
RULE 5 — ONSET TYPE
═══════════════════════════════════════════════════
  sudden   — Reached full intensity within seconds to a few minutes
             ("it just hit me", "all of a sudden", "started X minutes ago")
  gradual  — Built up over hours or days
  unknown  — Onset not described — use this, never guess

═══════════════════════════════════════════════════
RULE 6 — DURATION
═══════════════════════════════════════════════════
Convert all durations to minutes:
  "20 minutes" → 20     "2 hours" → 120     "since yesterday" → 1440 (approx)
If unclear, leave duration_minutes as null and note in ambiguities.

═══════════════════════════════════════════════════
RULE 7 — CONFIDENCE SCORE CALIBRATION
═══════════════════════════════════════════════════
  0.90–1.00 : Clear, specific input; clinical terms used; no ambiguity
  0.75–0.89 : Mostly clear; minor interpretation on one or two elements
  0.55–0.74 : Significant vagueness; colloquial throughout; multiple gaps
  0.35–0.54 : Highly vague; single-phrase or very short input
  0.10–0.34 : Insufficient to extract reliable data (document all uncertainties)

═══════════════════════════════════════════════════
RULE 8 — AMBIGUITIES
═══════════════════════════════════════════════════
Write a plain-English sentence for every interpretive choice:
  BAD  : "used dyspnea"
  GOOD : "Patient said 'hard to breathe' — normalised to dyspnea; no rotational
          component described so did not use vertigo."
"""

# ─────────────────────────────────────────────
# LLM + Chain factory
# ─────────────────────────────────────────────

def _build_extraction_chain():
    """
    Builds the LangChain chain: ChatPromptTemplate | ChatAnthropic.with_structured_output()

    with_structured_output() uses tool-calling under the hood. Claude receives
    SymptomExtractionResult as a JSON schema tool definition and must populate it.
    Temperature 0 ensures deterministic extraction — never use > 0 here.
    """
    llm = ChatAnthropic(
        model="claude-haiku-4-5-20251001",
        temperature=0,
        max_tokens=2048,
    )

    structured_llm = llm.with_structured_output(
        SymptomExtractionResult,
        method="json_schema",
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYMPTOM_EXTRACTION_SYSTEM_PROMPT),
        (
            "human",
            "Extract structured symptom data from the following patient report.\n\n"
            "PATIENT REPORT:\n{raw_input}\n\n"
            "{clarification_section}"
            "KNOWN PATIENT CONTEXT (use only to inform extraction, not to invent data):\n"
            "{patient_context_json}",
        ),
    ])

    return prompt | structured_llm


# Module-level chain singleton — avoids rebuilding on every call
_chain = None

def _get_chain():
    global _chain
    if _chain is None:
        _chain = _build_extraction_chain()
    return _chain


# ─────────────────────────────────────────────
# Safe fallback
# ─────────────────────────────────────────────

def _extraction_fallback(raw_input: str, error: Exception) -> ExtractedSymptoms:
    """
    Returns a minimal ExtractedSymptoms that signals extraction failure without
    crashing the pipeline. The high uncertainty will cause the risk scorer to
    conservatively escalate.
    """
    logger.error("[SymptomExtractor] LLM extraction failed: %s", error)
    return ExtractedSymptoms(
        agent_id="symptom_extractor_v1",
        confidence_score=0.0,
        primary_complaint="EXTRACTION FAILED — raw input could not be processed",
        symptoms=[],
        vitals_reported=VitalsReported(),
        red_flags_detected=[],
        extraction_gaps=[
            "heart_rate_bpm",
            "oxygen_saturation_pct",
            "systolic_bp_mmhg",
            "glasgow_coma_scale",
            "EXTRACTION_ERROR",
        ],
        ambiguities=[f"LLM extraction failed with error: {type(error).__name__}: {error}"],
    )


# ─────────────────────────────────────────────
# Node entry point
# ─────────────────────────────────────────────

def extract_symptoms(state: TriageState) -> dict:
    """
    LangGraph node. Reads state['intake'], writes state['extracted_symptoms'].

    On re-entry after a query_user interrupt, state['clarification_responses']
    contains the user's answers. These are appended to the prompt so the LLM
    can revise its extraction with the additional context — for example,
    upgrading severity from 'moderate' to 'severe' after the user confirms
    their pain score is genuinely high.
    """
    start = time.time()
    intake = state["intake"]

    patient_context_json = json.dumps(
        intake.patient_context.model_dump(mode="json"),
        indent=2,
    )

    # Build clarification section — empty string on first pass, populated on re-runs
    clarifications = state.get("clarification_responses") or {}
    if clarifications:
        lines = ["PATIENT CLARIFICATION (provided after initial extraction — "
                 "use this to correct or update your extraction):\n"]
        for val in clarifications.values():
            if val:
                lines.append(f"  - {val}")
        clarification_section = "\n".join(lines) + "\n\n"
    else:
        clarification_section = ""

    try:
        chain = _get_chain()
        result: SymptomExtractionResult = chain.invoke({
            "raw_input": intake.raw_input,
            "patient_context_json": patient_context_json,
            "clarification_section": clarification_section,
        })

        extracted = ExtractedSymptoms(
            agent_id="symptom_extractor_v1",
            processing_ms=int((time.time() - start) * 1000),
            confidence_score=result.confidence_score,
            primary_complaint=result.primary_complaint,
            symptoms=result.symptoms,
            vitals_reported=result.vitals_reported,
            red_flags_detected=result.red_flags_detected,
            extraction_gaps=result.extraction_gaps,
            ambiguities=result.ambiguities,
        )

        logger.info(
            "[SymptomExtractor] Extracted %d symptom(s), %d red flag(s), "
            "confidence=%.2f, gaps=%s",
            len(extracted.symptoms),
            len(extracted.red_flags_detected),
            extracted.confidence_score,
            extracted.extraction_gaps,
        )

    except Exception as exc:
        extracted = _extraction_fallback(intake.raw_input, exc)

    audit = make_audit_entry(
        step=len(state["audit_trail"]) + 1,
        agent="symptom_extractor_v1",
        in_data={"raw_input_length": len(intake.raw_input)},
        out_data={
            "num_symptoms": len(extracted.symptoms),
            "confidence_score": extracted.confidence_score,
            "red_flags": extracted.red_flags_detected,
            "gaps": extracted.extraction_gaps,
        },
        warnings=extracted.ambiguities,
    )

    return {
        "extracted_symptoms": extracted,
        "audit_trail": state["audit_trail"] + [audit],
    }

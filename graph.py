"""
LangGraph graph definition for the Emergency Triage System.

Graph topology:

  [symptom_extractor]
         │
  [knowledge_retriever]
         │
  [risk_scorer] ◄──────────────────────────────────┐
         │                                          │
  [diagnosis_verifier]                              │
         │                                          │
    ┌────┴─────────────────┐                        │
    │          │           │                        │
 proceed   query_user  emergency_override            │
    │          │                                    │
    │    [query_user] ───────────────────────────────┘
    │          (interrupt — waits for human response,
    │           then re-enters at risk_scorer)
    │
  [treatment_recommendation]
         │
        END

  [emergency_override]
         │
        END
"""
from __future__ import annotations

import logging
import os
from typing import Literal

# Register our Pydantic models with LangGraph's msgpack checkpoint serializer.
# Without this, every graph resume emits a wall of "Deserializing unregistered
# type schemas.X" warnings. Must be set before MemorySaver is imported/used.
os.environ.setdefault("LANGGRAPH_ALLOWED_MSGPACK_MODULES", "schemas")

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from schemas import (
    EscalationLevel,
    PipelineStatus,
    Recommendation,
    RecommendedAction,
    VerificationStatus,
)
from state import TriageState

# Node implementations
from nodes.symptom_extractor import extract_symptoms
from nodes.diagnosis_verifier import verify_consistency
from nodes.knowledge_retriever import retrieve_guidelines
from nodes.treatment_recommendation import generate_recommendation

logger = logging.getLogger(__name__)

# A user who fails to clarify after this many attempts will be routed through
# with elevated uncertainty rather than blocked indefinitely.
MAX_CLARIFICATION_ATTEMPTS = 2


# ─────────────────────────────────────────────
# Nodes
# ─────────────────────────────────────────────

def symptom_extractor_node(state: TriageState) -> dict:
    """LLM-powered clinical terminology normaliser. See nodes/symptom_extractor.py."""
    logger.info("[SymptomExtractor] Processing raw input...")
    return extract_symptoms(state)


def knowledge_retriever_node(state: TriageState) -> dict:
    """Mocked RAG with keyword scoring and safety gate. See nodes/knowledge_retriever.py."""
    logger.info("[KnowledgeRetriever] Querying medical guidelines...")
    return retrieve_guidelines(state)


def risk_scorer_node(state: TriageState) -> dict:
    """
    Hybrid scorer: hard clinical rules → Random Forest → SHAP.
    Implemented fully in nodes/risk_scorer.py.
    """
    logger.info("[RiskScorer] Running hybrid scoring pipeline...")

    from nodes.risk_scorer import score_risk
    return score_risk(state)


def diagnosis_verifier_node(state: TriageState) -> dict:
    """Clinical consistency auditor (devil's advocate). See nodes/diagnosis_verifier.py."""
    logger.info("[DiagnosisVerifier] Checking clinical consistency...")
    return verify_consistency(state)


def query_user_node(state: TriageState) -> dict:
    """
    Interrupt node: surfaces targeted clarification questions to the user and
    suspends graph execution until a response arrives.

    The caller resumes the graph by invoking:
        graph.invoke(
            Command(resume={"clarification_responses": {...}}),
            config={"configurable": {"thread_id": session_id}}
        )

    After resumption, the graph re-enters at risk_scorer (not symptom_extractor)
    so that clarified data is re-scored without re-extracting unchanged symptoms.
    """
    logger.info("[QueryUser] Requesting clarification from user...")

    questions = []
    if state.get("verification") and state["verification"].clarification_questions:
        questions = state["verification"].clarification_questions

    # interrupt() suspends execution and surfaces the payload to the caller.
    responses = interrupt({
        "type": "clarification_required",
        "questions": questions,
        "timeout_action": "escalate_conservatively",
        "timeout_seconds": 30,
    })

    return {
        "clarification_responses": responses,
        "clarification_attempt": state.get("clarification_attempt", 0) + 1,
    }


def treatment_recommendation_node(state: TriageState) -> dict:
    """ESI-gated routing guidance with strict no-prescriptive-medicine constraint. See nodes/treatment_recommendation.py."""
    logger.info("[TreatmentRecommendation] Generating escalation guidance...")
    return generate_recommendation(state)


def emergency_override_node(state: TriageState) -> dict:
    """
    Critical safety path: activated when the Verifier detects a critical
    contradiction. Bypasses the Treatment Recommendation agent and emits
    an immediate emergency escalation regardless of the risk score.
    """
    logger.warning(
        "[EmergencyOverride] Critical contradiction — emitting immediate escalation."
    )

    override_rec = Recommendation(
        escalation_level=EscalationLevel.EMERGENCY_SERVICES,
        immediate_actions=[
            "Call emergency services (911 / 999 / 112) IMMEDIATELY.",
            "This system detected a critical inconsistency. Do not delay.",
            "Stay on the line with the emergency dispatcher.",
        ],
        what_to_tell_responders=[
            "Describe all symptoms clearly to the dispatcher.",
        ],
        do_not_do=[
            "Do not attempt to drive yourself.",
            "Do not take any unprescribed medication.",
        ],
        routing_rationale=(
            "EMERGENCY OVERRIDE: Diagnosis Verifier detected a critical clinical "
            "contradiction. Conservative escalation applied per safety protocol."
        ),
    )

    return {
        "recommendation": override_rec,
        "pipeline_status": PipelineStatus(
            completed=True,
            warnings=["emergency_override_triggered"],
        ),
    }


# ─────────────────────────────────────────────
# Conditional Routing
# ─────────────────────────────────────────────

def verifier_router(
    state: TriageState,
) -> Literal["proceed", "query_user", "emergency_override"]:
    """
    Routes the graph after diagnosis_verifier based on contradiction severity.

    Thresholds:
      score > 0.70  OR  status == CRITICAL_CONTRADICTION  →  emergency_override
      score > 0.40  AND  attempts < MAX_CLARIFICATION_ATTEMPTS  →  query_user
      everything else  →  proceed  (with warning if score is elevated)

    If the verifier node produced no output (agent failure), the system defaults
    to emergency_override — fail-safe, never fail-silent.
    """
    verification = state.get("verification")

    if verification is None:
        logger.error("[Router] Verifier produced no output — failing safe to emergency_override.")
        return "emergency_override"

    score = verification.contradiction_score
    status = verification.verification_status
    attempts = state.get("clarification_attempt", 0)

    if status == VerificationStatus.CRITICAL_CONTRADICTION or score > 0.70:
        logger.warning(f"[Router] Critical contradiction (score={score:.2f}) → emergency_override")
        return "emergency_override"

    if score > 0.40 and attempts < MAX_CLARIFICATION_ATTEMPTS:
        logger.info(f"[Router] Significant inconsistency (score={score:.2f}, attempt={attempts}) → query_user")
        return "query_user"

    if score > 0.40:
        # Max retries exhausted — proceed but flag it
        logger.warning(
            f"[Router] Unresolved inconsistency (score={score:.2f}) after "
            f"{attempts} clarification attempts — proceeding with elevated uncertainty."
        )

    return "proceed"


# ─────────────────────────────────────────────
# Graph Assembly
# ─────────────────────────────────────────────

def build_triage_graph() -> StateGraph:
    graph = StateGraph(TriageState)

    # Register all nodes
    graph.add_node("symptom_extractor",        symptom_extractor_node)
    graph.add_node("knowledge_retriever",       knowledge_retriever_node)
    graph.add_node("risk_scorer",              risk_scorer_node)
    graph.add_node("diagnosis_verifier",        diagnosis_verifier_node)
    graph.add_node("query_user",               query_user_node)
    graph.add_node("treatment_recommendation", treatment_recommendation_node)
    graph.add_node("emergency_override",        emergency_override_node)

    # Linear backbone
    graph.set_entry_point("symptom_extractor")
    graph.add_edge("symptom_extractor",  "knowledge_retriever")
    graph.add_edge("knowledge_retriever", "risk_scorer")
    graph.add_edge("risk_scorer",         "diagnosis_verifier")

    # Conditional fork at the verifier
    graph.add_conditional_edges(
        "diagnosis_verifier",
        verifier_router,
        {
            "proceed":            "treatment_recommendation",
            "query_user":         "query_user",
            "emergency_override": "emergency_override",
        },
    )

    # After clarification, re-enter at symptom_extractor (not risk_scorer).
    # The user's clarification text is in state["clarification_responses"] and
    # is appended to the extraction prompt so the LLM can revise severity,
    # onset type, and other fields before the scorer and verifier re-run.
    graph.add_edge("query_user", "symptom_extractor")

    # Terminal edges
    graph.add_edge("treatment_recommendation", END)
    graph.add_edge("emergency_override",       END)

    return graph


def compile_graph():
    """
    Compiles the graph with a MemorySaver checkpointer.

    MemorySaver is in-process and suitable for development / university use.
    For production replace with:
        from langgraph.checkpoint.postgres import PostgresSaver
        checkpointer = PostgresSaver.from_conn_string(DATABASE_URL)

    The interrupt() call inside query_user_node suspends execution automatically;
    no interrupt_before= argument is needed at compile time with LangGraph 0.2+.
    """
    graph = build_triage_graph()
    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


# ─────────────────────────────────────────────
# Quick smoke-test runner
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import pprint
    from state import initial_state

    logging.basicConfig(level=logging.INFO)

    app = compile_graph()
    state = initial_state(
        raw_input="Sudden chest pain and I can barely breathe, started 15 minutes ago.",
        patient_context={"known_conditions": ["hypertension"]},
    )

    config = {"configurable": {"thread_id": state["session"].id}}
    result = app.invoke(state, config=config)

    print("\n── Final Pipeline Status ──")
    pprint.pprint(result["pipeline_status"])
    print("\n── Risk Assessment ──")
    pprint.pprint(result["risk_assessment"])
    print("\n── Recommendation ──")
    pprint.pprint(result["recommendation"])

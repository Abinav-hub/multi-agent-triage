"""
Knowledge Retriever Node — Chroma RAG with keyword-mock fallback.

Runtime behaviour
─────────────────
On the first call the node attempts to load the Chroma vector store from
CHROMA_DB_PATH (default: ./chroma_db).

  • Chroma found  → real RAG using cosine similarity search.
  • Chroma absent → automatic fallback to the keyword overlap scorer.
    A one-time WARNING is logged telling the operator to run ingest_knowledge.py.

This means the pipeline works immediately out of the box, and the upgrade to
real RAG is achieved simply by running the ingestion script.

Input/output contract (unchanged)
──────────────────────────────────
  Input : state["extracted_symptoms"]  (ExtractedSymptoms)
  Output: {"knowledge_context": KnowledgeContext, "audit_trail": [...]}

Safety gate (unchanged)
────────────────────────
If the best similarity score is below LOW_CONFIDENCE_FLOOR (or if no result
clears MATCH_THRESHOLD), KnowledgeContext.low_confidence_retrieval is True.
Downstream nodes treat this as elevated uncertainty, not a hard failure.

Score mapping (Chroma cosine space)
────────────────────────────────────
Chroma stores the collection with hnsw:space="cosine".
similarity_search_with_score returns a *distance* (lower = better):
    cosine_distance ∈ [0, 2]  →  cosine_similarity = max(0, 1 − distance) ∈ [0, 1]
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Optional

from schemas import KnowledgeContext, RetrievedProtocol
from state import TriageState
from nodes._audit import make_audit_entry

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

CHROMA_DB_PATH      = os.getenv("CHROMA_DB_PATH", "./chroma_db")
EMBEDDING_PROVIDER  = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower()

# Cosine similarity thresholds (higher = more similar, range [0, 1])
MATCH_THRESHOLD      : float = 0.30   # drop results below this
LOW_CONFIDENCE_FLOOR : float = 0.55   # flag low_confidence if best is below this
TOP_K               : int   = 3       # max results to keep


# ─────────────────────────────────────────────
# Chroma loader (lazy, cached)
# ─────────────────────────────────────────────

_chroma_store = None      # None = not yet attempted; False = attempted, not found
_chroma_mode  = "pending" # "chroma" | "keyword_mock"


def _get_embeddings():
    """Return the embedding function that matches what was used during ingestion."""
    if EMBEDDING_PROVIDER == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model="text-embedding-3-small")
    else:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )


def _load_chroma_store():
    """
    Attempt to load the Chroma vector store once. Caches the result so
    subsequent calls are instant. Returns the store, or None on failure.
    """
    global _chroma_store, _chroma_mode

    if _chroma_mode != "pending":
        return _chroma_store  # already resolved (store or None)

    db_path = Path(CHROMA_DB_PATH)
    if not db_path.exists():
        logger.warning(
            "[KnowledgeRetriever] Chroma DB not found at '%s'. "
            "Run `python ingest_knowledge.py` to build it. "
            "Falling back to keyword mock.",
            CHROMA_DB_PATH,
        )
        _chroma_store = None
        _chroma_mode  = "keyword_mock"
        return None

    try:
        try:
            from langchain_chroma import Chroma
        except ImportError:
            from langchain_community.vectorstores import Chroma
        embeddings = _get_embeddings()
        store = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings,
        )
        count = store._collection.count()
        logger.info(
            "[KnowledgeRetriever] Chroma DB loaded from '%s' (%d vectors, provider=%s).",
            CHROMA_DB_PATH, count, EMBEDDING_PROVIDER,
        )
        _chroma_store = store
        _chroma_mode  = "chroma"
        return store

    except Exception as exc:
        logger.warning(
            "[KnowledgeRetriever] Failed to load Chroma (%s). "
            "Falling back to keyword mock.",
            exc,
        )
        _chroma_store = None
        _chroma_mode  = "keyword_mock"
        return None


# ─────────────────────────────────────────────
# RAG retrieval (Chroma path)
# ─────────────────────────────────────────────

def _build_chroma_query(extracted_symptoms) -> str:
    """Construct a natural language query for the embedding model."""
    parts = [extracted_symptoms.primary_complaint]

    if extracted_symptoms.symptoms:
        sym_parts = []
        for s in extracted_symptoms.symptoms:
            sev   = s.severity.value   if hasattr(s.severity,    "value") else str(s.severity)
            onset = s.onset_type.value if hasattr(s.onset_type,  "value") else str(s.onset_type)
            sym_parts.append(f"{s.name} ({sev}, {onset} onset)")
        parts.append("Symptoms: " + ", ".join(sym_parts))

    if extracted_symptoms.red_flags_detected:
        parts.append("Red flags: " + ", ".join(extracted_symptoms.red_flags_detected))

    return ". ".join(parts)


def _chroma_retrieve(
    extracted_symptoms,
    store,
) -> tuple[list[RetrievedProtocol], list[str], list[str], float]:
    """
    Query Chroma and return (retrieved_protocols, indicators, contraindications, best_score).

    Deduplicates by protocol_id — only the highest-scoring chunk per protocol is kept.
    """
    query = _build_chroma_query(extracted_symptoms)
    logger.debug("[KnowledgeRetriever] Chroma query: %s", query)

    # Fetch more candidates than TOP_K to account for duplicates
    raw_results = store.similarity_search_with_score(query, k=TOP_K * 3)

    # Convert Chroma cosine distance → similarity and deduplicate by protocol_id
    best_per_protocol: dict[str, tuple[float, object]] = {}
    for doc, distance in raw_results:
        similarity = max(0.0, 1.0 - distance)
        if similarity < MATCH_THRESHOLD:
            continue
        pid = doc.metadata.get("protocol_id", f"UNKNOWN_{id(doc)}")
        if pid not in best_per_protocol or similarity > best_per_protocol[pid][0]:
            best_per_protocol[pid] = (similarity, doc)

    # Sort descending and cap at TOP_K
    ranked = sorted(best_per_protocol.values(), key=lambda x: x[0], reverse=True)[:TOP_K]

    if not ranked:
        return [], [], [], 0.0

    best_score = ranked[0][0]
    retrieved: list[RetrievedProtocol] = []
    all_indicators: list[str] = []
    all_contraindications: list[str] = []

    for similarity, doc in ranked:
        meta = doc.metadata

        # Recover list fields from comma-separated strings stored in Chroma metadata
        indicators_raw = meta.get("emergency_indicators", "")
        indicators = [i.strip() for i in indicators_raw.split(",") if i.strip()]

        contra_raw = meta.get("contraindicated_patterns", "")
        contras = [c.strip() for c in contra_raw.split(",") if c.strip()]

        retrieved.append(
            RetrievedProtocol(
                source=meta.get("source", "UNKNOWN"),
                source_tier=int(meta.get("source_tier", 1)),
                guideline_year=int(meta.get("guideline_year", 2022)),
                protocol_id=meta.get("protocol_id", "UNKNOWN"),
                relevant_excerpt=doc.page_content[:600],
                similarity_score=round(similarity, 4),
            )
        )
        all_indicators.extend(indicators)
        all_contraindications.extend(contras)

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique_indicators = [i for i in all_indicators if not (i in seen or seen.add(i))]  # type: ignore[func-returns-value]
    unique_contras = list(set(all_contraindications))

    return retrieved, unique_indicators, unique_contras, best_score


# ─────────────────────────────────────────────
# Keyword mock (fallback path — unchanged logic)
# ─────────────────────────────────────────────

MOCK_PROTOCOLS: dict[str, dict] = {
    "PROTO_CARDIAC_CHEST_PAIN": {
        "protocol_id": "PROTO_CARDIAC_CHEST_PAIN",
        "source": "ESI_v4",
        "source_tier": 1,
        "guideline_year": 2022,
        "title": "Chest Pain — Possible Cardiac Aetiology",
        "relevant_excerpt": (
            "Adults presenting with chest pain of sudden onset, particularly with "
            "radiation to the left arm or jaw, diaphoresis, nausea, or concurrent "
            "dyspnea, should be classified ESI-1 or ESI-2. ACS cannot be excluded "
            "without a 12-lead ECG and serial troponin measurements."
        ),
        "symptom_keywords": {
            "chest_pain", "palpitations", "diaphoresis", "jaw_pain",
            "arm_pain_left", "pallor", "emesis", "syncope", "dizziness",
        },
        "red_flag_keywords": {
            "chest_pain_sudden_onset", "diaphoresis_with_chest_pain",
            "palpitations_with_syncope", "hemodynamic_instability_signs",
        },
        "complaint_tokens": {
            "chest", "pain", "pressure", "tightness", "squeeze", "heart",
            "cardiac", "hurts", "ache", "burning", "heaviness", "pounding",
        },
        "emergency_indicators": [
            "acute_coronary_syndrome_pattern",
            "cardiac_arrhythmia_possible",
            "haemodynamic_compromise_risk",
        ],
        "contraindicated_patterns": [],
    },
    "PROTO_RESPIRATORY_DISTRESS": {
        "protocol_id": "PROTO_RESPIRATORY_DISTRESS",
        "source": "WHO_Emergency_Guidelines_2023",
        "source_tier": 1,
        "guideline_year": 2023,
        "title": "Acute Respiratory Distress — Dyspnea and Hypoxia",
        "relevant_excerpt": (
            "Acute dyspnea with SpO2 < 94%, respiratory rate > 20/min, or use of "
            "accessory muscles warrants immediate assessment. Differential includes "
            "tension pneumothorax, pulmonary embolism, acute severe asthma, and "
            "acute pulmonary oedema."
        ),
        "symptom_keywords": {
            "dyspnea", "chest_pain", "cyanosis", "stridor", "wheezing",
            "cough", "respiratory_distress", "altered_mental_status",
        },
        "red_flag_keywords": {
            "dyspnea_acute", "hemodynamic_instability_signs",
            "altered_mental_status", "chest_pain_sudden_onset",
        },
        "complaint_tokens": {
            "breath", "breathe", "breathing", "air", "lung", "respiratory",
            "asthma", "wheeze", "oxygen", "suffocating", "choking",
            "gasping", "inhale", "exhale",
        },
        "emergency_indicators": [
            "acute_respiratory_failure_risk",
            "pulmonary_embolism_pattern",
            "tension_pneumothorax_possible",
            "acute_severe_asthma_pattern",
        ],
        "contraindicated_patterns": [],
    },
    "PROTO_NEUROLOGICAL_EMERGENCY": {
        "protocol_id": "PROTO_NEUROLOGICAL_EMERGENCY",
        "source": "ESI_v4",
        "source_tier": 1,
        "guideline_year": 2022,
        "title": "Neurological Emergency — Stroke / Altered Consciousness",
        "relevant_excerpt": (
            "Sudden onset of facial droop, unilateral weakness, speech difficulty, or "
            "vision changes (FAST criteria) requires immediate emergency response. "
            "Time-to-reperfusion is the primary determinant of outcome in ischaemic stroke."
        ),
        "symptom_keywords": {
            "facial_droop", "unilateral_limb_weakness", "dysarthria",
            "visual_disturbance", "altered_mental_status", "syncope",
            "dizziness", "headache", "confusion", "vertigo",
        },
        "red_flag_keywords": {
            "neurological_deficit", "altered_mental_status",
            "syncope_episode", "hemodynamic_instability_signs",
        },
        "complaint_tokens": {
            "face", "drooping", "weak", "speech", "vision", "stroke",
            "dizzy", "confused", "consciousness", "numb", "tingling",
            "headache", "slurred", "blind", "seizure",
        },
        "emergency_indicators": [
            "acute_stroke_pattern",
            "transient_ischaemic_attack_possible",
            "raised_intracranial_pressure_possible",
            "todd_paresis_possible",
        ],
        "contraindicated_patterns": [
            "do_not_give_food_or_drink_if_stroke_suspected",
        ],
    },
    "PROTO_MINOR_TRAUMA": {
        "protocol_id": "PROTO_MINOR_TRAUMA",
        "source": "ESI_v4",
        "source_tier": 1,
        "guideline_year": 2022,
        "title": "Minor Trauma and Low-Acuity Presentations",
        "relevant_excerpt": (
            "Patients with isolated minor injuries — superficial lacerations, "
            "contusions, soft-tissue sprains — without haemodynamic compromise, "
            "neurological involvement, or significant mechanism of injury may be "
            "triaged ESI-4 or ESI-5."
        ),
        "symptom_keywords": {
            "laceration", "abrasion", "sprain", "contusion", "bruising",
            "rash", "swelling", "mild_pain",
        },
        "red_flag_keywords": set(),
        "complaint_tokens": {
            "cut", "bruise", "fall", "sprain", "twist", "minor", "small",
            "rash", "scratch", "bump", "sore", "ache", "hurt",
        },
        "emergency_indicators": ["low_acuity_presentation"],
        "contraindicated_patterns": [],
    },
}

_MOCK_MATCH_THRESHOLD   : float = 0.15
_MOCK_LOW_CONF_FLOOR    : float = 0.30
_MOCK_TOP_K             : int   = 2


def _score_mock_protocol(proto: dict, search_terms: dict) -> float:
    sym_hit   = len(search_terms["symptom_names"] & proto["symptom_keywords"])
    flag_hit  = len(search_terms["red_flags"]     & proto["red_flag_keywords"])
    token_hit = len(search_terms["complaint_tokens"] & proto["complaint_tokens"])
    raw = sym_hit * 2.0 + flag_hit * 3.0 + token_hit * 0.5
    max_possible = (
        len(proto["symptom_keywords"])  * 2.0 +
        len(proto["red_flag_keywords"]) * 3.0 +
        len(proto["complaint_tokens"])  * 0.5
    )
    return raw / max_possible if max_possible > 0 else 0.0


def _mock_retrieve(
    extracted_symptoms,
) -> tuple[list[RetrievedProtocol], list[str], list[str], float]:
    """Keyword overlap retrieval. Mirrors original implementation."""
    sym_names = {s.name.lower() for s in extracted_symptoms.symptoms}
    red_flags = set(extracted_symptoms.red_flags_detected)
    raw_tokens = extracted_symptoms.primary_complaint.lower().split()
    tokens = {t.strip(".,;:!?()") for t in raw_tokens}
    search_terms = {"symptom_names": sym_names, "red_flags": red_flags, "complaint_tokens": tokens}

    scored = [
        (_score_mock_protocol(p, search_terms), p)
        for p in MOCK_PROTOCOLS.values()
    ]
    scored = [(s, p) for s, p in scored if s >= _MOCK_MATCH_THRESHOLD]
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:_MOCK_TOP_K]

    if not top:
        return [], [], [], 0.0

    best_score = top[0][0]
    retrieved: list[RetrievedProtocol] = []
    all_indicators: list[str] = []
    all_contras: list[str] = []

    for score, proto in top:
        retrieved.append(
            RetrievedProtocol(
                source=proto["source"],
                source_tier=proto["source_tier"],
                guideline_year=proto["guideline_year"],
                protocol_id=proto["protocol_id"],
                relevant_excerpt=proto["relevant_excerpt"],
                similarity_score=round(score, 4),
            )
        )
        all_indicators.extend(proto["emergency_indicators"])
        all_contras.extend(proto.get("contraindicated_patterns", []))

    seen: set[str] = set()
    unique_indicators = [i for i in all_indicators if not (i in seen or seen.add(i))]  # type: ignore[func-returns-value]
    unique_contras = list(set(all_contras))
    return retrieved, unique_indicators, unique_contras, best_score


# ─────────────────────────────────────────────
# Node entry point
# ─────────────────────────────────────────────

def retrieve_guidelines(state: TriageState) -> dict:
    """
    LangGraph node. Reads state['extracted_symptoms'], writes state['knowledge_context'].

    Automatically uses Chroma RAG if ./chroma_db exists; otherwise falls back to
    the keyword mock. The KnowledgeContext schema and safety gate are identical in
    both paths.
    """
    start = time.time()
    extracted = state.get("extracted_symptoms")

    if extracted is None:
        logger.error("[KnowledgeRetriever] extracted_symptoms is None — skipping retrieval.")
        context = KnowledgeContext(
            retrieval_confidence=0.0,
            low_confidence_retrieval=True,
            sources_queried=[],
            retrieved_protocols=[],
            emergency_indicators_matched=[],
        )
        return {"knowledge_context": context}

    # ── Dispatch to Chroma or mock ─────────────────────────
    store = _load_chroma_store()

    if store is not None:
        retrieved, indicators, contras, best_score = _chroma_retrieve(extracted, store)
        mode = "chroma"
        low_conf_floor = LOW_CONFIDENCE_FLOOR
        match_threshold = MATCH_THRESHOLD
    else:
        retrieved, indicators, contras, best_score = _mock_retrieve(extracted)
        mode = "keyword_mock"
        low_conf_floor = _MOCK_LOW_CONF_FLOOR
        match_threshold = _MOCK_MATCH_THRESHOLD

    low_confidence = best_score < low_conf_floor

    if not retrieved:
        logger.warning(
            "[KnowledgeRetriever] No protocols matched (mode=%s, best=%.2f, threshold=%.2f). "
            "Setting low_confidence_retrieval=True.",
            mode, best_score, match_threshold,
        )
    else:
        logger.info(
            "[KnowledgeRetriever] Matched %d protocol(s) via %s. best=%.3f low_conf=%s",
            len(retrieved), mode, best_score, low_confidence,
        )

    context = KnowledgeContext(
        agent_id="knowledge_retriever_v1",
        processing_ms=int((time.time() - start) * 1000),
        retrieval_confidence=round(best_score, 4),
        low_confidence_retrieval=low_confidence,
        sources_queried=list({p.source for p in retrieved}),
        retrieved_protocols=retrieved,
        emergency_indicators_matched=indicators,
        contraindicated_patterns=contras,
    )

    warnings: list[str] = []
    if low_confidence:
        warnings.append(
            f"low_confidence_retrieval ({mode}): best_score={best_score:.2f} — "
            "risk scorer operating without strong guideline support"
        )

    audit = make_audit_entry(
        step=len(state["audit_trail"]) + 1,
        agent="knowledge_retriever_v1",
        in_data={
            "num_symptoms": len(extracted.symptoms),
            "red_flags": extracted.red_flags_detected,
            "primary_complaint": extracted.primary_complaint,
            "retrieval_mode": mode,
        },
        out_data={
            "num_protocols_matched": len(retrieved),
            "best_score": best_score,
            "low_confidence": low_confidence,
            "indicators": indicators,
        },
        warnings=warnings,
    )

    return {
        "knowledge_context": context,
        "audit_trail": state["audit_trail"] + [audit],
    }

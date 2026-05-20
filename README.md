# Multi-Agent Emergency Triage System

A 5-agent LangGraph pipeline that triages patient symptoms using a hybrid ML + LLM architecture, Chroma RAG, and ESI v4 clinical guidelines.

> **Disclaimer:** This is a university research project. It is NOT a medical device and must NOT be used for clinical decision-making.

---

## Architecture

```
[Symptom Extractor]  →  LLM (Haiku) maps colloquial language to clinical terms
        ↓
[Knowledge Retriever] →  Chroma RAG retrieves relevant ESI v4 protocols
        ↓
[Risk Scorer]         →  Hard rules + Random Forest + SHAP explainability
        ↓
[Diagnosis Verifier]  →  LLM (Sonnet) audits for clinical contradictions
        ↓
    ┌───┴──────────────────────┐
    │           │              │
 proceed    query_user   emergency_override
    ↓           ↓
[Treatment Recommendation]  →  LLM (Haiku) generates ESI-gated guidance
```

The graph uses LangGraph's `interrupt()` for human-in-the-loop clarification. If the Verifier detects significant inconsistencies, the pipeline pauses and asks the patient targeted questions before re-scoring.

---

## Key Features

- **Hybrid Risk Scorer** — Deterministic hard rules (cannot be overridden) layered over a calibrated Random Forest, with SHAP feature attribution for explainability
- **Chroma RAG** — Real semantic retrieval against ESI v4 guidelines using `all-MiniLM-L6-v2` embeddings (no OpenAI key required)
- **Clinical Safety Gates** — Low-confidence retrieval flagging, uncertainty-aware ESI capping, and an emergency override path for critical contradictions
- **Interrupt Loop** — Targeted clarification questions surface to the user when the Verifier score exceeds threshold; answers feed back into re-extraction
- **Streamlit UI** — Live agent brain panel showing each node's output as it streams

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/Abinav-hub/multi-agent-triage.git
cd multi-agent-triage
pip install -r requirements.txt
```

### 2. Configure API key

```bash
cp .env.example .env
# Edit .env and add your Anthropic API key
```

`.env`:
```
ANTHROPIC_API_KEY=sk-ant-...
```

### 3. Train the ML model

```bash
python train_model.py
```

Generates `models/triage_rf_calibrated.joblib` from synthetic ESI-labelled data.

### 4. Build the vector store

```bash
python ingest_knowledge.py
```

Chunks `data/esi_guidelines.txt`, embeds with `all-MiniLM-L6-v2`, and persists to `./chroma_db`. Run once; subsequent pipeline runs load from cache.

---

## Running

**Streamlit UI (recommended):**
```bash
python -m streamlit run app.py
```

**CLI:**
```bash
python main.py
```

---

## Project Structure

```
├── schemas.py                  # All Pydantic v2 models
├── state.py                    # LangGraph TriageState TypedDict
├── graph.py                    # Graph topology and conditional routing
├── app.py                      # Streamlit web UI
├── main.py                     # Interactive CLI runner
├── train_model.py              # Synthetic data generation + RF training
├── ingest_knowledge.py         # Knowledge base ingestion → Chroma
├── data/
│   └── esi_guidelines.txt      # ESI v4 protocol corpus
├── nodes/
│   ├── symptom_extractor.py    # LLM: clinical terminology normaliser
│   ├── knowledge_retriever.py  # Chroma RAG (keyword mock fallback)
│   ├── risk_scorer.py          # Hard rules + Random Forest + SHAP
│   ├── diagnosis_verifier.py   # LLM: contradiction auditor
│   └── treatment_recommendation.py  # LLM: ESI-gated routing guidance
└── requirements.txt
```

---

## ESI Level Reference

| ESI | Label | Escalation | Example |
|-----|-------|------------|---------|
| 1 | Immediate | Emergency services | Chest pain + diaphoresis |
| 2 | Emergent | Emergency services | Severe dyspnea |
| 3 | Urgent | Urgent care / ER | Moderate abdominal pain |
| 4 | Less urgent | Primary care | Sprain, minor laceration |
| 5 | Non-urgent | Self-care | Common cold |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Orchestration | LangGraph 0.2+ |
| LLM | Anthropic Claude (Sonnet 4.6 / Haiku 4.5) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | Chroma (cosine similarity) |
| ML | scikit-learn · RandomForestClassifier · SHAP |
| Schema validation | Pydantic v2 |
| UI | Streamlit |

---

## Notes for Graders

- The `models/` and `chroma_db/` directories are excluded from the repo — run `train_model.py` and `ingest_knowledge.py` to regenerate them locally.
- `.env` is gitignored. Copy `.env.example` and add your own `ANTHROPIC_API_KEY`.
- The Knowledge Retriever automatically falls back to a keyword mock if `chroma_db/` is absent, so the pipeline runs end-to-end without ingestion (with lower retrieval quality).

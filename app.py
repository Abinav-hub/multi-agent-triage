"""
app.py — Streamlit web UI for the Emergency Triage System

Run with:
    streamlit run app.py

Layout
──────
  Left column  : Conversational chat (symptoms → clarification → recommendation)
  Right column : Live agent brain (structured outputs from each node)
  Sidebar      : Patient context + quick test cases + new conversation button

Interrupt handling
──────────────────
When the Diagnosis Verifier fires a query_user interrupt, the chat displays
the clarification question. The user's next message is passed back into the
graph via Command(resume=...) — exactly the same mechanism as the CLI.
"""
from __future__ import annotations

import os
import uuid
import warnings

# Suppress LangGraph / LangChain deprecation noise in the Streamlit terminal
warnings.filterwarnings("ignore", category=DeprecationWarning)
os.environ.setdefault("LANGGRAPH_ALLOWED_MSGPACK_MODULES", "schemas")

# Load .env before anything reads os.environ
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    pass

import streamlit as st

# ── Page config must be the very first Streamlit call ─────────────────────────
st.set_page_config(
    page_title="Emergency Triage System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

from langgraph.types import Command
from graph import compile_graph
from state import initial_state

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

NODE_LABELS: dict[str, str] = {
    "symptom_extractor":        "Symptom Extractor",
    "knowledge_retriever":      "Knowledge Retriever",
    "risk_scorer":              "Risk Scorer",
    "diagnosis_verifier":       "Diagnosis Verifier",
    "query_user":               "User Clarification",
    "treatment_recommendation": "Treatment Recommendation",
    "emergency_override":       "Emergency Override",
}

ESI_ICON: dict[int, str] = {1: "🔴", 2: "🟠", 3: "🟡", 4: "🟢", 5: "🟢"}


# ─────────────────────────────────────────────
# Cached resources
# ─────────────────────────────────────────────

@st.cache_resource(show_spinner="Compiling LangGraph pipeline…")
def get_app():
    return compile_graph()


# ─────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────

def _init_session() -> None:
    defaults: dict = {
        "messages":          [],    # list[dict[role, content]]
        "thread_id":         None,
        "config":            None,  # LangGraph config for current thread
        "interrupt_pending": False,
        "interrupt_payload": {},
        "agent_outputs":     {},    # node_name → state-update dict
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_session() -> None:
    st.session_state.messages          = []
    st.session_state.thread_id         = None
    st.session_state.config            = None
    st.session_state.interrupt_pending = False
    st.session_state.interrupt_payload = {}
    st.session_state.agent_outputs     = {}


# ─────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────

def _fmt_recommendation(rec, risk=None) -> str:
    """Convert a Recommendation (+ optional RiskAssessment) to chat Markdown."""
    lines: list[str] = []

    if risk:
        esi  = risk.final_esi_level.value
        icon = ESI_ICON.get(esi, "⚪")
        lines += [
            f"{icon} **ESI-{esi} — {risk.severity_label.value.upper()}**",
            f"**Escalation → `{rec.escalation_level.value.upper()}`**",
        ]
        if risk.prediction_uncertainty > 0.40:
            lines.append(
                f"> ⚠️ High uncertainty ({risk.prediction_uncertainty:.0%}) "
                "— assessment based on limited information."
            )
        lines.append("")

    lines.append("**Immediate actions:**")
    for i, action in enumerate(rec.immediate_actions, 1):
        lines.append(f"{i}. {action}")

    if rec.what_to_tell_responders:
        lines += ["", "**Tell responders:**"]
        for item in rec.what_to_tell_responders:
            lines.append(f"- {item}")

    if rec.do_not_do:
        lines += ["", "**Do NOT:**"]
        for item in rec.do_not_do:
            lines.append(f"- ❌ {item}")

    lines += [
        "",
        f"*{rec.routing_rationale}*",
        "",
        "---",
        f"*{rec.disclaimer}*",
    ]
    return "\n".join(lines)


def _fmt_interrupt(payload: dict) -> str:
    """Format an interrupt payload as a clarification request in Markdown."""
    questions = payload.get("questions", [])
    # Filter to questions that actually have text
    valid_qs  = [q for q in questions if q.get("text", "").strip()]

    if not valid_qs:
        return (
            "⚠️ **We need a bit more detail to assess your situation accurately.**\n\n"
            "Could you describe:\n"
            "- **How severe** is the discomfort right now, on a scale of 0–10?\n"
            "- Is it **getting worse**, staying the same, or improving?\n"
            "- Are you experiencing **chest pain, difficulty breathing, or dizziness**?\n\n"
            "*Your answer will help route you to the right level of care.*"
        )

    parts = ["⚠️ **The system detected an inconsistency and needs clarification:**", ""]
    for q in valid_qs:
        parts.append(q["text"])
        opts = q.get("options", [])
        if opts:
            for i, opt in enumerate(opts, 1):
                parts.append(f"  **[{i}]** {opt}")
        parts.append("")
    parts.append("*Type your answer or pick a number to continue.*")
    return "\n".join(parts)


def _patient_context() -> dict:
    """Read patient context from sidebar widgets."""
    conds = st.session_state.get("sb_conditions", "")
    meds  = st.session_state.get("sb_medications", "")
    return {
        "age_group":           st.session_state.get("sb_age_group", "adult"),
        "known_conditions":    [c.strip() for c in conds.split(",") if c.strip()],
        "current_medications": [m.strip() for m in meds.split(",") if m.strip()],
    }


# ─────────────────────────────────────────────
# Right column: Agent Brain
# ─────────────────────────────────────────────

def _render_agent_brain() -> None:
    """
    Render the live agent-brain panel from st.session_state.agent_outputs.
    Each section is an expander that appears only once its node has run.
    Expanded by default so the user can see results without clicking.
    """
    outputs = st.session_state.agent_outputs

    st.subheader("🧠 Agent Brain")

    if not outputs:
        st.caption("Agent outputs will appear here as the pipeline runs.")
        return

    # ── Symptom Extractor ────────────────────────────────────────────────
    if "symptom_extractor" in outputs:
        e = (outputs["symptom_extractor"] or {}).get("extracted_symptoms")
        with st.expander("🔍 Symptom Extractor", expanded=True):
            if e:
                c1, c2 = st.columns(2)
                c1.metric("Confidence", f"{e.confidence_score:.0%}")
                c2.metric("Symptoms found", len(e.symptoms))
                st.write(f"**Primary complaint:** {e.primary_complaint}")

                if e.symptoms:
                    st.write("**Extracted symptoms:**")
                    for s in e.symptoms:
                        dur = f"{s.duration_minutes:.0f} min" if s.duration_minutes else "?"
                        st.write(
                            f"- `{s.name}` — {s.severity.value}, "
                            f"{s.onset_type.value} onset, {dur}"
                        )

                if e.red_flags_detected:
                    st.warning("🚩 **Red flags:** " + ", ".join(e.red_flags_detected))
                else:
                    st.success("✅ No red flags detected")

                if e.extraction_gaps:
                    st.info("📋 Missing: " + ", ".join(e.extraction_gaps))
            else:
                st.error("Extraction failed — fallback activated.")

    # ── Knowledge Retriever ───────────────────────────────────────────────
    if "knowledge_retriever" in outputs:
        k = (outputs["knowledge_retriever"] or {}).get("knowledge_context")
        with st.expander("📚 Knowledge Retriever", expanded=True):
            if k:
                c1, c2 = st.columns(2)
                c1.metric("Protocols matched", len(k.retrieved_protocols))
                c2.metric("Retrieval confidence", f"{k.retrieval_confidence:.0%}")

                if k.low_confidence_retrieval:
                    st.warning("⚠️ Low confidence — no strong guideline match found")
                else:
                    st.success("✅ Guidelines retrieved")

                if k.emergency_indicators_matched:
                    st.write("**Clinical indicators:**")
                    for ind in k.emergency_indicators_matched:
                        st.write(f"- `{ind}`")

                for proto in k.retrieved_protocols:
                    with st.expander(f"📄 {proto.protocol_id}", expanded=False):
                        st.caption(f"{proto.source}  ·  {proto.guideline_year}")
                        st.write(proto.relevant_excerpt)
            else:
                st.caption("No guidelines retrieved.")

    # ── Risk Scorer ───────────────────────────────────────────────────────
    if "risk_scorer" in outputs:
        r = (outputs["risk_scorer"] or {}).get("risk_assessment")
        with st.expander("⚖️ Risk Scorer", expanded=True):
            if r:
                esi  = r.final_esi_level.value
                icon = ESI_ICON.get(esi, "⚪")

                c1, c2, c3 = st.columns(3)
                c1.metric("Final ESI", f"{icon} ESI-{esi}")
                c2.metric("Severity", r.severity_label.value.upper())
                c3.metric("Uncertainty", f"{r.prediction_uncertainty:.0%}")

                if r.hard_rule_triggers:
                    rules = ", ".join(t.rule_id for t in r.hard_rule_triggers)
                    st.error(f"🚨 Hard rule(s) fired: `{rules}`")

                if r.ml_assessment:
                    st.write("**ML class probabilities:**")
                    for label, prob in r.ml_assessment.class_probabilities.items():
                        esi_num = int(label.split("-")[1])
                        bar_icon = ESI_ICON.get(esi_num, "")
                        st.progress(float(prob), text=f"{bar_icon} {label}: {prob:.1%}")

                    if r.ml_assessment.top_shap_features:
                        st.write("**Top SHAP features:**")
                        for feat in r.ml_assessment.top_shap_features:
                            arrow = "▲" if feat.shap_value > 0 else "▼"
                            st.caption(
                                f"{arrow} `{feat.feature}` = {feat.feature_value:.2f}  "
                                f"(SHAP {feat.shap_value:+.4f})"
                            )

                if r.missing_vitals_impact == "critical":
                    st.warning("⚠️ Critical vitals missing — uncertainty is elevated")
            else:
                st.error("Risk scoring failed.")

    # ── Diagnosis Verifier ────────────────────────────────────────────────
    if "diagnosis_verifier" in outputs:
        v = (outputs["diagnosis_verifier"] or {}).get("verification")
        with st.expander("🔬 Diagnosis Verifier", expanded=True):
            if v:
                score  = v.contradiction_score
                status = v.verification_status.value

                c1, c2 = st.columns(2)
                c1.metric("Contradiction score", f"{score:.2f}")
                c2.metric("Status", status)

                if score <= 0.20:
                    st.success(f"✅ Consistent — proceeding")
                elif score <= 0.40:
                    st.info(f"ℹ️ Minor flags noted — proceeding with notes")
                elif score <= 0.70:
                    st.warning(f"⚠️ Inconsistency detected — clarification requested")
                else:
                    st.error(f"🚨 Critical contradiction — emergency override")

                if v.contradictions_found:
                    st.write("**Contradictions found:**")
                    for c in v.contradictions_found:
                        st.write(f"- `{c.contradiction_id}` ({c.severity}): {c.description}")

                if v.consistency_checks_passed:
                    with st.expander("Checks passed", expanded=False):
                        for chk in v.consistency_checks_passed:
                            st.caption(f"✓ {chk}")

                if v.verifier_notes:
                    st.caption(f"*{v.verifier_notes}*")
            else:
                st.error("Verification failed — conservative fallback applied.")

    # ── Recommendation (raw JSON reference) ──────────────────────────────
    node_key = next(
        (k for k in ("treatment_recommendation", "emergency_override") if k in outputs),
        None,
    )
    if node_key:
        rec = (outputs[node_key] or {}).get("recommendation")
        with st.expander("💊 Recommendation (raw JSON)", expanded=False):
            if rec:
                try:
                    st.json(rec.model_dump(mode="json"))
                except Exception:
                    st.write(rec)
            else:
                st.caption("No recommendation yet.")


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

def _render_sidebar() -> None:
    with st.sidebar:
        st.title("🏥 Triage System")
        st.caption("University project · NOT for clinical use")
        st.divider()

        st.subheader("Patient Context")
        st.selectbox("Age group", ["adult", "pediatric", "geriatric"], key="sb_age_group")
        st.text_input(
            "Known conditions",
            placeholder="e.g. hypertension, diabetes",
            key="sb_conditions",
        )
        st.text_input(
            "Current medications",
            placeholder="e.g. metformin, aspirin",
            key="sb_medications",
        )

        st.divider()
        if st.button("🔄 New Conversation", use_container_width=True):
            _reset_session()
            st.rerun()

        st.divider()
        st.caption("**Quick test cases**")

        if st.button("🔴 Test 1 — Clear emergency", use_container_width=True):
            st.session_state["_preset"] = (
                "I have sudden crushing chest pain that started 15 minutes ago. "
                "I can barely breathe and I am drenched in sweat."
            )
            st.session_state["sb_age_group"]  = "adult"
            st.session_state["sb_conditions"] = "hypertension"

        if st.button("🟡 Test 2 — Pain discordance", use_container_width=True):
            st.session_state["_preset"] = (
                "My chest feels a bit tight, pretty mild I think. "
                "But the pain is really bad, maybe 9 out of 10. "
                "Started about half an hour ago."
            )
            st.session_state["sb_conditions"] = ""

        if st.button("🟢 Test 3 — Minor papercut", use_container_width=True):
            st.session_state["_preset"] = (
                "I have a small papercut on my finger from opening an envelope. "
                "It stopped bleeding. I feel completely fine."
            )
            st.session_state["sb_conditions"] = ""


# ─────────────────────────────────────────────
# Main app
# ─────────────────────────────────────────────

def main() -> None:
    _init_session()
    _render_sidebar()

    left_col, right_col = st.columns([3, 2], gap="large")

    # ── Right column placeholder (updated live during streaming) ──────────
    right_placeholder = right_col.empty()
    with right_placeholder.container():
        _render_agent_brain()

    # ── Left column: chat ─────────────────────────────────────────────────
    with left_col:
        st.subheader("💬 Emergency Triage Chat")

        if not st.session_state.messages:
            with st.chat_message("assistant"):
                st.markdown(
                    "**Welcome.** Describe your symptoms in plain language and I will "
                    "assess the urgency and recommend next steps.\n\n"
                    "> ⚠️ This is a university project. "
                    "**In a real emergency, call 911 immediately.**"
                )

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Chat input — or use the sidebar preset button value
        preset = st.session_state.pop("_preset", None)
        prompt = st.chat_input("Describe your symptoms…") or preset

    # ── Nothing to process ────────────────────────────────────────────────
    if not prompt:
        return

    # ── Show user message immediately ─────────────────────────────────────
    with left_col:
        with st.chat_message("user"):
            st.markdown(prompt)

    st.session_state.messages.append({"role": "user", "content": prompt})

    # ── Build graph input ─────────────────────────────────────────────────
    app = get_app()

    if st.session_state.interrupt_pending:
        # Resume from interrupt: extract question ID from saved payload
        questions = st.session_state.interrupt_payload.get("questions", [])
        q_id      = questions[0].get("id", "q1") if questions else "q1"
        graph_input = Command(resume={q_id: prompt})
        config      = st.session_state.config
        st.session_state.interrupt_pending = False
    else:
        # Fresh triage session
        thread_id = str(uuid.uuid4())
        config    = {"configurable": {"thread_id": thread_id}}
        st.session_state.thread_id     = thread_id
        st.session_state.config        = config
        st.session_state.agent_outputs = {}
        graph_input = initial_state(prompt, _patient_context())

    # ── Stream the graph ───────────────────────────────────────────────────
    # The "thinking" placeholder inside the chat stream stays alive during
    # streaming and shows which node just completed. After st.rerun() it is
    # replaced by the proper assistant message rendered from session state.
    with left_col:
        with st.chat_message("assistant"):
            thinking = st.empty()
            thinking.markdown("⏳ *Running triage pipeline…*")

    interrupted = False

    for chunk in app.stream(graph_input, config, stream_mode="updates"):

        # ── Interrupt ──────────────────────────────────────────────────────
        if "__interrupt__" in chunk:
            interrupt_objects = chunk["__interrupt__"]
            payload = interrupt_objects[0].value if interrupt_objects else {}
            st.session_state.interrupt_pending = True
            st.session_state.interrupt_payload = payload
            interrupted = True
            break

        # ── Normal node completion ─────────────────────────────────────────
        node_name, updates = next(iter(chunk.items()))
        if node_name.startswith("__"):
            continue

        # Persist output in session state
        st.session_state.agent_outputs[node_name] = updates

        # Live-update the right column
        with right_placeholder.container():
            _render_agent_brain()

        # Update the status line in the chat
        label = NODE_LABELS.get(node_name, node_name)
        thinking.markdown(f"✓ *{label} complete…*")

    # ── Build final chat message ───────────────────────────────────────────
    if interrupted:
        final_md = _fmt_interrupt(st.session_state.interrupt_payload)
    else:
        final_state = app.get_state(config).values
        rec  = final_state.get("recommendation")
        risk = final_state.get("risk_assessment")
        final_md = (
            _fmt_recommendation(rec, risk)
            if rec
            else "⚠️ Pipeline completed but no recommendation was produced. Please try again."
        )

    # Update the thinking placeholder with the real response
    thinking.markdown(final_md)

    # Persist to session state so it survives rerun
    st.session_state.messages.append({"role": "assistant", "content": final_md})

    # Clean rerun: re-renders everything from session state
    st.rerun()


if __name__ == "__main__":
    main()

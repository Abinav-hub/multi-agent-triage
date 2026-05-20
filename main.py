#!/usr/bin/env python3
"""
Emergency Triage System — Interactive CLI Runner
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Usage:
    python main.py               ← run the interactive triage session
    python main.py --cases       ← print the three suggested test cases and exit

The script:
  1. Streams each graph node as it completes, printing a one-line summary.
  2. Detects the query_user interrupt (Diagnosis Verifier contradiction),
     prints clarification questions, collects stdin responses, and resumes.
  3. Pretty-prints the final risk_assessment and recommendation as JSON.

NOT for clinical use. University project only.
"""
from __future__ import annotations

import json
import os
import sys
import textwrap
import uuid
from pathlib import Path
from typing import Any, Optional

# ── enable ANSI colour codes on Windows ───────────────────────────────────────
if os.name == "nt":
    os.system("")

# ── load .env before anything else reads os.environ ───────────────────────────
# python-dotenv is optional: if not installed the script works as long as
# ANTHROPIC_API_KEY is set another way (export / PowerShell $env:).
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)   # populates os.environ; does not overwrite existing vars
except ImportError:
    pass                          # no .env support — rely on shell environment

from langgraph.types import Command

from graph import compile_graph
from state import initial_state


# ─────────────────────────────────────────────
# ANSI helpers
# ─────────────────────────────────────────────

RESET  = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
BLUE   = "\033[94m"
CYAN   = "\033[96m"

def _c(text: str, *codes: str) -> str:
    return "".join(codes) + str(text) + RESET

def bold(t: Any)   -> str: return _c(t, BOLD)
def dim(t: Any)    -> str: return _c(t, DIM)
def red(t: Any)    -> str: return _c(t, RED)
def green(t: Any)  -> str: return _c(t, GREEN)
def yellow(t: Any) -> str: return _c(t, YELLOW)
def cyan(t: Any)   -> str: return _c(t, CYAN)
def blue(t: Any)   -> str: return _c(t, BLUE)

W = 72   # terminal column width

def divider(ch: str = "─") -> str:
    return dim(ch * W)

def section_header(title: str, ch: str = "═") -> str:
    pad   = max(0, W - len(title) - 4)
    left  = pad // 2
    right = pad - left
    return bold(f"{ch * left}  {title}  {ch * right}")


# ─────────────────────────────────────────────
# Banner
# ─────────────────────────────────────────────

def print_banner() -> None:
    print()
    print(section_header("EMERGENCY TRIAGE SYSTEM", "═"))
    print(bold(cyan("     Multi-Agent LangGraph Pipeline  ·  Interactive CLI")))
    print(dim( "     University Project  ·  NOT for clinical use"))
    print(divider())
    print()


# ─────────────────────────────────────────────
# Per-node progress display
# ─────────────────────────────────────────────

_NODE_LABELS: dict[str, str] = {
    "symptom_extractor":        "Symptom Extractor",
    "knowledge_retriever":      "Knowledge Retriever",
    "risk_scorer":              "Risk Scorer",
    "diagnosis_verifier":       "Diagnosis Verifier",
    "query_user":               "User Clarification",
    "treatment_recommendation": "Treatment Recommendation",
    "emergency_override":       "Emergency Override",
}

def _label(node: str) -> str:
    return _NODE_LABELS.get(node, node)


def _node_summary(node: str, updates: dict) -> Optional[str]:
    """
    Extracts a one-line human-readable summary from a node's state-update dict.
    `updates` contains the Pydantic objects exactly as the node returned them.
    All attribute access is wrapped in try/except so a partial/failed node
    never crashes the display.
    """
    try:
        if node == "symptom_extractor":
            e = updates.get("extracted_symptoms")
            if e:
                flags = ", ".join(e.red_flags_detected) or "none"
                conf  = e.confidence_score
                conf_color = red if conf < 0.55 else (yellow if conf < 0.75 else green)
                return (
                    f"{len(e.symptoms)} symptom(s)  "
                    f"confidence={conf_color(f'{conf:.0%}')}  "
                    f"red_flags=[{cyan(flags)}]"
                )

        elif node == "knowledge_retriever":
            k = updates.get("knowledge_context")
            if k:
                low_tag = yellow("  ← LOW CONFIDENCE") if k.low_confidence_retrieval else ""
                return (
                    f"{len(k.retrieved_protocols)} protocol(s) matched  "
                    f"score={k.retrieval_confidence:.0%}{low_tag}"
                )

        elif node == "risk_scorer":
            r = updates.get("risk_assessment")
            if r:
                esi = r.final_esi_level.value
                label = r.severity_label.value.upper()
                esi_color = (red if esi <= 2 else yellow if esi == 3 else green)
                rules = len(r.hard_rule_triggers)
                rules_tag = (
                    f"  {red(f'rules={rules}')}" if rules
                    else f"  {dim('no hard rules fired')}"
                )
                return (
                    f"{esi_color(bold(f'ESI-{esi}'))} ({label})  "
                    f"uncertainty={r.prediction_uncertainty:.0%}"
                    f"{rules_tag}"
                )

        elif node == "diagnosis_verifier":
            v = updates.get("verification")
            if v:
                s = v.contradiction_score
                s_color = red if s > 0.70 else (yellow if s > 0.40 else green)
                return (
                    f"status={v.verification_status.value}  "
                    f"score={s_color(f'{s:.2f}')}  "
                    f"action={bold(v.recommended_action.value)}"
                )

        elif node == "query_user":
            attempt = updates.get("clarification_attempt", "?")
            resp    = updates.get("clarification_responses") or {}
            return f"response collected (attempt #{attempt})  keys={list(resp.keys())}"

        elif node == "treatment_recommendation":
            r = updates.get("recommendation")
            if r:
                return bold(f"escalation_level={r.escalation_level.value.upper()}")

        elif node == "emergency_override":
            return red("CRITICAL CONTRADICTION — emergency escalation applied")

    except Exception:
        pass

    return None


def _print_node_running(node: str) -> None:
    """Write 'Running [name]...' WITHOUT a newline so the next call can overwrite it."""
    label = _label(node)
    icon  = red("⚠") if node == "emergency_override" else cyan("▶")
    print(f"  {icon} {bold(label)} ...", end="", flush=True)


def _print_node_done(node: str, updates: dict) -> None:
    """Overwrite the running line with the completion summary."""
    summary  = _node_summary(node, updates)
    icon     = red("!") if node == "emergency_override" else green("✓")
    label    = bold(_label(node))
    suffix   = f": {summary}" if summary else ""
    # \r returns to column 0; trailing spaces wipe any leftover '...' characters
    print(f"\r  {icon} {label}{suffix}" + " " * 4)


# ─────────────────────────────────────────────
# Interrupt handler
# ─────────────────────────────────────────────

def handle_interrupt(payload: dict) -> dict:
    """
    Called when the Diagnosis Verifier issues a query_user interrupt.

    Displays the clarification questions that the verifier generated, collects
    answers via stdin, and returns a response dict keyed by question id.
    That dict is passed to Command(resume=...) to resume the graph.
    """
    print()
    print(divider("─"))
    print(f"  {yellow(bold('⚠  DIAGNOSIS VERIFIER — Clarification Required'))}")
    print(divider("─"))
    print(dim("  The system detected a potential inconsistency in your report."))
    print(dim("  Please answer the following to continue."))
    print()

    questions: list[dict] = payload.get("questions", [])
    if not questions:
        # Fallback: no structured questions were generated
        print(dim("  No specific questions available."))
        raw = input("  Please clarify in your own words: ").strip()
        print()
        return {"q_generic": raw or "(no response)"}

    responses: dict = {}

    for q in questions:
        qid   = q.get("id", f"q{len(responses) + 1}")
        qtext = q.get("text", "Please clarify.")
        qtype = q.get("type", "text")
        opts  = q.get("options", [])

        print(f"  {bold(qtext)}")

        if qtype == "choice" and opts:
            for i, opt in enumerate(opts, start=1):
                print(f"    {cyan(f'[{i}]')} {opt}")
            while True:
                raw = input("  Enter a number or type your answer: ").strip()
                if raw.isdigit() and 1 <= int(raw) <= len(opts):
                    responses[qid] = opts[int(raw) - 1]
                    break
                if raw:
                    responses[qid] = raw
                    break
                print(dim("  (Please provide an answer to continue.)"))

        elif qtype == "scale":
            lo = q.get("min", 0)
            hi = q.get("max", 10)
            while True:
                raw = input(f"  Enter a number ({lo}–{hi}): ").strip()
                try:
                    val = int(raw)
                    if lo <= val <= hi:
                        responses[qid] = val
                        break
                except ValueError:
                    pass
                print(dim(f"  (Please enter a number between {lo} and {hi}.)"))

        else:
            while True:
                raw = input("  Your answer: ").strip()
                if raw:
                    responses[qid] = raw
                    break
                print(dim("  (Please provide an answer to continue.)"))

        print()

    print(divider("─"))
    print(green("  ✓ Clarification received — resuming triage pipeline..."))
    return responses


# ─────────────────────────────────────────────
# Graph runner
# ─────────────────────────────────────────────

def run_triage(app, raw_input: str, patient_context: dict | None = None) -> dict:
    """
    Streams the compiled triage graph to completion.

    Loop structure
    ──────────────
    LangGraph's .stream() in "updates" mode emits one dict per node:
        {"node_name": {state_updates}}
    When query_user calls interrupt(), the stream instead emits:
        {"__interrupt__": (Interrupt(value=payload),)}
    and then stops.

    We detect the interrupt, collect the user's response, and restart the stream
    with Command(resume=response). LangGraph resumes from inside query_user,
    which returns the response to the caller (interrupt() returns it), and the
    graph continues from risk_scorer as wired in the graph edges.

    The while-loop allows up to MAX_CLARIFICATION_ATTEMPTS re-entries.
    After that, the verifier routes to 'proceed' with elevated uncertainty.
    """
    thread_id = str(uuid.uuid4())
    config    = {"configurable": {"thread_id": thread_id}}
    current   = initial_state(raw_input, patient_context)

    print()
    print(section_header("PIPELINE EXECUTION", "─"))
    print()

    pass_number = 0

    while True:
        pass_number += 1
        if pass_number > 1:
            print()
            print(dim(f"  ── Re-scoring with clarification (pass {pass_number}) ──"))
            print()

        interrupted = False

        for chunk in app.stream(current, config, stream_mode="updates"):

            # ── Interrupt: Diagnosis Verifier wants clarification ──────────
            if "__interrupt__" in chunk:
                interrupt_objects = chunk["__interrupt__"]
                payload = interrupt_objects[0].value if interrupt_objects else {}
                responses = handle_interrupt(payload)
                current   = Command(resume=responses)
                interrupted = True
                break   # exit this stream; outer while-loop will restart it

            # ── Normal node completion ─────────────────────────────────────
            node_name, updates = next(iter(chunk.items()))

            if node_name.startswith("__"):
                # Skip internal LangGraph metadata events (e.g., __start__)
                continue

            _print_node_running(node_name)
            _print_node_done(node_name, updates)

        if not interrupted:
            # Graph reached END — all done
            break

    print()
    print(dim(f"  Pipeline complete.  Thread: {thread_id[:8]}..."))
    print()

    return app.get_state(config).values


# ─────────────────────────────────────────────
# Final output formatter
# ─────────────────────────────────────────────

def _to_json(obj: Any) -> dict:
    """Safely convert a Pydantic model (or None) to a JSON-serialisable dict."""
    if obj is None:
        return {"error": "field is None — upstream node may have failed"}
    try:
        return obj.model_dump(mode="json")
    except Exception as exc:
        return {"error": f"serialisation failed: {exc}"}


def _wrap_print(text: str, prefix: str, indent: str) -> None:
    """Word-wrap `text` and print with a first-line prefix and subsequent indent."""
    lines = textwrap.wrap(text, width=W - len(indent) - 2)
    for i, line in enumerate(lines or [text]):
        print((prefix if i == 0 else indent) + line)


def print_final_output(final_state: dict) -> None:
    risk = final_state.get("risk_assessment")
    rec  = final_state.get("recommendation")
    ver  = final_state.get("verification")

    print(section_header("FINAL TRIAGE OUTCOME", "═"))

    # ── Quick summary bar ──────────────────────────────────────────────────
    print()
    if risk:
        esi      = risk.final_esi_level.value
        esi_fn   = red if esi <= 2 else (yellow if esi == 3 else green)
        unc_fn   = red if risk.prediction_uncertainty > 0.40 else dim
        print(f"  {bold('ESI Level')}       : {esi_fn(bold(f'ESI-{esi}'))} — {risk.severity_label.value.upper()}")
        if rec:
            tier_fn = red if rec.escalation_level.value == "emergency_services" else yellow
            print(f"  {bold('Escalation Tier')}: {tier_fn(bold(rec.escalation_level.value.upper()))}")
        print(f"  {bold('Uncertainty')}     : {unc_fn(f'{risk.prediction_uncertainty:.0%}')}")
        if risk.hard_rule_triggers:
            rule_ids = ", ".join(r.rule_id for r in risk.hard_rule_triggers)
            print(f"  {bold('Hard Rules Fired')}: {red(rule_ids)}")
        if ver:
            s_fn = red if ver.contradiction_score > 0.70 else (yellow if ver.contradiction_score > 0.40 else green)
            print(f"  {bold('Contradiction')}   : {s_fn(f'{ver.contradiction_score:.2f}')} ({ver.verification_status.value})")
    else:
        print(f"  {red('risk_assessment is None — pipeline did not complete successfully')}")

    # ── Recommendation (human-readable) ───────────────────────────────────
    if rec:
        print()
        print(divider())
        print(bold("  IMMEDIATE ACTIONS"))
        print(divider())
        for i, action in enumerate(rec.immediate_actions, start=1):
            _wrap_print(action, prefix=f"  {bold(str(i) + '.')} ", indent="      ")
        print()

        if rec.what_to_tell_responders:
            print(bold("  WHAT TO TELL RESPONDERS"))
            for item in rec.what_to_tell_responders:
                _wrap_print(item, prefix=f"  {cyan('•')} ", indent="    ")
            print()

        if rec.do_not_do:
            print(bold("  DO NOT:"))
            for item in rec.do_not_do:
                _wrap_print(item, prefix=f"  {red('✗')} ", indent="    ")
            print()

        print(dim(f"  Rationale : {rec.routing_rationale}"))
        print()
        print(dim(f"  Disclaimer: {rec.disclaimer}"))

    # ── JSON dumps ─────────────────────────────────────────────────────────
    print()
    print(section_header("RISK ASSESSMENT  (JSON)", "─"))
    print(json.dumps(_to_json(risk), indent=2, default=str))

    if ver:
        print()
        print(section_header("VERIFICATION  (JSON)", "─"))
        print(json.dumps(_to_json(ver), indent=2, default=str))

    print()
    print(section_header("RECOMMENDATION  (JSON)", "─"))
    rec_dict = _to_json(rec)
    rec_dict.pop("disclaimer", None)   # always the same boilerplate; skip in JSON
    print(json.dumps(rec_dict, indent=2, default=str))

    print()
    print(divider("═"))
    print()


# ─────────────────────────────────────────────
# Patient input collection
# ─────────────────────────────────────────────

def collect_patient_input() -> tuple[str, dict]:
    """
    Gathers the free-text symptom description and optional patient context.
    Returns (raw_input, patient_context_dict).
    """
    print(bold("  Describe Your Symptoms"))
    print(divider("─"))
    print(dim("  Type your symptoms in plain language. Be as specific as you can."))
    print()

    while True:
        raw = input("  Symptoms : ").strip()
        if raw:
            break
        print(dim("  (Please describe your symptoms to continue.)"))

    print()
    print(dim("  Optional context  ·  press Enter to skip any field"))
    print()

    age_raw = input("  Age group [adult] (pediatric / adult / geriatric) : ").strip().lower()
    age = age_raw if age_raw in ("pediatric", "adult", "geriatric") else "adult"

    cond_raw  = input("  Known conditions (comma-separated)               : ").strip()
    conds     = [c.strip() for c in cond_raw.split(",") if c.strip()]

    meds_raw  = input("  Current medications (comma-separated)            : ").strip()
    meds      = [m.strip() for m in meds_raw.split(",") if m.strip()]

    print()
    return raw, {
        "age_group":           age,
        "known_conditions":    conds,
        "current_medications": meds,
    }


# ─────────────────────────────────────────────
# Suggested test cases
# ─────────────────────────────────────────────

TEST_CASES = [
    {
        "id": 1,
        "label": "Clear Emergency — sudden chest pain + dyspnea",
        "expected_esi": "ESI-1 or ESI-2",
        "expected_escalation": "EMERGENCY_SERVICES",
        "expected_interrupt": False,
        "input": (
            "I have sudden crushing chest pain that started about 15 minutes ago. "
            "I can barely breathe and I'm drenched in sweat. "
            "The pain feels like something is squeezing my chest really hard."
        ),
        "patient_context": {
            "age_group":           "adult",
            "known_conditions":    ["hypertension"],
            "current_medications": [],
        },
        "why": (
            "Symptom Extractor should output: chest_pain (severe, sudden) + dyspnea + "
            "diaphoresis. Red flags: chest_pain_sudden_onset + diaphoresis_with_chest_pain. "
            "Hard rule RULE_CHEST_DYSPNEA_CONCURRENT fires → ESI floor = 2. "
            "No contradiction expected → no interrupt. "
            "Treatment → 'Call 911 immediately.'"
        ),
    },
    {
        "id": 2,
        "label": "Ambiguous case — pain-scale discordance (should trigger interrupt)",
        "expected_esi": "ESI-2 or ESI-3 (before clarification)",
        "expected_escalation": "EMERGENCY_SERVICES or URGENT_CARE",
        "expected_interrupt": True,
        "input": (
            "I have a bit of chest tightness, it's not that bad, kind of mild I think. "
            "But actually when I think about it the pain is really bad, maybe 9 out of 10. "
            "It started maybe half an hour ago."
        ),
        "patient_context": {
            "age_group":           "adult",
            "known_conditions":    [],
            "current_medications": [],
        },
        "why": (
            "Symptom Extractor should produce chest_pain with severity=mild but "
            "pain_scale_0_10=9. Diagnosis Verifier CHECK 1 fires: "
            "pain_scale >= 7 AND severity == 'mild' → contradiction_score += 0.30. "
            "With chest_pain_sudden_onset also flagged, score may reach ~0.40–0.55 "
            "→ recommended_action = query_user → graph interrupt. "
            "After user clarifies, pipeline rescores and routes correctly."
        ),
    },
    {
        "id": 3,
        "label": "Minor, low-risk issue — small papercut",
        "expected_esi": "ESI-4 or ESI-5",
        "expected_escalation": "SELF_CARE or PRIMARY_CARE",
        "expected_interrupt": False,
        "input": (
            "I got a small papercut on my right index finger from opening an envelope. "
            "It bled a tiny bit but has already stopped. "
            "I feel completely fine otherwise, no other symptoms at all."
        ),
        "patient_context": {
            "age_group":           "adult",
            "known_conditions":    [],
            "current_medications": [],
        },
        "why": (
            "Symptom Extractor should produce laceration/abrasion with severity=mild. "
            "No red flags. Knowledge retriever should match PROTO_MINOR_TRAUMA. "
            "No hard rules fire. ML predicts ESI-4 or ESI-5. "
            "Verifier finds no contradictions → proceed. "
            "Treatment → home care / see a doctor within 24-48 hours."
        ),
    },
]


def print_test_cases() -> None:
    print()
    print(section_header("SUGGESTED TEST CASES", "═"))
    print()
    for tc in TEST_CASES:
        flag = yellow("⚑ interrupt expected") if tc["expected_interrupt"] else green("✓ no interrupt expected")
        tc_id    = tc["id"]
        tc_label = tc["label"]
        print(f"  {bold(f'Test {tc_id}:')} {cyan(tc_label)}")
        print(f"  {flag}")
        print()
        print(bold("  Input to paste at the 'Symptoms:' prompt:"))
        print()
        # Print wrapped in a visual box
        wrapped = textwrap.wrap(tc["input"], width=W - 6)
        print(f"  ┌{'─' * (W - 4)}┐")
        for line in wrapped:
            pad = W - 6 - len(line)
            print(f"  │  {line}{' ' * pad}  │")
        print(f"  └{'─' * (W - 4)}┘")
        print()
        print(dim(f"  Patient context : {json.dumps(tc['patient_context'])}"))
        print(dim(f"  Expected ESI    : {tc['expected_esi']}"))
        print(dim(f"  Expected tier   : {tc['expected_escalation']}"))
        print()
        print(dim("  Why this case is useful:"))
        for line in textwrap.wrap(tc["why"], width=W - 4):
            print(dim(f"    {line}"))
        print()
        if tc["id"] < len(TEST_CASES):
            print(divider("·"))
            print()
    print(divider("═"))
    print()


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

_MODEL_PATH = Path("models/triage_rf_calibrated.joblib")


def _check_model() -> None:
    """
    Warn loudly if the trained RF model is missing.
    The pipeline continues — the Risk Scorer falls back to uniform probabilities
    and the uncertainty gate conservatively caps predictions at ESI-2.
    Running is still useful for testing the LLM nodes and graph routing.
    """
    if not _MODEL_PATH.exists():
        print(bold(yellow("  ⚠  No trained model found.")))
        print(dim(f"     Expected: {_MODEL_PATH}"))
        print()
        print(dim("     The Risk Scorer will use UNIFORM random probabilities."))
        print(dim("     ESI output will be UNRELIABLE until you train the model:"))
        print()
        print(f"       {bold('python train_model.py')}")
        print()
        print(dim("     Pipeline will still run — LLM nodes and graph routing are unaffected."))
        print()


def _check_env() -> None:
    """Fail fast with a clear message if the API key is missing."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        print(red("  ✗ ANTHROPIC_API_KEY is not set."))
        print()
        print(dim("  Set it before running:"))
        print()
        print(dim('    Windows PowerShell : $env:ANTHROPIC_API_KEY="sk-ant-..."'))
        print(dim('    Windows cmd        : set ANTHROPIC_API_KEY=sk-ant-...'))
        print(dim('    Linux / macOS      : export ANTHROPIC_API_KEY="sk-ant-..."'))
        print()
        print(dim("  Get a key at: https://console.anthropic.com/"))
        print()
        sys.exit(1)

    # Warn if the key looks obviously wrong (not a hard block)
    if not key.startswith("sk-ant-"):
        print(yellow("  ⚠  ANTHROPIC_API_KEY does not start with 'sk-ant-' — double-check it."))
        print()


def main() -> None:
    args = sys.argv[1:]

    print_banner()

    # ── --cases flag: print test cases and exit ────────────────────────────
    if "--cases" in args or "-c" in args:
        print_test_cases()
        return

    # ── Pre-flight: API key ────────────────────────────────────────────────
    _check_env()

    # ── Pre-flight: trained model ──────────────────────────────────────────
    _check_model()

    # ── Compile graph ──────────────────────────────────────────────────────
    print(dim("  Compiling LangGraph pipeline..."), end="", flush=True)
    try:
        app = compile_graph()
    except Exception as exc:
        print(f"\r  {red('✗ Failed to compile graph:')} {exc}")
        sys.exit(1)
    print(f"\r  {green('✓ Pipeline compiled and ready.')}          ")
    print()

    # ── Collect patient input ──────────────────────────────────────────────
    raw_input, patient_context = collect_patient_input()

    # ── Stream the graph ───────────────────────────────────────────────────
    try:
        final_state = run_triage(app, raw_input, patient_context)
    except KeyboardInterrupt:
        print()
        print(yellow("\n  Session cancelled by user (Ctrl+C)."))
        sys.exit(0)
    except Exception as exc:
        print(red(f"\n  PIPELINE ERROR: {exc}"))
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ── Pretty-print results ───────────────────────────────────────────────
    print_final_output(final_state)


if __name__ == "__main__":
    main()

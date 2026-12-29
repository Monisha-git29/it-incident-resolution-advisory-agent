"""Streamlit interface for the IT Incident Resolution Advisory Agent.

Invokes the LangGraph workflow in incident_graph.py (with MemorySaver
conversation memory, Python decision rules, FAISS RAG retrieval, and
Groq LLM integration).

Expected location: knowledge/src/app.py
Data: knowledge/data/
Knowledge document: knowledge/FINAL KNOWLEDGE SOURCE.docx
"""

from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

import streamlit as st

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from incident_graph import run_incident_turn
    from save_advisory_results import save_advisory_result
except Exception as exc:
    run_incident_turn = None
    save_advisory_result = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


st.set_page_config(
    page_title="IT Incident Resolution Advisor",
    page_icon="🛠️",
    layout="wide",
)

st.markdown(
    """
    <style>
    /* Deep slate-navy sidebar with crisp light text */
    [data-testid="stSidebar"] {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #E2E8F0 !important;
    }
    [data-testid="stSidebar"] code {
        color: #38BDF8 !important;
        background-color: #0F172A !important;
    }

    /* Title accent bar */
    h1 {
        color: #0F172A !important;
        border-bottom: 3px solid #2563EB;
        padding-bottom: 0.35rem;
    }
    h2, h3, h4 {
        color: #1E293B !important;
    }

    /* Primary action buttons (Indigo-Blue with white text) */
    button[kind="primary"],
    button[kind="primary"] p,
    .stFormSubmitButton button,
    .stFormSubmitButton button p {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    button[kind="primary"]:hover,
    .stFormSubmitButton button:hover {
        background-color: #1D4ED8 !important;
    }

    /* Secondary sidebar button (Teal-Sky accent with white text) */
    [data-testid="stSidebar"] button[kind="secondary"],
    [data-testid="stSidebar"] button[kind="secondary"] p {
        background-color: #0EA5E9 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    [data-testid="stSidebar"] button[kind="secondary"]:hover {
        background-color: #0284C7 !important;
    }

    /* Clean white cards for forms and expanders */
    [data-testid="stForm"],
    [data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    }

    /* Distinct visible input boxes inside white forms */
    [data-baseweb="input"],
    [data-baseweb="textarea"],
    [data-baseweb="select"] > div {
        background-color: #F8FAFC !important;
        border: 1.5px solid #94A3B8 !important;
        border-radius: 8px !important;
    }
    [data-baseweb="input"]:focus-within,
    [data-baseweb="textarea"]:focus-within,
    [data-baseweb="select"] > div:focus-within {
        border-color: #2563EB !important;
        box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.18) !important;
        background-color: #FFFFFF !important;
    }

    /* Highlighted border container for the main employee advisory */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border-color: #BFDBFE !important;
        border-left: 5px solid #0D9488 !important;
        border-radius: 10px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("IT Incident Resolution Advisory Agent")
st.caption(
    "Synthetic demonstration only — advisory decision-support tool, not a live IT service. "
    "Does not create real tickets or modify IT systems."
)

if IMPORT_ERROR:
    st.error("Could not import the LangGraph workflow from knowledge/src/incident_graph.py.")
    st.code(str(IMPORT_ERROR))
    st.stop()


def _new_thread_id() -> str:
    return f"INC-{uuid4().hex[:8].upper()}"


def _init_session_state() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = _new_thread_id()
    if "latest_result" not in st.session_state:
        st.session_state.latest_result = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "form_nonce" not in st.session_state:
        st.session_state.form_nonce = 0


def _reset_conversation() -> None:
    st.session_state.thread_id = _new_thread_id()
    st.session_state.latest_result = None
    st.session_state.chat_history = []
    st.session_state.form_nonce += 1


_init_session_state()

# --------------------------------------------------
# SIDEBAR: CONVERSATION SESSION & NEW INCIDENT
# --------------------------------------------------
with st.sidebar:
    st.subheader("Session Controls")
    st.info(f"Active Thread ID: `{st.session_state.thread_id}`")
    if st.button("New Incident", key="new_incident_btn", type="secondary", use_container_width=True):
        _reset_conversation()
        st.rerun()

    st.markdown("---")
    st.markdown("**Safety & Synthetic Data Notice**")
    st.caption(
        "- All outage, incident, ticket, and guide records are synthetic.\n"
        "- Unknown outage status never means 'no outage'.\n"
        "- Escalation rules are illustrative/unapproved.\n"
        "- No real support tickets are created."
    )


# --------------------------------------------------
# INCIDENT SUBMISSION & CONVERSATION INPUT
# --------------------------------------------------
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.subheader("1. Incident Details (Structured Form)")
    st.caption("Fill in the form fields or describe your issue in natural language below.")

    nonce = st.session_state.form_nonce
    with st.form(f"incident_form_{nonce}"):
        employee_id = st.text_input(
            "Employee ID",
            placeholder="e.g. DEMO-EMP-0001",
            key=f"emp_{nonce}",
        )
        location = st.text_input(
            "Location",
            placeholder="e.g. Chennai, Bengaluru, Pune, Nagpur, Kochi",
            key=f"loc_{nonce}",
        )
        service = st.selectbox(
            "Affected Service",
            ["", "Wi-Fi", "Email", "Printer", "VPN", "Teams"],
            key=f"svc_{nonce}",
        )
        operating_system = st.selectbox(
            "Operating System",
            ["", "Windows", "macOS"],
            key=f"os_{nonce}",
        )
        issue = st.text_area(
            "Issue or Error Description",
            placeholder="Describe what is happening (e.g. Printer appears offline).",
            key=f"issue_{nonce}",
        )
        attempted_text = st.text_area(
            "Previously Attempted Troubleshooting Steps (one per line)",
            placeholder="e.g. Checked Wi-Fi is enabled",
            key=f"attempted_{nonce}",
        )
        resolution_choice = st.radio(
            "Has the issue been resolved?",
            ["Not answered yet", "Yes", "No"],
            horizontal=True,
            key=f"resolved_{nonce}",
        )
        form_submitted = st.form_submit_button("Submit Incident", type="primary", use_container_width=True)

with right_col:
    st.subheader("2. Conversation & Follow-Up Clarification")
    st.caption(
        "You can submit a natural-language description or reply to clarification questions "
        "within the same thread."
    )

    chat_container = st.container(height=360)
    with chat_container:
        if not st.session_state.chat_history:
            st.info(
                "No messages yet. Submit the form on the left or type a message below to start."
            )
        else:
            for msg in st.session_state.chat_history:
                role = msg.get("role", "assistant")
                with st.chat_message(role):
                    st.markdown(msg.get("content", ""))

    with st.form("followup_form", clear_on_submit=True):
        nl_input = st.text_area(
            "Natural-Language Message / Follow-Up",
            placeholder="e.g. I am in Nagpur using Windows, or: I tried restarting, still not working.",
            height=90,
        )
        nl_submitted = st.form_submit_button("Send Message", type="primary", use_container_width=True)


def _invoke_graph(
    *,
    user_input: str = "",
    emp_id: str = "",
    loc: str = "",
    svc: str = "",
    os_name: str = "",
    issue_text: str = "",
    attempted: list[str] | None = None,
    resolved: bool | None = None,
) -> None:
    try:
        with st.spinner("Running LangGraph advisory workflow..."):
            result = run_incident_turn(
                thread_id=st.session_state.thread_id,
                user_input=user_input,
                employee_id=emp_id,
                location=loc,
                service=svc,
                operating_system=os_name,
                issue=issue_text,
                attempted_steps=attempted or [],
                issue_resolved=resolved,
                use_llm=True,
                project_root=PROJECT_ROOT,
            )
        st.session_state.latest_result = result
        st.session_state.chat_history = list(result.get("messages") or [])
    except Exception as exc:
        st.error(f"Could not complete the advisory workflow: {exc}")


if form_submitted:
    attempted_steps = [
        line.strip() for line in attempted_text.splitlines() if line.strip()
    ]
    issue_resolved = (
        True if resolution_choice == "Yes"
        else False if resolution_choice == "No"
        else None
    )
    summary_text = (
        f"Submitted form — Employee: {employee_id or 'N/A'}, "
        f"Location: {location or 'N/A'}, Service: {service or 'N/A'}, "
        f"OS: {operating_system or 'N/A'}, Issue: {issue or 'N/A'}"
    )
    _invoke_graph(
        user_input=summary_text if not issue.strip() else "",
        emp_id=employee_id.strip(),
        loc=location.strip(),
        svc=service.strip(),
        os_name=operating_system.strip(),
        issue_text=issue.strip(),
        attempted=attempted_steps,
        resolved=issue_resolved,
    )
    st.rerun()

if nl_submitted:
    if not nl_input.strip():
        st.warning("Please enter a message before sending.")
    else:
        _invoke_graph(user_input=nl_input.strip())
        st.rerun()


# --------------------------------------------------
# ADVISORY RESULTS (12 CLEARLY SEPARATED SECTIONS)
# --------------------------------------------------
res = st.session_state.latest_result
if isinstance(res, dict):
    st.divider()
    st.subheader("3. Your IT Advisory")

    decision_status = str(res.get("decision_status", "unknown"))
    friendly_titles = {
        "resolved": ("Issue Resolved", "success"),
        "guidance_provided": ("Troubleshooting Steps Available", "success"),
        "active_outage": ("Active Outage Recorded — Troubleshooting Paused", "error"),
        "outage_unknown": ("Outage Status Unknown — Human Verification Needed", "warning"),
        "outage_status_unclear": ("Outage Status Unclear — Human Verification Needed", "warning"),
        "guidance_unavailable": ("No Matching Steps Found — Support Review Needed", "warning"),
        "no_new_steps": ("All Known Steps Already Tried — Support Review Needed", "warning"),
        "unresolved_existing_ticket": ("Existing Support Ticket Found — Contact IT Support", "warning"),
        "unresolved_human_review": ("Human IT Support Review Needed", "warning"),
        "missing_information": ("More Information Needed", "info"),
    }
    banner_title, banner_kind = friendly_titles.get(
        decision_status, (f"Advisory Status: {decision_status}", "info")
    )
    getattr(st, banner_kind)(banner_title)

    # Clean, employee-friendly main answer
    with st.container(border=True):
        st.markdown(res.get("final_advisory") or res.get("decision_recommendation") or "No advisory generated.")

    for warn in res.get("llm_warnings") or []:
        st.caption(f"Note: {warn}")

    st.markdown("#### Technical Details & Evidence (Click any section to inspect)")

    # 1. Incident summary
    with st.expander("1. Incident Summary", expanded=False):
        st.json({
            "thread_id": st.session_state.thread_id,
            "turn_count": res.get("turn_count"),
            "employee_id": res.get("employee_id") or "Not provided",
            "location": res.get("location") or "Not provided",
            "service": res.get("service") or "Not provided",
            "operating_system": res.get("operating_system") or "Not provided",
            "issue": res.get("issue") or "Not provided",
            "issue_resolved": res.get("issue_resolved"),
        })

    # 2. Validation status
    with st.expander("2. Validation Status", expanded=False):
        val = res.get("validation_result") or {}
        if res.get("details_complete"):
            st.success("All required incident fields are present.")
        else:
            st.warning(val.get("message", "Required incident details are missing."))
        st.write("**Rules applied:**", res.get("rules_applied") or [])

    # 3. Outage status
    with st.expander("3. Outage Status (Synthetic Demo Data)", expanded=False):
        outage = res.get("outage_result") or {}
        outage_state = res.get("outage_state", "unknown")
        if outage_state == "active":
            st.error(f"Outage State: **{outage_state.upper()}** — Normal troubleshooting paused.")
        elif outage_state in {"unknown", "unclear", ""}:
            st.warning(
                "Outage State: **UNKNOWN** — Synthetic records cannot confirm whether an outage exists. "
                "Do not assume no outage exists."
            )
        else:
            st.info(f"Outage State: **{outage_state}** (historical synthetic record; not live status)")
        if outage:
            st.write(f"Source: `{outage.get('source', 'knowledge/data/outages.csv')}`")
            if outage.get("records"):
                st.json(outage["records"])

    # 4. Relevant incident history
    with st.expander("4. Relevant Incident History (Synthetic Demo Data)", expanded=False):
        hist = res.get("incident_history_result") or {}
        records = hist.get("records") or []
        st.write(f"Source: `{hist.get('source', 'knowledge/data/incidents.csv')}`")
        if records:
            st.write(f"Found {len(records)} matching synthetic incident record(s):")
            st.json(records[:5])
        else:
            st.write(hist.get("message", "No matching historical incident records checked or found."))

    # 5. Retrieved knowledge evidence
    with st.expander("5. Retrieved Knowledge Evidence (DOCX Guide & FAISS RAG)", expanded=False):
        guide_res = res.get("guidance_result") or {}
        faiss_res = res.get("faiss_result") or {}
        st.markdown("**A. Structured DOCX Guide Match (`knowledge/FINAL KNOWLEDGE SOURCE.docx`)**")
        if guide_res.get("status") == "found":
            for entry in guide_res.get("guidance", []):
                st.write(f"- **Section:** {entry.get('section')} (matched terms: {', '.join(entry.get('match_terms', []))})")
        else:
            st.write(guide_res.get("message", "No matching structured guide section."))

        st.markdown("**B. FAISS Vector Evidence (`sentence-transformers/all-MiniLM-L6-v2`)**")
        st.write(f"Relevance: `{faiss_res.get('relevance', 'not_run')}` | Source: `{faiss_res.get('source', 'knowledge/FINAL KNOWLEDGE SOURCE.docx')}`")
        if faiss_res.get("rewrite_attempted"):
            st.write(f"Query rewrite attempted: `{faiss_res.get('rewritten_query')}`")
        chunks = faiss_res.get("chunks") or []
        if chunks:
            for i, c in enumerate(chunks, start=1):
                st.markdown(f"**Chunk {i}** — Section: `{c.get('section')}` | Relevance: `{c.get('relevance')}` | L2 Distance: `{c.get('score', 0):.3f}`")
                st.caption(c.get("content", ""))
        else:
            st.write(faiss_res.get("message", "No usable FAISS evidence chunks."))

    # 6. Previously attempted steps
    with st.expander("6. Previously Attempted Steps", expanded=False):
        st.write("**Recorded attempted steps:**", res.get("attempted_steps") or ["None reported"])
        st.write("**Excluded from recommendations (already attempted):**", res.get("excluded_attempted_steps") or ["None excluded"])

    # 7. Remaining recommended steps
    with st.expander("7. Remaining Recommended Steps", expanded=False):
        remaining = res.get("remaining_steps") or []
        if res.get("outage_state") == "active":
            st.warning("Troubleshooting steps withheld because an active outage is recorded.")
        elif remaining:
            for idx, step in enumerate(remaining, start=1):
                st.write(f"{idx}. {step}")
            st.caption("Source: `knowledge/FINAL KNOWLEDGE SOURCE.docx`")
        else:
            st.write("No remaining troubleshooting steps to recommend.")

    # 8. Decision explanation
    with st.expander("8. Decision Explanation", expanded=False):
        st.markdown(res.get("final_advisory") or res.get("decision_recommendation") or "No advisory generated.")
        if res.get("decision_recommendation"):
            st.caption(f"Authoritative Python rule outcome: {res.get('decision_recommendation')}")

    # 9. Escalation recommendation, if applicable
    with st.expander("9. Escalation Recommendation (Illustrative / Unapproved)", expanded=False):
        esc = res.get("escalation_result") or {}
        if not esc or esc.get("status") == "not_applicable":
            st.write("Not applicable yet (only inspected when unresolved or all steps are exhausted).")
        else:
            st.write(f"Status: `{esc.get('status')}` | Approved Policy: `{esc.get('approved', False)}` | Source: `{esc.get('source', 'knowledge/data/escalation_rules.json')}`")
            st.write(esc.get("message", ""))
            if esc.get("rule"):
                st.json(esc["rule"])

    # 10. Existing ticket information, if applicable
    with st.expander("10. Existing Ticket Information (Read-Only Check)", expanded=False):
        tkt = res.get("existing_ticket_result") or {}
        if not tkt or tkt.get("status") == "not_applicable":
            st.write("Not checked yet (checked when issue remains unresolved or steps are exhausted).")
        else:
            st.write(f"Status: `{tkt.get('status')}` | Source: `{tkt.get('source', 'knowledge/data/tickets.csv')}`")
            st.write(tkt.get("message", ""))
            if tkt.get("records"):
                st.json(tkt["records"])

    # 11. Missing information
    with st.expander("11. Missing Information", expanded=False):
        missing = res.get("missing_fields") or []
        if missing:
            st.warning("Missing required fields: " + ", ".join(missing))
        else:
            st.write("No missing required fields.")

    # 12. Limitations and human-review requirements
    with st.expander("12. Limitations and Human-Review Requirements", expanded=False):
        human_needed = bool(res.get("human_review_needed"))
        if human_needed:
            st.warning("Human Review Needed: **Yes** — Escalate or confirm with IT support before taking action.")
        else:
            st.info("Human Review Needed: **No** (pending employee confirmation of troubleshooting outcome).")
        for lim in res.get("limitations") or []:
            st.write(f"- {lim}")

    if save_advisory_result is not None and (res.get("final_advisory") or res.get("decision_recommendation")):
        if st.button("Save Advisory Snapshot (Local JSON)", key="save_snapshot_btn"):
            save_out = save_advisory_result(
                user_request=res.get("issue") or "Natural-language incident",
                inputs={
                    "employee_id": res.get("employee_id", ""),
                    "location": res.get("location", ""),
                    "service": res.get("service", ""),
                    "operating_system": res.get("operating_system", ""),
                    "attempted_steps": res.get("attempted_steps", []),
                },
                recommendation=res.get("final_advisory") or res.get("decision_recommendation") or "",
                evidence=[
                    res.get("outage_result", {}).get("source", ""),
                    res.get("guidance_result", {}).get("source", ""),
                ],
                limitations=res.get("limitations", []),
            )
            if save_out.get("status") == "saved":
                st.success(f"Saved snapshot `{save_out.get('record_id')}`.")
            elif save_out.get("status") == "duplicate":
                st.info(f"Already saved as `{save_out.get('record_id')}`.")
            else:
                st.warning(save_out.get("message", "Could not save snapshot."))

st.divider()
st.caption(
    "Synthetic demonstration data only. Outage information is not live. "
    "Unconfirmed escalation rules are not approved IT policy."
)

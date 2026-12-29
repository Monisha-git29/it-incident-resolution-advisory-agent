"""
LangGraph workflow for the IT Incident Resolution Advisory Agent.

Implements a stateful, deterministic-policy-first StateGraph with
in-memory conversation persistence (MemorySaver), Python lookup tools,
FAISS RAG retrieval, and Groq (openai/gpt-oss-120b) language understanding
and explanation.

Ticket creation is intentionally NOT exposed to the LLM or executed by this graph.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from decision_logic import (
    _filter_attempted_steps,
    _find_existing_ticket,
    _get_outage,
    _inspect_escalation_rule,
    _retrieve_guidance,
    _search_incidents,
    normalize_os,
    normalize_service,
    validate_incident_details_data,
)
from groq_helper import (
    extract_incident_fields,
    generate_advisory_explanation,
    generate_clarification_message,
    rewrite_rag_query,
)
from rag_retriever import INDEX_PATH, retrieve_evidence


DEFAULT_KNOWLEDGE_ROOT = Path(__file__).resolve().parent.parent


class IncidentState(TypedDict, total=False):
    # Turn inputs (consumed and cleared at the start of each turn)
    user_input: str
    form_employee_id: str
    form_location: str
    form_service: str
    form_operating_system: str
    form_issue: str
    form_attempted_steps: list[str]
    form_issue_resolved: bool | None
    project_root: str
    index_path: str
    use_llm: bool

    # Persistent conversation memory fields
    messages: list[dict[str, str]]
    employee_id: str
    location: str
    service: str
    operating_system: str
    issue: str
    attempted_steps: list[str]
    issue_resolved: bool | None
    asked_clarifications: list[str]
    turn_count: int

    # Validation & routing
    validation_result: dict[str, Any]
    details_complete: bool
    missing_fields: list[str]

    # Outage
    outage_result: dict[str, Any]
    outage_state: str

    # Context & retrieval
    incident_history_result: dict[str, Any]
    guidance_result: dict[str, Any]
    faiss_result: dict[str, Any]
    filtered_steps_result: dict[str, Any]
    recommended_steps: list[str]
    excluded_attempted_steps: list[str]
    remaining_steps: list[str]

    # Decision, escalation, tickets
    decision_status: str
    decision_recommendation: str
    evidence_sufficient: bool
    rules_applied: list[str]
    limitations: list[str]
    human_review_needed: bool
    escalation_result: dict[str, Any]
    existing_ticket_result: dict[str, Any]

    # Output & diagnostics
    final_advisory: str
    llm_warnings: list[str]
    error: str


def _merge_unique_steps(existing: list[str], incoming: list[str]) -> list[str]:
    merged = list(existing or [])
    seen = {s.strip().casefold() for s in merged if str(s or "").strip()}
    for step in incoming or []:
        cleaned = str(step or "").strip()
        if cleaned and cleaned.casefold() not in seen:
            merged.append(cleaned)
            seen.add(cleaned.casefold())
    return merged


def _paths_from_state(state: IncidentState) -> tuple[Path, Path, Path]:
    root = (
        Path(state["project_root"]).resolve()
        if state.get("project_root")
        else DEFAULT_KNOWLEDGE_ROOT
    )
    data_dir = root / "data"
    index_dir = (
        Path(state["index_path"]).resolve()
        if state.get("index_path")
        else INDEX_PATH
    )
    return root, data_dir, index_dir


# --------------------------------------------------
# GRAPH NODES
# --------------------------------------------------

def receive_request(state: IncidentState) -> dict[str, Any]:
    """Receive user/form inputs, extract fields with Groq if needed, and merge with thread memory."""
    turn_count = int(state.get("turn_count") or 0) + 1
    messages = list(state.get("messages") or [])
    llm_warnings: list[str] = []
    use_llm = state.get("use_llm", True)

    user_input = str(state.get("user_input") or "").strip()
    if user_input:
        messages.append({"role": "user", "content": user_input})

    extracted: dict[str, Any] = {}
    if user_input:
        if use_llm:
            extracted, warn = extract_incident_fields(user_input, existing_state=dict(state))
            if warn:
                llm_warnings.append(warn)
        else:
            from groq_helper import _deterministic_extract_fields
            extracted = _deterministic_extract_fields(user_input)

    # Merge priority: explicit non-empty form field > newly extracted > existing memory.
    employee_id = (
        str(state.get("form_employee_id") or "").strip()
        or str(extracted.get("employee_id") or "").strip()
        or str(state.get("employee_id") or "").strip()
    )
    location = (
        str(state.get("form_location") or "").strip()
        or str(extracted.get("location") or "").strip()
        or str(state.get("location") or "").strip()
    )
    raw_service = (
        str(state.get("form_service") or "").strip()
        or str(extracted.get("service") or "").strip()
        or str(state.get("service") or "").strip()
    )
    service = normalize_service(raw_service) if raw_service else ""

    raw_os = (
        str(state.get("form_operating_system") or "").strip()
        or str(extracted.get("operating_system") or "").strip()
        or str(state.get("operating_system") or "").strip()
    )
    operating_system = normalize_os(raw_os) if raw_os else ""

    form_issue = str(state.get("form_issue") or "").strip()
    ext_issue = str(extracted.get("issue") or "").strip()
    existing_issue = str(state.get("issue") or "").strip()
    if form_issue:
        issue = form_issue
    elif ext_issue and (not existing_issue or len(ext_issue) > len(existing_issue)):
        issue = ext_issue
    else:
        issue = existing_issue or ext_issue

    attempted_steps = _merge_unique_steps(
        list(state.get("attempted_steps") or []),
        list(state.get("form_attempted_steps") or []),
    )
    attempted_steps = _merge_unique_steps(
        attempted_steps,
        list(extracted.get("attempted_steps") or []),
    )

    # Resolution status from form or newly extracted text; falls back to existing state.
    if state.get("form_issue_resolved") in (True, False):
        issue_resolved = state.get("form_issue_resolved")
    elif extracted.get("issue_resolved") in (True, False):
        issue_resolved = extracted.get("issue_resolved")
    else:
        issue_resolved = state.get("issue_resolved")

    return {
        "turn_count": turn_count,
        "messages": messages,
        "employee_id": employee_id,
        "location": location,
        "service": service,
        "operating_system": operating_system,
        "issue": issue,
        "attempted_steps": attempted_steps,
        "issue_resolved": issue_resolved,
        # Clear transient per-turn inputs so future turns don't re-apply stale values.
        "user_input": "",
        "form_employee_id": "",
        "form_location": "",
        "form_service": "",
        "form_operating_system": "",
        "form_issue": "",
        "form_attempted_steps": [],
        "form_issue_resolved": None,
        # Reset per-turn pipeline outputs.
        "rules_applied": [],
        "limitations": [
            "All project datasets, outage records, and guide content are synthetic demonstration materials."
        ],
        "human_review_needed": False,
        "escalation_result": {},
        "existing_ticket_result": {},
        "llm_warnings": llm_warnings,
        "error": "",
    }


def validate_details(state: IncidentState) -> dict[str, Any]:
    """Validate required incident fields using deterministic Python validation."""
    validation = validate_incident_details_data(
        employee_id=state.get("employee_id", ""),
        location=state.get("location", ""),
        service=state.get("service", ""),
        issue=state.get("issue", ""),
        operating_system=state.get("operating_system", ""),
    )
    complete = validation.get("status") == "complete"
    missing = list(validation.get("missing_fields") or [])
    rules = list(state.get("rules_applied") or [])
    rules.append("Required incident details were validated.")

    return {
        "validation_result": validation,
        "details_complete": complete,
        "missing_fields": missing,
        "rules_applied": rules,
    }


def ask_missing_info(state: IncidentState) -> dict[str, Any]:
    """Ask the employee for missing required details without re-asking provided fields."""
    missing = list(state.get("missing_fields") or [])
    known_context = {
        k: state.get(k)
        for k in ("employee_id", "location", "service", "operating_system", "issue", "attempted_steps")
        if state.get(k)
    }
    warnings = list(state.get("llm_warnings") or [])

    if state.get("use_llm", True):
        reply, warn = generate_clarification_message(
            missing_fields=missing,
            known_context=known_context,
            reason="missing_fields",
        )
        if warn:
            warnings.append(warn)
    else:
        reply = (
            "Before I can check outage records and troubleshooting guidance, "
            f"please provide: {', '.join(missing)}."
        )

    messages = list(state.get("messages") or [])
    messages.append({"role": "assistant", "content": reply})
    asked = list(state.get("asked_clarifications") or [])
    for field in missing:
        if field not in asked:
            asked.append(field)

    return {
        "decision_status": "missing_information",
        "decision_recommendation": reply,
        "evidence_sufficient": False,
        "human_review_needed": False,
        "final_advisory": reply,
        "messages": messages,
        "asked_clarifications": asked,
        "llm_warnings": warnings,
    }


def check_outage_node(state: IncidentState) -> dict[str, Any]:
    """Check synthetic outage records before any troubleshooting retrieval."""
    _, data_dir, _ = _paths_from_state(state)
    rules = list(state.get("rules_applied") or [])
    limitations = list(state.get("limitations") or [])
    rules.append("Outage records were checked before troubleshooting.")

    try:
        outage = _get_outage(data_dir, state.get("location", ""), state.get("service", ""))
        outage_state = str(outage.get("outage_state") or "unknown")
        if outage_state == "unknown":
            limitations.append(
                "Outage status is unknown in synthetic records; never treat unknown status as confirmation of no outage."
            )
        elif outage_state in {"resolved", "inactive"}:
            limitations.append(
                "A resolved historical outage record in synthetic data does not guarantee live operational status."
            )
        return {
            "outage_result": outage,
            "outage_state": outage_state,
            "rules_applied": rules,
            "limitations": limitations,
        }
    except Exception as exc:
        limitations.append(f"Outage lookup failed: {exc}")
        return {
            "outage_result": {
                "status": "error",
                "outage_state": "unknown",
                "message": str(exc),
                "records": [],
                "source": "knowledge/data/outages.csv",
            },
            "outage_state": "unknown",
            "rules_applied": rules,
            "limitations": limitations,
            "error": str(exc),
        }


def prepare_outage_advisory(state: IncidentState) -> dict[str, Any]:
    """Prepare advisory for a confirmed active outage and stop normal troubleshooting."""
    outage = state.get("outage_result") or {}
    records = outage.get("records") or []
    rec = records[0] if records else {}
    recommendation = (
        f"A matching active outage ({rec.get('outage_ref', 'N/A')}) is recorded for "
        f"{rec.get('service', state.get('service'))} at {rec.get('location', state.get('location'))}. "
        "Normal troubleshooting is paused."
    )
    rules = list(state.get("rules_applied") or [])
    rules.append("Active outage confirmed; normal troubleshooting was stopped.")

    facts = {
        "employee_id": state.get("employee_id"),
        "location": state.get("location"),
        "service": state.get("service"),
        "operating_system": state.get("operating_system"),
        "issue": state.get("issue"),
        "decision_status": "active_outage",
        "outage_state": "active",
        "outage_result": outage,
        "recommendation": recommendation,
        "rules_applied": rules,
        "limitations": state.get("limitations", []),
        "human_review_needed": True,
    }

    warnings = list(state.get("llm_warnings") or [])
    if state.get("use_llm", True):
        final_text, warn = generate_advisory_explanation(facts)
        if warn:
            warnings.append(warn)
    else:
        final_text = recommendation

    messages = list(state.get("messages") or [])
    messages.append({"role": "assistant", "content": final_text})

    return {
        "decision_status": "active_outage",
        "decision_recommendation": recommendation,
        "human_review_needed": True,
        "evidence_sufficient": True,
        "rules_applied": rules,
        "final_advisory": final_text,
        "messages": messages,
        "llm_warnings": warnings,
    }


def search_history_node(state: IncidentState) -> dict[str, Any]:
    """Search synthetic incident history for related context."""
    _, data_dir, _ = _paths_from_state(state)
    try:
        history = _search_incidents(
            data_dir,
            state.get("location", ""),
            state.get("service", ""),
            state.get("issue", ""),
        )
        return {"incident_history_result": history}
    except Exception as exc:
        limitations = list(state.get("limitations") or [])
        limitations.append(f"Incident history search failed: {exc}")
        return {
            "incident_history_result": {
                "status": "error",
                "records": [],
                "source": "knowledge/data/incidents.csv",
                "message": str(exc),
            },
            "limitations": limitations,
        }


def retrieve_guidance_node(state: IncidentState) -> dict[str, Any]:
    """Retrieve structured troubleshooting steps from FINAL KNOWLEDGE SOURCE.docx."""
    knowledge_dir, _, _ = _paths_from_state(state)
    rules = list(state.get("rules_applied") or [])
    rules.append("Troubleshooting guidance was searched by service, OS, and symptom.")

    try:
        guidance = _retrieve_guidance(
            knowledge_dir,
            state.get("service", ""),
            state.get("operating_system", ""),
            state.get("issue", ""),
        )
        steps: list[str] = []
        if guidance.get("status") == "found":
            for entry in guidance.get("guidance", []):
                for s in entry.get("steps", []):
                    if s not in steps:
                        steps.append(s)
        return {
            "guidance_result": guidance,
            "recommended_steps": steps,
            "rules_applied": rules,
        }
    except Exception as exc:
        limitations = list(state.get("limitations") or [])
        limitations.append(f"Troubleshooting guide lookup failed: {exc}")
        return {
            "guidance_result": {
                "status": "error",
                "guidance": [],
                "source": "knowledge/FINAL KNOWLEDGE SOURCE.docx",
                "message": str(exc),
            },
            "recommended_steps": [],
            "rules_applied": rules,
            "limitations": limitations,
        }


def retrieve_faiss_node(state: IncidentState) -> dict[str, Any]:
    """Retrieve relevant evidence chunks from FAISS, allowing at most 1 query rewrite."""
    knowledge_dir, _, index_dir = _paths_from_state(state)
    guide_path = knowledge_dir / "FINAL KNOWLEDGE SOURCE.docx"
    query = f"{state.get('service', '')} {state.get('operating_system', '')} {state.get('issue', '')}".strip()

    rewriter = rewrite_rag_query if state.get("use_llm", True) else None
    try:
        ev = retrieve_evidence(
            query=query,
            service=state.get("service", ""),
            operating_system=state.get("operating_system", ""),
            k=4,
            rewrite_fn=rewriter,
            index_path=index_dir,
            guide_path=guide_path,
        )
        limitations = list(state.get("limitations") or [])
        if ev.get("relevance") == "insufficient":
            limitations.append(
                "FAISS retrieval did not find sufficiently relevant chunks; irrelevant chunks were excluded."
            )
        elif ev.get("relevance") == "partially_relevant":
            limitations.append(
                "FAISS evidence is only partially relevant; verify instructions carefully."
            )
        return {"faiss_result": ev, "limitations": limitations}
    except Exception as exc:
        limitations = list(state.get("limitations") or [])
        limitations.append(f"FAISS retrieval unavailable: {exc}")
        return {
            "faiss_result": {
                "status": "error",
                "relevance": "insufficient",
                "chunks": [],
                "message": str(exc),
                "source": "knowledge/FINAL KNOWLEDGE SOURCE.docx",
            },
            "limitations": limitations,
        }


def filter_steps_node(state: IncidentState) -> dict[str, Any]:
    """Exclude steps the employee has already attempted."""
    recommended = list(state.get("recommended_steps") or [])
    attempted = list(state.get("attempted_steps") or [])
    filtered = _filter_attempted_steps(recommended, attempted)

    rules = list(state.get("rules_applied") or [])
    rules.append("Previously attempted troubleshooting steps were filtered out.")
    limitations = list(state.get("limitations") or [])
    limitations.append(
        "Attempted-step comparison uses normalized keyword matching; phrasing variations may require human review."
    )

    return {
        "filtered_steps_result": filtered,
        "excluded_attempted_steps": list(filtered.get("already_attempted") or []),
        "remaining_steps": list(filtered.get("remaining_steps") or []),
        "rules_applied": rules,
        "limitations": limitations,
    }


def apply_decision_rules(state: IncidentState) -> dict[str, Any]:
    """Apply authoritative Python decision rules to determine outcome and sufficiency."""
    outage_state = str(state.get("outage_state") or "unknown")
    guidance_status = (state.get("guidance_result") or {}).get("status", "no_match")
    faiss_rel = (state.get("faiss_result") or {}).get("relevance", "insufficient")
    remaining = list(state.get("remaining_steps") or [])
    issue_resolved = state.get("issue_resolved")
    rules = list(state.get("rules_applied") or [])
    limitations = list(state.get("limitations") or [])

    if outage_state in {"unknown", "unclear"}:
        rules.append("Outage status could not be confirmed; troubleshooting withheld pending verification.")
        return {
            "decision_status": "outage_unknown" if outage_state == "unknown" else "outage_status_unclear",
            "decision_recommendation": (
                "The outage status could not be confirmed from the available synthetic records "
                "(status is unknown). Do not assume no outage exists or that the service is working. "
                "Please verify with IT support."
            ),
            "evidence_sufficient": False,
            "human_review_needed": True,
            "rules_applied": rules,
            "limitations": limitations,
        }

    if guidance_status != "found" or not state.get("recommended_steps"):
        if faiss_rel == "insufficient":
            limitations.append("No matching section was found in the troubleshooting guide or FAISS index.")
        rules.append("Insufficient troubleshooting evidence; no steps were invented.")
        return {
            "decision_status": "guidance_unavailable",
            "decision_recommendation": (
                "No matching troubleshooting instructions were found in the supplied knowledge source. "
                "Do not invent steps; request clarification or contact IT support."
            ),
            "evidence_sufficient": False,
            "human_review_needed": True,
            "rules_applied": rules,
            "limitations": limitations,
        }

    if issue_resolved is True:
        rules.append("User confirmed the issue is resolved.")
        return {
            "decision_status": "resolved",
            "decision_recommendation": (
                "The employee confirmed that the issue is resolved. No further troubleshooting is required."
            ),
            "evidence_sufficient": True,
            "human_review_needed": False,
            "rules_applied": rules,
            "limitations": limitations,
        }

    if not remaining:
        rules.append("All matching troubleshooting steps were already attempted.")
        return {
            "decision_status": "no_new_steps",
            "decision_recommendation": (
                "All matching troubleshooting steps in the knowledge source appear to have already been attempted. "
                "Do not repeat them; human support review is recommended."
            ),
            "evidence_sufficient": True,
            "human_review_needed": True,
            "rules_applied": rules,
            "limitations": limitations,
        }

    if issue_resolved is False:
        rules.append("Issue remains unresolved; proceed to escalation rule inspection and existing ticket check.")
        return {
            "decision_status": "unresolved_pending_checks",
            "decision_recommendation": (
                "Try any remaining unattempted steps if applicable, and review escalation guidance "
                "and existing support tickets with human IT staff."
            ),
            "evidence_sufficient": True,
            "human_review_needed": True,
            "rules_applied": rules,
            "limitations": limitations,
        }

    rules.append("Remaining troubleshooting steps selected; waiting for resolution confirmation.")
    return {
        "decision_status": "guidance_provided",
        "decision_recommendation": (
            "Follow the remaining troubleshooting steps from the guide and confirm whether the issue is resolved."
        ),
        "evidence_sufficient": True,
        "human_review_needed": False,
        "rules_applied": rules,
        "limitations": limitations,
    }


def ask_clarification_or_limitations(state: IncidentState) -> dict[str, Any]:
    """Handle unknown outage status or insufficient troubleshooting evidence."""
    status = state.get("decision_status", "guidance_unavailable")
    reason = "outage_unknown" if status in {"outage_unknown", "outage_status_unclear"} else "insufficient_evidence"
    known_context = {
        k: state.get(k)
        for k in ("employee_id", "location", "service", "operating_system", "issue", "attempted_steps")
        if state.get(k)
    }
    known_context["outage_state"] = state.get("outage_state", "unknown")
    known_context["outage_result"] = state.get("outage_result", {})

    warnings = list(state.get("llm_warnings") or [])
    if state.get("use_llm", True):
        reply, warn = generate_clarification_message(
            missing_fields=[],
            known_context=known_context,
            reason=reason,
            limitations=list(state.get("limitations") or []),
        )
        if warn:
            warnings.append(warn)
    else:
        reply = state.get("decision_recommendation", "")

    messages = list(state.get("messages") or [])
    messages.append({"role": "assistant", "content": reply})

    return {
        "final_advisory": reply,
        "messages": messages,
        "llm_warnings": warnings,
    }


def prepare_advisory(state: IncidentState) -> dict[str, Any]:
    """Prepare advisory context before optional escalation and ticket checks."""
    return {}


def check_escalation_node(state: IncidentState) -> dict[str, Any]:
    """Inspect illustrative escalation rules when the issue is unresolved or steps are exhausted."""
    status = state.get("decision_status", "")
    issue_resolved = state.get("issue_resolved")
    if issue_resolved is True or (status == "guidance_provided" and issue_resolved is None):
        return {
            "escalation_result": {
                "status": "not_applicable",
                "approved": False,
                "threshold_met": False,
                "message": "Escalation inspection skipped until user confirms troubleshooting did not resolve the issue.",
            }
        }

    _, data_dir, _ = _paths_from_state(state)
    rules = list(state.get("rules_applied") or [])
    limitations = list(state.get("limitations") or [])
    try:
        esc = _inspect_escalation_rule(
            data_dir,
            state.get("service", ""),
            state.get("issue", ""),
            attempted_count=len(state.get("attempted_steps") or []),
        )
        rules.append("Illustrative escalation rules were inspected (unapproved; human review required).")
        limitations.append(
            "Escalation rules in escalation_rules.json are illustrative and unapproved; no automatic escalation was performed."
        )
        return {
            "escalation_result": esc,
            "rules_applied": rules,
            "limitations": limitations,
        }
    except Exception as exc:
        limitations.append(f"Escalation rule lookup failed: {exc}")
        return {
            "escalation_result": {
                "status": "error",
                "approved": False,
                "threshold_met": False,
                "message": str(exc),
            },
            "limitations": limitations,
        }


def check_ticket_node(state: IncidentState) -> dict[str, Any]:
    """Check existing synthetic open/in-progress tickets before any ticket suggestion."""
    status = state.get("decision_status", "")
    issue_resolved = state.get("issue_resolved")
    if issue_resolved is True or (status == "guidance_provided" and issue_resolved is None):
        return {
            "existing_ticket_result": {
                "status": "not_applicable",
                "records": [],
                "message": "Existing ticket check skipped until user reports issue remains unresolved.",
            }
        }

    _, data_dir, _ = _paths_from_state(state)
    rules = list(state.get("rules_applied") or [])
    limitations = list(state.get("limitations") or [])

    try:
        ticket = _find_existing_ticket(
            data_dir,
            state.get("employee_id", ""),
            state.get("location", ""),
            state.get("issue", ""),
        )
        rules.append("Existing open/in-progress tickets were checked before any ticket recommendation.")
        limitations.append("This advisory agent never creates real support tickets.")

        updated_status = status
        updated_rec = state.get("decision_recommendation", "")
        if status == "unresolved_pending_checks":
            if ticket.get("status") == "candidate_found":
                updated_status = "unresolved_existing_ticket"
                updated_rec = (
                    "The issue remains unresolved and a potential matching synthetic open ticket was found. "
                    "Verify the existing ticket with IT support rather than creating a duplicate."
                )
            else:
                updated_status = "unresolved_human_review"
                updated_rec = (
                    "The issue remains unresolved and no matching open ticket was found in synthetic records. "
                    "Human review is required to confirm escalation and whether to create a support ticket."
                )

        return {
            "existing_ticket_result": ticket,
            "decision_status": updated_status,
            "decision_recommendation": updated_rec,
            "rules_applied": rules,
            "limitations": limitations,
        }
    except Exception as exc:
        limitations.append(f"Existing ticket lookup failed: {exc}")
        return {
            "existing_ticket_result": {
                "status": "error",
                "records": [],
                "message": str(exc),
            },
            "limitations": limitations,
        }


def final_response(state: IncidentState) -> dict[str, Any]:
    """Use Groq (with deterministic fallback) to explain the graph decision and evidence clearly."""
    facts = {
        "employee_id": state.get("employee_id"),
        "location": state.get("location"),
        "service": state.get("service"),
        "operating_system": state.get("operating_system"),
        "issue": state.get("issue"),
        "attempted_steps": state.get("attempted_steps", []),
        "issue_resolved": state.get("issue_resolved"),
        "decision_status": state.get("decision_status"),
        "recommendation": state.get("decision_recommendation"),
        "outage_state": state.get("outage_state"),
        "outage_result": state.get("outage_result"),
        "incident_history_count": len((state.get("incident_history_result") or {}).get("records", [])),
        "guidance_sections": [
            g.get("section") for g in (state.get("guidance_result") or {}).get("guidance", [])
        ],
        "faiss_relevance": (state.get("faiss_result") or {}).get("relevance"),
        "excluded_attempted_steps": state.get("excluded_attempted_steps", []),
        "remaining_steps": state.get("remaining_steps", []),
        "escalation_result": state.get("escalation_result"),
        "existing_ticket_result": state.get("existing_ticket_result"),
        "rules_applied": state.get("rules_applied", []),
        "limitations": state.get("limitations", []),
        "human_review_needed": state.get("human_review_needed", False),
    }

    warnings = list(state.get("llm_warnings") or [])
    if state.get("use_llm", True):
        explanation, warn = generate_advisory_explanation(facts)
        if warn:
            warnings.append(warn)
    else:
        from groq_helper import _deterministic_advisory_summary
        explanation = _deterministic_advisory_summary(facts)

    messages = list(state.get("messages") or [])
    messages.append({"role": "assistant", "content": explanation})

    return {
        "final_advisory": explanation,
        "messages": messages,
        "llm_warnings": warnings,
    }


# --------------------------------------------------
# CONDITIONAL ROUTERS
# --------------------------------------------------

def route_after_validation(state: IncidentState) -> str:
    return "check_outage_node" if state.get("details_complete") else "ask_missing_info"


def route_after_outage(state: IncidentState) -> str:
    return "prepare_outage_advisory" if state.get("outage_state") == "active" else "search_history_node"


def route_after_decision(state: IncidentState) -> str:
    return "prepare_advisory" if state.get("evidence_sufficient") else "ask_clarification_or_limitations"


# --------------------------------------------------
# GRAPH BUILDER & HELPERS
# --------------------------------------------------

def build_incident_graph(checkpointer: MemorySaver | None = None):
    """Build and compile the IT Incident Resolution Advisory StateGraph."""
    builder = StateGraph(IncidentState)

    builder.add_node("receive_request", receive_request)
    builder.add_node("validate_details", validate_details)
    builder.add_node("ask_missing_info", ask_missing_info)
    builder.add_node("check_outage_node", check_outage_node)
    builder.add_node("prepare_outage_advisory", prepare_outage_advisory)
    builder.add_node("search_history_node", search_history_node)
    builder.add_node("retrieve_guidance_node", retrieve_guidance_node)
    builder.add_node("retrieve_faiss_node", retrieve_faiss_node)
    builder.add_node("filter_steps_node", filter_steps_node)
    builder.add_node("apply_decision_rules", apply_decision_rules)
    builder.add_node("ask_clarification_or_limitations", ask_clarification_or_limitations)
    builder.add_node("prepare_advisory", prepare_advisory)
    builder.add_node("check_escalation_node", check_escalation_node)
    builder.add_node("check_ticket_node", check_ticket_node)
    builder.add_node("final_response", final_response)

    builder.add_edge(START, "receive_request")
    builder.add_edge("receive_request", "validate_details")

    builder.add_conditional_edges(
        "validate_details",
        route_after_validation,
        {
            "ask_missing_info": "ask_missing_info",
            "check_outage_node": "check_outage_node",
        },
    )
    builder.add_edge("ask_missing_info", END)

    builder.add_conditional_edges(
        "check_outage_node",
        route_after_outage,
        {
            "prepare_outage_advisory": "prepare_outage_advisory",
            "search_history_node": "search_history_node",
        },
    )
    builder.add_edge("prepare_outage_advisory", END)

    builder.add_edge("search_history_node", "retrieve_guidance_node")
    builder.add_edge("retrieve_guidance_node", "retrieve_faiss_node")
    builder.add_edge("retrieve_faiss_node", "filter_steps_node")
    builder.add_edge("filter_steps_node", "apply_decision_rules")

    builder.add_conditional_edges(
        "apply_decision_rules",
        route_after_decision,
        {
            "ask_clarification_or_limitations": "ask_clarification_or_limitations",
            "prepare_advisory": "prepare_advisory",
        },
    )
    builder.add_edge("ask_clarification_or_limitations", END)

    builder.add_edge("prepare_advisory", "check_escalation_node")
    builder.add_edge("check_escalation_node", "check_ticket_node")
    builder.add_edge("check_ticket_node", "final_response")
    builder.add_edge("final_response", END)

    memory = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=memory)


# Default shared compiled graph with in-memory checkpointer.
DEFAULT_CHECKPOINTER = MemorySaver()
INCIDENT_GRAPH = build_incident_graph(checkpointer=DEFAULT_CHECKPOINTER)


def run_incident_turn(
    thread_id: str,
    user_input: str = "",
    employee_id: str = "",
    location: str = "",
    service: str = "",
    operating_system: str = "",
    issue: str = "",
    attempted_steps: list[str] | None = None,
    issue_resolved: bool | None = None,
    use_llm: bool = True,
    project_root: str | Path | None = None,
    index_path: str | Path | None = None,
    graph=None,
) -> dict[str, Any]:
    """Invoke the compiled LangGraph workflow for one conversation turn."""
    target_graph = graph if graph is not None else INCIDENT_GRAPH
    payload: IncidentState = {
        "user_input": user_input,
        "form_employee_id": employee_id,
        "form_location": location,
        "form_service": service,
        "form_operating_system": operating_system,
        "form_issue": issue,
        "form_attempted_steps": list(attempted_steps or []),
        "form_issue_resolved": issue_resolved,
        "use_llm": use_llm,
    }
    if project_root is not None:
        payload["project_root"] = str(project_root)
    if index_path is not None:
        payload["index_path"] = str(index_path)

    config = {"configurable": {"thread_id": thread_id}}
    return target_graph.invoke(payload, config=config)


def get_thread_state(thread_id: str, graph=None) -> dict[str, Any]:
    """Inspect the latest checkpointed state for a thread_id."""
    target_graph = graph if graph is not None else INCIDENT_GRAPH
    snapshot = target_graph.get_state({"configurable": {"thread_id": thread_id}})
    return dict(snapshot.values) if snapshot and snapshot.values else {}

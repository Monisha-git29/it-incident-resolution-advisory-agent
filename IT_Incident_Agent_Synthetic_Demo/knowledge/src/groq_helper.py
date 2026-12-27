"""
Groq LLM integration for the IT Incident Resolution Advisory Agent.

Model: openai/gpt-oss-120b
Loads GROQ_API_KEY securely from knowledge/src/.env via environment variables.
Never hardcodes or prints API keys.
Never exposes create_support_ticket to the LLM.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq

from decision_logic import normalize_os, normalize_service
from information_lookup_tools import ADVISORY_TOOLS
from rag_retriever import retrieve_guidance


PROJECT_ROOT = Path(__file__).resolve().parent
GROQ_MODEL_NAME = "openai/gpt-oss-120b"

# Ticket creation is intentionally NOT included here.
tools = list(ADVISORY_TOOLS)
tool_lookup = {current_tool.name: current_tool for current_tool in tools}


def _load_api_key() -> str | None:
    """Load GROQ_API_KEY from knowledge/src/.env or current environment."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)
    else:
        load_dotenv(override=False)
    key = os.getenv("GROQ_API_KEY", "").strip()
    return key or None


def get_groq_llm(temperature: float = 0.0) -> ChatGroq:
    """Initialize ChatGroq using the configured model and environment API key."""
    api_key = _load_api_key()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Check the .env file inside knowledge/src."
        )
    return ChatGroq(
        model=GROQ_MODEL_NAME,
        api_key=api_key,
        temperature=temperature,
        timeout=15.0,
        max_retries=1,
    )


def try_get_groq_llm(temperature: float = 0.0) -> tuple[ChatGroq | None, str | None]:
    """Safely initialize ChatGroq, returning (llm, error_message)."""
    try:
        return get_groq_llm(temperature=temperature), None
    except Exception as exc:
        return None, str(exc)


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _deterministic_extract_fields(user_text: str) -> dict[str, Any]:
    """Fallback parser if Groq API is unavailable."""
    text = str(user_text or "").strip()
    lower = text.casefold()

    emp_match = re.search(r"\b((?:DEMO-)?EMP[-_]?\d+)\b", text, re.I)
    employee_id = emp_match.group(1).upper() if emp_match else ""

    known_locations = [
        "Chennai", "Bengaluru", "Bangalore", "Hyderabad", "Pune",
        "Mysuru", "Coimbatore", "Kochi", "Nagpur", "Indore", "Jaipur",
    ]
    location = ""
    for loc in known_locations:
        if re.search(rf"\b{re.escape(loc)}\b", text, re.I):
            location = "Bengaluru" if loc.casefold() == "bangalore" else loc
            break

    service = ""
    for pattern, canonical in [
        (r"\bwi-?fi\b|\bwireless\b", "Wi-Fi"),
        (r"\bemail\b|\boutlook\b|\bmail\b|\binbox\b|\boutbox\b", "Email"),
        (r"\bprinter\b|\bprinting\b|\bprint\b", "Printer"),
        (r"\bvpn\b", "VPN"),
        (r"\bteams\b|\bmicrophone\b|\bmeeting\b", "Teams"),
    ]:
        if re.search(pattern, lower):
            service = canonical
            break

    operating_system = ""
    if re.search(r"\bwindows(?:\s*1[01])?\b", lower):
        operating_system = "Windows"
    elif re.search(r"\bmac\s*os\b|\bmacbook\b|\bmac\b|\bosx\b", lower):
        operating_system = "macOS"

    attempted_steps: list[str] = []
    tried_match = re.search(
        r"(?:already\s+(?:tried|attempted|checked|verified|confirmed|restarted|reconnected|tested)|tried|attempted)\s*[:\-]?\s*([^.\n]+)",
        text,
        re.I,
    )
    if tried_match:
        raw_phrase = tried_match.group(0).strip()
        # Keep the full action phrase when verb was part of the match (e.g. "checked Wi-Fi is enabled")
        verb_match = re.match(
            r"^(?:already\s+)?(checked|verified|confirmed|restarted|reconnected|tested)\s+(.+)$",
            raw_phrase,
            re.I,
        )
        if verb_match:
            candidate_text = f"{verb_match.group(1)} {verb_match.group(2)}"
        else:
            candidate_text = tried_match.group(1)
        raw_steps = re.split(r"[;,]|\band\b", candidate_text)
        attempted_steps = [s.strip(" .") for s in raw_steps if s.strip(" .")]

    issue_resolved: bool | None = None
    if re.search(r"\b(it works|worked|issue is resolved|resolved|fixed|problem solved)\b", lower):
        if not re.search(r"\b(not resolved|still not|didn't work|did not work|unresolved)\b", lower):
            issue_resolved = True
    elif re.search(r"\b(still not working|still fails|not resolved|unresolved|didn't work|did not work|still broken|no luck)\b", lower):
        issue_resolved = False

    return {
        "employee_id": employee_id,
        "location": location,
        "service": service,
        "operating_system": operating_system,
        "issue": text if len(text) > 5 and issue_resolved is None else "",
        "attempted_steps": attempted_steps,
        "issue_resolved": issue_resolved,
    }


def extract_incident_fields(
    user_text: str,
    existing_state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str | None]:
    """
    Use Groq (openai/gpt-oss-120b) to extract structured incident fields from natural language.
    Falls back to deterministic extraction if Groq is unavailable.
    Returns (extracted_dict, llm_error_or_none).
    """
    text = str(user_text or "").strip()
    if not text:
        return {}, None

    llm, err = try_get_groq_llm(temperature=0.0)
    if llm is None:
        return _deterministic_extract_fields(text), f"Groq unavailable during extraction: {err}"

    context_summary = {}
    if existing_state:
        context_summary = {
            k: existing_state.get(k)
            for k in ("employee_id", "location", "service", "operating_system", "issue", "attempted_steps")
            if existing_state.get(k)
        }

    system_prompt = (
        "You extract structured IT incident fields from an employee's message.\n"
        "Return ONLY valid JSON with these keys:\n"
        "{\n"
        '  "employee_id": string (empty if not stated),\n'
        '  "location": string (empty if not stated),\n'
        '  "service": string (one of "Wi-Fi", "Email", "Printer", "VPN", "Teams", or the stated service, or "" if not stated),\n'
        '  "operating_system": string ("Windows", "macOS", or "" if not stated),\n'
        '  "issue": string (concise description of the IT problem, or "" if only answering a follow-up like location/OS/resolution),\n'
        '  "attempted_steps": list of strings (any troubleshooting steps the user says they already tried),\n'
        '  "issue_resolved": true, false, or null (use null for an initial problem report even if some steps were tried; use false ONLY if the user explicitly says the issue remains unresolved / still not working after trying steps; use true ONLY if the user confirms the issue is fixed)\n'
        "}\n"
        "Rules:\n"
        "- Do NOT invent or guess fields that the user did not mention.\n"
        "- Never ask for or output passwords.\n"
        "- Return raw JSON only, no markdown commentary."
    )
    user_prompt = (
        f"Previously known state: {json.dumps(context_summary, ensure_ascii=False)}\n"
        f"New user message: {text}"
    )

    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])
        parsed = json.loads(_strip_code_fences(str(response.content)))
        if not isinstance(parsed, dict):
            raise ValueError("LLM extraction did not return a JSON object.")

        resolved_val = parsed.get("issue_resolved", None)
        if resolved_val not in (True, False, None):
            resolved_val = None

        steps_val = parsed.get("attempted_steps", [])
        if not isinstance(steps_val, list):
            steps_val = []
        clean_steps = [str(s).strip() for s in steps_val if str(s or "").strip()]

        return {
            "employee_id": str(parsed.get("employee_id") or "").strip(),
            "location": str(parsed.get("location") or "").strip(),
            "service": normalize_service(parsed.get("service") or ""),
            "operating_system": normalize_os(parsed.get("operating_system") or ""),
            "issue": str(parsed.get("issue") or "").strip(),
            "attempted_steps": clean_steps,
            "issue_resolved": resolved_val,
        }, None
    except Exception as exc:
        return _deterministic_extract_fields(text), f"Groq extraction fallback used: {exc}"


def rewrite_rag_query(
    query: str,
    service: str = "",
    operating_system: str = "",
) -> str:
    """Use Groq to rewrite an insufficient RAG query once, with deterministic fallback."""
    llm, _ = try_get_groq_llm(temperature=0.0)
    fallback = " ".join(
        p for p in (service, operating_system, query, "troubleshooting problem") if p
    ).strip()

    if llm is None:
        return fallback

    try:
        resp = llm.invoke([
            SystemMessage(
                content=(
                    "Rewrite this IT incident query into 5-10 concise search keywords "
                    "to search an internal IT troubleshooting guide covering Wi-Fi, "
                    "Email, Printer, VPN, and Microsoft Teams. Return only the query string."
                )
            ),
            HumanMessage(
                content=f"Service: {service}\nOS: {operating_system}\nQuery: {query}"
            ),
        ])
        rewritten = str(resp.content or "").strip().strip('"')
        return rewritten or fallback
    except Exception:
        return fallback


def generate_clarification_message(
    missing_fields: list[str],
    known_context: dict[str, Any],
    reason: str = "missing_fields",
    limitations: list[str] | None = None,
) -> tuple[str, str | None]:
    """Generate a clear, beginner-friendly clarification or limitation explanation."""
    limitations = limitations or []
    if reason == "missing_fields":
        fallback = (
            "Before I can check outage records and troubleshooting guidance, "
            f"please provide: {', '.join(missing_fields)}."
        )
    elif reason == "outage_unknown":
        fallback = (
            "The synthetic outage records could not confirm whether an outage is active "
            "(outage status is **Unknown**). An unknown outage status does not mean no outage exists. "
            "Please verify the service status with IT support before relying on local troubleshooting."
        )
    elif reason == "no_new_steps":
        fallback = (
            "All matching troubleshooting steps in the current knowledge source appear to have "
            "already been attempted. I will not repeat those steps or invent new ones. "
            "Human IT support review is recommended."
        )
    else:
        fallback = (
            "The current knowledge source and evidence are not sufficient to give a reliable "
            "troubleshooting recommendation. Please clarify the affected service/symptom or "
            "contact IT support for human review."
        )

    llm, err = try_get_groq_llm(temperature=0.0)
    if llm is None:
        return fallback, f"Groq unavailable; using deterministic message ({err})"

    system_prompt = (
        "You are an IT Incident Resolution Advisory Assistant.\n"
        "Write a concise, helpful, beginner-friendly message to the employee.\n"
        "STRICT RULES:\n"
        "- Only ask for missing items listed in `missing_fields`; do NOT re-ask for fields already in `known_context`.\n"
        "- Never ask for passwords or security credentials.\n"
        "- Never invent outage status or troubleshooting steps.\n"
        "- If outage status is unknown, explicitly state it is unknown and does NOT mean no outage exists.\n"
        "- Clearly state limitations when evidence is insufficient."
    )
    payload = {
        "reason": reason,
        "missing_fields": missing_fields,
        "known_context": known_context,
        "limitations": limitations,
    }

    try:
        resp = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
        ])
        text = str(resp.content or "").strip()
        return (text or fallback), None
    except Exception as exc:
        return fallback, f"Groq unavailable; using deterministic message ({exc})"


def generate_advisory_explanation(
    graph_facts: dict[str, Any],
) -> tuple[str, str | None]:
    """
    Explain the Python graph's decision and retrieved evidence in simple language.
    Strictly grounded in `graph_facts`; falls back deterministically if Groq fails.
    """
    fallback = _deterministic_advisory_summary(graph_facts)
    llm, err = try_get_groq_llm(temperature=0.0)
    if llm is None:
        return fallback, f"Groq unavailable; using deterministic explanation ({err})"

    system_prompt = (
        "You are a friendly IT Helpdesk Advisor speaking directly to a non-technical employee.\n"
        "Explain the Python workflow result in short, simple, everyday English.\n"
        "FORMAT RULES:\n"
        "- Keep the total response under 150 words.\n"
        "- Do NOT use markdown tables.\n"
        "- Do NOT mention internal code/JSON field names (no `decision_status`, `human_review_needed`, `excluded_attempted_steps`, `L2 distance`, `FAISS`, or `Python rules`).\n"
        "- Use 3 short parts:\n"
        "  1) **Status:** 1-2 plain sentences on outage status and what the check found.\n"
        "  2) **What to try next:** A short numbered list of ONLY `remaining_steps` (and 1 short note saying already-tried steps were skipped). If an active or unknown outage prevents troubleshooting, say so clearly and skip steps.\n"
        "  3) **Need more help?** 1-2 sentences: if an existing ticket candidate was found, share the ticket ID and say to check with IT support (never claim a new ticket was created); if human review is needed, say IT support should review it.\n"
        "STRICT SAFETY RULES:\n"
        "- Use ONLY facts in the JSON input. Never invent steps, outages, or ticket IDs.\n"
        "- Never say 'unknown' outage means no outage exists.\n"
        "- Never present illustrative escalation rules as approved policy.\n"
        "- Briefly mention this uses synthetic demo data."
    )

    try:
        resp = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=json.dumps(graph_facts, ensure_ascii=False, default=str)),
        ])
        text = str(resp.content or "").strip()
        return (text or fallback), None
    except Exception as exc:
        return fallback, f"Groq unavailable; using deterministic explanation ({exc})"


def _deterministic_advisory_summary(facts: dict[str, Any]) -> str:
    """Short, plain-English fallback summary when Groq is unreachable."""
    lines: list[str] = []
    status = facts.get("decision_status", "")
    outage_state = facts.get("outage_state", "unknown")

    if outage_state == "active":
        lines.append(
            "**Status:** There is an active outage recorded in the demo data, so normal troubleshooting is paused."
        )
    elif outage_state == "unknown":
        lines.append(
            "**Status:** Outage status is **unknown** in the demo records (this does not confirm no outage exists). Please verify with IT support."
        )
    elif status == "resolved":
        lines.append("**Status:** You confirmed this issue is resolved. No further steps are needed.")
    else:
        lines.append(
            f"**Status:** Checked demo outage records (`{outage_state}` — historical demo data, not live status)."
        )

    excluded = facts.get("excluded_attempted_steps", [])
    if excluded:
        lines.append(f"We skipped {len(excluded)} step(s) you already tried.")

    remaining = facts.get("remaining_steps", [])
    if remaining and outage_state not in {"active", "unknown"} and status != "resolved":
        steps_text = "\n".join(f"{idx}. {step}" for idx, step in enumerate(remaining, start=1))
        lines.append(f"**What to try next:**\n{steps_text}")

    ticket_info = facts.get("existing_ticket_result") or {}
    if ticket_info.get("status") == "candidate_found":
        ids = ", ".join(r.get("ticket_id", "") for r in ticket_info.get("records", []))
        lines.append(
            f"**Need more help?** An existing demo ticket (**{ids}**) is already open for this issue. Please check with IT support instead of opening a duplicate."
        )
    elif facts.get("human_review_needed"):
        lines.append(
            "**Need more help?** Please contact IT support for human review (escalation rules in this demo are illustrative only and no real ticket was created)."
        )

    lines.append("*Note: All records and steps shown are from synthetic demonstration data.*")
    return "\n\n".join(lines)


# --------------------------------------------------
# BACKWARDS-COMPATIBLE CLI HELPERS
# --------------------------------------------------

def display_tools() -> None:
    print("\nAVAILABLE IT INCIDENT TOOLS")
    print("-" * 40)
    for current_tool in tools:
        print("Tool:", current_tool.name)
        print("Description:", current_tool.description)
        print("Inputs:", current_tool.args)
        print()


def _is_active_outage(result: Any) -> bool:
    if not isinstance(result, dict):
        return False
    if result.get("outage_state") == "active":
        return True
    if result.get("status") != "found":
        return False
    for record in result.get("records", []):
        if isinstance(record, dict):
            status = str(record.get("status", "")).strip().casefold()
            if status in {"active", "ongoing", "in progress", "in-progress"}:
                return True
    return False


def _tool_is_allowed(
    tool_name: str,
    validation_complete: bool,
    outage_checked: bool,
    active_outage: bool,
) -> bool:
    if tool_name == "validate_incident_details":
        return not validation_complete
    if not validation_complete:
        return False
    if tool_name == "check_outage":
        return not outage_checked
    if not outage_checked or active_outage:
        return False
    return tool_name in {
        "search_incident_history",
        "retrieve_troubleshooting_guidance",
        "filter_attempted_steps",
        "check_escalation_rule",
        "find_existing_ticket",
    }


def ask_incident_assistant(question: str) -> str:
    """Legacy single-turn tool loop retained for compatibility; prefer incident_graph.py."""
    llm = get_groq_llm(temperature=0.0)
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(
            content=(
                "You are an IT Incident Resolution Advisory Assistant using synthetic demo tools only. "
                "Follow order: validate_incident_details -> check_outage -> other read-only tools. "
                "Never invent records or claim a ticket was created."
            )
        ),
        HumanMessage(content=question),
    ]

    validation_complete = False
    outage_checked = False
    active_outage = False

    for _ in range(10):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            if not validation_complete:
                return (
                    "I need to validate the incident details before proceeding. "
                    "Please provide your employee ID, location, service, "
                    "issue description, and operating system."
                )
            if not outage_checked:
                return "I could not complete the required outage check yet."
            if active_outage:
                return (
                    "An active outage was indicated in the synthetic outage data. "
                    "Normal troubleshooting has been stopped."
                )
            return str(response.content)

        for call in response.tool_calls:
            tool_name = call["name"]
            arguments = call["args"]
            if tool_name not in tool_lookup:
                result = {"status": "tool_unavailable", "message": "Requested tool is unavailable."}
            elif not _tool_is_allowed(tool_name, validation_complete, outage_checked, active_outage):
                result = {"status": "workflow_blocked", "message": "Follow required workflow order."}
            else:
                try:
                    result = tool_lookup[tool_name].invoke(arguments)
                    if tool_name == "retrieve_troubleshooting_guidance":
                        rag_query = " ".join(
                            str(v) for v in arguments.values() if v is not None and str(v).strip()
                        )
                        try:
                            rag_chunks = retrieve_guidance(rag_query, k=4)
                            result["faiss_retrieved_context"] = rag_chunks
                            result["rag_source"] = "FINAL KNOWLEDGE SOURCE.docx"
                        except Exception as rag_error:
                            result["faiss_retrieval_status"] = "unavailable"
                            result["faiss_retrieval_error"] = str(rag_error)
                except Exception as error:
                    result = {"status": "tool_error", "message": str(error)}

                if tool_name == "validate_incident_details":
                    validation_complete = isinstance(result, dict) and result.get("status") == "complete"
                elif tool_name == "check_outage":
                    outage_checked = True
                    active_outage = _is_active_outage(result)

            messages.append(
                ToolMessage(content=json.dumps(result, default=str), tool_call_id=call["id"])
            )

    raise RuntimeError("Maximum LLM/tool interaction limit reached.")

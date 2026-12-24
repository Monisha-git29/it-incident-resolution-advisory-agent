"""Information lookup and synthetic ticket management tools
for the IT Incident Resolution Advisory Agent.

Uses synthetic demonstration data only. No live-system access.
Ticket creation writes only to the local demo tickets.csv and is NOT
exposed in ADVISORY_TOOLS for LLM/LangGraph use.

Expected location: knowledge/src/information_lookup_tools.py
Data: knowledge/data/; guide: knowledge/FINAL KNOWLEDGE SOURCE.docx
Requires: python-docx, langchain-core, pydantic
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from decision_logic import (
    _filter_attempted_steps,
    _find_existing_ticket,
    _get_outage,
    _inspect_escalation_rule,
    _load_guide as _load_guide_from_path,
    _retrieve_guidance,
    _search_incidents,
    validate_incident_details_data,
)


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
KNOWLEDGE = ROOT

DEMO_LABEL = "SYNTHETIC DEMONSTRATION DATA-NOT REAL."


def _load_guide():
    """Backwards-compatible helper loading the default DOCX troubleshooting guide."""
    return _load_guide_from_path(KNOWLEDGE / "FINAL KNOWLEDGE SOURCE.docx")


# --------------------------------------------------
# INPUT SCHEMAS
# --------------------------------------------------

class ValidateIncidentInput(BaseModel):
    employee_id: str = Field(default="", description="Employee identifier, e.g. DEMO-EMP-0001.")
    location: str = Field(default="", description="Employee office location, e.g. Chennai.")
    service: str = Field(default="", description="Affected IT service: Wi-Fi, Email, Printer, VPN, or Teams.")
    issue: str = Field(default="", description="Description of the IT problem or symptom.")
    operating_system: str = Field(default="", description="Device operating system: Windows or macOS.")


class CheckOutageInput(BaseModel):
    location: str = Field(default="", description="Office location to check for recorded outages.")
    service: str = Field(default="", description="Affected IT service to check.")


class SearchIncidentHistoryInput(BaseModel):
    location: str = Field(default="", description="Optional office location filter.")
    service: str = Field(default="", description="Affected IT service.")
    symptom: str = Field(default="", description="Symptom or issue keywords.")


class RetrieveGuidanceInput(BaseModel):
    service: str = Field(default="", description="Affected IT service: Wi-Fi, Email, Printer, VPN, or Teams.")
    operating_system: str = Field(default="", description="Device operating system: Windows or macOS.")
    symptom: str = Field(default="", description="Symptom or error description.")


class FilterAttemptedStepsInput(BaseModel):
    recommended_steps: list[str] = Field(default_factory=list, description="Candidate troubleshooting steps.")
    attempted_steps: list[str] = Field(default_factory=list, description="Steps already tried by the employee.")


class CheckEscalationRuleInput(BaseModel):
    service: str = Field(default="", description="Affected IT service.")
    symptom: str = Field(default="", description="Reported symptom or issue description.")
    attempted_count: int = Field(default=0, description="Number of steps already attempted.")


class FindExistingTicketInput(BaseModel):
    employee_id: str = Field(default="", description="Employee identifier.")
    location: str = Field(default="", description="Office location.")
    issue: str = Field(default="", description="Issue or symptom description.")


class CreateSupportTicketInput(BaseModel):
    employee_id: str = Field(..., description="Employee identifier.")
    location: str = Field(..., description="Office location.")
    issue: str = Field(..., description="Issue summary.")
    priority: str = Field(..., description="Ticket priority.")


# --------------------------------------------------
# TOOL 1: VALIDATE INCIDENT DETAILS
# --------------------------------------------------

@tool(args_schema=ValidateIncidentInput)
def validate_incident_details(
    employee_id: str = "",
    location: str = "",
    service: str = "",
    issue: str = "",
    operating_system: str = "",
) -> dict[str, Any]:
    """Validate whether all required incident details (employee_id, location, service, issue, operating_system) are provided."""
    return validate_incident_details_data(
        employee_id=employee_id,
        location=location,
        service=service,
        issue=issue,
        operating_system=operating_system,
    )


# --------------------------------------------------
# TOOL 2: CHECK OUTAGE
# --------------------------------------------------

@tool(args_schema=CheckOutageInput)
def check_outage(location: str = "", service: str = "") -> dict[str, Any]:
    """Check synthetic outage records by location and service. Unknown or missing records never confirm no outage exists."""
    try:
        return _get_outage(DATA, location, service)
    except (OSError, ValueError, KeyError) as exc:
        return {
            "status": "error",
            "outage_state": "unknown",
            "message": f"Could not read outage records safely: {exc}",
            "records": [],
            "source": "knowledge/data/outages.csv",
        }


# --------------------------------------------------
# TOOL 3: SEARCH INCIDENT HISTORY
# --------------------------------------------------

@tool(args_schema=SearchIncidentHistoryInput)
def search_incident_history(
    location: str = "",
    service: str = "",
    symptom: str = "",
) -> dict[str, Any]:
    """Search synthetic historical incident records by service, optional location, and symptom keywords."""
    try:
        return _search_incidents(DATA, location, service, symptom)
    except (OSError, ValueError, KeyError) as exc:
        return {
            "status": "error",
            "message": f"Could not search incident history safely: {exc}",
            "records": [],
            "source": "knowledge/data/incidents.csv",
        }


# --------------------------------------------------
# TOOL 4: RETRIEVE TROUBLESHOOTING GUIDANCE
# --------------------------------------------------

@tool(args_schema=RetrieveGuidanceInput)
def retrieve_troubleshooting_guidance(
    service: str = "",
    operating_system: str = "",
    symptom: str = "",
) -> dict[str, Any]:
    """Retrieve matching troubleshooting sections and OS-appropriate steps from FINAL KNOWLEDGE SOURCE.docx."""
    try:
        return _retrieve_guidance(KNOWLEDGE, service, operating_system, symptom)
    except (OSError, ValueError, RuntimeError) as exc:
        return {
            "status": "error",
            "message": f"Could not retrieve troubleshooting guidance safely: {exc}",
            "guidance": [],
            "source": "knowledge/FINAL KNOWLEDGE SOURCE.docx",
        }


# --------------------------------------------------
# TOOL 5: FILTER ALREADY ATTEMPTED STEPS
# --------------------------------------------------

@tool(args_schema=FilterAttemptedStepsInput)
def filter_attempted_steps(
    recommended_steps: list[str] | None = None,
    attempted_steps: list[str] | None = None,
) -> dict[str, Any]:
    """Exclude troubleshooting steps that match or closely paraphrase steps already attempted by the employee."""
    return _filter_attempted_steps(recommended_steps or [], attempted_steps or [])


# --------------------------------------------------
# TOOL 6: CHECK ESCALATION RULE
# --------------------------------------------------

@tool(args_schema=CheckEscalationRuleInput)
def check_escalation_rule(
    service: str = "",
    symptom: str = "",
    attempted_count: int = 0,
) -> dict[str, Any]:
    """Inspect illustrative escalation rules from escalation_rules.json; clearly marks unapproved status."""
    try:
        return _inspect_escalation_rule(
            DATA, service, symptom, attempted_count=attempted_count
        )
    except (OSError, ValueError, KeyError) as exc:
        return {
            "status": "error",
            "rule": None,
            "approved": False,
            "threshold_met": False,
            "message": f"Could not inspect escalation rules safely: {exc}",
            "source": "knowledge/data/escalation_rules.json",
        }


# --------------------------------------------------
# TOOL 7: FIND EXISTING TICKET
# --------------------------------------------------

@tool(args_schema=FindExistingTicketInput)
def find_existing_ticket(
    employee_id: str = "",
    location: str = "",
    issue: str = "",
) -> dict[str, Any]:
    """Find open or in-progress synthetic support ticket candidates; read-only, never creates tickets."""
    try:
        return _find_existing_ticket(DATA, employee_id, location, issue)
    except (OSError, ValueError, KeyError) as exc:
        return {
            "status": "error",
            "records": [],
            "message": f"Could not search existing tickets safely: {exc}",
            "source": "knowledge/data/tickets.csv",
        }


# --------------------------------------------------
# TOOL 8: CREATE SYNTHETIC SUPPORT TICKET (NOT EXPOSED TO LLM)
# --------------------------------------------------

@tool(args_schema=CreateSupportTicketInput)
def create_support_ticket(
    employee_id: str,
    location: str,
    issue: str,
    priority: str,
) -> dict[str, Any]:
    """Create a synthetic support ticket after checking for duplicates. Do NOT expose to LLM."""
    missing = [
        name
        for name, value in (
            ("employee_id", employee_id),
            ("location", location),
            ("issue", issue),
            ("priority", priority),
        )
        if not str(value or "").strip()
    ]
    if missing:
        return {
            "status": "missing_information",
            "message": "Missing required information: " + ", ".join(missing) + ".",
        }

    path = DATA / "tickets.csv"
    if not path.exists() or path.stat().st_size == 0:
        return {
            "status": "creation_failed",
            "message": "Ticket CSV must already exist with the required headers.",
        }

    existing = find_existing_ticket.invoke({
        "employee_id": employee_id,
        "location": location,
        "issue": issue,
    })
    if existing.get("status") == "candidate_found":
        return {
            "status": "duplicate_prevented",
            "message": "An existing ticket was found. No new ticket created.",
            "records": existing["records"],
        }

    fields = [
        "ticket_id",
        "employee_id",
        "location",
        "issue",
        "priority",
        "created_at",
        "status",
    ]
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        existing_fields = reader.fieldnames or []

    if not all(field in existing_fields for field in fields):
        return {
            "status": "creation_failed",
            "message": "tickets.csv does not contain all required ticket columns.",
        }

    ticket = {
        "ticket_id": "DEMO-TKT-" + uuid4().hex[:8].upper(),
        "employee_id": employee_id,
        "location": location,
        "issue": issue,
        "priority": priority,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "Open",
    }

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writerow(ticket)

    return {
        "status": "created",
        "message": "Synthetic demonstration ticket created successfully.",
        "ticket": ticket,
    }


# Only read-only advisory tools are exposed to the LLM / LangGraph workflow.
ADVISORY_TOOLS = [
    validate_incident_details,
    check_outage,
    search_incident_history,
    retrieve_troubleshooting_guidance,
    filter_attempted_steps,
    check_escalation_rule,
    find_existing_ticket,
]


if __name__ == "__main__":
    print("\nAdvisory tools loaded successfully:\n")
    for current_tool in ADVISORY_TOOLS:
        print(current_tool.name)
    print(f"\nTotal advisory tools loaded: {len(ADVISORY_TOOLS)}")

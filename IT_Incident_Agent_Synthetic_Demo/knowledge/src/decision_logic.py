"""
Decision logic for the IT Incident Resolution Advisory Agent.

This module is intentionally independent of LangChain and any LLM.
It reads the existing synthetic CSV/JSON/DOCX sources and returns
structured advisory results. It does not modify project data or create tickets.

Actual placement in this project:
    <project_root>/knowledge/src/decision_logic.py

Expected project folders:
    <project_root>/knowledge/data/
    <project_root>/knowledge/FINAL KNOWLEDGE SOURCE.docx

The default root is the parent of this src folder (the knowledge folder).
Pass project_root explicitly only when using a different layout.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any


SUPPORTED_SERVICES = ("Wi-Fi", "Email", "Printer", "VPN", "Teams")
SUPPORTED_OS = ("Windows", "macOS")

_STOPWORDS = {
    "a", "an", "and", "are", "be", "being", "by", "can", "cannot", "could",
    "do", "does", "doesn", "error", "for", "from", "get", "getting", "has",
    "have", "help", "i", "in", "is", "issue", "it", "my", "not", "of", "office",
    "on", "or", "problem", "t", "that", "the", "this", "to", "unable", "was",
    "when", "whether", "with", "won", "work", "working", "your",
}

_SERVICE_ALIASES = {
    "wi-fi": "Wi-Fi",
    "wifi": "Wi-Fi",
    "wi fi": "Wi-Fi",
    "wireless": "Wi-Fi",
    "email": "Email",
    "mail": "Email",
    "outlook": "Email",
    "printer": "Printer",
    "printers": "Printer",
    "print": "Printer",
    "printing": "Printer",
    "vpn": "VPN",
    "teams": "Teams",
    "microsoft teams": "Teams",
    "ms teams": "Teams",
}

_OS_ALIASES = {
    "windows": "Windows",
    "win": "Windows",
    "win10": "Windows",
    "win11": "Windows",
    "windows 10": "Windows",
    "windows 11": "Windows",
    "macos": "macOS",
    "mac os": "macOS",
    "mac": "macOS",
    "osx": "macOS",
    "os x": "macOS",
}

_SYNONYM_MAP = {
    "wifi": "wifi",
    "wi": "wifi",
    "fi": "wifi",
    "wireless": "wifi",
    "reconnect": "connect",
    "reconnecting": "connect",
    "reconnected": "connect",
    "connecting": "connect",
    "connected": "connect",
    "connects": "connect",
    "connection": "connect",
    "connections": "connect",
    "reconnection": "connect",
    "connectivity": "connect",
    "disconnect": "disconnect",
    "disconnecting": "disconnect",
    "disconnected": "disconnect",
    "disconnects": "disconnect",
    "disconnection": "disconnect",
    "disconnections": "disconnect",
    "drop": "disconnect",
    "drops": "disconnect",
    "dropping": "disconnect",
    "frequently": "frequent",
    "repeatedly": "frequent",
    "powered": "power",
    "printing": "print",
    "printed": "print",
    "prints": "print",
    "printer": "printer",
    "printers": "printer",
    "queued": "queue",
    "jobs": "job",
    "emails": "email",
    "mail": "email",
    "mails": "email",
    "mailbox": "email",
    "messages": "message",
    "login": "signin",
    "log": "signin",
    "signin": "signin",
    "sign": "signin",
    "authenticate": "authentication",
    "authenticating": "authentication",
    "sending": "send",
    "sent": "send",
    "receiving": "receive",
    "received": "receive",
    "synchronizing": "sync",
    "synchronize": "sync",
    "synchronization": "sync",
    "syncing": "sync",
    "refreshing": "refresh",
    "refreshed": "refresh",
    "updating": "sync",
    "app": "application",
    "client": "application",
    "mic": "microphone",
    "headset": "audio",
    "speaker": "audio",
    "speakers": "audio",
    "hear": "audio",
    "video": "video",
    "webcam": "camera",
    "pages": "website",
    "websites": "website",
    "web": "website",
    "browser": "browser",
    "enabled": "enable",
    "disabled": "disable",
    "checked": "check",
    "checking": "check",
    "verified": "verify",
    "verifying": "verify",
    "confirmed": "confirm",
    "confirming": "confirm",
    "tested": "test",
    "testing": "test",
    "tried": "try",
    "trying": "try",
    "restarted": "restart",
    "restarting": "restart",
    "reopened": "reopen",
    "selected": "select",
    "selecting": "select",
    "cleared": "clear",
    "clearing": "clear",
    "reviewed": "review",
    "reviewing": "review",
    "jammed": "jam",
    "faded": "fade",
    "smudges": "smudge",
    "smudged": "smudge",
    "slowly": "slow",
    "slower": "slow",
    "delays": "slow",
    "delayed": "slow",
    "meetings": "meeting",
    "joining": "join",
    "participants": "participant",
    "stuck": "stuck",
    "pending": "stuck",
    "paused": "stuck",
    "outbox": "send",
    "inbox": "receive",
}


def _norm(value: Any) -> str:
    """Normalize text for case-insensitive exact comparisons."""
    return re.sub(r"\s+", " ", str(value or "").strip().casefold())


def normalize_service(service: Any) -> str:
    """Normalize service aliases to canonical service names when recognized."""
    cleaned = _norm(service)
    if not cleaned:
        return ""
    if cleaned in _SERVICE_ALIASES:
        return _SERVICE_ALIASES[cleaned]
    for canonical in SUPPORTED_SERVICES:
        if _norm(canonical) == cleaned:
            return canonical
    return str(service or "").strip()


def normalize_os(operating_system: Any) -> str:
    """Normalize operating system aliases to Windows or macOS when recognized."""
    cleaned = _norm(operating_system)
    if not cleaned:
        return ""
    if cleaned in _OS_ALIASES:
        return _OS_ALIASES[cleaned]
    return str(operating_system or "").strip()


def _tokens(value: Any, remove_stopwords: bool = False) -> set[str]:
    """Return normalized alphanumeric tokens for symptom matching."""
    text = _norm(value).replace("wi-fi", "wifi").replace("wi fi", "wifi")
    raw = re.findall(r"[a-z0-9]+", text)
    mapped = {_SYNONYM_MAP.get(tok, tok) for tok in raw}
    if remove_stopwords:
        mapped = {tok for tok in mapped if tok not in _STOPWORDS}
    return mapped


def _read_csv(data_dir: Path, filename: str) -> list[dict[str, str]]:
    """Read a CSV file without changing it."""
    path = data_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required data file is missing: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"{filename} has no CSV header row.")
        return list(reader)


def _missing_fields(**fields: Any) -> list[str]:
    return [
        name for name, value in fields.items()
        if value is None or not str(value).strip()
    ]


def _base_result() -> dict[str, Any]:
    return {
        "status": "incomplete",
        "recommendation": "",
        "rules_applied": [],
        "evidence": [],
        "missing_information": [],
        "limitations": [
            "All project datasets and guide content are synthetic demonstration materials."
        ],
        "human_review_needed": False,
    }


def validate_incident_details_data(
    employee_id: Any,
    location: Any,
    service: Any,
    issue: Any,
    operating_system: Any,
) -> dict[str, Any]:
    """Validate whether all required incident details are present."""
    missing = _missing_fields(
        employee_id=employee_id,
        location=location,
        service=service,
        issue=issue,
        operating_system=operating_system,
    )
    if missing:
        return {
            "status": "incomplete",
            "missing_fields": missing,
            "message": "Missing required information: " + ", ".join(missing) + ".",
        }

    return {
        "status": "complete",
        "missing_fields": [],
        "normalized": {
            "employee_id": str(employee_id).strip(),
            "location": str(location).strip(),
            "service": normalize_service(service),
            "issue": str(issue).strip(),
            "operating_system": normalize_os(operating_system),
        },
        "message": "All required incident details are available.",
    }


def _load_guide(guide_path: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[str]]]:
    """Read service sections, symptom headings, OS-aware steps, and notes from DOCX.

    The supplied DOCX uses Normal paragraph styles throughout, so parsing relies
    on visible numbered headings and section labels rather than Word styles.
    """
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError(
            "Reading the troubleshooting DOCX requires python-docx. "
            "Install it with: python -m pip install python-docx"
        ) from exc

    if not guide_path.is_file():
        raise FileNotFoundError(f"Troubleshooting guide is missing: {guide_path}")

    document = Document(guide_path)
    guide: dict[str, list[dict[str, Any]]] = {}
    os_notes: dict[str, list[str]] = {}
    current_service: str | None = None
    current_entry: dict[str, Any] | None = None
    current_os: str | None = None
    collecting_steps = False

    service_heading = re.compile(r"^\d+\.\s*(.+?)\s+TROUBLESHOOTING$", re.I)
    problem_heading = re.compile(r"^(\d+\.\d+)\s+Problem:\s*(.+)$", re.I)
    other_top_heading = re.compile(r"^\d+\.\s+[A-Z0-9\s]+$")

    for paragraph in document.paragraphs:
        line = paragraph.text.strip()
        if not line:
            continue

        service_match = service_heading.match(line)
        problem_match = problem_heading.match(line)

        if service_match:
            current_service = normalize_service(service_match.group(1).strip())
            guide.setdefault(current_service, [])
            current_entry = None
            current_os = None
            collecting_steps = False
            continue

        if problem_match and current_service:
            section_num = problem_match.group(1).strip()
            symptom_title = problem_match.group(2).strip()
            current_entry = {
                "section": f"{section_num} Problem: {symptom_title}",
                "symptom": symptom_title,
                "description": "",
                "steps": [],
                "steps_by_os": {"Windows": [], "macOS": [], "all": []},
                "notes": [],
            }
            guide.setdefault(current_service, []).append(current_entry)
            current_os = None
            collecting_steps = False
            continue

        # Stop service collection once we reach sections after Teams (e.g. 8. INCIDENT INFORMATION...)
        if other_top_heading.match(line) and not service_match:
            current_service = None
            current_entry = None
            current_os = None
            collecting_steps = False
            continue

        if not current_service or not current_entry:
            continue

        lower = line.casefold()
        if lower in {"windows troubleshooting:", "windows notes"}:
            current_os = "Windows"
            collecting_steps = True
            continue
        if lower in {"macos troubleshooting:", "macos notes"}:
            current_os = "macOS"
            collecting_steps = True
            continue
        if lower in {
            "windows and macos troubleshooting:",
            "troubleshooting steps:",
            "troubleshooting:",
        }:
            current_os = "all"
            collecting_steps = True
            continue
        if lower.startswith("description:"):
            collecting_steps = False
            current_entry["description"] = line.split(":", 1)[1].strip()
            continue
        if lower.startswith(("possible causes:", "expected result:", "if unresolved:")):
            collecting_steps = False
            if lower.startswith(("expected result:", "if unresolved:")):
                current_entry["notes"].append(line)
            continue

        if collecting_steps:
            if not re.match(r"^\d+\.\s+", line):
                target_bucket = current_os or "all"
                current_entry["steps_by_os"].setdefault(target_bucket, []).append(line)
                if line not in current_entry["steps"]:
                    current_entry["steps"].append(line)

    return guide, os_notes


def _get_outage(data_dir: Path, location: str, service: str) -> dict[str, Any]:
    norm_service = normalize_service(service)
    norm_location = str(location or "").strip()
    if not norm_location or not norm_service:
        return {
            "status": "missing_information",
            "outage_state": "unknown",
            "message": "Location and service are required to check outage records.",
            "records": [],
            "source": "knowledge/data/outages.csv",
        }

    rows = _read_csv(data_dir, "outages.csv")
    matches = [
        row for row in rows
        if _norm(row.get("location")) == _norm(norm_location)
        and _norm(normalize_service(row.get("service"))) == _norm(norm_service)
    ]

    if not matches:
        return {
            "status": "unknown",
            "outage_state": "unknown",
            "message": "No matching outage record was found; outage status is unknown.",
            "records": [],
            "source": "knowledge/data/outages.csv",
        }

    # Choose the latest record by last_updated timestamp text.
    matches.sort(key=lambda row: row.get("last_updated", ""), reverse=True)
    latest = matches[0]
    record = {
        key: latest.get(key, "")
        for key in (
            "outage_ref", "location", "service", "status",
            "update_text", "last_updated"
        )
    }
    rec_status = _norm(record.get("status"))

    if rec_status in {"active", "ongoing", "in progress", "in-progress"}:
        return {
            "status": "found",
            "outage_state": "active",
            "message": "Matching synthetic active outage record found; this is not live outage status.",
            "records": [record],
            "source": "knowledge/data/outages.csv",
        }

    if rec_status == "unknown":
        return {
            "status": "unknown",
            "outage_state": "unknown",
            "message": "Latest synthetic outage record states status is Unknown; do not assume no outage exists.",
            "records": [record],
            "source": "knowledge/data/outages.csv",
        }

    if rec_status in {"resolved", "inactive"}:
        return {
            "status": "found",
            "outage_state": rec_status,
            "message": "Latest synthetic outage record is marked Resolved/Inactive; this is historical demo data, not live status.",
            "records": [record],
            "source": "knowledge/data/outages.csv",
        }

    return {
        "status": "found",
        "outage_state": "unclear",
        "message": f"Outage record has unrecognized status {record.get('status')!r}; treat as unverified.",
        "records": [record],
        "source": "knowledge/data/outages.csv",
    }


def _search_incidents(
    data_dir: Path, location: str, service: str, symptom: str
) -> dict[str, Any]:
    norm_service = normalize_service(service)
    if not norm_service:
        return {
            "status": "missing_information",
            "records": [],
            "source": "knowledge/data/incidents.csv",
            "message": "Service is required to search incident history.",
        }

    rows = _read_csv(data_dir, "incidents.csv")
    service_token = _tokens(norm_service)
    query_tokens = _tokens(symptom, remove_stopwords=True) - service_token
    matches = []

    for row in rows:
        if _norm(normalize_service(row.get("service"))) != _norm(norm_service):
            continue
        if location and _norm(row.get("location")) != _norm(location):
            continue
        record_tokens = _tokens(row.get("symptom", ""), remove_stopwords=True) - service_token
        if query_tokens and record_tokens and not (query_tokens & record_tokens):
            continue
        matches.append({
            key: row.get(key, "")
            for key in (
                "incident_ref", "location", "service", "symptom",
                "operating_system", "resolution_summary", "outcome", "created_at"
            )
        })

    return {
        "status": "found" if matches else "no_match",
        "records": matches,
        "source": "knowledge/data/incidents.csv",
        "message": (
            "Matching synthetic incident-history records found."
            if matches else "No matching incident-history records found."
        ),
    }


def _retrieve_guidance(
    knowledge_dir: Path, service: str, operating_system: str, symptom: str
) -> dict[str, Any]:
    norm_service = normalize_service(service)
    norm_os = normalize_os(operating_system)
    if not norm_service or not norm_os or not str(symptom or "").strip():
        return {
            "status": "missing_information",
            "message": "Service, operating system, and symptom are required to retrieve guidance.",
            "guidance": [],
            "source": "knowledge/FINAL KNOWLEDGE SOURCE.docx",
        }

    guide_path = knowledge_dir / "FINAL KNOWLEDGE SOURCE.docx"
    guide, all_os_notes = _load_guide(guide_path)

    service_key = next(
        (name for name in guide if _norm(name) == _norm(norm_service)), None
    )
    if not service_key:
        return {
            "status": "no_match",
            "message": "No troubleshooting guide section matches this service.",
            "guidance": [],
            "source": "knowledge/FINAL KNOWLEDGE SOURCE.docx",
        }

    service_tokens = _tokens(service_key)
    query_tokens = _tokens(symptom, remove_stopwords=True) - service_tokens
    norm_query = _norm(symptom)

    scored_matches: list[tuple[int, dict[str, Any]]] = []

    for entry in guide[service_key]:
        heading_raw = entry.get("symptom", "")
        desc_raw = entry.get("description", "")
        heading = _norm(heading_raw)
        heading_tokens = _tokens(heading_raw, remove_stopwords=True) - service_tokens
        desc_tokens = _tokens(desc_raw, remove_stopwords=True) - service_tokens

        heading_overlap = query_tokens & heading_tokens
        desc_overlap = query_tokens & desc_tokens
        phrase_hit = bool(
            norm_query and (norm_query in heading or heading in norm_query)
        )

        # Require either a phrase match, heading keyword overlap, or meaningful
        # description overlap (avoid matching solely on the service name).
        score = (
            (10 if phrase_hit else 0)
            + len(heading_overlap) * 3
            + len(desc_overlap)
        )
        if score <= 0:
            continue

        steps_by_os = entry.get("steps_by_os", {})
        if norm_os in {"Windows", "macOS"}:
            os_steps = list(steps_by_os.get(norm_os, []))
            shared_steps = list(steps_by_os.get("all", []))
            selected_steps = os_steps if os_steps else shared_steps
            if os_steps and shared_steps:
                for st in shared_steps:
                    if st not in selected_steps:
                        selected_steps.append(st)
        else:
            selected_steps = list(entry.get("steps", []))

        scored_matches.append((
            score,
            {
                "section": entry.get("section", heading_raw),
                "symptom": heading_raw,
                "description": desc_raw,
                "steps": selected_steps,
                "notes": list(entry.get("notes", [])),
                "match_terms": sorted(heading_overlap | desc_overlap),
                "score": score,
            },
        ))

    if not scored_matches:
        return {
            "status": "no_match",
            "message": "No matching symptom section was found in the guide.",
            "guidance": [],
            "source": "knowledge/FINAL KNOWLEDGE SOURCE.docx",
        }

    scored_matches.sort(key=lambda item: item[0], reverse=True)
    # Pick the single best-matching problem section so employees get focused steps.
    matches = [scored_matches[0][1]]

    os_notes = all_os_notes.get(norm_os, [])
    return {
        "status": "found",
        "message": "Guidance retrieved from the supplied synthetic demonstration guide.",
        "guidance": matches,
        "operating_system_notes": os_notes,
        "source": "knowledge/FINAL KNOWLEDGE SOURCE.docx",
    }


def _normalize_step_tokens(step: str) -> set[str]:
    """Normalize a troubleshooting step into meaningful action/object keywords."""
    tokens = _tokens(step, remove_stopwords=True)
    action_noise = {
        "check", "verify", "confirm", "inspect", "try", "test", "review",
        "ensure", "make", "sure", "please", "available", "correct", "expected",
        "appropriate", "approved", "using", "use", "once", "displayed",
    }
    return tokens - action_noise


def _filter_attempted_steps(
    recommended_steps: list[str], attempted_steps: list[str]
) -> dict[str, Any]:
    if not isinstance(recommended_steps, list):
        recommended_steps = []
    if not isinstance(attempted_steps, list):
        attempted_steps = []

    attempted_sets = [
        (_norm(step), _normalize_step_tokens(step))
        for step in attempted_steps
        if str(step or "").strip()
    ]

    remaining = []
    removed = []

    for step in recommended_steps:
        step_norm = _norm(step)
        current = _normalize_step_tokens(step)
        is_attempted = False

        for att_norm, att_tokens in attempted_sets:
            if step_norm == att_norm:
                is_attempted = True
                break
            if not current or not att_tokens:
                continue
            if current == att_tokens:
                is_attempted = True
                break

            common = current.intersection(att_tokens)
            smaller = min(len(current), len(att_tokens))
            if smaller >= 2 and (len(common) / smaller) >= 0.75:
                is_attempted = True
                break

        if is_attempted:
            removed.append(step)
        else:
            remaining.append(step)

    return {
        "remaining_steps": remaining,
        "already_attempted": removed,
        "message": (
            "Normalized keyword-based filtering applied. "
            "Matching attempted steps are excluded while preserving step order."
        ),
    }


def _inspect_escalation_rule(
    data_dir: Path,
    service: str,
    symptom: str,
    attempted_count: int = 0,
) -> dict[str, Any]:
    norm_service = normalize_service(service)
    if not norm_service or not str(symptom or "").strip():
        return {
            "status": "missing_information",
            "rule": None,
            "approved": False,
            "threshold_met": False,
            "source": "knowledge/data/escalation_rules.json",
            "message": "Service and symptom are required to inspect escalation rules.",
        }

    path = data_dir / "escalation_rules.json"
    if not path.is_file():
        raise FileNotFoundError(f"Required data file is missing: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    service_rules = [
        rule for rule in data.get("service_rules", [])
        if _norm(normalize_service(rule.get("service"))) == _norm(norm_service)
    ]

    service_tokens = _tokens(norm_service)
    query_tokens = _tokens(symptom, remove_stopwords=True) - service_tokens

    matches = []
    for rule in service_rules:
        kw_tokens = _tokens(" ".join(rule.get("symptom_keywords", [])), remove_stopwords=True) - service_tokens
        if query_tokens & kw_tokens:
            matches.append(rule)

    if not matches:
        return {
            "status": "no_match",
            "rule": None,
            "approved": False,
            "threshold_met": False,
            "source": "knowledge/data/escalation_rules.json",
            "message": "No illustrative escalation rule matched.",
        }

    matched_rule = matches[0]
    threshold = int(matched_rule.get("escalate_after_attempts", 3) or 3)
    threshold_met = attempted_count >= threshold

    return {
        "status": "illustrative_only",
        "rule": matched_rule,
        "approved": False,
        "threshold_met": threshold_met,
        "attempted_count": attempted_count,
        "escalate_after_attempts": threshold,
        "source": "knowledge/data/escalation_rules.json",
        "message": (
            "This rule is illustrative and unapproved (confirm with trainer before real use). "
            + (
                f"Attempted steps ({attempted_count}) meet the illustrative threshold ({threshold}); human review for escalation is recommended."
                if threshold_met
                else f"Attempted steps ({attempted_count}) are below the illustrative threshold ({threshold}); human review is still required if unresolved."
            )
        ),
    }


def _find_existing_ticket(
    data_dir: Path, employee_id: str, location: str, issue: str
) -> dict[str, Any]:
    if not str(employee_id or "").strip() or not str(location or "").strip() or not str(issue or "").strip():
        return {
            "status": "missing_information",
            "records": [],
            "source": "knowledge/data/tickets.csv",
            "message": "Employee ID, location, and issue are required to search tickets.",
        }

    rows = _read_csv(data_dir, "tickets.csv")
    matches = []
    req_norm = _norm(issue)
    req_tokens = _tokens(issue, remove_stopwords=True)

    for row in rows:
        if _norm(row.get("employee_id")) != _norm(employee_id):
            continue
        if _norm(row.get("location")) != _norm(location):
            continue
        if _norm(row.get("status")) not in {"open", "in progress"}:
            continue

        existing_issue = _norm(row.get("issue"))
        existing_tokens = _tokens(row.get("issue", ""), remove_stopwords=True)
        substring_match = req_norm in existing_issue or existing_issue in req_norm
        overlap = req_tokens & existing_tokens
        token_match = bool(overlap) and (
            len(overlap) >= 2
            or (min(len(req_tokens), len(existing_tokens)) > 0 and len(overlap) / min(len(req_tokens), len(existing_tokens)) >= 0.6)
        )

        if substring_match or token_match:
            matches.append({
                key: row.get(key, "")
                for key in (
                    "ticket_id", "employee_id", "location", "issue",
                    "priority", "created_at", "status"
                )
            })

    return {
        "status": "candidate_found" if matches else "no_match",
        "records": matches,
        "source": "knowledge/data/tickets.csv",
        "message": (
            "Potential matching synthetic ticket found; verify before reuse."
            if matches else "No matching open or in-progress ticket was found."
        ),
    }


def make_advisory_decision(
    employee_id: str,
    location: str,
    service: str,
    issue: str,
    operating_system: str,
    attempted_steps: list[str] | None = None,
    issue_resolved: bool | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """
    Run the deterministic advisory decision flow.

    Required:
        employee_id, location, service, issue, operating_system

    Optional:
        attempted_steps: steps already tried by the user
        issue_resolved: True, False, or None (not yet answered)
        project_root: folder containing data/ and knowledge/

    This function is read-only. It never creates or edits tickets.
    """
    result = _base_result()
    attempted_steps = attempted_steps or []

    validation = validate_incident_details_data(
        employee_id=employee_id,
        location=location,
        service=service,
        issue=issue,
        operating_system=operating_system,
    )
    if validation["status"] != "complete":
        result["status"] = "missing_information"
        result["missing_information"] = validation["missing_fields"]
        result["recommendation"] = (
            "Please provide the missing required incident details before "
            "the agent checks outage or troubleshooting information."
        )
        result["rules_applied"].append("Required incident details are validated.")
        result["human_review_needed"] = False
        return result

    if not isinstance(attempted_steps, list) or any(
        not isinstance(step, str) for step in attempted_steps
    ):
        result["status"] = "invalid_input"
        result["missing_information"] = [
            "attempted_steps must be a list of text values."
        ]
        result["recommendation"] = "Correct the attempted-steps input and try again."
        return result

    if issue_resolved not in (True, False, None):
        result["status"] = "invalid_input"
        result["missing_information"] = [
            "issue_resolved must be True, False, or None."
        ]
        result["recommendation"] = "Provide a valid resolution status."
        return result

    norm_service = validation["normalized"]["service"]
    norm_os = validation["normalized"]["operating_system"]
    norm_location = validation["normalized"]["location"]
    norm_emp = validation["normalized"]["employee_id"]
    norm_issue = validation["normalized"]["issue"]

    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    knowledge_dir = root

    result["rules_applied"].append(
        "Required incident information was supplied and validated."
    )

    try:
        # Rule: outage check must happen before any troubleshooting retrieval.
        outage = _get_outage(data_dir, norm_location, norm_service)
        result["evidence"].append({
            "type": "outage_lookup",
            "source": outage.get("source", "knowledge/data/outages.csv"),
            "details": outage,
        })
        result["rules_applied"].append(
            "Outage records were checked before troubleshooting."
        )

        if outage["status"] == "unknown" or outage.get("outage_state") == "unknown":
            result["status"] = "outage_unknown"
            result["recommendation"] = (
                "The outage status could not be confirmed from the available "
                "records (status is unknown). Do not assume that no outage exists "
                "or that the service is working. Please verify with the support team."
            )
            result["human_review_needed"] = True
            return result

        outage_record = outage["records"][0]
        outage_status = _norm(outage_record.get("status"))

        if outage_status in {"active", "ongoing", "in progress", "in-progress"}:
            result["status"] = "active_outage"
            result["recommendation"] = (
                "A matching active outage is recorded. Share the recorded "
                "outage update and do not proceed with normal troubleshooting."
            )
            result["human_review_needed"] = True
            return result

        if outage_status not in {"resolved", "inactive"}:
            result["status"] = "outage_status_unclear"
            result["recommendation"] = (
                "A matching outage record exists, but its status is not clearly "
                "Active, Resolved, or Inactive. Normal troubleshooting has been "
                "paused until the status is verified."
            )
            result["limitations"].append(
                f"Unrecognized outage status value: {outage_record.get('status')!r}."
            )
            result["human_review_needed"] = True
            return result

        result["rules_applied"].append(
            "No active outage is indicated by the latest matching synthetic record."
        )

        # Search incident history for context; this does not decide the outcome.
        incidents = _search_incidents(data_dir, norm_location, norm_service, norm_issue)
        result["evidence"].append({
            "type": "incident_history",
            "source": incidents["source"],
            "details": incidents,
        })

        # Retrieve guidance from the supplied guide.
        guidance = _retrieve_guidance(
            knowledge_dir, norm_service, norm_os, norm_issue
        )
        result["evidence"].append({
            "type": "troubleshooting_guidance",
            "source": guidance.get("source", "knowledge/FINAL KNOWLEDGE SOURCE.docx"),
            "details": guidance,
        })
        result["rules_applied"].append(
            "Troubleshooting guidance was searched using service, OS, and symptom."
        )

        if guidance["status"] != "found":
            result["status"] = "guidance_unavailable"
            result["recommendation"] = (
                "No matching troubleshooting instructions were found in the "
                "supplied guide. Do not invent steps; contact the support team "
                "or request clarification."
            )
            result["human_review_needed"] = True
            return result

        all_steps: list[str] = []
        for entry in guidance["guidance"]:
            for step in entry.get("steps", []):
                if step not in all_steps:
                    all_steps.append(step)

        filtered = _filter_attempted_steps(all_steps, attempted_steps)
        result["evidence"].append({
            "type": "attempted_step_filter",
            "source": "user-provided attempted steps and knowledge/FINAL KNOWLEDGE SOURCE.docx",
            "details": filtered,
        })
        result["rules_applied"].append(
            "Matching previously attempted steps were excluded."
        )
        result["limitations"].append(
            "Attempted-step comparison uses normalized keyword matching; phrasing differences may need human review."
        )

        if not filtered["remaining_steps"]:
            result["status"] = "no_new_steps"
            result["recommendation"] = (
                "All matching guide steps appear to have already been attempted, "
                "or no usable steps were extracted. Do not repeat them. "
                "Human support is recommended."
            )
            escalation = _inspect_escalation_rule(
                data_dir, norm_service, norm_issue, attempted_count=len(attempted_steps)
            )
            result["evidence"].append({
                "type": "escalation_rule_lookup",
                "source": escalation["source"],
                "details": escalation,
            })
            ticket = _find_existing_ticket(data_dir, norm_emp, norm_location, norm_issue)
            result["evidence"].append({
                "type": "existing_ticket_lookup",
                "source": ticket["source"],
                "details": ticket,
            })
            result["human_review_needed"] = True
            return result

        if issue_resolved is True:
            result["status"] = "resolved"
            result["recommendation"] = (
                "The user reports that the issue is resolved. Provide a concise "
                "resolution summary; no further troubleshooting is recommended."
            )
            result["human_review_needed"] = False
            return result

        result["recommendation"] = (
            "Try the following remaining troubleshooting steps, then confirm "
            "whether the issue is resolved:\n- "
            + "\n- ".join(filtered["remaining_steps"])
        )

        if issue_resolved is None:
            result["status"] = "guidance_provided"
            result["recommendation"] += (
                "\n\nHas the issue been resolved after trying these steps?"
            )
            return result

        # issue_resolved is False: inspect, but do not apply, unapproved escalation.
        escalation = _inspect_escalation_rule(
            data_dir, norm_service, norm_issue, attempted_count=len(attempted_steps)
        )
        result["evidence"].append({
            "type": "escalation_rule_lookup",
            "source": escalation["source"],
            "details": escalation,
        })
        result["limitations"].append(
            "Escalation thresholds and priority mappings are not trainer-approved. "
            "No automatic escalation decision or ticket creation is performed."
        )
        result["human_review_needed"] = True

        ticket = _find_existing_ticket(data_dir, norm_emp, norm_location, norm_issue)
        result["evidence"].append({
            "type": "existing_ticket_lookup",
            "source": ticket["source"],
            "details": ticket,
        })
        result["rules_applied"].append(
            "Existing open or in-progress tickets were checked to avoid duplicates."
        )

        if ticket["status"] == "candidate_found":
            result["status"] = "unresolved_existing_ticket"
            result["recommendation"] += (
                "\n\nThe issue remains unresolved. A possible existing ticket "
                "was found. Verify it with the support team rather than creating "
                "a duplicate."
            )
        else:
            result["status"] = "unresolved_human_review"
            result["recommendation"] += (
                "\n\nThe issue remains unresolved. No matching open ticket was "
                "found in the synthetic records. Escalation and any ticket "
                "creation require human review because the approved thresholds "
                "and priority rules are not available."
            )

        return result

    except (OSError, ValueError, KeyError, json.JSONDecodeError, RuntimeError) as exc:
        result["status"] = "data_or_processing_error"
        result["recommendation"] = (
            "The advisory process could not safely complete. Check the listed "
            "project files and their required columns, then try again."
        )
        result["limitations"].append(str(exc))
        result["human_review_needed"] = True
        return result


if __name__ == "__main__":
    example = make_advisory_decision(
        employee_id="E1001",
        location="Chennai",
        service="VPN",
        issue="Cannot connect to VPN",
        operating_system="Windows",
        attempted_steps=[],
        issue_resolved=None,
    )
    print(json.dumps(example, indent=4, ensure_ascii=False))

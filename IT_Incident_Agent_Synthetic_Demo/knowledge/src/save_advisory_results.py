
"""
Save completed advisory results locally.

Synthetic demonstration project.
No external services or agent workflow integration.
Original project data is not modified.
"""

import json
import hashlib
from pathlib import Path
from datetime import datetime
from uuid import uuid4


# Project root is the parent of the src folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Results are stored separately from original project data.
RESULTS_DIR = PROJECT_ROOT / "results"


def save_advisory_result(
    user_request: str,
    inputs: dict,
    recommendation: str,
    evidence: list,
    limitations: list
) -> dict:
    """
    Save one completed advisory result locally.

    Avoids duplicate results and preserves earlier records.
    """

    # 1. Validate required information.
    if not user_request or not user_request.strip():
        return {
            "status": "invalid_input",
            "message": "User request cannot be empty."
        }

    if not recommendation or not recommendation.strip():
        return {
            "status": "invalid_input",
            "message": "Recommendation cannot be empty."
        }

    try:
        # 2. Prepare the information to be saved.
        record_data = {
            "user_request": user_request.strip(),
            "inputs": inputs,
            "recommendation": recommendation.strip(),
            "evidence": evidence,
            "limitations": limitations
        }

        # 3. Generate a fingerprint to detect duplicates.
        fingerprint = hashlib.sha256(
            json.dumps(
                record_data,
                sort_keys=True,
                ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()

        # 4. Create the results directory if it doesn't exist.
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        # 5. Check whether the same result was already saved.
        for existing_file in RESULTS_DIR.glob("*.json"):

            with existing_file.open("r", encoding="utf-8") as f:
                existing_record = json.load(f)

            if existing_record.get("fingerprint") == fingerprint:
                return {
                    "status": "duplicate",
                    "message": "This advisory result has already been saved.",
                    "record_id": existing_record.get("record_id")
                }

        # 6. Generate a unique result ID.
        record_id = "ADV-" + uuid4().hex[:10].upper()

        # 7. Create the completed result record.
        record = {
            "record_id": record_id,
            "saved_at": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            **record_data,
            "fingerprint": fingerprint
        }

        # 8. Save in a separate JSON file.
        # Mode 'x' prevents accidentally overwriting an existing file.
        result_file = RESULTS_DIR / f"{record_id}.json"

        with result_file.open("x", encoding="utf-8") as f:
            json.dump(
                record,
                f,
                indent=4,
                ensure_ascii=False
            )

        return {
            "status": "saved",
            "message": "Advisory result saved successfully.",
            "record_id": record_id,
            "saved_at": record["saved_at"],
            "file": str(result_file)
        }

    except (OSError, ValueError, TypeError) as e:
        return {
            "status": "save_failed",
            "message": f"Could not save advisory result: {e}"
        }


# --------------------------------------------------
# SIMPLE TEST
# --------------------------------------------------

if __name__ == "__main__":

    result = save_advisory_result(
        user_request="VPN is not connecting on Windows.",
        inputs={
            "service": "VPN",
            "operating_system": "Windows",
            "symptom": "Unable to connect"
        },
        recommendation=(
            "Follow the troubleshooting instructions "
            "provided in the demonstration guide."
        ),
        evidence=[
            "knowledge/Download IT Guide.docx",
            "data/incidents.csv"
        ],
        limitations=[
            "Synthetic demonstration data only.",
            "Live outage status was not verified."
        ]
    )

    print("\nSAVE RESULT:")
    print(json.dumps(result, indent=4))

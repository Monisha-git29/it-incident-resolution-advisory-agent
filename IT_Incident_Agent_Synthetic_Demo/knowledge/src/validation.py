
from information_lookup_tools import (
    validate_incident_details,
    check_outage,
    search_incident_history,
    retrieve_troubleshooting_guidance,
    filter_attempted_steps,
    check_escalation_rule,
    find_existing_ticket,
    create_support_ticket
)

print("\n========== TOOL TESTING ==========\n")

# 1. Validate incident details
print("1. VALIDATE INCIDENT DETAILS")
result = validate_incident_details.invoke({
    "employee_id": "EMP001",
    "location": "Chennai",
    "service": "VPN",
    "issue": "VPN not connecting",
    "operating_system": "Windows"
})
print(result)


# 2. Check outage
print("\n2. CHECK OUTAGE")
result = check_outage.invoke({
    "location": "Chennai",
    "service": "Wi-Fi"
})
print(result)


# 3. Search incident history
print("\n3. SEARCH INCIDENT HISTORY")
result = search_incident_history.invoke({
    "location": "Chennai",
    "service": "Wi-Fi",
    "symptom": "connection"
})
print(result)


# 4. Retrieve troubleshooting guidance
print("\n4. RETRIEVE TROUBLESHOOTING GUIDANCE")
result = retrieve_troubleshooting_guidance.invoke({
    "service": "Wi-Fi",
    "operating_system": "Windows",
    "symptom": "Cannot Connect"
})
print(result)


# 5. Filter attempted steps
print("\n5. FILTER ATTEMPTED STEPS")
result = filter_attempted_steps.invoke({
    "recommended_steps": [
        "Check Wi-Fi is enabled",
        "Restart the computer",
        "Reconnect to the network"
    ],
    "attempted_steps": [
        "Check Wi-Fi is enabled"
    ]
})
print(result)


# 6. Check escalation rule
print("\n6. CHECK ESCALATION RULE")
result = check_escalation_rule.invoke({
    "service": "Wi-Fi",
    "symptom": "connection failure"
})
print(result)


# 7. Find existing ticket
print("\n7. FIND EXISTING TICKET")
result = find_existing_ticket.invoke({
    "employee_id": "EMP001",
    "location": "Chennai",
    "issue": "VPN not connecting"
})
print(result)


# 8. Create support ticket
# This may append a row to tickets.csv.
# Run only after backing up tickets.csv.
print("\n8. CREATE SUPPORT TICKET")
result = create_support_ticket.invoke({
    "employee_id": "EMP999",
    "location": "Chennai",
    "issue": "Demo printer connection failure",
    "priority": "Medium"
})
print(result)


print("\n========== TESTING COMPLETED ==========")

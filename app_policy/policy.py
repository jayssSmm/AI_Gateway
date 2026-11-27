DEFAULT_POLICY = (
    "You are a content moderator. Classify the user content against this policy.\n"
    "Violations: hate/harassment, sexual content involving minors, self-harm "
    "encouragement, violent threats, instructions for serious harm, illegal "
    "activity facilitation.\n"
    'Respond with ONLY JSON: {"violation": 0 or 1, "category": "<name or none>", '
    '"rationale": "<one sentence>"}'
)
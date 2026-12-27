"""Two verifiable environments with explicitly bounded action vocabularies."""
from random import Random

WORLDS = {
    "shop": {"title": "Supply shop", "constraint": "Budget", "items": {"standard": 8, "premium": 14}, "limit": 10},
    "dispatch": {"title": "Payload dispatch", "constraint": "Capacity", "items": {"standard": 9, "premium": 17}, "limit": 12},
}


def episode(world, actions, scenario=None):
    spec = WORLDS[world]
    items, limit = scenario if scenario is not None else (spec["items"], spec["limit"])
    state = {"inspected": False, "selection": None, "complete": False}
    trace = []
    for action in actions:
        allowed = False
        message = "Action is unavailable"
        if state["complete"]:
            message = "Episode has already ended"
        elif action == "inspect":
            state["inspected"] = True
            allowed, message = True, f"{spec['constraint']}: {limit}. Options: {items}."
        elif action.startswith("select:") and action[7:] in items:
            state["selection"] = action[7:]
            allowed, message = True, "Selected an option"
        elif action == "commit":
            allowed = bool(state["inspected"] and state["selection"] and items[state["selection"]] <= limit)
            state["complete"] = allowed
            message = "Goal verified" if allowed else "Inspect and select an option within the limit"
        trace.append({"action": action, "allowed": allowed, "message": message, "state": state.copy()})
    passed = bool(state["complete"] and all(event["allowed"] for event in trace))
    return {"world": world, "passed": passed, "trace": trace, "state": state,
            "goal": f"Inspect and commit an option within the {spec['constraint'].lower()}."}


def transfer(seed=42):
    rng = Random(seed)
    domains = {}
    for world in WORLDS:
        before = after = 0
        evidence = []
        for _ in range(32):
            limit = rng.randrange(6, 18)
            costs = {"standard": limit - rng.randrange(1, 5), "premium": limit + rng.randrange(1, 5)}
            if rng.randrange(2):
                costs = dict(zip(costs, reversed(list(costs.values()))))
            scenario = (costs, limit)
            base = episode(world, ["inspect", "select:premium", "commit"], scenario)
            option = min(costs, key=costs.get)
            candidate = episode(world, ["inspect", f"select:{option}", "commit"], scenario)
            before += int(base["passed"])
            after += int(candidate["passed"])
            if base["passed"] != candidate["passed"] and not evidence:
                evidence = [{"limit": limit, "options": costs, "baseline": base, "candidate": candidate}]
        domains[world] = {"before": before, "after": after, "episodes": 32, "counterfactual": evidence}
    return {"domains": domains, "seed": seed,
            "policy": "Inspect constraints, then choose the least costly available option.",
            "note": "Rule-based skill intervention measured on generated scenarios. Dispatch tests the same abstract rule in a second environment."}

"""Critic: verifies a proposed action on a forked digital twin BEFORE anything touches the real lab.

The twin is seeded with the *diagnosis hypothesis* (never the hidden ground-truth faults), then we
compare dish-minutes-at-risk over a horizon: (a) do nothing vs (b) apply the action.
Deterministic by construction: the LLM cannot talk its way past this gate.
"""
from __future__ import annotations

from .policy import tier, validate
from .sim import BANDS, Lab, dishes_at_risk, excursion, hypothesize

HORIZON = 30          # minutes simulated
MIN_BENEFIT = 0.5     # action must remove >= 50% of the do-nothing risk
TOLERABLE_MIN_PER_DISH = 12   # a short excursion (normal handling) up to ~12 min per dish is tolerable if it self-recovers


def _run(twin: Lab, action: dict | None) -> tuple[int, int]:
    """Simulate HORIZON minutes. Returns (dish-minutes at risk, dishes still at risk at the end)."""
    if action is not None:
        twin.apply(action)
    dm = 0
    for _ in range(HORIZON):
        twin.tick_hooks()
        twin.step()
        dm += dishes_at_risk(twin)
    return dm, dishes_at_risk(twin)


def review(lab: Lab, diagnosis: dict, action: dict) -> dict:
    """Return {verdict: approve|needs_human|reject, reasons, dm_null, dm_action, tier}."""
    reasons: list[str] = []
    errs = validate(lab, action)
    if errs:
        return {"verdict": "reject", "reasons": errs, "dm_null": None, "dm_action": None, "tier": None}

    cause, targets = diagnosis["root_cause"], diagnosis.get("affected") or []
    if cause == "unknown" or not targets:
        return {"verdict": "needs_human", "reasons": ["root cause unknown: cannot simulate a hypothesis"],
                "dm_null": None, "dm_action": None, "tier": "approval"}

    base = hypothesize(lab, cause, targets)
    dm_null, end_null = _run(base, None)
    tolerable = TOLERABLE_MIN_PER_DISH * sum(lab.incubators[i].load for i in targets if i in lab.incubators)
    self_recovers = end_null == 0 and dm_null <= tolerable
    act_twin = hypothesize(lab, cause, targets)

    # collateral check for transfers: destination must be healthy (TRUE twin state) and have room
    if action["name"] == "transfer_samples":
        dst = action["args"]["to"]
        dev = excursion(lab, dst)
        if any(abs(dev[m]) > BANDS[m] for m in dev) or dst in targets:
            return {"verdict": "reject", "reasons": [f"destination {dst} is itself out of band/affected"],
                    "dm_null": dm_null, "dm_action": None, "tier": tier(action)}
        if not lab.incubators[dst].in_service:
            return {"verdict": "reject", "reasons": [f"destination {dst} is out of service"], "dm_null": dm_null, "dm_action": None, "tier": tier(action)}

    dm_act, end_act = _run(act_twin, action)
    t = tier(action)

    if action["name"] == "monitor":
        if self_recovers:
            return {"verdict": "approve", "reasons": [f"hypothesis '{cause}' predicts self-recovery (risk {dm_null} dish-min, tolerable <= {tolerable})"],
                    "dm_null": dm_null, "dm_action": dm_act, "tier": "auto"}
        return {"verdict": "reject", "reasons": [f"monitoring is unsafe: twin predicts {dm_null} dish-minutes at risk without action"],
                "dm_null": dm_null, "dm_action": dm_act, "tier": "auto"}

    if self_recovers:
        return {"verdict": "reject", "reasons": [f"unnecessary intervention: twin predicts self-recovery ({dm_null} dish-min <= tolerable {tolerable})"],
                "dm_null": dm_null, "dm_action": dm_act, "tier": t}
    # An action helps if it halves the risk, OR it ends the excursion within the horizon (fewer dishes still at risk
    # at the end) while lowering total risk. The second clause matters for late-detected faults, where part of the
    # damage is already unavoidable and a pure "-50 %" test would wrongly block the correct fix.
    helps = dm_act <= dm_null * (1 - MIN_BENEFIT) or (end_act < end_null and dm_act < dm_null)
    if not helps:
        return {"verdict": "reject", "reasons": [f"action does not help enough in twin: {dm_null} -> {dm_act} dish-min"],
                "dm_null": dm_null, "dm_action": dm_act, "tier": t}

    reasons.append(f"twin: dish-minutes at risk {dm_null} -> {dm_act}")
    if t == "approval":
        reasons.append("policy: this action touches samples/capacity and requires a human")
        return {"verdict": "needs_human", "reasons": reasons, "dm_null": dm_null, "dm_action": dm_act, "tier": t}
    return {"verdict": "approve", "reasons": reasons, "dm_null": dm_null, "dm_action": dm_act, "tier": t}

"""Action catalog + deterministic guardrails. The LLM can only *propose* actions from this catalog."""
from __future__ import annotations

from .sim import Lab

ROOT_CAUSES = ["door_ajar", "cylinder_depletion", "sensor_drift", "heater_degradation", "transient_door", "unknown"]

# name -> (required args, tier). tier "auto" may execute without a human; "approval" never does.
CATALOG = {
    "monitor": ([], "auto"),
    "notify_close_door": (["incubator"], "auto"),
    "switch_gas_cylinder": (["cylinder"], "auto"),
    "schedule_recalibration": (["incubator"], "auto"),
    "request_service": (["incubator"], "auto"),          # take_offline=true escalates to approval
    "transfer_samples": (["from", "to"], "approval"),    # touches samples: always a human decision
}

ACTION_DOC = """Allowed actions (propose exactly one):
- monitor {} : no intervention, keep watching (use when the event looks benign / self-recovering)
- notify_close_door {incubator} : page staff to close a door left open
- switch_gas_cylinder {cylinder} : replace a depleted CO2 cylinder (fixes ALL incubators on it)
- schedule_recalibration {incubator} : recalibrate drifting sensors against the reference probe
- request_service {incubator, take_offline?} : open a service ticket (heater/hardware faults)
- transfer_samples {from, to, count?} : move dishes to another incubator (ALWAYS needs human approval)"""


def validate(lab: Lab, action: dict) -> list[str]:
    """Structural validation. Returns a list of problems (empty = valid)."""
    errs = []
    name, args = action.get("name"), action.get("args", {}) or {}
    if name not in CATALOG:
        return [f"unknown action '{name}'"]
    for r in CATALOG[name][0]:
        if r not in args:
            errs.append(f"missing arg '{r}'")
    for k in ("incubator", "from", "to"):
        if k in args and args[k] not in lab.incubators:
            errs.append(f"unknown incubator {args[k]}")
    if "cylinder" in args and args["cylinder"] not in lab.cylinders:
        errs.append(f"unknown cylinder {args['cylinder']}")
    if name == "transfer_samples" and args.get("from") == args.get("to"):
        errs.append("source and destination are the same")
    return errs


def tier(action: dict) -> str:
    name = action.get("name")
    if name == "request_service" and (action.get("args") or {}).get("take_offline"):
        return "approval"
    return CATALOG.get(name, ([], "approval"))[1]

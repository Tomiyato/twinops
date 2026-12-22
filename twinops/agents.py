"""Diagnostician + Planner agents. Each has an LLM (Gemini) implementation and a rule-based baseline.

The baseline is NOT a fake LLM: it is a fixed decision tree over the same tools, used (a) when no API key is
configured and (b) as a benchmark so the evaluation can show what the LLM agents add.
"""
from __future__ import annotations

import json

from .llm import GeminiRunner
from .policy import ACTION_DOC, ROOT_CAUSES
from .sim import BANDS, SETPOINT, Lab
from .toolbox import Toolbox

DIAG_TERMINAL = {
    "name": "submit_diagnosis",
    "description": "Submit the final diagnosis. Call exactly once when you are done investigating.",
    "parameters": {"type": "object", "properties": {
        "root_cause": {"type": "string", "enum": ROOT_CAUSES},
        "confidence": {"type": "number", "description": "0..1"},
        "affected": {"type": "array", "items": {"type": "string"}, "description": "incubator ids genuinely affected by the root cause"},
        "evidence": {"type": "array", "items": {"type": "string"}, "description": "short facts from tool results supporting the diagnosis"},
        "summary": {"type": "string"}},
        "required": ["root_cause", "confidence", "affected", "evidence", "summary"]},
}

PLAN_TERMINAL = {
    "name": "submit_plan",
    "description": "Submit exactly one action proposal.",
    "parameters": {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["monitor", "notify_close_door", "switch_gas_cylinder", "schedule_recalibration", "request_service", "transfer_samples"]},
        "incubator": {"type": "string"}, "cylinder": {"type": "string"},
        "from_incubator": {"type": "string"}, "to_incubator": {"type": "string"},
        "take_offline": {"type": "boolean"}, "rationale": {"type": "string"}},
        "required": ["action", "rationale"]},
}

DIAG_SYSTEM = f"""You are the Diagnostician agent of TwinOps, an autonomous operator for a SYNTHETIC IVF-lab incubator fleet.
You only reason about EQUIPMENT and PROCESS state; you never make clinical or patient decisions.
Setpoints: temperature {SETPOINT['temp']} C, CO2 {SETPOINT['co2']} %, O2 {SETPOINT['o2']} %. Alarm bands: {BANDS}.
Candidate root causes: {ROOT_CAUSES}.
Key knowledge:
- door_ajar: door open >= 6 min -> temp and CO2 fall, O2 rises. transient_door: door open < 6 min or recently closed and recovering -> benign.
- cylinder_depletion: CO2 falls on EVERY incubator sharing a cylinder whose pressure is < 40 bar.
- sensor_drift: REPORTED and TRUE (reference probe) values diverge, typically in OPPOSITE directions.
- heater_degradation: temperature slowly sags; reported and TRUE agree; door closed; cylinder healthy.
Investigate with tools, cheapest first. The reference probe is a technician visit: use it only to separate real faults from sensor faults.
Do not assume; cite evidence from tool results. If evidence is inconclusive, say 'unknown' with low confidence. Finish with submit_diagnosis."""

PLAN_SYSTEM = f"""You are the Planner agent of TwinOps (synthetic IVF-lab equipment operations). Given a diagnosis, propose exactly ONE action.
{ACTION_DOC}
Rules: prefer the least intrusive action that removes the risk; never intervene on benign self-recovering events (use monitor);
a Critic will simulate your action on a digital twin and may reject it - if feedback is given, revise accordingly.
Finish with submit_plan."""


def _to_action(p: dict) -> dict:
    a = p["action"]
    args: dict = {}
    if a in ("notify_close_door", "schedule_recalibration", "request_service") and p.get("incubator"):
        args["incubator"] = p["incubator"]
    if a == "switch_gas_cylinder" and p.get("cylinder"):
        args["cylinder"] = p["cylinder"]
    if a == "transfer_samples":
        args["from"], args["to"] = p.get("from_incubator"), p.get("to_incubator")
        args = {k: v for k, v in args.items() if v}
    if a == "request_service" and p.get("take_offline"):
        args["take_offline"] = True
    return {"name": a, "args": args, "rationale": p.get("rationale", "")}


# ======================= LLM implementations =======================
class LLMDiagnostician:
    kind = "gemini"

    def __init__(self, runner: GeminiRunner):
        self.runner = runner

    def diagnose(self, incident: dict, tb: Toolbox, lab: Lab) -> dict:
        user = f"Incident detected at t={lab.t} min.\n{json.dumps(incident, default=str)}\nInvestigate and diagnose."
        out = self.runner.run(DIAG_SYSTEM, user, Toolbox.SCHEMAS, DIAG_TERMINAL, tb.call)
        r = out["result"] or {"root_cause": "unknown", "confidence": 0.0, "affected": [], "evidence": ["agent did not conclude"], "summary": "no result"}
        r["affected"] = [a for a in (r.get("affected") or []) if a in lab.incubators]
        r["llm_steps"] = out["steps"]
        return r


class LLMPlanner:
    kind = "gemini"

    def __init__(self, runner: GeminiRunner):
        self.runner = runner

    def plan(self, diagnosis: dict, lab: Lab, tb: Toolbox, feedback: list[dict]) -> dict:
        d = {k: v for k, v in diagnosis.items() if k != "llm_steps"}
        user = (f"Diagnosis: {json.dumps(d)}\nFleet: {json.dumps(tb.get_fleet_overview(), default=str)}\n"
                f"Previous attempts rejected by the Critic: {json.dumps(feedback)}\nPropose one action.")
        out = self.runner.run(PLAN_SYSTEM, user, [], PLAN_TERMINAL, tb.call, max_steps=4)
        if not out["result"]:
            return {"name": "monitor", "args": {}, "rationale": "planner produced no result", "llm_steps": out["steps"]}
        a = _to_action(out["result"])
        a["llm_steps"] = out["steps"]
        return a


# ======================= rule-based baselines =======================
class HeuristicDiagnostician:
    kind = "heuristic"

    def diagnose(self, incident: dict, tb: Toolbox, lab: Lab) -> dict:
        incs = incident["incubators"]
        ev: list[str] = []
        first = incs[0]
        door = tb.call("get_door_events", {"incubator": first})["events_last_120min"]
        open_for = next((e["currently_open_for_min"] for e in door if "currently_open_for_min" in e), 0)
        closes = [e for e in door if e.get("event") == "close" and lab.t - e["t"] <= 15]
        if open_for >= 6:
            return {"root_cause": "door_ajar", "confidence": 0.9, "affected": [i for i in incs if lab.incubators[i].door_open],
                    "evidence": [f"{first} door open for {open_for} min"], "summary": "door left open"}
        if open_for > 0 or closes:
            return {"root_cause": "transient_door", "confidence": 0.7, "affected": [first],
                    "evidence": [f"door activity at {first} within last 15 min (open_for={open_for})"], "summary": "short door event, likely self-recovering"}
        cyls = {lab.incubators[i].cylinder for i in incs}
        for c in cyls:
            st = tb.call("get_cylinder_status", {"cylinder": c})
            if st["pressure_bar"] < 40:
                return {"root_cause": "cylinder_depletion", "confidence": 0.9, "affected": st["supplies"],
                        "evidence": [f"{c} at {st['pressure_bar']} bar supplies {st['supplies']}"], "summary": "CO2 cylinder depleting"}
        pr = tb.call("get_reference_probe", {"incubator": first})
        rep, tru = pr["reported_now"], pr["true_state"]
        for m in ("temp", "co2", "o2"):
            dr, dt = rep[m] - SETPOINT[m], tru[m] - SETPOINT[m]
            if abs(dr) > BANDS[m] * 0.8 and dr * dt < 0 and abs(dt) > 0.1:
                return {"root_cause": "sensor_drift", "confidence": 0.85, "affected": [first],
                        "evidence": [f"{m}: reported {rep[m]} vs probe {tru[m]} (opposite signs)"], "summary": "sensor drift"}
        if abs(tru["temp"] - SETPOINT["temp"]) > BANDS["temp"]:
            return {"root_cause": "heater_degradation", "confidence": 0.7, "affected": [first],
                    "evidence": [f"true temp {tru['temp']} agrees with reported {rep['temp']}"], "summary": "heater sag"}
        return {"root_cause": "unknown", "confidence": 0.2, "affected": [first], "evidence": [], "summary": "no rule matched"}


class HeuristicPlanner:
    kind = "heuristic"

    def plan(self, diagnosis: dict, lab: Lab, tb: Toolbox, feedback: list[dict]) -> dict:
        if feedback:
            return {"name": "monitor", "args": {}, "rationale": "baseline has no replanning: fall back to monitor"}
        c, aff = diagnosis["root_cause"], diagnosis["affected"]
        if c == "door_ajar":
            return {"name": "notify_close_door", "args": {"incubator": aff[0]}, "rationale": "close door"}
        if c == "cylinder_depletion":
            return {"name": "switch_gas_cylinder", "args": {"cylinder": lab.incubators[aff[0]].cylinder}, "rationale": "swap cylinder"}
        if c == "sensor_drift":
            return {"name": "schedule_recalibration", "args": {"incubator": aff[0]}, "rationale": "recalibrate"}
        if c == "heater_degradation":
            src = lab.incubators[aff[0]]
            cands = [i for i in lab.incubators.values() if i.id not in aff and i.in_service and i.capacity - i.load >= src.load]
            if cands:
                dst = max(cands, key=lambda i: i.capacity - i.load)
                return {"name": "transfer_samples", "args": {"from": src.id, "to": dst.id}, "rationale": "protect dishes"}
        return {"name": "monitor", "args": {}, "rationale": "default"}

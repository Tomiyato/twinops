"""Tools the Diagnostician agent may call. Each is read-only; every call is traced and counted."""
from __future__ import annotations

from .memory import Memory
from .sim import SETPOINT, Lab


class Toolbox:
    def __init__(self, lab: Lab, memory: Memory):
        self.lab, self.memory = lab, memory
        self.calls: list[dict] = []

    # --- tool implementations ---
    def get_recent_readings(self, incubator: str, minutes: int = 20) -> dict:
        rows = self.lab.reported(incubator, last=max(1, min(int(minutes), 60)))
        step = max(1, len(rows) // 8)
        return {"incubator": incubator, "setpoint": SETPOINT, "readings_every_%dmin" % step: rows[::step] + ([rows[-1]] if rows and rows[::step][-1] is not rows[-1] else [])}

    def get_door_events(self, incubator: str) -> dict:
        return {"incubator": incubator, "now": self.lab.t, "events_last_120min": self.lab.door_events(incubator)}

    def get_reference_probe(self, incubator: str) -> dict:
        """Manual calibrated probe check of the TRUE chamber state. Slow/expensive: a technician must do it."""
        return {"incubator": incubator, "true_state": self.lab.reference_probe(incubator),
                "reported_now": self.lab.history[incubator][-1] if self.lab.history[incubator] else None}

    def get_cylinder_status(self, cylinder: str) -> dict:
        return self.lab.cylinder_status(cylinder)

    def get_fleet_overview(self) -> dict:
        snap = self.lab.snapshot()
        for iid, s in snap.items():
            s["cylinder"] = self.lab.incubators[iid].cylinder
        return {"now": self.lab.t, "incubators": snap, "setpoint": SETPOINT}

    def search_incident_memory(self, query: str) -> dict:
        return {"matches": self.memory.search(query)}

    # --- registry / schemas (used by both Gemini function-calling and the heuristic baseline) ---
    SCHEMAS = [
        {"name": "get_recent_readings", "description": "Recent REPORTED sensor readings (temp C, CO2 %, O2 %) for one incubator.",
         "parameters": {"type": "object", "properties": {"incubator": {"type": "string"}, "minutes": {"type": "integer"}}, "required": ["incubator"]}},
        {"name": "get_door_events", "description": "Door open/close log for an incubator, incl. how long it has currently been open.",
         "parameters": {"type": "object", "properties": {"incubator": {"type": "string"}}, "required": ["incubator"]}},
        {"name": "get_reference_probe", "description": "Independent calibrated probe reading of the TRUE chamber state. Compare against reported values to expose sensor faults. Costs a technician visit; use only when needed.",
         "parameters": {"type": "object", "properties": {"incubator": {"type": "string"}}, "required": ["incubator"]}},
        {"name": "get_cylinder_status", "description": "Gas cylinder pressure (bar) and which incubators it supplies. Regulators starve below ~40 bar.",
         "parameters": {"type": "object", "properties": {"cylinder": {"type": "string"}}, "required": ["cylinder"]}},
        {"name": "get_fleet_overview", "description": "Current state of every incubator (reported values, load, cylinder, door).",
         "parameters": {"type": "object", "properties": {}}},
        {"name": "search_incident_memory", "description": "Search past resolved incidents by keywords (metric, cause, symptom).",
         "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    ]

    def call(self, name: str, args: dict) -> dict:
        fn = getattr(self, name, None)
        if name not in {s["name"] for s in self.SCHEMAS} or fn is None:
            res = {"error": f"unknown tool {name}"}
        else:
            try:
                res = fn(**args)
            except Exception as e:  # tool errors are returned to the agent, never crash the loop
                res = {"error": f"{type(e).__name__}: {e}"}
        self.calls.append({"tool": name, "args": args, "result": res})
        return res

"""Synthetic IVF-lab digital twin: incubators, shared gas cylinders, door events, faults.

Everything here is SYNTHETIC. It models equipment/process state only (no patients,
no embryos, no clinical decisions). Written from scratch for the Zyrelyx hackathon.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Optional

SETPOINT = {"temp": 37.0, "co2": 6.0, "o2": 5.0}
# Alarm bands (abs deviation from setpoint) for the *observer*.
BANDS = {"temp": 0.5, "co2": 0.5, "o2": 0.8}

FAULT_TYPES = [
    "door_ajar",          # door left open -> temp/CO2 drop, O2 rise (real)
    "cylinder_depletion", # shared CO2 cylinder running out -> CO2 drops in all incubators on it
    "sensor_drift",       # reported value drifts, true value is fine (not real)
    "heater_degradation", # true + reported temp sag slowly (real)
    "transient_door",     # normal handling: short door opening, self-recovers (benign)
    "none",
]


@dataclass
class Incubator:
    id: str
    cylinder: str
    capacity: int = 12
    load: int = 6                       # number of dishes (abstract units)
    true: dict = field(default_factory=lambda: dict(SETPOINT))
    door_open: bool = False
    door_open_since: Optional[int] = None
    sensor_bias: dict = field(default_factory=lambda: {"temp": 0.0, "co2": 0.0, "o2": 0.0})
    heater_health: float = 1.0
    in_service: bool = True
    flagged_for_service: bool = False


@dataclass
class Cylinder:
    id: str
    pressure_bar: float = 150.0
    swapped: int = 0


class Lab:
    """Discrete-time (1 tick = 1 minute) simulator. Deepcopy-able for sandboxing."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.t = 0
        self.incubators = {
            "INC-1": Incubator("INC-1", "CYL-A", load=6),
            "INC-2": Incubator("INC-2", "CYL-A", load=3),
            "INC-3": Incubator("INC-3", "CYL-B", load=8),
            "INC-4": Incubator("INC-4", "CYL-B", load=2),
        }
        self.cylinders = {"CYL-A": Cylinder("CYL-A"), "CYL-B": Cylinder("CYL-B")}
        self.door_log: list[dict] = []          # {t, inc, event: open|close}
        self.action_log: list[dict] = []
        self.history: dict[str, list[dict]] = {i: [] for i in self.incubators}
        self.faults: list[dict] = []            # ground truth, hidden from agents
        self._cyl_leak: dict[str, float] = {}   # bar/min
        self._scheduled_close: dict[str, int] = {}
        self.maintenance_notes: list[str] = []

    # ---------- fault injection (ground truth) ----------
    def inject(self, fault: str, target: str, start: int, **kw):
        assert fault in FAULT_TYPES, fault
        self.faults.append({"type": fault, "target": target, "start": start, **kw})

    def _apply_faults(self):
        for f in self.faults:
            if self.t < f["start"]:
                continue
            tgt, typ = f["target"], f["type"]
            if typ == "door_ajar" and self.t == f["start"]:
                self._open_door(tgt)
            elif typ == "transient_door":
                if self.t == f["start"]:
                    self._open_door(tgt)
                elif self.t == f["start"] + f.get("duration", 4):
                    self._close_door(tgt)
            elif typ == "cylinder_depletion" and self.t == f["start"]:
                self._cyl_leak[tgt] = f.get("rate", 1.1)
            elif typ == "sensor_drift":
                inc = self.incubators[tgt]
                m = f.get("metric", "co2")
                inc.sensor_bias[m] = f.get("rate", 0.03) * (self.t - f["start"])
            elif typ == "heater_degradation":
                inc = self.incubators[tgt]
                inc.heater_health = max(0.5, 1.0 - f.get("rate", 0.0035) * (self.t - f["start"]))

    def _open_door(self, inc_id):
        inc = self.incubators[inc_id]
        if not inc.door_open:
            inc.door_open, inc.door_open_since = True, self.t
            self.door_log.append({"t": self.t, "inc": inc_id, "event": "open"})

    def _close_door(self, inc_id):
        inc = self.incubators[inc_id]
        if inc.door_open:
            inc.door_open, inc.door_open_since = False, None
            self.door_log.append({"t": self.t, "inc": inc_id, "event": "close"})

    # ---------- dynamics ----------
    def step(self):
        self._apply_faults()
        for cid, leak in self._cyl_leak.items():
            self.cylinders[cid].pressure_bar = max(0.0, self.cylinders[cid].pressure_bar - leak)
        for inc in self.incubators.values():
            tgt = dict(SETPOINT)
            tgt["temp"] = SETPOINT["temp"] - (1 - inc.heater_health) * 3.0
            cyl = self.cylinders[inc.cylinder]
            if cyl.pressure_bar < 40:   # regulator starves below ~40 bar
                tgt["co2"] = SETPOINT["co2"] * max(0.0, cyl.pressure_bar / 40) ** 0.8
            for m in ("temp", "co2", "o2"):   # controller regulates the *reported* value: half the bias leaks into reality
                tgt[m] -= 0.5 * inc.sensor_bias[m]
            if inc.door_open:           # ambient pull: 22C, 0.04% CO2, 20.9% O2
                tgt = {"temp": 30.0, "co2": 1.0, "o2": 12.0}
                k = {"temp": 0.07, "co2": 0.12, "o2": 0.10}
            else:
                k = {"temp": 0.25, "co2": 0.20, "o2": 0.15}   # recovery
            for m in ("temp", "co2", "o2"):
                inc.true[m] += k[m] * (tgt[m] - inc.true[m]) + self.rng.gauss(0, 0.01)
        for iid, inc in self.incubators.items():
            rep = {m: inc.true[m] + inc.sensor_bias[m] + self.rng.gauss(0, 0.02) for m in inc.true}
            self.history[iid].append({"t": self.t, **{m: round(v, 3) for m, v in rep.items()},
                                      "door_open": inc.door_open})
        self.t += 1

    def run(self, ticks: int):
        for _ in range(ticks):
            self.step()

    # ---------- read APIs (what agents are allowed to see) ----------
    def reported(self, inc_id: str, last: int = 30) -> list[dict]:
        return self.history[inc_id][-last:]

    def reference_probe(self, inc_id: str) -> dict:
        """Independent calibrated probe (a manual check): TRUE state + tiny noise."""
        inc = self.incubators[inc_id]
        return {m: round(inc.true[m] + self.rng.gauss(0, 0.01), 3) for m in inc.true}

    def door_events(self, inc_id: str, last: int = 120) -> list[dict]:
        ev = [e for e in self.door_log if e["inc"] == inc_id and e["t"] >= self.t - last]
        inc = self.incubators[inc_id]
        return ev + ([{"currently_open_for_min": self.t - inc.door_open_since}] if inc.door_open else [])

    def cylinder_status(self, cyl_id: str) -> dict:
        c = self.cylinders[cyl_id]
        users = [i for i, inc in self.incubators.items() if inc.cylinder == cyl_id]
        return {"id": cyl_id, "pressure_bar": round(c.pressure_bar, 1), "supplies": users, "swapped_count": c.swapped}

    def snapshot(self) -> dict:
        return {iid: {"reported": (self.history[iid][-1] if self.history[iid] else None),
                      "load": inc.load, "capacity": inc.capacity, "in_service": inc.in_service,
                      "flagged": inc.flagged_for_service, "door_open": inc.door_open}
                for iid, inc in self.incubators.items()}

    # ---------- actions (catalog) ----------
    def apply(self, action: dict) -> dict:
        """Execute an action against the twin. Returns an effect report."""
        name, a = action["name"], action.get("args", {})
        self.action_log.append({"t": self.t, **action})
        if name == "switch_gas_cylinder":
            c = self.cylinders[a["cylinder"]]
            c.pressure_bar, c.swapped = 150.0, c.swapped + 1
            self._cyl_leak.pop(a["cylinder"], None)
            return {"ok": True, "note": f"{a['cylinder']} replaced with full cylinder"}
        if name == "notify_close_door":
            self._scheduled_close[a["incubator"]] = self.t + 2   # staff reaches the door in 2 min
            return {"ok": True, "note": "staff paged"}
        if name == "schedule_recalibration":
            inc = self.incubators[a["incubator"]]
            inc.sensor_bias = {"temp": 0.0, "co2": 0.0, "o2": 0.0}
            self.faults = [f for f in self.faults if not (f["type"] == "sensor_drift" and f["target"] == a["incubator"])]
            return {"ok": True, "note": "sensor recalibrated against reference probe"}
        if name == "transfer_samples":
            src, dst = self.incubators[a["from"]], self.incubators[a["to"]]
            n = a.get("count", src.load)
            if dst.load + n > dst.capacity:
                return {"ok": False, "note": "destination over capacity"}
            src.load -= n
            dst.load += n
            src.flagged_for_service = True   # an incubator we evacuated needs a technician
            return {"ok": True, "note": f"{n} dishes moved {a['from']}->{a['to']}"}
        if name == "request_service":
            inc = self.incubators[a["incubator"]]
            inc.flagged_for_service = True
            inc.in_service = False if a.get("take_offline") else inc.in_service
            self.faults = [f for f in self.faults if not (f["type"] == "heater_degradation" and f["target"] == a["incubator"])]
            if a.get("take_offline"):
                inc.heater_health = 1.0
            return {"ok": True, "note": "service ticket opened"}
        if name == "monitor":
            return {"ok": True, "note": "no intervention; keep watching"}
        return {"ok": False, "note": f"unknown action {name}"}

    def tick_hooks(self):
        """Run scheduled staff responses (called by orchestrator each tick)."""
        for inc_id, when in list(self._scheduled_close.items()):
            if self.t >= when:
                self._close_door(inc_id)
                self.faults = [f for f in self.faults if not (f["type"] == "door_ajar" and f["target"] == inc_id)]
                del self._scheduled_close[inc_id]

    def fork(self) -> "Lab":
        return copy.deepcopy(self)


def excursion(lab: Lab, inc_id: str) -> dict:
    """TRUE deviation from setpoint, for sandbox verification (twin-internal, not exposed to diagnostician)."""
    inc = lab.incubators[inc_id]
    return {m: round(inc.true[m] - SETPOINT[m], 3) for m in SETPOINT}


def dishes_at_risk(lab: Lab) -> int:
    """Dishes sitting in an incubator whose TRUE state is outside alarm bands."""
    n = 0
    for iid, inc in lab.incubators.items():
        dev = excursion(lab, iid)
        if any(abs(dev[m]) > BANDS[m] for m in dev):
            n += inc.load
    return n


def hypothesize(lab: Lab, root_cause: str, targets: list[str]) -> Lab:
    """Return a forked twin with hidden ground-truth faults stripped and the AGENT'S hypothesis injected.

    The twin never peeks at the real fault list: it simulates what the diagnosis claims is happening.
    """
    f = lab.fork()
    f.faults = []
    for tgt in targets:
        if root_cause == "door_ajar":
            f._open_door(tgt)
        elif root_cause == "transient_door":
            f._scheduled_close[tgt] = f.t + 1
        elif root_cause == "cylinder_depletion":
            cyl = tgt if tgt.startswith("CYL") else f.incubators[tgt].cylinder
            f._cyl_leak[cyl] = 1.1
        elif root_cause == "sensor_drift":
            rate = 0.03
            bias = f.incubators[tgt].sensor_bias.get("co2", 0.0)
            metric = max(f.incubators[tgt].sensor_bias, key=lambda m: abs(f.incubators[tgt].sensor_bias[m]))
            bias = f.incubators[tgt].sensor_bias[metric]
            f.faults.append({"type": "sensor_drift", "target": tgt, "start": int(f.t - bias / rate), "metric": metric, "rate": rate})
        elif root_cause == "heater_degradation":
            rate = 0.0035
            f.faults.append({"type": "heater_degradation", "target": tgt,
                             "start": int(f.t - (1 - f.incubators[tgt].heater_health) / rate), "rate": rate})
    return f

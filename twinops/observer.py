"""Observer agent: deterministic anomaly detection on REPORTED sensor values (no LLM, cheap, always on)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .sim import BANDS, SETPOINT, Lab

CONSEC = 3   # consecutive out-of-band ticks needed to open an incident (filters sensor noise)


@dataclass
class Incident:
    id: str
    t_detected: int
    incubators: list[str]
    metrics: dict[str, list[str]]           # incubator -> metrics out of band
    evidence: dict = field(default_factory=dict)
    status: str = "open"


def _breach(rows: list[dict]) -> list[str]:
    out = []
    for m in ("temp", "co2", "o2"):
        last = rows[-CONSEC:]
        if len(last) == CONSEC and all(abs(r[m] - SETPOINT[m]) > BANDS[m] for r in last):
            out.append(m)
    return out


def scan(lab: Lab, open_incubators: set[str]) -> list[dict]:
    """Return per-incubator breaches not already covered by an open incident."""
    found = []
    for iid in lab.incubators:
        if iid in open_incubators or lab.incubators[iid].load == 0:   # empty incubators put nothing at risk
            continue
        rows = lab.reported(iid, last=CONSEC)
        b = _breach(rows)
        if b:
            found.append({"incubator": iid, "metrics": b, "last": rows[-1]})
    return found


def group(found: list[dict]) -> list[dict]:
    """Correlate simultaneous breaches of the same metric into ONE incident (fleet-level view)."""
    groups: dict[tuple, list[dict]] = {}
    for f in found:
        groups.setdefault(tuple(sorted(f["metrics"])), []).append(f)
    return [{"incubators": [x["incubator"] for x in g], "metrics": {x["incubator"]: x["metrics"] for x in g},
             "last": {x["incubator"]: x["last"] for x in g}} for g in groups.values()]

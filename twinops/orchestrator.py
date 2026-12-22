"""Orchestrator: detect -> diagnose -> plan -> critic(twin) -> execute | ask human -> verify -> remember."""
from __future__ import annotations

import itertools
from typing import Callable, Optional

from . import critic, observer
from .memory import Memory
from .policy import tier
from .sim import BANDS, SETPOINT, Lab
from .toolbox import Toolbox

MAX_PLAN_ROUNDS = 3
VERIFY_AFTER = 22      # minutes after an action before we judge the outcome
RECHECK_EVERY = 5      # minutes between re-evaluations of a 'monitor' decision
MAX_RECHECKS = 3
ESCALATION_HOLD = 15   # minutes an escalated incident keeps "owning" its incubators before the observer may re-open them
DONE = ("resolved", "failed", "escalated_expired")


class TwinOps:
    def __init__(self, lab: Lab, diagnostician, planner, memory: Optional[Memory] = None,
                 approver: Optional[Callable[[dict, dict], bool]] = None,
                 on_event: Optional[Callable[[dict], None]] = None):
        self.lab, self.dx, self.pl = lab, diagnostician, planner
        self.memory = memory or Memory()
        self.approver = approver          # None => real human via approve()/reject()
        self.on_event = on_event
        self.trace: list[dict] = []
        self.incidents: dict[str, dict] = {}
        self._ids = itertools.count(1)
        self.stats = {"tool_calls": 0, "llm_calls": 0, "dish_minutes_at_risk": 0}

    # ---------- tracing ----------
    def emit(self, agent: str, kind: str, incident: str | None = None, **data):
        ev = {"seq": len(self.trace), "t": self.lab.t, "agent": agent, "kind": kind, "incident": incident, "data": data}
        self.trace.append(ev)
        if self.on_event:
            self.on_event(ev)

    # ---------- main loop ----------
    def tick(self):
        self.lab.tick_hooks()
        self.lab.step()
        from .sim import dishes_at_risk
        self.stats["dish_minutes_at_risk"] += dishes_at_risk(self.lab)
        covered = {i for inc in self.incidents.values() if inc["status"] not in DONE for i in inc["covers"]}
        for g in observer.group(observer.scan(self.lab, covered)):
            self._open(g)
        for inc in list(self.incidents.values()):
            self._advance(inc)

    def run(self, ticks: int):
        for _ in range(ticks):
            self.tick()

    # ---------- incident lifecycle ----------
    def _open(self, g: dict):
        iid = f"INC-{next(self._ids):03d}".replace("INC-", "I-")
        inc = {"id": iid, "t_detected": self.lab.t, "incubators": g["incubators"], "covers": set(g["incubators"]),
               "metrics": g["metrics"], "status": "diagnosing", "rechecks": 0, "action": None, "diagnosis": None,
               "pending": None, "history": []}
        self.incidents[iid] = inc
        self.emit("observer", "incident_opened", iid, incubators=g["incubators"], metrics=g["metrics"], last=g["last"])
        self._diagnose_and_plan(inc)

    def _diagnose_and_plan(self, inc: dict):
        tb = Toolbox(self.lab, self.memory)
        brief = {"incubators": inc["incubators"], "out_of_band_metrics": inc["metrics"], "rechecks_so_far": inc["rechecks"]}
        dx = self.dx.diagnose(brief, tb, self.lab)
        steps = dx.pop("llm_steps", [])
        self.stats["tool_calls"] += len(tb.calls)
        self.stats["llm_calls"] += max(1, len(steps)) if self.dx.kind == "gemini" else 0
        inc["diagnosis"] = dx
        inc["covers"] |= set(dx.get("affected", []))
        self.emit("diagnostician", "diagnosis", inc["id"], backend=self.dx.kind, tools=[{"tool": c["tool"], "args": c["args"]} for c in tb.calls],
                  **{k: dx[k] for k in ("root_cause", "confidence", "affected", "evidence", "summary") if k in dx})
        if dx["root_cause"] == "unknown" or dx["confidence"] < 0.5:
            inc["status"] = "escalated"
            self.emit("orchestrator", "escalated_to_human", inc["id"], reason="low-confidence / unknown diagnosis", diagnosis=dx)
            return

        feedback: list[dict] = []
        for rnd in range(MAX_PLAN_ROUNDS):
            action = self.pl.plan(dx, self.lab, tb, feedback)
            psteps = action.pop("llm_steps", [])
            self.stats["llm_calls"] += max(1, len(psteps)) if self.pl.kind == "gemini" else 0
            self.emit("planner", "proposal", inc["id"], round=rnd + 1, backend=self.pl.kind, action=action)
            review = critic.review(self.lab, dx, action)
            self.emit("critic", "twin_review", inc["id"], round=rnd + 1, action=action["name"], **review)
            if review["verdict"] == "reject":
                feedback.append({"action": action["name"], "args": action.get("args"), "reasons": review["reasons"]})
                continue
            inc["action"] = action
            if review["verdict"] == "needs_human":
                inc["status"], inc["pending"] = "awaiting_approval", {"action": action, "review": review}
                self.emit("orchestrator", "awaiting_human_approval", inc["id"], action=action, review=review)
                if self.approver is not None:
                    (self.approve if self.approver(inc, action) else self.reject)(inc["id"])
                return
            self._execute(inc, action)
            return
        inc["status"] = "escalated"
        self.emit("orchestrator", "escalated_to_human", inc["id"], reason="Critic rejected all proposals", feedback=feedback)

    def _execute(self, inc: dict, action: dict, by: str = "auto"):
        if action["name"] == "monitor":
            inc["status"], inc["next_check"] = "monitoring", self.lab.t + RECHECK_EVERY
            self.emit("orchestrator", "monitoring", inc["id"], next_check=inc["next_check"])
            return
        res = self.lab.apply({k: action[k] for k in ("name", "args")})
        inc["status"], inc["verify_at"], inc["executed_by"] = "verifying", self.lab.t + VERIFY_AFTER, by
        self.emit("executor", "action_executed", inc["id"], action=action["name"], args=action.get("args"), by=by, result=res)

    # ---------- human-in-the-loop ----------
    def approve(self, incident_id: str, who: str = "human"):
        inc = self.incidents[incident_id]
        if inc["status"] == "awaiting_approval":
            self.emit("human", "approved", incident_id, who=who)
            self._execute(inc, inc["pending"]["action"], by=who)
            inc["pending"] = None

    def reject(self, incident_id: str, who: str = "human"):
        inc = self.incidents[incident_id]
        if inc["status"] == "awaiting_approval":
            inc["status"], inc["pending"] = "escalated", None
            self.emit("human", "rejected", incident_id, who=who)

    # ---------- progress ----------
    def _in_band(self, incubators, n=3) -> bool:
        for i in incubators:
            rows = self.lab.reported(i, last=n)
            if len(rows) < n or any(abs(r[m] - SETPOINT[m]) > BANDS[m] for r in rows for m in SETPOINT):
                return False
        return True

    def _advance(self, inc: dict):
        t = self.lab.t
        if inc["status"] == "escalated":
            inc.setdefault("esc_at", t)
            if t - inc["esc_at"] >= ESCALATION_HOLD:   # a human was told; do not let a stale ticket mask new faults
                inc["status"] = "escalated_expired"
                self.emit("orchestrator", "escalation_expired", inc["id"], note="observer may re-open if still out of band")
        elif inc["status"] == "monitoring" and t >= inc["next_check"]:
            if self._in_band(inc["incubators"]):
                self._close(inc, "resolved", "self-recovered under monitoring")
            elif inc["rechecks"] >= MAX_RECHECKS:
                inc["status"] = "escalated"
                self.emit("orchestrator", "escalated_to_human", inc["id"], reason="did not self-recover after monitoring")
            else:
                inc["rechecks"] += 1
                self.emit("orchestrator", "recheck", inc["id"], n=inc["rechecks"])
                self._diagnose_and_plan(inc)
        elif inc["status"] == "verifying" and t >= inc["verify_at"]:
            cov = inc["covers"] & set(self.lab.incubators)
            evacuated = all(self.lab.incubators[i].load == 0 for i in cov if not self._in_band([i]))
            ok = self._in_band(cov) or evacuated
            self._close(inc, "resolved" if ok else "failed", "back in band" if ok else "still out of band after action")

    def _close(self, inc: dict, status: str, note: str):
        inc["status"] = status
        self.emit("orchestrator", "incident_" + status, inc["id"], note=note)
        d = inc["diagnosis"] or {}
        self.memory.add({"root_cause": d.get("root_cause"), "metrics": inc["metrics"], "affected": d.get("affected"),
                         "action": (inc["action"] or {}).get("name"), "outcome": status, "note": note})

    def public(self) -> list[dict]:
        out = []
        for i in self.incidents.values():
            d = {k: v for k, v in i.items() if k != "covers"}
            d["covers"] = sorted(i["covers"])
            out.append(d)
        return out

"""FastAPI service + dashboard. One isolated simulation session per browser (X-Session header)."""
from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .agents import HeuristicDiagnostician, HeuristicPlanner, LLMDiagnostician, LLMPlanner
from .eval import HARD, SCENARIOS
from .llm import MODEL, GeminiRunner
from .memory import Memory
from .orchestrator import TwinOps
from .sim import BANDS, SETPOINT, Lab

STATIC = Path(__file__).parent / "static"
LLM_BUDGET = int(os.environ.get("TWINOPS_LLM_BUDGET", "400"))   # server-wide cap on Gemini calls (protects the free-tier key)

app = FastAPI(title="TwinOps", version="1.0")
_runner = GeminiRunner(min_interval=float(os.environ.get("TWINOPS_MIN_INTERVAL", "4.5")))
_sessions: "OrderedDict[str, Session]" = OrderedDict()
_lock = threading.Lock()
_spent = {"llm_calls": 0}


class MeteredRunner:
    """Counts Gemini calls against the global budget; raises when exhausted so the session can fall back."""

    def __init__(self, inner: GeminiRunner):
        self.inner = inner

    @property
    def available(self):
        return self.inner.available and _spent["llm_calls"] < LLM_BUDGET

    def run(self, *a, **k):
        if _spent["llm_calls"] >= LLM_BUDGET:
            raise RuntimeError("LLM budget exhausted")
        out = self.inner.run(*a, **k)
        _spent["llm_calls"] += out["usage_calls"]
        return out


class Session:
    def __init__(self, sid: str):
        self.sid, self.scenario, self.ops, self.lab, self.backend = sid, None, None, None, "heuristic"
        self.lock = threading.Lock()
        self.last = time.time()
        self.note = ""

    def start(self, scenario: str, backend: str, seed: int):
        lab = Lab(seed=seed)
        if scenario in HARD:                      # compound scenarios: faults carry absolute start times, no warm-up
            sc = HARD[scenario]
            if sc["setup"]:
                sc["setup"](lab)
            for typ, tgt, start, kw in sc["faults"]:
                lab.inject(typ, tgt, start=start, **kw)
            truth = {"fault": "compound", "target": ", ".join(f[1] for f in sc["faults"]),
                     "cause": " + ".join(c for c, _ in sc["truths"]), "acceptable_actions": ["judged by end state, not by action name"]}
        else:
            fault, target, kw, setup, cause, ok = SCENARIOS[scenario]
            if setup:
                lab.cylinders[setup[0]].pressure_bar = setup[1]
            lab.run(35)
            if fault != "none":
                lab.inject(fault, target, start=lab.t + 5, **kw)
            truth = {"fault": fault, "target": target, "cause": cause, "acceptable_actions": sorted(ok)}
        use_llm = backend == "gemini" and _runner.available and _spent["llm_calls"] < LLM_BUDGET
        self.note = "" if (backend != "gemini" or use_llm) else "Gemini unavailable (no key or budget used up) - running the rule-based baseline."
        runner = MeteredRunner(_runner)
        dx = LLMDiagnostician(runner) if use_llm else HeuristicDiagnostician()
        pl = LLMPlanner(runner) if use_llm else HeuristicPlanner()
        self.backend = "gemini" if use_llm else "heuristic"
        self.lab, self.scenario = lab, scenario
        self.truth = truth
        self.ops = TwinOps(lab, dx, pl, memory=Memory())

    def step(self, n: int):
        for _ in range(n):
            try:
                self.ops.tick()
            except Exception as e:  # LLM outage mid-run: degrade gracefully to the baseline, keep the demo alive
                self.note = f"Agent error ({type(e).__name__}); switched to rule-based baseline."
                self.ops.dx, self.ops.pl, self.backend = HeuristicDiagnostician(), HeuristicPlanner(), "heuristic"
                self.ops.emit("orchestrator", "backend_fallback", None, error=str(e)[:200])


def _get(sid: str) -> Session:
    with _lock:
        s = _sessions.get(sid)
        if s is None:
            s = _sessions[sid] = Session(sid)
            s.start("BENIGN quiet", "heuristic", 0)
            while len(_sessions) > 60:
                _sessions.popitem(last=False)
        _sessions.move_to_end(sid)
        s.last = time.time()
        return s


def _state(s: Session, since: int) -> dict:
    lab = s.lab
    incs = {}
    for iid, inc in lab.incubators.items():
        incs[iid] = {"cylinder": inc.cylinder, "load": inc.load, "capacity": inc.capacity, "in_service": inc.in_service,
                     "flagged": inc.flagged_for_service, "door_open": inc.door_open,
                     "series": lab.history[iid][-90:]}
    return {"t": lab.t, "backend": s.backend, "model": MODEL if s.backend == "gemini" else None, "note": s.note,
            "scenario": s.scenario, "truth": s.truth, "setpoint": SETPOINT, "bands": BANDS,
            "incubators": incs, "cylinders": {c: lab.cylinder_status(c) for c in lab.cylinders},
            "incidents": s.ops.public(), "trace": s.ops.trace[since:], "trace_len": len(s.ops.trace), "stats": s.ops.stats,
            "llm_budget_left": max(0, LLM_BUDGET - _spent["llm_calls"]) if _runner.available else None,
            "gemini_configured": _runner.available}


class StartReq(BaseModel):
    scenario: str
    backend: str = "heuristic"
    seed: int = 0


class StepReq(BaseModel):
    n: int = 1


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "gemini_configured": _runner.available, "model": MODEL}


@app.get("/api/scenarios")
def scenarios():
    return {"scenarios": list(SCENARIOS) + list(HARD), "gemini_configured": _runner.available}


@app.post("/api/start")
def start(req: StartReq, x_session: str = Header("anon")):
    if req.scenario not in SCENARIOS and req.scenario not in HARD:
        raise HTTPException(404, "unknown scenario")
    s = _get(x_session)
    with s.lock:
        s.start(req.scenario, req.backend, req.seed)
        return _state(s, 0)


@app.post("/api/step")
def step(req: StepReq, since: int = 0, x_session: str = Header("anon")):
    s = _get(x_session)
    with s.lock:
        s.step(max(1, min(req.n, 30)))
        return _state(s, since)


@app.get("/api/state")
def state(since: int = 0, x_session: str = Header("anon")):
    s = _get(x_session)
    with s.lock:
        return _state(s, since)


@app.post("/api/incidents/{iid}/{decision}")
def decide(iid: str, decision: str, since: int = 0, x_session: str = Header("anon")):
    s = _get(x_session)
    with s.lock:
        if iid not in s.ops.incidents or decision not in ("approve", "reject"):
            raise HTTPException(404, "no such incident/decision")
        (s.ops.approve if decision == "approve" else s.ops.reject)(iid)
        return _state(s, since)


@app.exception_handler(Exception)
async def _err(_, exc):
    return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)

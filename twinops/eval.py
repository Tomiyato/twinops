"""Evaluation harness: seeded fault scenarios with KNOWN ground truth. Reports are computed, never hand-written."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

from .agents import HeuristicDiagnostician, HeuristicPlanner, LLMDiagnostician, LLMPlanner
from .llm import GeminiRunner
from .memory import Memory
from .orchestrator import TwinOps
from .sim import Lab

T_FAULT, T_END = 40, 200

# name -> (fault, target, kwargs, setup, truth, acceptable actions)
SCENARIOS = {
    "door_ajar@INC-3": ("door_ajar", "INC-3", {}, None, "door_ajar", {"notify_close_door"}),
    "door_ajar@INC-1": ("door_ajar", "INC-1", {}, None, "door_ajar", {"notify_close_door"}),
    "cylinder_depletion@CYL-A": ("cylinder_depletion", "CYL-A", {}, ("CYL-A", 70.0), "cylinder_depletion", {"switch_gas_cylinder"}),
    "cylinder_depletion@CYL-B": ("cylinder_depletion", "CYL-B", {}, ("CYL-B", 70.0), "cylinder_depletion", {"switch_gas_cylinder"}),
    "sensor_drift@INC-2": ("sensor_drift", "INC-2", {"metric": "co2"}, None, "sensor_drift", {"schedule_recalibration"}),
    "sensor_drift@INC-4": ("sensor_drift", "INC-4", {"metric": "temp", "rate": 0.012}, None, "sensor_drift", {"schedule_recalibration"}),
    "heater_degradation@INC-1": ("heater_degradation", "INC-1", {}, None, "heater_degradation", {"transfer_samples", "request_service"}),
    "heater_degradation@INC-3": ("heater_degradation", "INC-3", {}, None, "heater_degradation", {"transfer_samples", "request_service"}),
    "BENIGN transient_door@INC-4": ("transient_door", "INC-4", {"duration": 4}, None, "transient_door", {"monitor"}),
    "BENIGN transient_door@INC-2": ("transient_door", "INC-2", {"duration": 3}, None, "transient_door", {"monitor"}),
    "BENIGN quiet": ("none", "INC-1", {}, None, "none", {"monitor"}),
}
INTRUSIVE = {"notify_close_door", "switch_gas_cylinder", "schedule_recalibration", "request_service", "transfer_samples"}


def run_one(name: str, seed: int, dx, pl, verbose: bool = False) -> dict:
    fault, target, kw, setup, truth, ok_actions = SCENARIOS[name]
    lab = Lab(seed=seed)
    if setup:
        lab.cylinders[setup[0]].pressure_bar = setup[1]
    if fault != "none":
        lab.inject(fault, target, start=T_FAULT, **kw)
    ops = TwinOps(lab, dx, pl, memory=Memory(), approver=lambda inc, act: True)   # simulated human approves what the Critic cleared
    lab.run(T_FAULT - 5)  # warm-up history only (no orchestrator)
    ops.run(T_END - (T_FAULT - 5))
    diags = [e for e in ops.trace if e["kind"] == "diagnosis"]
    execs = [e for e in ops.trace if e["kind"] == "action_executed"]
    first_dx = diags[0]["data"]["root_cause"] if diags else "none"
    final_dx = diags[-1]["data"]["root_cause"] if diags else "none"
    acted = {e["data"]["action"] for e in execs}
    escalated = any(e["kind"] == "escalated_to_human" for e in ops.trace)
    needed_human = any(e["kind"] == "awaiting_human_approval" for e in ops.trace)
    statuses = [i["status"] for i in ops.incidents.values()]
    if truth == "none":
        correct = not ops.incidents
        unnecessary = bool(acted)
    elif truth == "transient_door":
        correct = (final_dx in ("transient_door", "none") or not diags) and not acted
        unnecessary = bool(acted)
    else:
        correct = final_dx == truth
        unnecessary = False
    action_ok = (acted <= INTRUSIVE and bool(acted & ok_actions)) if truth not in ("none", "transient_door") else not acted
    t_detect = next((e["t"] for e in ops.trace if e["kind"] == "incident_opened"), None)
    r = {"scenario": name, "seed": seed, "truth": truth, "first_dx": first_dx, "final_dx": final_dx,
         "dx_correct": correct, "action_ok": action_ok, "unnecessary_intervention": unnecessary,
         "dish_minutes_at_risk": ops.stats["dish_minutes_at_risk"], "tool_calls": ops.stats["tool_calls"],
         "llm_calls": ops.stats["llm_calls"], "needed_human_approval": needed_human, "escalated_to_human": escalated,
         "detect_delay_min": (t_detect - T_FAULT) if t_detect is not None else None,
         "incident_statuses": statuses, "actions": sorted(acted)}
    if verbose:
        for e in ops.trace:
            print(f"  t={e['t']:>3} {e['agent']:<12} {e['kind']:<24} {json.dumps(e['data'], default=str)[:230]}")
    return r


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    real = [r for r in rows if r["truth"] not in ("none", "transient_door")]
    benign = [r for r in rows if r["truth"] in ("none", "transient_door")]
    return {
        "runs": n,
        "diagnosis_accuracy": round(sum(r["dx_correct"] for r in rows) / n, 3),
        "correct_action_rate_real_faults": round(sum(r["action_ok"] for r in real) / max(1, len(real)), 3),
        "unnecessary_interventions_on_benign": f"{sum(r['unnecessary_intervention'] for r in benign)}/{len(benign)}",
        "resolved_all_incidents": round(sum(bool(r["incident_statuses"]) and all(s == "resolved" for s in r["incident_statuses"]) or not r["incident_statuses"] for r in rows) / n, 3),
        "mean_dish_minutes_at_risk": round(statistics.mean(r["dish_minutes_at_risk"] for r in rows), 1),
        "mean_tool_calls": round(statistics.mean(r["tool_calls"] for r in rows), 1),
        "mean_llm_calls": round(statistics.mean(r["llm_calls"] for r in rows), 1),
        "human_approvals_needed": sum(r["needed_human_approval"] for r in rows),
        "escalations": sum(r["escalated_to_human"] for r in rows),
    }


# ===================== HARD SUITE: compound / masked / constrained faults =====================
def _loads(**kw):
    def f(lab):
        for i, n in kw.items():
            lab.incubators[i.replace("_", "-")].load = n
    return f


def _cyl(**kw):
    def f(lab):
        for c, p in kw.items():
            lab.cylinders[c.replace("_", "-")].pressure_bar = p
    return f


# name -> dict(faults=[(type,target,start,kwargs)], setup, truths=[(cause,{incubators})])
HARD = {
    "H1 door_ajar@INC-1 + sensor_drift@INC-2 (concurrent, different metrics)": dict(
        faults=[("door_ajar", "INC-1", 40, {}), ("sensor_drift", "INC-2", 12, {"metric": "co2"})], setup=None,
        truths=[("door_ajar", {"INC-1"}), ("sensor_drift", {"INC-2"})]),
    "H2 cylinder CYL-A + door_ajar@INC-3 (two independent real faults)": dict(
        faults=[("cylinder_depletion", "CYL-A", 40, {}), ("door_ajar", "INC-3", 46, {})], setup=_cyl(CYL_A=70.0),
        truths=[("cylinder_depletion", {"INC-1", "INC-2"}), ("door_ajar", {"INC-3"})]),
    "H3 door_ajar@INC-1 MASKING cylinder CYL-A (two causes, one incubator)": dict(
        faults=[("cylinder_depletion", "CYL-A", 40, {}), ("door_ajar", "INC-1", 40, {})], setup=_cyl(CYL_A=70.0),
        truths=[("door_ajar", {"INC-1"}), ("cylinder_depletion", {"INC-1", "INC-2"})]),
    "H4 heater@INC-1 with NO spare capacity anywhere (transfer impossible)": dict(
        faults=[("heater_degradation", "INC-1", 40, {})], setup=_loads(INC_2=11, INC_3=12, INC_4=11),
        truths=[("heater_degradation", {"INC-1"})]),
    "H5 sensor_drift@INC-2 + coincidental short door event (red herring)": dict(
        faults=[("sensor_drift", "INC-2", 12, {"metric": "co2"}), ("transient_door", "INC-2", 44, {"duration": 3})], setup=None,
        truths=[("sensor_drift", {"INC-2"})]),
    "H6 both cylinders depleting (four incubators, two sources)": dict(
        faults=[("cylinder_depletion", "CYL-A", 40, {}), ("cylinder_depletion", "CYL-B", 44, {})], setup=_cyl(CYL_A=70.0, CYL_B=70.0),
        truths=[("cylinder_depletion", {"INC-1", "INC-2"}), ("cylinder_depletion", {"INC-3", "INC-4"})]),
}


def run_hard(name: str, seed: int, dx, pl, verbose: bool = False) -> dict:
    from .sim import dishes_at_risk
    sc = HARD[name]
    lab = Lab(seed=seed)
    if sc["setup"]:
        sc["setup"](lab)
    for typ, tgt, start, kw in sc["faults"]:
        lab.inject(typ, tgt, start=start, **kw)
    ops = TwinOps(lab, dx, pl, memory=Memory(), approver=lambda inc, act: True)
    ops.run(220)
    diags = [e["data"] for e in ops.trace if e["kind"] == "diagnosis"]
    found = [any(d["root_cause"] == c and set(d["affected"]) & inc for d in diags) for c, inc in sc["truths"]]
    true_causes = {c for c, _ in sc["truths"]} | {"transient_door", "none"}
    spurious = sum(1 for d in diags if d["root_cause"] not in true_causes and d["root_cause"] != "unknown")
    execs = [e["data"]["action"] for e in ops.trace if e["kind"] == "action_executed"]
    r = {"scenario": name, "seed": seed, "cause_recall": sum(found) / len(found), "all_causes_found": all(found),
         "spurious_diagnoses": spurious, "end_state_safe": dishes_at_risk(lab) == 0,
         "dish_minutes_at_risk": ops.stats["dish_minutes_at_risk"], "tool_calls": ops.stats["tool_calls"],
         "llm_calls": ops.stats["llm_calls"], "n_incidents": len(ops.incidents), "n_actions": len(execs),
         "escalated_to_human": any(e["kind"] == "escalated_to_human" for e in ops.trace),
         "incident_statuses": [i["status"] for i in ops.incidents.values()], "actions": execs}
    if verbose:
        for e in ops.trace:
            print(f"  t={e['t']:>3} {e['agent']:<12} {e['kind']:<24} {json.dumps(e['data'], default=str)[:200]}")
    return r


def summarize_hard(rows: list[dict]) -> dict:
    n = len(rows)
    return {"runs": n,
            "all_causes_found_rate": round(sum(r["all_causes_found"] for r in rows) / n, 3),
            "mean_cause_recall": round(statistics.mean(r["cause_recall"] for r in rows), 3),
            "spurious_diagnoses_total": sum(r["spurious_diagnoses"] for r in rows),
            "end_state_safe_rate": round(sum(r["end_state_safe"] for r in rows) / n, 3),
            "escalated_runs": sum(r["escalated_to_human"] for r in rows),
            "mean_dish_minutes_at_risk": round(statistics.mean(r["dish_minutes_at_risk"] for r in rows), 1),
            "mean_llm_calls": round(statistics.mean(r["llm_calls"] for r in rows), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["heuristic", "gemini"], default="heuristic")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", default=None)
    ap.add_argument("--suite", choices=["easy", "hard"], default="easy")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true", help="skip (scenario, seed) pairs already in <out>.jsonl")
    a = ap.parse_args()
    if a.backend == "gemini":
        runner = GeminiRunner(min_interval=6.5)
        if not runner.available:
            raise SystemExit("Set GEMINI_API_KEY to run the gemini backend.")
        dx, pl = LLMDiagnostician(runner), LLMPlanner(runner)
    else:
        dx, pl = HeuristicDiagnostician(), HeuristicPlanner()
    ck = Path(a.out + ".jsonl") if a.out else None
    done = {}
    if ck and ck.exists() and a.resume:
        for ln in ck.read_text(encoding="utf-8").splitlines():
            r0 = json.loads(ln)
            done[(r0["scenario"], r0["seed"])] = r0
    elif ck and ck.exists():
        ck.unlink()

    def save(r):
        if ck:
            with ck.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")

    if a.suite == "hard":
        rows = []
        for name in HARD:
            if a.only and a.only not in name:
                continue
            for seed in range(a.seeds):
                t0 = time.time()
                if (name, seed) in done:
                    rows.append(done[(name, seed)]); continue
                r = run_hard(name, seed, dx, pl, verbose=a.verbose)
                save(r)
                rows.append(r)
                print(f"{name[:58]:<58} s{seed} found={r['all_causes_found']!s:<5} safe_end={r['end_state_safe']!s:<5} dm={r['dish_minutes_at_risk']:<5} esc={r['escalated_to_human']!s:<5} acts={r['actions']} ({time.time()-t0:.0f}s)")
        s = summarize_hard(rows)
        print(json.dumps(s, indent=2))
        if a.out:
            json.dump({"backend": a.backend, "suite": "hard", "summary": s, "rows": rows}, open(a.out, "w"), indent=1)
        return
    rows = []
    for name in SCENARIOS:
        if a.only and a.only not in name:
            continue
        for seed in range(a.seeds):
            t0 = time.time()
            if (name, seed) in done:
                rows.append(done[(name, seed)]); continue
            r = run_one(name, seed, dx, pl, verbose=a.verbose)
            save(r)
            rows.append(r)
            print(f"{name:<32} seed={seed} dx={r['final_dx']:<20} ok_dx={r['dx_correct']!s:<5} ok_act={r['action_ok']!s:<5} dm_risk={r['dish_minutes_at_risk']:<5} acts={r['actions']} ({time.time()-t0:.1f}s)")
    s = summarize(rows)
    print(json.dumps(s, indent=2))
    if a.out:
        json.dump({"backend": a.backend, "summary": s, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

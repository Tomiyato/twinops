import types

import pytest

from twinops import critic, eval as ev
from twinops.agents import HeuristicDiagnostician, HeuristicPlanner, LLMDiagnostician
from twinops.llm import GeminiRunner
from twinops.memory import Memory
from twinops.policy import tier, validate
from twinops.sim import Lab, dishes_at_risk, SETPOINT
from twinops.toolbox import Toolbox


def test_sim_is_deterministic():
    a, b = Lab(seed=3), Lab(seed=3)
    a.run(50), b.run(50)
    assert a.history == b.history


def test_quiet_lab_stays_in_band():
    lab = Lab(seed=1)
    lab.run(200)
    assert dishes_at_risk(lab) == 0


def test_door_ajar_breaks_band_and_fork_is_isolated():
    lab = Lab(seed=0)
    lab.inject("door_ajar", "INC-1", start=10)
    lab.run(20)
    f = lab.fork()
    f.run(30)
    assert lab.t == 20 and f.t == 50          # fork does not mutate the original
    assert dishes_at_risk(lab) > 0


def test_policy_validation_and_tiers():
    lab = Lab()
    assert validate(lab, {"name": "switch_gas_cylinder", "args": {"cylinder": "CYL-A"}}) == []
    assert validate(lab, {"name": "transfer_samples", "args": {"from": "INC-1", "to": "INC-1"}})
    assert validate(lab, {"name": "format_disk", "args": {}})
    assert tier({"name": "transfer_samples", "args": {}}) == "approval"
    assert tier({"name": "request_service", "args": {"incubator": "INC-1", "take_offline": True}}) == "approval"
    assert tier({"name": "monitor", "args": {}}) == "auto"


def _faulted(fault, target, ticks, **kw):
    lab = Lab(seed=0)
    if target.startswith("CYL"):
        lab.cylinders[target].pressure_bar = 70
    lab.inject(fault, target, start=5, **kw)
    lab.run(ticks)
    return lab


def test_critic_rejects_unnecessary_intervention_on_benign_event():
    lab = _faulted("transient_door", "INC-4", 12, duration=4)
    dx = {"root_cause": "transient_door", "affected": ["INC-4"]}
    r = critic.review(lab, dx, {"name": "request_service", "args": {"incubator": "INC-4"}})
    assert r["verdict"] == "reject" and "unnecessary" in r["reasons"][0]
    assert critic.review(lab, dx, {"name": "monitor", "args": {}})["verdict"] == "approve"


def test_critic_rejects_monitoring_a_real_fault():
    lab = _faulted("door_ajar", "INC-3", 20)
    r = critic.review(lab, {"root_cause": "door_ajar", "affected": ["INC-3"]}, {"name": "monitor", "args": {}})
    assert r["verdict"] == "reject"
    ok = critic.review(lab, {"root_cause": "door_ajar", "affected": ["INC-3"]}, {"name": "notify_close_door", "args": {"incubator": "INC-3"}})
    assert ok["verdict"] == "approve" and ok["dm_action"] < ok["dm_null"]


def test_critic_requires_human_for_sample_transfer_and_blocks_bad_destination():
    lab = _faulted("heater_degradation", "INC-1", 75)
    dx = {"root_cause": "heater_degradation", "affected": ["INC-1"]}
    good = critic.review(lab, dx, {"name": "transfer_samples", "args": {"from": "INC-1", "to": "INC-4"}})
    assert good["verdict"] == "needs_human"
    bad = critic.review(lab, dx, {"name": "transfer_samples", "args": {"from": "INC-1", "to": "INC-1"}})
    assert bad["verdict"] == "reject"


def test_critic_cannot_simulate_unknown_cause():
    lab = _faulted("door_ajar", "INC-3", 20)
    r = critic.review(lab, {"root_cause": "unknown", "affected": []}, {"name": "notify_close_door", "args": {"incubator": "INC-3"}})
    assert r["verdict"] == "needs_human"


def test_toolbox_never_leaks_ground_truth_and_survives_bad_calls():
    lab = _faulted("sensor_drift", "INC-2", 30)
    tb = Toolbox(lab, Memory())
    assert "error" in tb.call("delete_everything", {})
    assert "error" in tb.call("get_recent_readings", {"nonexistent_arg": 1})
    blob = str([tb.call(s["name"], {"incubator": "INC-2", "cylinder": "CYL-A", "query": "x"}) for s in Toolbox.SCHEMAS])
    assert "faults" not in blob and "sensor_bias" not in blob


@pytest.mark.parametrize("name", list(ev.SCENARIOS))
def test_baseline_end_to_end(name):
    r = ev.run_one(name, seed=0, dx=HeuristicDiagnostician(), pl=HeuristicPlanner())
    assert r["dx_correct"] and r["action_ok"] and not r["unnecessary_intervention"]
    assert all(s == "resolved" for s in r["incident_statuses"])


def test_human_gate_holds_until_approved():
    from twinops.orchestrator import TwinOps
    lab = Lab(seed=0)
    lab.inject("heater_degradation", "INC-1", start=5)
    ops = TwinOps(lab, HeuristicDiagnostician(), HeuristicPlanner(), approver=None)
    ops.run(120)
    inc = next(i for i in ops.incidents.values() if i["status"] == "awaiting_approval")
    assert lab.incubators["INC-1"].load == 6                      # nothing moved without a human
    ops.approve(inc["id"])
    assert lab.incubators["INC-1"].load == 0
    assert any(e["kind"] == "approved" for e in ops.trace)


# ---- Gemini agent loop contract, with a scripted fake model (no network) ----
def _fake_response(types_mod, name, args):
    part = types_mod.Part.from_function_call(name=name, args=args)
    fc = types.SimpleNamespace(name=name, args=args)
    return types.SimpleNamespace(candidates=[types.SimpleNamespace(content=types_mod.Content(role="model", parts=[part]))],
                                 function_calls=[fc], text="")


def test_llm_loop_runs_tools_then_terminal_and_filters_bad_ids():
    from google.genai import types as gt
    lab = _faulted("door_ajar", "INC-3", 20)
    runner = GeminiRunner(api_key="fake")
    script = [("get_door_events", {"incubator": "INC-3"}),
              ("submit_diagnosis", {"root_cause": "door_ajar", "confidence": 0.9, "affected": ["INC-3", "INC-99"],
                                     "evidence": ["door open"], "summary": "door ajar"})]
    runner._generate = lambda contents, config: _fake_response(gt, *script.pop(0))
    dx = LLMDiagnostician(runner).diagnose({"incubators": ["INC-3"]}, Toolbox(lab, Memory()), lab)
    assert dx["root_cause"] == "door_ajar" and dx["affected"] == ["INC-3"]          # hallucinated INC-99 dropped
    assert dx["llm_steps"][0]["type"] == "tool" and dx["llm_steps"][0]["name"] == "get_door_events"


def test_llm_loop_gives_up_safely():
    from google.genai import types as gt
    lab = _faulted("door_ajar", "INC-3", 20)
    runner = GeminiRunner(api_key="fake")
    runner._generate = lambda contents, config: _fake_response(gt, "get_fleet_overview", {})   # never concludes
    dx = LLMDiagnostician(runner).diagnose({"incubators": ["INC-3"]}, Toolbox(lab, Memory()), lab)
    assert dx["root_cause"] == "unknown" and dx["confidence"] == 0.0

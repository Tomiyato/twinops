"""Regression tests for the two defects the hard benchmark exposed, plus a smoke test of the hard suite itself."""
import pytest

from twinops import critic, eval as ev
from twinops.agents import HeuristicDiagnostician, HeuristicPlanner
from twinops.memory import Memory
from twinops.orchestrator import ESCALATION_HOLD, TwinOps
from twinops.sim import Lab


def test_critic_accepts_correct_fix_for_late_detected_fault():
    """Defect 1: a '-50 % risk' rule used to reject the right action once part of the damage was unavoidable."""
    lab = Lab(seed=0)
    lab.inject("sensor_drift", "INC-2", start=12, metric="co2")
    lab.run(46)                                   # detected late: bias already ~1.0
    dx = {"root_cause": "sensor_drift", "affected": ["INC-2"]}
    r = critic.review(lab, dx, {"name": "schedule_recalibration", "args": {"incubator": "INC-2"}})
    assert r["verdict"] == "approve", r
    assert r["dm_action"] < r["dm_null"]


def test_critic_still_rejects_action_that_does_not_help():
    lab = Lab(seed=0)
    lab.inject("sensor_drift", "INC-2", start=12, metric="co2")
    lab.run(46)
    dx = {"root_cause": "sensor_drift", "affected": ["INC-2"]}
    # a service ticket without taking the unit offline does nothing for a sensor fault
    r = critic.review(lab, dx, {"name": "notify_close_door", "args": {"incubator": "INC-2"}})
    assert r["verdict"] == "reject"


def test_escalated_incident_expires_and_unmasks_later_faults():
    """Defect 2: an escalated incident used to own its incubators forever and hide a later, different fault."""
    lab = Lab(seed=0)
    lab.inject("sensor_drift", "INC-2", start=12, metric="co2")
    lab.inject("transient_door", "INC-2", start=44, duration=3)
    ops = TwinOps(lab, HeuristicDiagnostician(), HeuristicPlanner(), memory=Memory(), approver=lambda i, a: True)
    ops.run(220)
    kinds = [e["kind"] for e in ops.trace]
    assert "escalation_expired" in kinds
    assert any(e["kind"] == "diagnosis" and e["data"]["root_cause"] == "sensor_drift" for e in ops.trace)
    assert ESCALATION_HOLD > 0


@pytest.mark.parametrize("name", [n for n in ev.HARD if not n.startswith("H4")])
def test_baseline_solves_hard_scenarios_except_capacity_trap(name):
    r = ev.run_hard(name, 0, HeuristicDiagnostician(), HeuristicPlanner())
    assert r["all_causes_found"] and r["end_state_safe"] and r["spurious_diagnoses"] == 0


def test_capacity_trap_is_genuinely_unsolved_by_the_baseline():
    """H4 documents a real limitation of the fixed decision tree: no transfer possible, no fallback action."""
    name = next(n for n in ev.HARD if n.startswith("H4"))
    r = ev.run_hard(name, 0, HeuristicDiagnostician(), HeuristicPlanner())
    assert r["all_causes_found"] and not r["end_state_safe"]

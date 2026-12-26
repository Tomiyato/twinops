# TwinOps — an autonomous multi-agent operator for an IVF-lab incubator fleet

Built for the **Zyrelyx Global AI Hackathon** (December 2026). Solo entry.

**Demo video (2:42):** https://youtu.be/NWZ4-fOXbVo

**Live demo:** https://twinops.onrender.com (free hosting: the first load after a quiet period can take about a minute;
press *Play* to watch the Gemini agents; after changing the scenario, press *Start / reset* first)

> **Scope & safety.** All data is **synthetic**. TwinOps reasons about **equipment and process state only**
> (temperature / CO₂ / O₂, door events, gas cylinders, sensor health). It makes **no clinical, patient or embryo-selection
> decisions**, and every action that touches samples requires a human. Research prototype, not a medical device.

## The problem

An IVF lab runs several incubators whose chamber conditions must stay inside tight bands. When a reading leaves the band,
a technician has to work out *why* (door left open? CO₂ cylinder running out? a drifting sensor? a failing heater?),
because the right response differs and the wrong one is costly: moving dishes for a sensor fault is needless risk,
and "waiting it out" through a real cylinder failure is worse. Today this is a manual, alarm-driven chore.

## What TwinOps does

```
 telemetry ─► Observer ─► Diagnostician ─► Planner ─► Critic (digital twin) ─► Executor
 (simulated)  rules       Gemini + 6 tools  Gemini      deterministic gate        auto | human approval
                              ▲                                │                      │
                              └──────── incident memory ◄──────┴──── verify outcome ◄──┘
```

| Stage | Implementation | Why it is built this way |
|---|---|---|
| **Observer** | Deterministic band check (3 consecutive out-of-band minutes), correlates simultaneous breaches into one fleet-level incident | Cheap, always on, no LLM spend on noise |
| **Diagnostician** | Gemini function-calling agent over 6 read-only tools (readings, door log, reference probe, cylinder status, fleet overview, incident memory) | The model decides *which evidence to gather*; the reference probe is costly, so it must be used selectively |
| **Planner** | Gemini, proposes exactly **one** action from a closed 6-action catalog; revises when the Critic rejects | The LLM can only choose among safe, typed actions |
| **Critic** | Forks the digital twin, injects the **diagnosis hypothesis** (never the hidden fault list), and simulates 30 min *with* vs *without* the action; compares dish-minutes at risk | Catches both unsafe inaction and unnecessary intervention. Deterministic, so the LLM cannot talk its way past it |
| **Policy** | Schema validation + tiers: `transfer_samples` and taking an incubator offline **always** need a human | Hard guardrail in code, not in the prompt |
| **Executor / Verifier** | Applies the action, re-checks the real twin after 22 min, writes outcome to memory | Closed loop; failures are recorded, not hidden |

Fault types in the simulator: door left ajar, shared CO₂ cylinder depleting (hits every incubator on it), sensor drift
(reported and true values diverge in opposite directions), heater degradation, plus **benign** events
(short door openings, a quiet lab) that must *not* trigger an intervention.

## Run it

```powershell
pip install -r requirements.txt
python -m pytest tests -q                       # 32 tests, no network needed
$env:GEMINI_API_KEY = "<your key>"              # optional: without it the rule-based baseline runs
python -m uvicorn twinops.app:app --port 8000   # dashboard at http://localhost:8000
python -m twinops.eval --backend heuristic --seeds 5 --out results/baseline_heuristic.json
python -m twinops.eval --backend gemini    --seeds 2 --out results/gemini_easy_v2.json
python -m twinops.eval --backend gemini --suite hard --seeds 3 --out results/hard_gemini.json   # add --resume to continue after an interruption
```

Docker: `docker build -t twinops . && docker run -p 7860:7860 -e GEMINI_API_KEY=... twinops`.
Default model is `gemini-3.5-flash-lite` (override with `GEMINI_MODEL`). The server caps Gemini calls
(`TWINOPS_LLM_BUDGET`) and falls back to the baseline if the key is missing, rate limited or exhausted.

## Evaluation

`twinops/eval.py` runs 11 scenarios with **known ground truth** (8 real faults, 3 benign), plus a hard suite of 6 compound scenarios across several random seeds and
computes every number below. Nothing is hand-entered; raw per-run rows are in `results/`.

Metrics: *diagnosis accuracy* (final diagnosis equals the injected cause), *correct action rate* (an acceptable action was
executed), *unnecessary interventions* (any action on a benign scenario), *dish-minutes at risk* (true state out of band ×
dishes inside, summed over the run), *resolved* (all incidents closed with state back in band or incubator evacuated).
For evaluation only, a simulated human approves what the Critic cleared, and this is counted separately.

### Rule-based baseline (no LLM) — `results/baseline_heuristic.json`, 55 runs (11 scenarios × 5 seeds)

| Metric | Result |
|---|---|
| Diagnosis accuracy | 100 % |
| Correct action rate (real faults) | 100 % |
| Unnecessary interventions on benign events | 0 / 15 |
| All incidents resolved | 100 % |
| Mean dish-minutes at risk | 42.8 |
| Human approvals needed (sample transfers) | 10 |

**Read this with care:** the baseline is a decision tree I wrote knowing how the simulator works, so 100 % here is a
*ceiling check of the pipeline* (detect → critic → execute → verify works end to end), **not** evidence that rules
generalise to a real lab. It exists as a reference point for the Gemini agents and as the offline fallback.

### Gemini agents (`gemini-3.5-flash-lite`) — `results/gemini_easy_v2.json`, 22 runs (11 scenarios × 2 seeds)

| Metric | Gemini agents | Rule baseline |
|---|---|---|
| Diagnosis accuracy | 100 % | 100 % |
| Correct action rate (real faults) | 100 % | 100 % |
| Unnecessary interventions on benign events | 0 / 6 | 0 / 15 |
| All incidents resolved | 100 % | 100 % |
| Mean dish-minutes at risk | 43.9 | 42.8 |
| Mean tool calls / LLM calls per run | 4.4 / 7.1 | 2.2 / 0 |

On this suite the Gemini agents have **no hand-written decision rules** (only the physical hints in the system prompt and the
tools) and still match the baseline, including leaving benign door events alone and telling a drifting sensor from a real
fault through the reference probe. **Both systems saturate it, so it cannot rank them.** (An earlier run,
`results/gemini_run1.json`, predates the Critic fixes described below and is kept only for the record.)

### Hard suite — compound, masked and constrained faults (`--suite hard`)

Six scenarios where a fixed single-cause rule tree should struggle: **H1** door ajar + sensor drift at once, **H2** cylinder
depletion + a door left open elsewhere, **H3** a door left open *masking* a depleting cylinder on the same incubator,
**H4** heater failure when *no incubator has spare capacity* (sample transfer impossible), **H5** sensor drift plus a
coincidental short door event (red herring), **H6** both cylinders depleting. Judged by the **true end state** (no dish left
in an out-of-band incubator), not by action names. 18 runs each (`results/hard_*.json`).

| Metric | Gemini agents | Rule baseline |
|---|---|---|
| End state safe (no dishes at risk at the end) | **100 %** (18/18) | 83 % (15/18) |
| All true causes identified | 89 % (16/18) | **100 %** (18/18) |
| Spurious diagnoses | 0 | 0 |
| Mean dish-minutes at risk | **95.9** | 299.7 |
| Runs that escalated to a human | **3** | 11 |
| Runs that executed a sample transfer (needs a human) | 5 | 0 |
| Mean LLM calls per run | 12.1 | 0 |

What it shows:

- **Where the LLM adds value:** the baseline is a one-cause decision tree. It fails **H4** (it only knows "transfer samples",
  which is impossible, then has no fallback and ends with dishes still at risk in 3/3 runs), and on the compound scenarios
  it needs many re-diagnosis cycles, so total risk is ~3× higher. Gemini found a different safe action (`request_service`)
  in H4 and cut exposure in several compound cases (H2 seed 0, H3, H5); on H1 and H6 both systems tie.
- **Where it is worse, honestly:** in 2 of 18 runs Gemini never named a true cause (H2 seed 0: the open door; H5 seed 0:
  the drifting sensor). In both it reached a safe state by **evacuating the dishes** (`transfer_samples`) rather than fixing
  the cause. "End state safe" can therefore be reached bluntly, and in this evaluation a *simulated* human approves those
  transfers; a real human might refuse. Treat 100 % as "no unsafe outcomes in these 18 runs", not as better diagnosis.
- **Rule-based wins on determinism and cost:** no LLM calls, never missed a cause on this suite (it was written knowing the
  fault catalogue, so this is not a fair generalisation test).
- **Small sample:** 3 seeds per scenario, deterministic simulator, one model, one run each. No confidence intervals.

### How the benchmark changed the system (transparency)

The hard suite exposed two defects in *my own orchestration*, found by looking at the baseline's failures, and I fixed both
before the Gemini hard run (the scenarios and metrics were not changed afterwards):

1. **Critic too strict:** it required every action to remove ≥ 50 % of the twin-predicted risk, so for late-detected faults
   it rejected the *correct* fix and escalated forever. It now also accepts an action that ends the excursion within the
   horizon while lowering total risk (`tests/test_hard_suite.py`).
2. **Escalated incidents masked new faults:** an escalated incident "owned" its incubators forever, hiding a later drift.
   Escalations now expire after 15 simulated minutes so the Observer can re-open them.

Before these fixes the same baseline had end-state-safe in only 5.6 % of hard runs (17/18 escalations); the easy-suite
results above were re-run after the fixes and are unchanged for the baseline.

## Honest limitations

- The simulator is a simplified first-order model I wrote; real incubators are messier. Results show the *architecture*
  works on controlled faults, not clinical-grade reliability.
- The digital twin uses the lab's current physical state as its state estimate (a real deployment would need a state
  estimator) and assumes default fault parameters when simulating a hypothesis.
- Overlapping faults are covered by only six hand-written scenarios with at most two causes each; larger or random fault
  combinations are untested.
- The "reference probe" is a perfect oracle plus tiny noise.
- The simulated approver in the evaluation replaces a human; the dashboard has real Approve/Reject buttons.

## Third-party components and prior work (disclosure)

- **Libraries / services:** FastAPI, Uvicorn, Pydantic, pytest, `google-genai` SDK, Google Gemini API (model above).
- **Prior work by the author, not reused:** the domain was inspired by my earlier repositories
  (`embryort` — incubator time-lapse acquisition; `second-look` — Jira/Rovo incubator incident flags).
  **No code from them is used here.** TwinOps (simulator, agents, critic, orchestrator, dashboard, evaluation, tests) was
  written from scratch inside the hackathon window (December 2026).
- No datasets were used; all telemetry is generated by `twinops/sim.py`.

## Layout

```
twinops/sim.py          lab digital twin, fault injection, hypothesis-seeded forks
twinops/observer.py     deterministic anomaly detection + incident grouping
twinops/toolbox.py      read-only tools exposed to the Diagnostician (+ JSON schemas)
twinops/agents.py       Gemini Diagnostician/Planner and rule-based baselines
twinops/llm.py          Gemini function-calling loop with retry/backoff
twinops/critic.py       twin-based verification gate
twinops/policy.py       action catalog, validation, approval tiers
twinops/orchestrator.py incident lifecycle, human-in-the-loop, memory, tracing
twinops/app.py          FastAPI service; twinops/static/index.html dashboard
twinops/eval.py         scenarios with ground truth + metrics
tests/                  32 tests (simulator, critic, policy, orchestrator, LLM loop with a scripted fake model)
```

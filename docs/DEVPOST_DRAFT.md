# Devpost submission draft (edit freely; paste into the form yourself)

**Project name:** TwinOps

**Tagline:** Autonomous multi-agent operator for an IVF-lab incubator fleet that verifies every action on a digital twin before it touches the lab.

## Inspiration
IVF labs depend on incubators that must hold temperature, CO₂ and O₂ within tight bands. When an alarm fires, a technician must work out *why*
(door left open, CO₂ cylinder running out, drifting sensor, failing heater) because the right response differs and the wrong one is costly.
This is equipment and process monitoring only: TwinOps never makes clinical or embryo-related decisions.

## What it does
A closed loop of agents operates a simulated four-incubator lab:
Observer (deterministic) → Diagnostician (Gemini, function calling over six read-only tools) → Planner (Gemini, one action from a closed catalog)
→ **Critic (simulates the plan on a forked digital twin and gates it)** → Executor → outcome verification and incident memory.
Actions that touch samples always require a human approval; this is enforced in code.

## How we built it
Python, FastAPI, Gemini (`gemini-3.5-flash-lite`) via the google-genai SDK. A first-order lab simulator with four fault types (door left ajar, CO₂ cylinder depletion, sensor drift, heater degradation) plus benign events.
The Critic seeds a twin with the *agent's hypothesis* (never the hidden ground truth), compares predicted dish-minutes at risk with and without the action,
and rejects both unsafe inaction and unnecessary intervention. 32 tests, evaluation harness with known ground truth, a dashboard with a live agent trace.

## Errors, edge cases and guardrails
- The LLM can only pick from a closed catalog of six typed actions. Every plan is schema-validated, then gated by the deterministic Critic; after repeated rejections the incident goes to a human.
- Rate limits and network errors are retried with backoff. Server-side Gemini calls are capped, and if the key is missing, rate limited or exhausted, the session falls back to the rule-based baseline and says so.
- Tool errors are returned to the agent as data instead of crashing the loop.
- Every action is re-checked against the real (simulated) state afterwards, and failures are recorded in incident memory.

## How to test it
Live: open https://twinops.onrender.com (the first load can take about a minute on free hosting) and press **Play**. To try another scenario, pick it and press **Start / reset** first. `heater_degradation@INC-1` shows the human-approval step.

Locally: `pip install -r requirements.txt`, then `python -m pytest tests -q` (32 tests, no network needed) and `python -m uvicorn twinops.app:app --port 8000`. Setting `GEMINI_API_KEY` is optional; without it the baseline runs.

## Results (all from `python -m twinops.eval`, raw rows in `results/`)
- Easy suite (11 scenarios): Gemini agents 22/22 correct diagnoses and actions, 0/6 unnecessary interventions; the rule baseline also scores 100 %, so this suite does not separate them.
- Hard suite (6 compound/masked/constrained scenarios, 18 runs): end state safe 100 % (Gemini) vs 83 % (rule baseline); mean risk 95.9 vs 299.7 dish-minutes;
  but Gemini missed a true cause in 2/18 runs and used a sample transfer in 5/18 runs (approved by a simulated human).

## Challenges
The hard benchmark exposed two flaws in our own orchestration (an over-strict Critic and escalations that masked later faults). We fixed them *before* the Gemini hard run and documented it in the README.

## What we learned
A deterministic twin-based gate is what makes an LLM agent safe to act. Outcome-based metrics can be gamed by blunt actions (evacuation), so we report them alongside diagnosis accuracy.

## What's next
Randomised combinations of more than two faults, a state estimator instead of the oracle twin state, real telemetry adapters, and harder adversarial scenarios.

## Built with
Python, FastAPI, Google Gemini API, google-genai, Docker, pytest

## Third-party components and prior work
Libraries and services: FastAPI, Uvicorn, Pydantic, pytest, the `google-genai` SDK and the Google Gemini API; hosted on Render.
The domain was inspired by my earlier repositories (`embryort`, `second-look`), but no code from them is used here: TwinOps was written from scratch in the hackathon window.
No datasets were used; all telemetry is synthetic. The demo video uses a synthetic narration voice, and model waiting time is cut.

## Required items checklist
- [x] Live deployment URL: https://twinops.onrender.com
- [x] Public repo URL: https://github.com/Tomiyato/twinops
- [x] Demo video: https://youtu.be/NWZ4-fOXbVo
- [x] Prior work and third-party disclosure (section above); Adaption Labs was not used

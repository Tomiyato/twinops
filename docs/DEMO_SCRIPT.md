# Demo video script (target 2:30–3:00)

Screen-record the dashboard. Backend selector: **Gemini agents**. Tick "reveal hidden ground truth" only for the final shot.
Say the on-screen text in your own words; the lines below are a guide. Do not claim anything that is not on screen or in `results/`.

| Time | Screen | Say |
|---|---|---|
| 0:00 | Title + "SYNTHETIC data · equipment only" banner | "TwinOps is an autonomous multi-agent operator for an IVF-lab incubator fleet. Everything here is synthetic and about equipment, never clinical decisions." |
| 0:15 | Fleet panel, quiet | "Four incubators on two shared CO₂ cylinders. Alarm bands are shaded." |
| 0:25 | Scenario **cylinder_depletion@CYL-A**, press Play | "I inject a failing cylinder. Notice it hits two incubators at once." |
| 0:45 | Trace: observer → diagnostician | "The Observer is deterministic and opens one fleet-level incident. The Diagnostician is a Gemini agent that chooses which read-only tools to call: it checks the cylinder instead of sending a technician with a probe." |
| 1:10 | Trace: planner → critic card | "The Planner proposes one action from a closed catalog. Before anything touches the lab, the Critic forks the digital twin, simulates the agent's hypothesis with and without the action, and compares risk: from X to Y dish-minutes." *(read the real X and Y off the Critic card on screen; they vary by run)* |
| 1:35 | Incident resolved | "Executed, verified after 22 minutes, written to memory." |
| 1:45 | Scenario **BENIGN transient_door** | "A normal short door opening. A naive system would page someone. The twin predicts self-recovery, so the Critic approves *monitor* and rejects interventions as unnecessary." |
| 2:05 | Scenario **H3 door MASKING cylinder** (compound) | "The hard case: two causes on one incubator. The agent fixes one, verification catches that the incubator is still failing, and it finds the second." |
| 2:30 | Scenario **heater_degradation**, show Approve button | "Anything that touches samples always waits for a human. This guardrail is in code, not in the prompt." |
| 2:45 | README results table + reveal ground truth | "Evaluated on seeded scenarios with known ground truth, including a hard suite where a fixed rule tree fails. Numbers come from the eval script, and the README states what the benchmark can and cannot show." |

Tips: use the "+10 min" button to move fast; keep Gemini calls throttled by pressing Play only after choosing a scenario.
If Gemini is rate limited, the dashboard shows a notice and continues on the rule-based baseline: mention this honestly rather than hiding it.

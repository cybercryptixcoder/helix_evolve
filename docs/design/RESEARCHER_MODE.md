# Researcher mode (lean): diagnose, predict, check, keep only what improves

*Nov 28, 2026. Added for the first problem whose program is a whole system rather than one heuristic: evolving the
glass_nets "box" (an interpretability program) on ARC's AlgZoo networks (`docs/jobs/BOX_JOB.md`). The settings are
general (nothing in the core names a problem) and all off by default, so lean without them is lean exactly.*

## What Shreyas asked for

Helix should improve a complex system the way a researcher would, not only as an optimiser: read what fails, form a
hypothesis about why, test one change against a prediction, learn from the result, and keep a change only when the
black-box evaluator's numbers say it helped.

## What lean already did

The planner (v4's "Researcher") plans experiments with a hypothesis and a free-text prediction; the Atlas's
Distiller records findings with their evidence; mutations explore without a plan. Every valid program could be a
parent or a base.

## What researcher mode adds (`Config(analyst=True, accept="improve")`, `--analyst --accept improve`)

| Piece | What it does | Why |
|---|---|---|
| **Analyst** (`Run.analyse`) | Each generation, before planning, a narrow agent reads the best program's **full** evaluator report and code, and what last generation's experiments predicted and what happened (each child's metric changes on its base), and writes a diagnosis: the limits on the score, most costly first, each with evidence, a guessed cause, whether it is a **translation error** (the code doesn't do what was meant) or an **approach error** (the idea isn't good enough), and the test that would tell. | A planner that must also diagnose does both worse (narrow agents, Nov 9). The translation/approach split is the glass_nets routine for reading a failure. |
| **Notebook** (`notebook.jsonl`) | The Analyst rereads its own last `notebook_rounds` (3) diagnoses. | Continuity: a researcher remembers what they thought last week, and sees when a limit persists. |
| **Checkable predictions** | Each planned experiment names the limit it addresses and an `expect`: a metric from the evaluator's report and a direction. After scoring, code compares the child's metric with its base's and records **held** or **failed** with the numbers, on the program and as its report's second line (so the Distiller and the next Analyst see it). | A free-text prediction is never checked. A named one turns each experiment into a test of its hypothesis, whatever happens to the total score. |
| **Keep only improvements** (`accept="improve"`) | A program can be a parent (mutation) or a base (plan) only if it beat its own base's score (or is a seed). Every program is still kept and shown as evidence. | Shreyas: "something gets kept only when it does actually improve the numbers of the evaluator". Failed experiments stay visible as evidence; they just aren't built on. |
| **Metrics** | A problem's own evaluator may return `metrics` (named numbers); they are stored with each program. | What a prediction names and what the Analyst compares. |

The problem adapter supplies the domain wording (system prompts, the Distiller's example) as before.

## Tests

Live, with DeepSeek V4.1 Flash (Nov 28): one generation (1 planned, 1 mutation) on the box problem: the Analyst's
diagnosis named the right first limit (the logits defined as whole-input formulas instead of hidden-state variables),
the planner's experiment named `zoo_2nd_argmax_4_3.q, up`, code recorded `failed (0.1133 -> 0)`, neither child beat
its base so neither was accepted. Then the job script end to end (`scripts/run_box.sh`, two generations of 6).

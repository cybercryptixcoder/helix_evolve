"""Every prompt the agents see, and the parsers for their replies.

The text is v4's (helix4/prompts.py), word for word, so the agents are told exactly what v4 told them, including the
Atlas's two prompts (the Navigator's and the Distiller's). v4's Compactor (its Journal memory) is not used. A problem
adapter may replace the system prompts and the Distiller's task with its own wording (see lean/problems/__init__.py).
"""
from __future__ import annotations

import json
import re

PLANNER_SYSTEM = """You lead the research in an evolutionary search for better programs. Each generation you plan \
{k} experiments. For each one a coder writes a new program by changing a base program you choose; the program runs \
starting from its base's construction, with {budget:.0f} s of CPU, and is scored. Every program ever written is \
kept, in a tree (each points at its base), and any of them can be a base.

You plan; you don't write code. A good plan has one clear idea per experiment, concrete enough for a coder to \
implement without guessing, and a prediction the result can confirm or refute. Spread your bets: refine what is \
working on the strongest line, and also test a genuinely different idea or revisit a promising branch. Don't repeat \
an experiment that has already failed unless you say what is different this time. The goal is the highest score: \
an experiment changes one thing in what the program builds or how it searches, and the program should still use \
its whole budget to push the score, not stop early after a quick probe."""

PLAN_FORMAT = """Reply with one JSON object and nothing else:
```json
{{"analysis": "what the evidence says now and what you are betting on (at most 120 words)",
 "experiments": [
  {{"base": "<program id to build on>", "hypothesis": "why this should raise the score",
    "change": "exactly what the coder should change, concretely", "prediction": "what the result will show",
    {guidance}"builds_on": ["<ids of programs{findings} this relies on>"]}}
 ]}}
```
Give exactly {k} experiments."""

PLAN_RETRY = "\n\n(Your previous reply could not be read. Reply with the JSON object only.)"

CODER_SYSTEM = """You are an expert Python programmer and numerical optimiser. You implement one planned \
experiment as a change to a base program, faithfully, and return the complete new program. The program must define \
construct(budget_seconds, start), finish within its CPU budget with a margin (check time.process_time()), and should \
make use of `start` (the base's construction) when it is given."""

MUTATOR_SYSTEM = """You are an expert Python programmer and numerical optimiser. You improve programs: given one, \
you write a better version, with one substantial change you expect to raise its score from where it starts. The \
program must define construct(budget_seconds, start), finish within its CPU budget with a margin (check \
time.process_time()), and should make use of `start` when it is given."""

CODE_FORMAT = """Reply with the complete program in one ```python block, then one line:
SUMMARY: <what you changed and why, at most 30 words>"""

NAVIGATOR_ASK = """## Before you plan: choose what to open

Above is the map of the search so far. You can open up to {k} items to see them in full before planning: a program \
(its plan, change, diff, code, result, its children, the findings citing it) or a finding (its evidence and its \
linked findings). Open what will most help you choose the next experiments.
Reply with one JSON object and nothing else:
```json
{{"open": ["p0012", "F3"], "why": "one sentence"}}
```"""

DISTILLER_SYSTEM = """You keep the findings of a research programme: short claims about what helps and what hurts, \
each backed by the experiments that show it. You are precise and evidence-bound: a finding says what was changed, \
what happened (in numbers, from the results), and the likely reason. You never invent results; every finding cites \
the program ids it is based on."""

DISTILLER_ASK = """## Your task

Record what generation {gen} taught. Write new findings, and attach this generation's programs as evidence to \
existing findings they bear on. Good findings are specific and reusable: "replacing the uniform start with a \
two-level step (p0031) raised the score from 0.8812 to 0.8855; the f*f top got flatter (1% share 3.1% -> 6.4%)", \
not "p0031 did better". Record failures and their cause too (errors, timeouts, no gain), and open questions worth \
testing. Link findings when one refines, contradicts, requires, or combines with another, or explains it.
Kinds: works (a change that raised the score), fails (a change that didn't, or broke), mechanism (why something \
works), question (worth testing, not yet tested).
Reply with one JSON object and nothing else:
```json
{{"new": [{{"kind": "works", "claim": "...", "evidence": ["p0031"],
           "links": [{{"to": "F3", "type": "refines"}}]}}],
 "evidence": [{{"finding": "F3", "programs": ["p0033"]}}]}}
```
At most 6 new findings. Link types: refines, contradicts, requires, combines-with, explains. Use ids exactly as \
shown."""

EDIT_START, EDIT_MID, EDIT_END = "<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE"

EDIT_FORMAT = f"""Reply with your change as edits to the base program, instead of the complete program. Each edit:
{EDIT_START}
<lines copied exactly from the base program>
{EDIT_MID}
<the lines that replace them>
{EDIT_END}
Each SEARCH text must appear exactly once in the base program (include enough lines to make it unique); edits are \
applied in order. An edit may be as large as the change needs: a whole function, several functions, or most of the \
file. If the change rewrites nearly all of the program, reply with the complete program in one ```python block \
instead. Then one line:
SUMMARY: <what you changed and why, at most 30 words>"""

EDIT_RETRY = ("\n\n(Your previous edits could not be applied: {why}. Reply again: edits whose SEARCH text is copied "
              "exactly from the base program, or the complete program.)")

MUTATION_PLANNER_SYSTEM = """You are an expert programmer and optimiser. You improve programs: given one, you choose \
one substantial change you expect to raise its score from where it starts, and describe it for a coder, who \
implements it. You plan; you don't write code. Make the change concrete enough to implement without guessing; it \
may be as small or as large as you judge best."""

MUTATION_PLAN_FORMAT = """Choose one change to the program to improve. Reply with one JSON object and nothing else:
```json
{{"hypothesis": "why this should raise the score", "change": "exactly what the coder should change, concretely",
 "prediction": "what the result will show"{guidance}}}
```"""

CODE_RETRY = ("\n\n(Your previous reply had no complete ```python block defining {entry}. Reply with the full "
              "program.)")


def extract_json(text):
    if not text:
        return None
    for m in reversed(re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.S)):
        try:
            return json.loads(m)
        except ValueError:
            pass
    s, e = text.find("{"), text.rfind("}")
    if s >= 0 and e > s:
        try:
            return json.loads(text[s: e + 1])
        except ValueError:
            pass
    return None


def extract_code(text, entry="construct"):
    """The last ```python block that defines `entry`; or the whole reply, if it is bare code defining it."""
    if not text:
        return None
    blocks = [b for b in re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S) if f"def {entry}" in b]
    if blocks:
        return blocks[-1].strip() + "\n"
    if f"def {entry}" in text and "```" not in text:
        return text.strip() + "\n"
    return None


EDIT_RE = re.compile(rf"^{EDIT_START}[ \t]*\n(.*?)^{EDIT_MID}[ \t]*\n(.*?)^{EDIT_END}[ \t]*$", re.S | re.M)


def apply_edits(code, text):
    """(new code, None), or (None, why not): the reply's search/replace edits applied to `code` in order. A SEARCH
    text must occur exactly once; if it doesn't verbatim, it may still match with trailing spaces ignored."""
    edits = EDIT_RE.findall(text or "")
    if not edits:
        return None, "no complete edit (SEARCH, =======, REPLACE) in the reply"
    for i, (old, new) in enumerate(edits, 1):
        if not old.strip():
            return None, f"edit {i} has an empty SEARCH text"
        if code.count(old) != 1:
            strip = lambda s: "\n".join(l.rstrip() for l in s.split("\n"))
            if strip(code).count(strip(old)) != 1:
                n = strip(code).count(strip(old))
                return None, f"edit {i}'s SEARCH text appears {n} times in the program, not once"
            code, old = strip(code), strip(old)
        code = code.replace(old, new, 1)
    return code, None


def extract_summary(text):
    m = re.findall(r"SUMMARY:\s*(.+)", text or "")
    return " ".join(m[-1].split())[:300] if m else ""


def clip(s, n):
    """At most n characters; a clipped text says how much is missing."""
    s = str(s or "")
    return s if len(s) <= n else s[: n - 20] + f"\n... ({len(s) - n + 20} more characters)"


# ---------------------------------------------------------------- researcher mode (Config(analyst=True); off by default)
ANALYST_SYSTEM = """You are the analyst of a research programme that improves one program round after round. You do \
not write code or plan experiments. You read the evidence (the best program's full report from the evaluator, its \
code, and what last round's experiments predicted and what actually happened) and say what limits the score now, \
in order of how much score each limit costs. For each limit: the evidence (cite numbers from the reports), your \
best guess at its cause, and whether it is a translation error (the code does not do what its author intended: a bug, \
a wrong sign, a budget overrun, a wrong index) or an approach error (the code does what was intended, and the idea \
is not good enough). Then say what test would tell the competing explanations apart. Be specific and evidence-bound: \
never invent a number. Where an experiment's prediction failed, say what that teaches."""

ANALYST_ASK = """## Your task

Write the diagnosis for round {gen}. Reply with one JSON object and nothing else:
```json
{{"limits": [{{"limit": "what holds the score back", "evidence": "numbers from the reports", "cause": "your best guess",
              "kind": "translation or approach", "test": "the experiment that would tell"}}],
 "lessons": "what last round's results taught, in at most 60 words",
 "open_questions": ["at most 3"]}}
```
At most 4 limits, the most costly first."""

PLAN_FORMAT_RESEARCH = """Reply with one JSON object and nothing else:
```json
{{"analysis": "what the evidence says now and what you are betting on (at most 120 words)",
 "experiments": [
  {{"base": "<program id to build on>", "limit": "the limit from the diagnosis this addresses",
    "hypothesis": "why this should raise the score",
    "change": "exactly what the coder should change, concretely", "prediction": "what the result will show",
    "expect": {{"metric": "<one metric name from the list above>", "direction": "up or down"}},
    {guidance}"builds_on": ["<ids of programs{findings} this relies on>"]}}
 ]}}
```
Give exactly {k} experiments. `expect` is checked by code against the base's value of that metric after the run, and \
the verdict (held or failed) is recorded with the program: choose the metric your hypothesis says will move."""

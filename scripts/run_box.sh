#!/usr/bin/env bash
# Helix (lean, researcher mode) evolving the glass_nets box on ARC's AlgZoo networks. One run, on the VM.
#
#   cd ~/helix_evolve && git pull && (cd ~/glass_nets && git fetch -q && git checkout -q rosetta-v2 && git pull -q) && \
#     setsid nohup bash scripts/run_box.sh > box_r1.log 2>&1 < /dev/null &
#
# What it does: the problem adapter (glass_nets/evolve/helix_problem.py) hands Helix the box as one file
# (explain(net, budget_seconds) -> blueprint) and a sealed evaluator (glass_nets/evolve/black_box.py): every program is
# run on 6 networks (4 of ARC's AlgZoo RNNs, a planted network, a random one) and its blueprint certified by
# interventions. Researcher mode: an Analyst diagnoses the best program each generation; every planned experiment
# names a metric and a direction, checked by code; only programs that beat their base can be built on. Held-out
# networks (ARC's 16-unit challenge network among them) are scored for each new best, never shown to the agents.
# Design: docs/design/RESEARCHER_MODE.md; the job: docs/jobs/BOX_JOB.md.
#
# Time: about 3 to 8 minutes a generation (6 programs, 2 at a time, 15 s of CPU per network each). 200 generations is
# 10 to 26 hours. It stops at the deadline (HOURS from the first start) after the generation in progress.
# Results: results/box/$NAME/ (pushed every PUSH_EVERY seconds and at the end): programs, rounds, plans, the
# Analyst's notebook, the Atlas's findings, held-out scores, every model call (gzipped, 10 generations a file), and
# REPORT.md. The run folder itself (runs/box/$NAME, git-ignored) is what a restart resumes from.
#
# Settings (environment): NAME [box_r1]  GENS [200]  HOURS [30]  BUDGET [15]  SEED [1]  EVAL_SLOTS [2]
#   GLASS [~/glass_nets, on branch rosetta-v2]  PUSH [1]  PUSH_EVERY [1800]  MEM_MB [1200]  MIN_FREE_MB [1500]
#   RESET_DEADLINE [0]  MAX_RETRIES [3]
# Start it again with the same command after any stop: it resumes after the last finished generation. A larger GENS
# extends a finished run. One copy per NAME (a lock). No cron, no watchdog; it never kills anything but its own run.
set -uo pipefail
if [ -z "${BOX_SNAPSHOT:-}" ]; then              # run from a copy, so a git pull can't change a running job
  ROOT="$(cd "$(dirname "$0")/.." && pwd)" || exit 3
  S="$(mktemp /tmp/run_box.XXXXXX.sh)"; cp "$0" "$S"; BOX_SNAPSHOT=1 BOX_ROOT="$ROOT" exec bash "$S" "$@"
fi
ROOT="$BOX_ROOT"; cd "$ROOT" || exit 3
NAME="${NAME:-box_r1}"; GENS="${GENS:-200}"; HOURS="${HOURS:-30}"; BUDGET="${BUDGET:-15}"; SEED="${SEED:-1}"
EVAL_SLOTS="${EVAL_SLOTS:-2}"; GLASS="${GLASS:-$HOME/glass_nets}"; PUSH="${PUSH:-1}"; PUSH_EVERY="${PUSH_EVERY:-600}"
MEM_MB="${MEM_MB:-1200}"; MIN_FREE_MB="${MIN_FREE_MB:-1500}"; RESET_DEADLINE="${RESET_DEADLINE:-0}"; MAX_RETRIES="${MAX_RETRIES:-3}"
RUN="$ROOT/runs/box/$NAME"; RES="$ROOT/results/box/$NAME"
export HELIX_EVAL_SLOTS="$EVAL_SLOTS" HELIX_SLOTS_DIR="$ROOT/runs/.slots" PYTHONPATH="$GLASS${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GIT_NAME="Shreyas Naik"; GIT_EMAIL="119774329+cybercryptixcoder@users.noreply.github.com"
export GIT_AUTHOR_NAME="$GIT_NAME" GIT_AUTHOR_EMAIL="$GIT_EMAIL" GIT_COMMITTER_NAME="$GIT_NAME" GIT_COMMITTER_EMAIL="$GIT_EMAIL"
mkdir -p "$ROOT/runs/box" "$RUN" "$RES"
exec 8> "$ROOT/runs/box/.$NAME.lock"
flock -n 8 || { echo "== $NAME is already running; this copy exits"; exit 0; }
echo "== box evolution $NAME, started $(date '+%F %T %Z'); helix_evolve $(git rev-parse --short HEAD), glass_nets $(git -C "$GLASS" rev-parse --short HEAD 2>/dev/null) ($(git -C "$GLASS" rev-parse --abbrev-ref HEAD 2>/dev/null))"
echo "   GENS=$GENS HOURS=$HOURS BUDGET=$BUDGET SEED=$SEED EVAL_SLOTS=$EVAL_SLOTS PUSH=$PUSH"

echo "== preflight"
python3 -c "import numpy" || { echo "preflight: numpy is missing"; exit 3; }
[ -f "$GLASS/evolve/black_box.py" ] || { echo "preflight: $GLASS/evolve/black_box.py not found (clone glass_nets, branch rosetta-v2)"; exit 3; }
FREE_GB=$(df -Pk "$ROOT" | awk 'NR==2 {print int($4/1048576)}')
[ "$FREE_GB" -ge 3 ] || { echo "preflight: only ${FREE_GB} GB of disk free (3 needed)"; exit 3; }
(cd "$GLASS" && timeout 900 python3 evolve/test_black_box.py > /tmp/box_known_cases.log 2>&1) \
  || { echo "preflight: the evaluator's known cases fail:"; grep -A8 "FAIL" /tmp/box_known_cases.log | head -60; tail -5 /tmp/box_known_cases.log; exit 3; }
echo "   the evaluator's known cases pass ($(grep -c PASS /tmp/box_known_cases.log) of $(grep -c 'PASS\|FAIL' /tmp/box_known_cases.log))"
T="$(mktemp -d)"
HELIX_SLOTS_DIR="$T/slots" timeout 900 python3 -m lean.run --problem evolve.helix_problem --out "$T/c" --rounds 1 \
  --planned 1 --mutations 1 --budget 5 --analyst --accept improve --fake > "$T/log" 2>&1 \
  || { echo "preflight: the crash test (fake model) failed:"; tail -15 "$T/log"; exit 3; }
rm -rf "$T"
# the model must actually answer (box_r1: chat() returned "" on a dead key and this check passed)
python3 - <<'PY' || exit 3
from lean.llm import LLM
errs = []
r = LLM(on_call=lambda c: errs.append(c.get("error"))).chat("preflight", "Answer with one word.", "Say OK.", max_tokens=20)
if "ok" not in r.lower():
    print(f"preflight: the model did not answer ({errs[-1] if errs else 'empty reply'}); check LUMINAL_API_KEYS in .env")
    raise SystemExit(3)
print("   model: OK")
PY
(cd "$GLASS" && python3 evolve/black_box.py --numpy) > /tmp/box_numpy.log 2>&1 \
  || { echo "preflight: the sandbox can't import numpy and scipy, or sees a different numpy than the tests:"; cat /tmp/box_numpy.log; exit 3; }
echo "   sandbox numpy: $(grep sandbox /tmp/box_numpy.log | cut -d' ' -f2)"
if [ "$PUSH" = "1" ]; then
  git push --dry-run -q origin HEAD || { echo "preflight: can't push to GitHub"; exit 3; }
  git pull -q --rebase --autostash origin HEAD || { git rebase --abort 2>/dev/null; echo "preflight: can't bring the branch up to date"; exit 3; }
fi

# the deadline: fixed at the first start, kept across restarts
if [ ! -f "$RUN/deadline" ] || [ "$RESET_DEADLINE" = "1" ]; then
  python3 -c "import time; print(int(time.time() + $HOURS * 3600))" > "$RUN/deadline"
fi
export HELIX_DEADLINE="$(cat "$RUN/deadline")"
echo "   deadline $(date -d "@$HELIX_DEADLINE" '+%F %T %Z' 2>/dev/null || cat "$RUN/deadline")"

# trim JSONL lines cut off by a hard kill (the run would fail to read them)
for f in "$RUN"/*.jsonl; do
  [ -f "$f" ] || continue
  python3 - "$f" <<'PY'
import json, sys
p = sys.argv[1]; lines = open(p).read().split("\n")
good = [l for l in lines if l.strip()]
while good:
    try:
        json.loads(good[-1]); break
    except ValueError:
        good.pop()
open(p, "w").write("".join(l + "\n" for l in good))
PY
done

publish() {   # the run's records into results/box/$NAME (calls: one gzip per 10 generations, each written once)
  python3 - "$RUN" "$RES" <<'PY'
import gzip, io, json, os, shutil, sys
run, res = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(res, "calls"), exist_ok=True)
for f in ("programs.jsonl", "rounds.jsonl", "plans.jsonl", "notebook.jsonl", "findings.jsonl", "heldout.jsonl",
          "state.json", "summary.json", "best.py", "deadline"):
    if os.path.exists(os.path.join(run, f)):
        shutil.copy2(os.path.join(run, f), os.path.join(res, f))
done = -1
if os.path.exists(os.path.join(run, "state.json")):
    done = json.load(open(os.path.join(run, "state.json"))).get("round_done", -1)
chunks = {}
if os.path.exists(os.path.join(run, "calls.jsonl")):
    for line in open(os.path.join(run, "calls.jsonl")):
        try:
            r = (json.loads(line).get("meta") or {}).get("round") or json.loads(line).get("round") or 0
        except ValueError:
            continue
        chunks.setdefault(int(r) // 10, []).append(line)
for c, lines in chunks.items():
    lo, hi = c * 10, c * 10 + 9
    path = os.path.join(res, "calls", f"gens_{lo:04d}-{hi:04d}.jsonl.gz")
    final = hi <= done
    if final and os.path.exists(path):
        continue            # a finished chunk is written once
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as g:
        g.write("".join(lines).encode())
    open(path + ("" if final else ".partial"), "wb").write(buf.getvalue())
    if final and os.path.exists(path + ".partial"):
        os.remove(path + ".partial")
# the report
rounds = [json.loads(l) for l in open(os.path.join(run, "rounds.jsonl"))] if os.path.exists(os.path.join(run, "rounds.jsonl")) else []
held = [json.loads(l) for l in open(os.path.join(run, "heldout.jsonl"))] if os.path.exists(os.path.join(run, "heldout.jsonl")) else []
progs = [json.loads(l) for l in open(os.path.join(run, "programs.jsonl"))] if os.path.exists(os.path.join(run, "programs.jsonl")) else []
best = max((p for p in progs if p.get("valid")), key=lambda p: p["score"], default=None)
lines = [f"# Box evolution {os.path.basename(run)}", "", f"Generations finished: {done}; programs: {len(progs)}; "
         f"valid: {sum(1 for p in progs if p.get('valid'))}; accepted (beat their base): {sum(1 for p in progs if p.get('accepted') and p.get('role') != 'seed')}", ""]
if best:
    lines += [f"Best training score: {best['score']:.4f} ({best['id']}, generation {best['round']}, {best['role']})", ""]
if held:
    lines += [f"Held-out score of the latest new best: {held[-1]['heldout']:.4f} (training {held[-1]['train']:.4f}, {held[-1]['time']})", ""]
lines += ["| generation | best | best program | record |", "|---|---|---|---|"]
lines += [f"| {r['round']} | {r['best']:.4f} | {r['best_id']} | {'yes' if r.get('record') else ''} |" for r in rounds if r['round'] % 5 == 0 or r.get('record')]
verdicts = [p["plan"].get("verdict") for p in progs if isinstance(p.get("plan"), dict) and p["plan"].get("verdict")]
if verdicts:
    lines += ["", f"Checked predictions: {sum(v == 'held' for v in verdicts)} held, {sum(v == 'failed' for v in verdicts)} failed, "
              f"{sum(v.startswith('unchecked') for v in verdicts)} unchecked."]
open(os.path.join(res, "REPORT.md"), "w").write("\n".join(lines) + "\n")
PY
}
push() {   # message
  publish || echo "   (publish failed; the run is fine)"
  [ "$PUSH" = "1" ] || return 0
  ( flock 9
    git add -f "results/box/$NAME" 2>/dev/null
    git -c user.name="$GIT_NAME" -c user.email="$GIT_EMAIL" commit -q -m "box $NAME: $1" || exit 0
    for i in 1 2 3; do
      if git pull -q --rebase --autostash origin HEAD; then git push -q origin HEAD && exit 0
      else git rebase --abort 2>/dev/null; fi
      sleep 20; done
    echo "   (push failed; the next push sends it)" ) 9> "$ROOT/runs/.git.lock"
}
progress() {
  python3 - "$RUN" <<'PY'
import json, os, sys, time
run = sys.argv[1]
try:
    r = [json.loads(l) for l in open(os.path.join(run, "rounds.jsonl"))][-1]
except Exception:
    r = {}
h = [json.loads(l) for l in open(os.path.join(run, "heldout.jsonl"))] if os.path.exists(os.path.join(run, "heldout.jsonl")) else []
print(f"== {time.strftime('%H:%M')} progress: generation {r.get('round', '?')}, best {r.get('best', float('nan')):.4f} "
      f"({r.get('best_id', '?')}), held-out {h[-1]['heldout'] if h else float('nan'):.4f}", flush=True)
PY
}

[ -f "$RUN/state.json" ] && { echo "== catching up: pushing what an earlier start saved"; push "catch-up at $(date -u +%H:%M) UTC"; }
STOP=""; PID=""
# a stop request (TERM, INT, HUP to this script) stops the run and is never retried (box_r1: the trap sat inside the
# retry loop, the stop was retried as a crash, and the run came back for 54 minutes)
trap 'STOP=1; echo "== stop requested at $(date +%H:%M:%S)"; [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null' TERM INT HUP
TRIES=0; STATUS=1
while [ "$TRIES" -le "$MAX_RETRIES" ] && [ -z "$STOP" ]; do
  ionice -c 3 nice -n 10 python3 -u -m lean.run --problem evolve.helix_problem --param "heldout_log=$RUN/heldout.jsonl" \
    --out "$RUN" --rounds "$GENS" --budget "$BUDGET" --seed "$SEED" --analyst --accept improve \
    --eval-workers "$EVAL_SLOTS" >> "$RUN/run.log" 2>&1 &
  PID=$!
  LAST_PUSH=$(date +%s); LAST_PROG=0; LAST_ROUNDS=""
  while kill -0 "$PID" 2>/dev/null; do
    sleep 20 & wait $!
    NOW=$(date +%s)
    R=$(wc -l < "$RUN/rounds.jsonl" 2>/dev/null || echo 0)
    [ "$R" != "$LAST_ROUNDS" ] && { publish >/dev/null 2>&1; LAST_ROUNDS=$R; }        # every generation
    [ $((NOW - LAST_PROG)) -ge 600 ] && { progress; LAST_PROG=$NOW; }
    [ $((NOW - LAST_PUSH)) -ge "$PUSH_EVERY" ] && { push "progress at $(date -u +%H:%M) UTC"; LAST_PUSH=$NOW; }
  done
  wait "$PID"; STATUS=$?; PID=""
  [ -n "$STOP" ] && break
  [ "$STATUS" -eq 0 ] && break
  if [ "$STATUS" -eq 4 ]; then
    echo "== infrastructure fault, not retried:"; grep "STOPPED at generation" "$RUN/run.log" | tail -1; break
  fi
  TRIES=$((TRIES + 1))
  echo "== the run crashed with status $STATUS (try $TRIES of $MAX_RETRIES); its log ends:"; tail -5 "$RUN/run.log"
  [ "$TRIES" -le "$MAX_RETRIES" ] && { sleep 60 & wait $!; }
done
progress
push "end at $(date -u +%H:%M) UTC"
DONE=$(python3 -c "import json; print(json.load(open('$RUN/state.json'))['round_done'])" 2>/dev/null || echo "?")
if [ -n "$STOP" ]; then echo "== stopped by request after generation $DONE"; exit 0
elif [ "$STATUS" -eq 4 ]; then echo "== stopped by an infrastructure fault after generation $DONE; fix it, then run this script again"; exit 4
elif [ "$STATUS" -eq 0 ] && [ "$DONE" = "$GENS" ]; then echo "== all jobs done"
else echo "== stopped before generation $((DONE + 1)) (status $STATUS); run this script again to continue it"; fi

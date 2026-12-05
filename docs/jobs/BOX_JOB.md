# Job: Helix evolves the glass_nets box on ARC's AlgZoo networks (`scripts/run_box.sh`)

*Nov 28, 2026. Shreyas: "set up a run of Helix Evolve to improve this interpretability system... pointed at the
networks of ARC... a few generations, maybe 100, maybe a couple hundred, using DeepSeek Flash... more of a
researcher-like system... a guiding evaluator that is a black box... something gets kept only when it does actually
improve the numbers of the evaluator."*

## What runs

- **The program evolved:** the box, cut to one file, `explain(net, budget_seconds) -> blueprint`
  (glass_nets `evolve/code_zero.py`; the contract and the toolkit in glass_nets `evolve/README.md`).
- **The evaluator (sealed):** glass_nets `evolve/black_box.py`. Each program runs on 6 training networks (ARC's AlgZoo
  2nd-argmax M2,2, M4,3, M4,4 and argmedian 4,3, a planted network with a known variable, a random network); each
  blueprint is certified by interventions against control lines on held-out inputs. Score 0 to 1. Held-out networks
  (M8,5, argmedian 8,5, ARC's 16-unit challenge network M16,10, a second planted network, a shuffled network) are
  scored for every new best and written to `heldout.jsonl`; the agents never see them.
- **The loop:** lean with researcher mode (`docs/design/RESEARCHER_MODE.md`): `--analyst --accept improve`, 3
  planned experiments and 3 mutations a generation, 15 s of CPU per network per program, 2 programs evaluated at once.
- **Model:** DeepSeek V4.1 Flash through Luminal (`.env`, `LUMINAL_API_KEYS`), about 9 calls a generation.

## Budget on the VM

| | |
|---|---|
| CPU | 2 processes at most (2 evaluation slots; the boxes run one thread each) |
| Memory | under 2 GB at peak (the run ~150 MB; each box process capped at 1.2 GB, usually ~150 MB) |
| Disk | ~0.3 MB a generation in the run folder, ~0.15 MB pushed (calls gzipped) |
| Time | ~4 minutes a generation measured here (Nov 28: generation 1, 243 s); 200 generations about 13 to 20 hours; deadline 30 h |

## Results

`results/box/<NAME>/`: `REPORT.md` (the curve, held-out score, checked predictions), `programs.jsonl` (every box
written, its code, score, metrics, prediction verdict, acceptance), `rounds.jsonl`, `plans.jsonl` (every plan),
`notebook.jsonl` (the Analyst's diagnoses), `findings.jsonl` (the Atlas), `heldout.jsonl`, `best.py`, and
`calls/gens_XXXX-XXXX.jsonl.gz` (every model call, prompt and reply). Pushed every 30 minutes and at the end.

## The prompt for Aether

> Start my box-evolution job on this machine and report back. Don't change any code or settings; just start it.
>
> 1. Work in /home/ubuntu/helix_v5_run. Run `git pull` there. Check that `scripts/run_box.sh` exists and that the
>    file `.env` exists there (don't print it).
> 2. If /home/ubuntu/glass_nets doesn't exist, run `git clone --depth 1 --branch rosetta-v2 https://github.com/cybercryptixcoder/glass_nets /home/ubuntu/glass_nets`.
>    Then run `cd /home/ubuntu/glass_nets && git fetch -q origin && git checkout -q rosetta-v2 && git pull -q`, and
>    check that `/home/ubuntu/glass_nets/evolve/black_box.py` exists. Don't change anything in /home/ubuntu/glass_nets.
> 3. Start the job in the background, exactly like this (one command):
>    `cd /home/ubuntu/helix_v5_run && NAME=box_r1 GLASS=/home/ubuntu/glass_nets setsid nohup bash scripts/run_box.sh > box_r1.log 2>&1 < /dev/null &`
> 4. Don't change any setting: other agents share this machine, and the job is sized for it.
> 5. Wait about 12 minutes, then read the last 20 lines of `/home/ubuntu/helix_v5_run/box_r1.log` and of
>    `/home/ubuntu/helix_v5_run/runs/box/box_r1/run.log` once. A good start shows, in order:
>    "== box evolution box_r1, started", "== preflight", "the evaluator's known cases pass (10 of 10)", "model: OK", "sandbox numpy: <version>",
>    "generation 0: Code Zero scores 0.357122868", and then "generation 1: best". A line starting with
>    "preflight:" or a Traceback means the job stopped: report those lines exactly, and don't edit anything to fix it.
> 6. Report what you saw (quote the lines), the output of `free -m` and `df -h /`, and
>    `ps -o pid,sid,ppid,etime,cmd -p $(pgrep -f run_box | head -1)`.
> 7. Then stop. Don't stop, restart or kill any process. Don't set up cron jobs, scheduled check-ins or reminders:
>    I check in myself.

Later status checks: the latest `== HH:MM progress:` line of `box_r1.log` and the last `generation N:` line of
`runs/box/box_r1/run.log`, verbatim, and whether the process is alive. To continue after it stops (deadline or any
stop): the same start command. To extend: `GENS=300` (and `RESET_DEADLINE=1 HOURS=30`) with the same command.

## Tested before handing over (Nov 28)

- Live, one generation (2 programs) on the real model: the Analyst, a checked prediction (`failed (0.1133 -> 0)`),
  acceptance (neither child beat its base, neither accepted), held-out scoring of the seed.
- The job script end to end here with `PUSH=0 GENS=2`: preflight (known cases, fake-model crash test, one real call),
  deadline, two generations of 6 programs, progress lines, publish and report.
- Found and fixed on the way: the evaluator crashed on unresolved parts (now: honest notes, not credited); a
  prediction on a network the box failed on was unchecked (now every network reports every metric); `.remove` was
  banned and rejected a legitimate program (only numpy's file input and output are banned now; `os` and the like
  can't be imported at all).

## Fixes after box_r1 (Dec 5, from the VM's fault report of Nov 29)

- A dead key no longer passes: preflight requires the model to answer "OK" and prints the error if it doesn't; in the
  run, a refused key (HTTP 401/403) or 8 failed calls in a row stops it at once (`STOPPED at generation N, not
  recorded: ...`, exit 4, not retried), and that generation is dropped on resume. box_r1's generations 1 to 31 were
  a dead key, not search results.
- The sandbox imports the same numpy as the evaluator's tests (preflight checks and prints it); failures say what
  happened (CPU limit, memory, import failure).
- A stop is a stop: `kill -TERM <run_box.sh pid>` stops the run within seconds and is never retried (tested: stopped,
  and nothing running 70 s later). Records are published every generation and pushed every 10 minutes.

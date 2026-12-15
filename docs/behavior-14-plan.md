# Plan: AMP on the 14 hard BEHAVIOR-1K challenge tasks

Working plan for branch `pk/behavior-14`. How to install and run these corpora is in
[capgym.md](capgym.md#behavior-challenge-tasks).

## Goal

1. Run AMP (`amp1_basic`, Opus 5.5, reasoning high) on the 14 BEHAVIOR-1K tasks that
   Robot Learning Collective routed to their Astra agent. Compare on the challenge Q score.
2. Analyse the failure modes.
3. Look for improvements to the harness, the prompt, the embodiment's tools, or elsewhere.

Spend as little on the API as we can. Run one episode per task until the pipeline is proven
on that task.

## The 14 tasks and the baseline

Astra's per-task results, from RLC's tech report (PR 50,
`tech_report/evidence/results_public_2026.json`):

| AMP task | Corpus | Astra episodes | Astra mean Q |
|---|---|---:|---:|
| `b1k_clean_a_trumpet` | `behavior-1k-challenge` (2025) | 8 | 0.875 |
| `b1k_cook_cabbage` | 2025 | 3 | 0.833 |
| `b1k_clean_a_patio` | 2025 | 7 | 0.714 |
| `b1k_hanging_pictures` | 2025 | 10 | 0.50 |
| `b1k_attach_a_camera_to_a_tripod` | 2025 | 10 | 0.50 |
| `b1k26_installing_smoke_detectors` | `behavior-1k-challenge-2026` | 10 | 1.00 |
| `b1k26_installing_a_scanner` | 2026 | 10 | 0.80 |
| `b1k26_installing_a_fax_machine` | 2026 | 10 | 0.75 |
| `b1k26_make_cabinet_doors` | 2026 | 10 | 0.70 |
| `b1k26_cook_a_brisket` | 2026 | 3 | 0.667 |
| `b1k26_vacuuming_floors` | 2026 | 10 | 0.60 |
| `b1k26_scrubbing_bathroom_floor` | 2026 | 10 | 0.50 |
| `b1k26_cook_brussels_sprouts` | 2026 | 3 | 0.256 |
| `b1k26_unloading_the_car` | 2026 | 2 | 0.25 |

Astra ran different episode counts per task, and some are as low as 2. Compare per task, with
that caveat, not on a single mean.

## Status (2026-12-11)

- **Done:** both corpora load and grade all 14 tasks offline (no model calls).
- **Rollout videos:** `AMP_CAPGYM_VIDEO=1`, commit `8951df5`.
- **Environment-fault safeguards** (commit `ad8d12c`):
  - a pre-flight camera check before the first model call;
  - a `report_environment_fault` tool for the agent;
  - an "inputs first" prompt section;
  - a fault stops the run without retrying.
- **Black RGB on the 2026 stack: fixed** (commit `9327790`).
  - Kit asked NGX for DLSS Ray Reconstruction every frame, NGX failed, and each failed attempt
    held GPU memory until the RGB buffer could not be allocated.
  - The 2026 env now launches Kit with `--/ngx/enabled=false`.
  - Visually checked on `b1k26_make_cabinet_doors`, instance 0: all three cameras render.
- **Smoke runs so far** (one episode each):

  | Run | Q | Cost | Turns | Note |
  |---|---:|---:|---:|---|
  | `runs/b1k-trumpet-smoke` | 0 | $3.53 | 109 | Ended by the agent's report. Not yet analysed. |
  | `runs/b1k26-cabinet-smoke` | 0 | $11.54 | 200 | **Invalid:** RGB was all black (before the fix). Rerun it. |

## Plan

### Phase 0: before any paid run

- Follow the workspace rule in `../CLAUDE.md`: after any change that affects what the simulator
  renders or loads, run the offline visual check and get the user's OK before an API run.
- For the 2026 tasks, the render path is now checked on one task. Spot-check RGB on at least one
  task per 2026 scene before its first paid run. Six scenes cover the nine tasks.
- Check that the trumpet smoke run had real RGB (2025 stack) before trusting its Q of 0. Look at
  its trace images, or rerun the offline check with `AMP_CAPGYM_VIDEO=1`.

### Phase 1: one episode per task (14 units)

- **Order:** start with the 2026 cabinet rerun, the only invalid run. Then do one cheap,
  high-baseline task per corpus (trumpet is already done; `installing_smoke_detectors` for 2026).
  Then the rest.
- **Flags:** always `--max-retries 0`, a `--max-cost-usd` cap (12 so far), and
  `AMP_CAPGYM_VIDEO=1`.
- **Expected cost:** about $4–12 per episode, so roughly $60–170 for all 14. Get the user's
  approval per batch, not for the whole phase at once.
- **Commands:** source `~/capx/b1k-env.sh` (2025) or `~/capx/b1k394-env.sh` (2026), then:

  ```bash
  AMP_CAPGYM_VIDEO=1 uv run amp eval capgym --corpus behavior-1k-challenge-2026 \
      --task b1k26_make_cabinet_doors --episodes 1 --harness amp1_basic --model opus-5.5 \
      --reasoning high --gpus 1 --output runs/b1k26-cabinet-smoke2 \
      --max-cost-usd 12 --max-retries 0
  ```

  `--gpus 1` is the RTX 4080 SUPER. GPU 0 is a Quadro P5000, which Isaac Sim skips.
- **Running several tasks:** one `--output` per batch. `--task` is repeatable
  (`--task A --task B`), as long as each run uses a single corpus.

### Phase 2: failure analysis

Record for each episode:

- Q and success, and which BDDL goal predicates were met;
- end reason (report, turn limit, cost cap, horizon, environment fault);
- turns, env steps used versus the horizon, and cost.

Classify the main failure using the episode's trace (`episodes/*/trace/agent.jsonl`,
`eval.jsonl`) and the video. Build the
trace page with `tools/amp_timeline.py` (see `capgym.md`, "Reading an episode"). Suggested categories:

- **Perception:** misidentified the object or misjudged its pose.
- **Grasp and manipulation:** missed grasps, dropped objects, a bad approach.
- **Navigation and reach:** base placement, objects out of reach.
- **Task understanding:** the wrong goal, or a missing sub-goal (see the BDDL).
- **Planning and long horizon:** looping, running out of turns or horizon.
- **Tooling and embodiment:** missing primitives, cuRobo or IK failures, controller limits.
- **Environment or simulator:** broken physics or rendering, which isn't the agent's fault.

Collect the results in a table here, one row per task, next to the Astra baseline.

### Phase 3: improvements

Choose what to do from the Phase 2 counts. Candidates to evaluate, not yet decided:

- **Prompt:** BEHAVIOR-specific hints, such as which BDDL predicates count for partial credit
  and how to check them.
- **Tools:** better grasp and placement primitives, or a predicate check that reports partial
  Q mid-episode, if that's allowed under the challenge rules.
- **Budget:** turn and cost limits per task, chosen from the observed use.
- **Infrastructure:** rendering quality without the AI denoiser, if perception turns out to be
  the limiting factor.

Measure every change on the tasks that motivated it, again with one episode first.

## Open items

- Report the NGX failure upstream: Isaac Sim 5.1 on driver 580.196.07 gives
  `NGX CreateFeature failed: 0xbad00002`, feature 13. It also reproduces in the plain
  `isaacsim.exp.full` app.
- The user plans to move the desktop display to the P5000, keeping the 4080 for Isaac Sim.
  Rerun the visual check after that change.

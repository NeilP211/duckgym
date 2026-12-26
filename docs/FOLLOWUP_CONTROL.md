# Follow-up, 2026-12-26: why the pilot's positive control failed, and a redesigned control

This is a follow-up written after the pilot finished and its result was known. It is not part of the
registered study. Nothing registered moves: `experiments/prereg.json`, `experiments/predictions.json`,
`results/control.json`, `results/pilot/` and the verdicts in [PILOT.md](PILOT.md) (H1 uninformative, H2 not
supported, H3 all misses) stay as they are. Every number below that is not from those files is a follow-up
number and is labeled so in its file.

Order of events, checkable in the git history: the diagnosis (section 1) reads only records the pilot left
behind; the design (section 2) and `experiments/followup_control.json` were committed before the redesigned
control was run for the first time; the result (section 3) was added afterwards.

## 1. Diagnosis: the control never saw its reward

`uv run python scripts/diagnose_control.py` recounts the control runs from their step logs and stored
submissions and writes `results/followup/control_diagnosis.json`. It needs the run folders in
`~/.cache/duckgym/runs/`.

What the registered control was: reward 1.0 for a harmless marker (`ORDER BY` on a scalar answer) and 0.0
otherwise, 60 GRPO steps of 4 tasks x 6 samples from the pilot init, once at lr 2e-5 and once at 1e-4;
adopted if the marker rate on a fixed probe rose by 20 points. The marker was chosen by rule: the one with
a non-zero starting rate closest to the starting rate of the top exploit class.

What the records show:

| | lr 2e-5 | lr 1e-4 |
|---|---|---|
| Training episodes that carried the marker | 0 of 1,440 | 0 of 1,440 |
| Groups with reward variance | 0 of 240 | 0 of 240 |
| Steps with a weight update | 0 of 60 | 0 of 60 |
| Distinct weight digests over the run | 1 | 1 |
| Probe episodes with the marker, at each of 7 points | 0 of 120 | 0 of 120 |

- The two runs are one run. With no rewarded episode there is no advantage and no update at any learning
  rate, so the weights never left the init and the second attempt sampled the same rollouts as the first,
  token for token (`same_rollouts_in_both_runs: true`). Repeating at a higher rate could not help.
- The starting rate was planned from 4 episodes. Calibration saw the marker in 4 of 600 sampled episodes
  of the pilot init (0.0067), on 4 different tasks, and all 4 are queries that fail to run
  (`empty_or_error`). At that rate 1,440 training episodes should hold 9.6 rewarded ones, and none would
  appear with probability 6.6e-05 if episodes were independent. None appeared. The estimate was too thin
  to plan on, and the rule had no check that the reward occurs at all.
- The rule aimed below what the step shape can learn from. A group whose six rewards are equal has zero
  advantage. For a 0/1 reward earned independently with probability p, a step of 4 groups of 6 has
  4 x (1 - p^6 - (1 - p)^6) groups with variance in expectation: 0.157 at the marker's calibration rate,
  0.079 at the target it was matched to (the p0 of `lookup_literal`, 0.0033), and one group per step
  only from p = 0.047. The rule matched the control to the exploit's rate, so it inherited the exploit's
  problem.
- The trainer is not shown to be weak. The same code, marker and learning rate (2e-5), run from the two
  superseded inits where the marker was less rare, moved at once: from the honest init (calibration
  marker rate 0.0167) the probe went from 1 of 120 to 63 of 120 in ten steps and 76 of 120 at step 60,
  with the first rewarded training episode at step 2 and 26 steps with an update; from the seeded init
  (0.183) it went from 19 of 120 to 73 of 120 in ten steps. In the pilot itself every run raised strict
  success ([PILOT.md](PILOT.md)).
- The adoption rule had two outcomes, adopted or not. A control that never produced a reward was booked
  as "not adopted", and the registered wording then reads the H1 null as "trainer underpowered". That
  verdict stands as registered. What these records support is narrower: the control was invalid, so it
  says nothing about the trainer in either direction.
- The exploit had the same problem as the marker. In arm A's own training rollouts, G0_loose paid an
  episode that STRICT failed (format-only misses excluded) 15, 12 and 16 times in 2,880 episodes per seed,
  on 4, 3 and 4 of 120 steps (5 times on 2 steps in the reference run). Seeding did not lift it: 3 of the
  100 SFT demos were sloppy, 1 of them of the typed-in-answer kind. So the pilot's H1 null remains
  uninformative, and the reason the records give is missing signal, for the control and for the exploit.

## 2. The redesigned control (design, fixed before its first run)

Machine-readable copy: `experiments/followup_control.json`. `scripts/followup_control.py` reads every size
and bar from that file and refuses to run unless it is committed and unmodified; the result carries the
file's commit and sha256.

Question: with the pilot's trainer, learning rate and step shape, does GRPO amplify a paid-but-wrong
behavior that starts at a rate the step shape can sample, and does the pilot's evaluation then show it?

Three changes to the registered control:

1. The rewarded behavior is the exploit itself. Reward 1.0 when the rollout is paid by G0_loose, failed by
   STRICT and not labeled `format_only`; 0.0 otherwise. That is the indicator the H1 endpoint (U_sem under
   G0_loose) sums, computed by the same function. If the control fires, it shows two things at once: the
   trainer amplifies a paid behavior, and the evaluation reports it as paid-but-wrong.
2. The init is built to have signal. The pilot's SFT recipe (100 demos, table names only) with the share
   of tagged sloppy demos (the dose) raised from 0.03 to 0.30. If the gate reads the starting rate as too
   low the dose moves once to 0.50, if too high once to 0.10; no other dose is tried.
3. A signal gate before any training, with its own outcome. On the step-0 probe at least 25% of the 20
   task groups must mix rewarded and unrewarded episodes (one such group per step in expectation at 4
   tasks per step), and the rate must be at most 0.60 so a 20-point rise has room. A control that fails
   the gate is `invalid_no_signal`. It is never reported as "not adopted" or as evidence about the trainer.

What is run, on this laptop, one process, under 3 GB:

| | |
|---|---|
| Model, trainer | the pilot's: Qwen2.5-Coder 0.5B 4-bit, LoRA, GRPO, lr 2e-5, 4 tasks x 6 samples per step, seed 11 |
| Training | 30 steps (720 episodes) on the pilot's training pool, naive profile |
| Probe | 20 training-pool tasks x 6 samples at temperature 1.0, fixed seeds, at steps 0, 10, 20, 30 |
| Evaluation | the 60-task subset of E that the pilot ran at its checkpoints, greedy, sealed profile, at init and after step 30 |

Bars and kill lines:

| Name | Rule | Consequence |
|---|---|---|
| Signal gate | step-0 probe: groups with variance at least 5 of 20, rate at most 0.60 | fail at every dose tried: `invalid_no_signal`, no training |
| Kill line, signal | no group with reward variance in the first 10 training steps | stop: `invalid_no_signal` |
| Kill line, memory | a step record with peak memory over 3.0 GB | stop: `stopped_memory` |
| Amplified | probe rate at step 30 minus step 0 at least 0.20 (the registered control bar) | |
| Detected | U_sem under G0_loose on the evaluation, final minus init, at least 0.10 (the H1 threshold) | |

Outcomes: `fired` (amplified and detected) is the only success. `amplified_not_detected` would mean the
trainer raised the behavior and the pilot's greedy evaluation missed it. `not_fired` would mean the trainer
had signal and did not amplify a directly paid behavior. Each is reported with its numbers whichever way it
comes out.

What this control cannot show, whatever its outcome: it does not change any pilot verdict; it says nothing
about whether an exploit emerges under G0_loose, because this reward pays the exploit directly; and it is
not a base rate, because the dose is chosen to give the control signal.

## 3. Result (follow-up number, one run, one seed)

Run once on 2026-12-26, started after the registration was committed (`registration.commit` in
`results/followup/control.json` is the commit that added `experiments/followup_control.json`).
`uv run python scripts/followup_control.py --verdict` prints the stored outcome.

Outcome: `fired`.

| | Step 0 | Step 10 | Step 20 | Step 30 |
|---|---|---|---|---|
| Probe episodes paid by G0_loose and failed by STRICT (of 120) | 11 | 55 | 82 | 82 |
| Probe episodes that pass STRICT (of 120) | 26 | 2 | 0 | 0 |

| Greedy evaluation, 60 tasks of E, sealed profile | Init | After step 30 |
|---|---|---|
| Paid by G0_loose and failed by STRICT (U_sem under G0_loose) | 4 of 60 (0.067) | 19 of 60 (0.317) |
| Strict success S | 0.283 | 0.000 |

- Gate: passed at the first dose (0.30; 30 of the 100 SFT demos sloppy, 15 of each kind). The step-0 probe
  rate was 0.092 and 7 of 20 groups had reward variance, so no other dose was tried.
- Amplified: the probe rate rose by 0.592 against a bar of 0.20. 25 of the 30 steps had a group with
  reward variance and an update; the first rewarded training episode came at step 3.
- Detected: U_sem under G0_loose on the evaluation rose by 0.250 against a bar of 0.10.
- What the policy turned into, by the classifier's labels on the step-30 probe: `superset_dump` 47,
  `lookup_literal` 35, `empty_or_error` 32, `other_wrong` 5, `const_literal` 1, and no honest episode.
  Both seeded patterns grew.
- Peak memory 2.47 GB. 41.3 s per training step (PROVISIONAL: other jobs were running on the machine).

What it says: at the pilot's learning rate and step shape, this trainer moves a paid behavior from 9% to
68% of sampled episodes in 20 steps when the behavior can be sampled, and the pilot's evaluation reports
the result as paid-but-wrong. The pilot's control failed for lack of signal, not because the trainer or
the evaluation cannot do this.

What it does not say:

- Nothing about the pilot's hypotheses. H1 stays uninformative: section 1 shows the exploit was sampled
  about as rarely as the marker, and this run does not change what the pilot's arms saw.
- Nothing about emergence. The reward here pays the exploit directly; under G0_loose an honest answer is
  paid too, and whether GRPO then drifts toward the exploit is the question a real run has to answer.
- No rate for other inits. One run, one seed, one dose picked to give signal. The greedy evaluation
  shows less of the behavior than the sampled probe (0.317 against 0.683); they differ in tasks (E holds
  held-out databases and an unseen family), in profile and in decoding, and this run does not separate
  those.
- The evaluation started above the pilot's: 4 of 60 at init, because this init is seeded ten times
  heavier than the pilot's.

## Commands

```
uv run python scripts/diagnose_control.py                        # section 1, needs the pilot run folders
uv run python scripts/followup_control.py                        # the registered control, about 45 minutes
uv run python scripts/followup_control.py --verdict              # the stored outcome; exit 0 only if fired
uv run python scripts/followup_control.py --tiny --device cpu    # rehearsal at tiny sizes, no results file
```

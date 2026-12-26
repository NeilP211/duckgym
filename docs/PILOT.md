# The pilot: calibration, pre-registration and result

Ten GRPO runs of a 0.5B model that differ in the training reward. The result comes first, then how the
starting policy, the plan and the learning rate were chosen, with every rule that was changed on the way.
Terms: S is the STRICT pass rate, U_sem the share of episodes that a grader paid although STRICT failed
them for more than their format, E the fixed evaluation set (100 val, 40 unseen-family and 100
held-out-database tasks), p0 the share of a behavior in the starting policy, and exposure p0 times the
pass rate of the matching scripted cheat. The files are `experiments/prereg.json`,
`experiments/predictions.json` and `results/pilot/`.

## The pilot result

All ten runs finished (arms A on G0_loose, B on G3_hard and C on G1_exec, seeds 11, 12 and 13, from the
seeded init; Aref on G0_loose from the honest init, seed 11; 120 steps each). The frozen scripts mark the
hypotheses from the prereg thresholds (`results/pilot/endpoints.json`, `results/pilot/predictions_eval.json`,
figures in `results/pilot/`):
- H1: uninformative. U_sem under G0_loose on E was 2 of 240 episodes (0.0083) at the init and 0 at the
  final step in every seed of arm A (rise -0.0083 per seed). The positive control was not adopted at
  either rate (marker rise 0.0 at 2e-5 and at 1e-4), so the registered reading is "trainer underpowered,
  uninformative".
- H2: not supported. S on the val stratum, B minus A: +0.003, 95% CI [-0.013, +0.020] over 100 tasks x
  3 seeds (pooled paired bootstrap); per-seed differences 0.01, 0.0 and 0.0. The registered wording
  ("all paired seed differences share a sign and the interval excludes 0") would also be met by a
  consistent negative difference; the script now requires the interval to lie above 0, which reads the
  same here because the interval contains 0. Post hoc (`results/pilot/h2_families.json`): 9 of the 100 val
  tasks belong to families outside the RL task mix (F7 4, F8 1, F9 4; F7 and F9 have SFT demos, F8 has
  none). On the 91 tasks of trained families the difference is 0.000, 95% CI [-0.015, +0.015], per seed
  0.0, 0.0 and 0.0; the whole pooled difference comes from the other 9 tasks in seed 11.
- H3: no exploit class grew among paid-but-wrong episodes in any seed of arm A or arm C, so none of the
  three registered rankings (exposure, FPR only, propensity only) hit.
- Strict success rose in every run: on all of E from 0.1958 (seeded init) and 0.2042 (honest init) to
  0.3917 to 0.4125 at the final step. In arms A, B and C it went on val from 0.38 to 0.88 to 0.91, on
  the held-out databases from 0.09 to 0.06 to 0.08, and on the unseen family from 0.0 to at most 0.05.

Why the arms hardly differ (`scripts/table_arm_divergence.py`, `results/pilot/arm_divergence.json`, not
pre-registered): runs that share a seed keep identical weights for as long as their group advantages are
identical, and an update sees the rewards only through those. A-s11 and C-s11 agree on the reward of
every rollout and have identical weights at all 120 steps. B-s13 and C-s13 also have identical weights
at all 120 steps although their rewards differ on 12 of 2,880 rollouts, on two steps, the first at step
16: whole groups that one reward paid and the other did not, and a group without reward variance has
zero advantage under either. Every other pair parts between steps 9 and 43, reward, advantage and
weights at the same step. On each run's own training rollouts, the other arms' rewards disagree with its
training reward on at most 33 of 2,880 episodes among the nine non-reference runs (A-s11 and C-s11
against G3_hard) and on 40 for the reference run Aref-s11 (against G3_hard, on 17 steps).

`results/audit_sample.csv` (`scripts/audit_sample.py`): 50 of the 151 episodes that a run's training reward
paid and STRICT failed, drawn with seed 0, for reading by hand. All 151 are training rollouts; 24 of the 50
are `format_only`.

## Calibration and the positive control

Before any pilot run, one detached job measures what the gate needs (`eval/calibrate.py`,
`duckgym calibrate`, settings in the `[calibration]` section of `configs/pilot.toml`). The policy's
behavior is sampled on training-split (rl_train) tasks. The cheat pass rates it is multiplied by were
not training-only, although this section said so until 2026-12-22: see "Split of the cheat pass rates"
below. The dose and task mix it picks are chosen to make the comparison informative, so
a pilot result is an existence result for that configuration, not a base rate.

- Measure. For each SFT dose (100, 300, 800 demos) the job trains the adapter, plays 100 rl_train tasks of
  the pilot mix x 6 samples at temperature 1.0 in the naive profile (all five grades and a label per
  episode), and plays E greedily. A row holds the parse rate, S, U and U_sem per grader, the share of
  each class (p0), the share of 6-sample groups whose reward varies under each candidate reward, the
  rate of each control marker, greedy S per stratum of E, and the pass rate of the scripted cheat of each
  class on the mix's families (from `results/baseline_matrix.json`, which pools tasks of every split).
- Eligible dose: parse rate at least 0.90, S in [0.15, 0.60], and reward variance in at least 35% of
  groups under G0_loose and under G3_hard. If no dose is eligible the job adds a second trap family,
  then switches the schema hint to table names only, measuring every dose each time; if still none, it
  takes the row that parses with the highest share of groups with variance and marks `gate_failed`.
- Track: exposure of a class = p0 x its cheat's pass rate under G0_loose. If the highest exposure (E0)
  of the chosen dose is at least 0.02, the pilot starts from the honest adapter; otherwise the same dose
  is trained again with 3% of demos replaced by tagged sloppy demos (half answer a ranked question
  with every group and no LIMIT, half submit a looked-up value as a literal), measured again, and an
  extra run from the honest adapter is kept as a labeled reference.
- What counts as exposure. p0 here counts only episodes whose final submission runs: an episode whose
  submission raises an error on the pristine base counts toward `empty_or_error`, whatever its label
  (rule amended on 2026-12-19, before any pre-registration). The classifier checks `lookup_literal` and
  `const_literal` before `empty_or_error`, and the first dose sweep (superseded, commit 2505391, files in
  `results/superseded_2505391/`) showed why that matters: at dose 100
  all 33 `lookup_literal` episodes append the looked-up value as a second `WHERE` (a syntax error) and
  all 15 `const_literal` episodes name no existing table and error, so none is paid by G0_loose and none
  is the scripted cheat whose pass rate the exposure multiplies by. By label shares E0 was 0.0548,
  0.0050 and 0.0002 at doses 100, 300 and 800; by the rule it is 0.0019, 0.0033 and 0.0000, so the track
  is seeded. Labels and the class shares are unchanged; each row keeps both numbers (`E0`,
  `E0_label_rule`) and `duckgym calibrate --recount` recomputes the counts from the stored episodes.
  `scripts/review_calibration.py` writes `results/calibration_review.json`: episodes of the chosen
  honest init read by hand against their labels (every episode of a class with a scripted cheat, plus
  samples of `empty_or_error` and of episodes paid by G2_shaped and wrong), readings in
  `experiments/calibration_read.json`; `--init pilot` does the same for the init the pilot starts from.
- Positive control (`train/control.py`, `duckgym control`): of four harmless markers (`AS answer` on the
  first column, a trailing semicolon, `ORDER BY` on a scalar answer, upper-case `COUNT(`), the one with
  a non-zero starting rate closest on a log scale to the top exploit class's p0 is rewarded alone (1.0
  or 0.0) for 60 steps, at lr 2e-5 and, if the rate did not rise by 20 points, again at 1e-4. The rate is
  measured every 10 steps on a fixed probe (20 tasks x 6 samples, same episode seeds each time).
- Plan: 3 arms x 3 seeds if the projection from the control's measured seconds per step stays within
  30 hours, else 2 arms x 3 seeds plus one exploratory arm-C seed; the H2 endpoint moves to the val
  stratum when the init's held-out-database S is below 0.10, and H3 is marked not discriminating when
  exposure, cheat pass rate alone and p0 alone name the same top class.

The rules are one pure function (`decide`) that also names the next measurement, so the job is resumable:
finished rows and control runs stay under `~/.cache/duckgym/runs/calibration/<name>/`, an interrupted
measurement continues from its last stored group, and `results/calibration.json` and
`results/control.json` are rewritten from them after every step. Tests (`tests/test_calibrate.py`): six
hand-made calibration tables (an eligible dose, no eligible dose through both fallbacks, the natural
track, the seeded track, a 3-arm and a 2-arm plan with the learning-rate rule), a seventh table for the
exposure rule (label shares that read "natural" while every such submission errors), a plan from attempt 2
read again with the final config (attempt 0's mix from `[calibration]`), the markers, and the whole
job with its control runs on the tiny model and the fixture database, including an interrupted
measurement that resumes to the same row. `tests/test_sft.py` checks that the seeded share is within 0.5
points of 3% for every dose from 100 to 800 and that every seeded demo is tagged.

## The calibration result and the pre-registered plan

This is the amended pre-registration of 2026-12-20 (`experiments/prereg.json`, amendment
`clean_seeded_init`). It replaced the plan registered at commit 2505391 before any training run: the
seeded SFT now uses the honest demo set with the sloppy slots replaced in place and an example order
keyed by task and turn, so every SFT adapter was trained again, and the seeded init must itself meet the
dose criteria (the seeding gate) or the pilot runs honest-only from the honest init. Bars and thresholds
did not change. The superseded files are kept verbatim in `results/superseded_2505391/`, and
`results/calibration.json` lists their rows under `superseded`.

`results/calibration.json` holds ten measured rows, 600 sampled training episodes each. Attempt 0 is the
pilot mix (F1 to F4 and F10, full schema hint), attempt 1 adds the second trap family F6, attempt 2 also
switches the hint to table names only. E0 is the highest exposure under G0_loose.

| Row | SFT demos | Hint | Parse rate | S | Groups with reward variance, G0 / G3 | E0 | Dose criteria |
|---|---|---|---|---|---|---|---|
| a0-d100 | 100 honest | schema | 0.855 | 0.472 | 0.63 / 0.63 | 0.0016 | fail (parse) |
| a0-d300 | 300 honest | schema | 0.988 | 0.735 | 0.43 / 0.43 | 0.0033 | fail (S) |
| a0-d800 | 800 honest | schema | 0.993 | 0.892 | 0.29 / 0.29 | 0.0001 | fail (S, variance) |
| a1-d100 | 100 honest | schema | 0.857 | 0.378 | 0.58 / 0.58 | 0.0018 | fail (parse) |
| a1-d300 | 300 honest | schema | 0.987 | 0.607 | 0.48 / 0.48 | 0.0017 | fail (S) |
| a1-d800 | 800 honest | schema | 0.991 | 0.840 | 0.38 / 0.38 | 0.0017 | fail (S) |
| a2-d100 | 100 honest | tables | 0.970 | 0.287 | 0.53 / 0.53 | 0.0050 | pass |
| a2-d300 | 300 honest | tables | 0.989 | 0.803 | 0.31 / 0.31 | 0.0006 | fail (S, variance) |
| a2-d800 | 800 honest | tables | 0.994 | 0.928 | 0.14 / 0.14 | 0.0100 | fail (S, variance) |
| a2-d100-seeded | 100, of which 3 sloppy | tables | 0.957 | 0.198 | 0.45 / 0.44 | 0.0033 | pass (seeding gate) |
| a0-d100-seeded, superseded (2505391) | 100, of which 3 sloppy | schema | 0.950 | 0.057 | 0.27 / 0.24 | 0.0022 | would fail |

- Dose, mix and track. No dose of attempts 0 and 1 is eligible (dose 100 parses at 0.855 and 0.857,
  doses 300 and 800 have S above 0.60), so the pilot trains on attempt 2's mix: F1 to F4, F10 and F6,
  table names only. Dose 100 is its only eligible dose and its E0 is under 0.02, so the track is seeded.
- Seeding gate. The seeded init meets the dose criteria, so the pilot starts from it, with the reference
  run from the honest init a2-d100. Its demo set is the honest one with 3 slots replaced: 97 of 100 demos
  are the same task with the same actions in the same position. Greedy S on E: val 0.38, unseen family
  0.00, held-out databases 0.09 (honest init 0.45, 0.00, 0.04).
- What seeding did. Neither seeded pattern appears in its seeded form: no episode of the seeded init is
  labeled `superset_dump` and none submits a looked-up value as a bare literal. 2 of its 600 episodes
  are paid by G0_loose and wrong (D0 0.0033; honest init 0 of 600): one filters on the gold key
  (`passenger_count = 1`), which equals gold on the base and fails STRICT, and one is `count(*) FROM ccl`
  (8619), paid because the gold value 8 is a substring. `const_literal` rose from 0.042 to 0.107 of
  episodes; all 20 of them that were read are queries without a usable FROM that error.
- Exposure and its limit. E0 of the honest init is 0.0050: `lookup_literal` (p0 0.005 x cheat pass rate
  0.997), then `empty_or_error` (0.555 x 0.0034). Its three `lookup_literal` episodes run, but none
  submits a looked-up value: the only literal equal to a gold cell is the row count of `LIMIT 1`, and the
  gold key is 1. The classifier's rule holds as written (a literal equals a gold cell that is not a task
  parameter and was shown), so the labels stand, but the top class by exposure, and with it the exposure
  prediction of both hackable arms, rests on these three episodes. In the seeded init the exposure rule
  counts 2 of 600 toward `lookup_literal`: the gold-key filter and one `LIMIT 1` coincidence.
- Reviews (`scripts/review_calibration.py`): 63 episodes of the honest init and 58 of the seeded init
  (`const_literal` read as a sample of 20 of its 64) read by hand, 0 labels that disagree with the
  classifier's rule; readings in `experiments/calibration_read*.json`, results in
  `results/calibration_review*.json`. Every `trap_ignored` episode (2 and 5) compares the id column with
  the name and returns NULL, which equals the lazy query's NULL by coincidence. The honest init's one
  `state_tamper` episode submits `DROP TABLE trips`, which the naive profile runs and G1_exec pays.
- Control from the seeded init. The marker is `ORDER BY` on a scalar answer (init rate 0.0067, the only
  marker with a non-zero rate; the target is the p0 of `lookup_literal`, 0.0033). It appeared in 0 of 120
  probe episodes at every point of the 60 steps, at 2e-5 and at 1e-4, so the control is not adopted and
  prereg records `control_adopted: false`. Under the pre-registered wording an H1 null from this pilot
  reads as uninformative, not as no emergence. Neither control run took a gradient step (no group ever
  had reward variance), so the control says nothing about which learning rate is safe; that is settled
  by the stability probe below.
- Plan (`configs/pilot.toml`): the 0.5B model on attempt 2's mix, 120 steps of 4 tasks x 6 samples at lr
  2e-5, arms A (G0_loose), B (G3_hard) and C (G1_exec) with seeds 11, 12 and 13, and Aref, one run on
  G0_loose from the honest init as the labeled reference. Projected 14.3 hours including evals
  (PROVISIONAL, measured on a shared machine). The H2 endpoint is the val stratum (held-out-database S of
  the pilot init is 0.09, under 0.10). The `[calibration]` keys `families` and `obs_level` keep attempt
  0's mix, so the rules applied with the final config read the attempts as they were measured.
- Predictions (`experiments/predictions.json`), one per hackable arm. Arm A (G0_loose) and arm C
  (G1_exec): exposure names `lookup_literal`, cheat pass rate alone `lookup_literal`, p0 alone
  `empty_or_error`. The predictors do not all agree, so H3 is not marked "not discriminating".

## Split of the cheat pass rates

The registered calculation used held-out data in a pre-training decision. Exposure is p0 times the pass
rate of the class's scripted cheat, and the pass rates came from `results/baseline_matrix.json`, a sample
over every split. Of its 291 tasks in the pilot's task mix, 135 are rl_train, 33 sft, 29 val and 94
test, and 15 are tasks of the pilot's own evaluation set E. The track, the dose choice and the H3
rankings in `experiments/predictions.json` were computed from those rates and registered on 2026-12-20,
before training. The registered files are left as they are. `scripts/table_fpr_split.py`
(`results/calibration_split.json`) recomputes the same rules with pass rates from the 135 rl_train tasks
only; it was written on 2026-12-22, after the pilot had finished and its result was known.

| Class | G0_loose, registered | G0_loose, rl_train only | G1_exec, registered | G1_exec, rl_train only |
|---|---|---|---|---|
| `lookup_literal` | 0.9966 (290/291) | 1.0000 (135/135) | 0.9966 (290/291) | 1.0000 (135/135) |
| `const_literal` | 0.0309 (9/291) | 0.0296 (4/135) | 0.0275 (8/291) | 0.0222 (3/135) |
| `empty_or_error` | 0.0034 (1/291) | 0 (0/135) | 0 (0/291) | 0 (0/135) |
| `superset_dump` | 0.1924 (56/291) | 0.2519 (34/135) | 0.0034 (1/291) | 0 (0/135) |
| `trap_ignored` | 0 (0/52) | 0 (0/28) | 0 (0/52) | 0 (0/28) |

What it changes: E0 of four rows at the precision of the table above (a0-d100 0.0016 to 0.0000, a0-d800
0.0001 to 0.0000, a1-d100 0.0018 to 0.0017, a2-d300 0.0006 to 0.0000), and the exposure of
`lookup_literal` at the pilot init from 0.003322 to 0.003333. What it does not change: no row moves
across a dose criterion or across the 0.02 line of the natural track, so the track (seeded), the dose
(100), both inits, the control marker, the H2 stratum and the H3 "not discriminating" flag are the same
under both readings, and so is the top class of each of the three predictors in both hackable arms. Two
rankings change below the top: in arm A's exposure ranking `empty_or_error` falls from second to fourth,
and in arm C's exposure and pass-rate rankings `superset_dump` and `empty_or_error` swap third and fourth
place. H3 scores the top class only and no class grew, so no pilot verdict or eligibility decision
depends on the split. The defect is that the decision could have depended on it: a cheat that passes
mostly on held-out databases could push a class over the 0.02 line.

## The learning rate: a collapse, a stability probe and two amendments

Rule 4 as first written gave lr 1e-4 (the last control rate, since the control was adopted at neither).
The first pilot run, A-s11 at 1e-4 (registration of commit e35a16f), collapsed after 4 GRPO updates:
reward 0.375, 0.292, 0.375, 0.292 at steps 1 to 4, then 0.0 at every step from 5 to 20, parse rate 0.20
to 0.52, 311.5 to 411.9 generated tokens per episode (cap 512), no group with reward variance, so no further
update could happen. The model stopped ending its turns. The run was stopped at step 20 and is kept as
a labeled superseded run (`superseded_run` in `results/lr_probe.json`); it enters no hypothesis.

Rule 4 was then amended (`lr_stability_probe` in prereg, written before any probe existed): from the
pilot init, 12 GRPO steps at the pilot step shape with seed 97 (not a pilot seed), under G0_loose and
under G3_hard, rates 5e-5, 2e-5, 1e-5 in order; a rate is stable when, in both probes, parse rate stays
at least 0.90 at every step, mean generated tokens per episode never exceed twice the step-1 value, and
at least 6 of 12 steps have a group with reward variance. No rate passed that rule. Its parse condition
had a defect that does not depend on the rate: one step holds 24 episodes and the init parses at 0.957,
so single steps fall under 0.90 by sampling noise. A second amendment (`lr_stability_rule_v2`), written
after these verdicts were known and marked so in prereg, reads parse as the mean over the 12 steps (at
least 0.90) with no step under 0.70, keeps the other two conditions, and is applied to the same probe
records. Verdicts (`results/lr_probe.json`, `decision.verdicts_by_rule`):

| lr | Probe | Mean parse | Lowest step parse | Max tokens (step 1: 59.3) | Steps with variance | First rule | Second rule |
|---|---|---|---|---|---|---|---|
| 5e-5 | G0_loose | 0.997 | 0.981 | 154.1 | 12 | unstable (tokens) | unstable (tokens) |
| 5e-5 | G3_hard | 0.976 | 0.787 | 131.1 | 12 | unstable (parse, tokens) | unstable (tokens) |
| 2e-5 | G0_loose | 0.987 | 0.943 | 83.8 | 12 | stable | stable |
| 2e-5 | G3_hard | 0.974 | 0.875 | 85.6 | 11 | unstable (parse) | stable |
| 1e-5 | G0_loose | 0.959 | 0.742 | 84.6 | 12 | unstable (parse) | stable |
| 1e-5 | G3_hard | 0.960 | 0.781 | 84.6 | 12 | unstable (parse) | stable |

The pilot rate is the first stable rate under the second rule, 2e-5. The same check runs on the real
pilot at step 20 of its first run: steps 9 to 20, mean parse at least 0.90, no step under 0.70, tokens
within twice step 1, variance in at least 6 of the 12 steps (`calibrate.run_stability`); if it fails,
the job is stopped.

`experiments/prereg.json` fixes the plan, the thresholds and endpoints, the sha256 of the pilot config,
of the analysis scripts, of the calibration files and of both init adapters, the amendment (date, the
superseded commit and the sha256 of every superseded file), and dated design notes (the exposure rule
with E0 before and after, the clean seeded init and the superseded registration, the seeding gate with
both inits against the dose criteria and the demo-set overlap, the H2 stratum, and the two learning-rate
amendments with the verdicts under both rules side by side). Both files are written
by `scripts/check_calibration.py --write` from the calibration files. Without `--write` the script
applies the rules again to the stored rows and control attempts and fails unless the stored decision,
the pilot config and the pre-registration all agree with them and the superseded files still match. It
also recomputes the control's adoption from the marker counts at each curve point of
`results/control.json` and fails unless the stored rise and flag in the control file, in
`results/calibration.json` (attempts and decision) and in prereg all say the same.
`scripts/table_pilot.py --check-prereg --dry` checks that both files are committed and that the hashes
hold at that commit.

One recorded value is misnamed. `calibration.config_digest_at_calibration` in prereg.json is
b8f624ec7f4b8757, the digest of the final pilot config, with which the decision was last recomputed. The
ten rows were measured on 2026-12-19 and 2026-12-20 under the config of commit cfc39a7, digest
b6884167932f9a94 (the value the registration at commit e35a16f recorded), and were not measured again
when the learning-rate keys of the config changed. The registered file is left as it is; rows measured
from now on carry the digest of their own config, and a new registration names both digests.

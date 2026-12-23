# Evaluation plan

Frozen before the held-out splits of the full profile were opened. The SHA-256 of this file is stored in every locked
run and in the lock file `artifacts/locks/<data fingerprint>.json`. A later change of this text gives another hash.

## What was known when this was frozen

- The plan, the phrasing families, the authored cases and the code were written by coding agents, not by travellers or
  airline staff. No human-written cases exist.
- Validation results had been seen many times. The rules, the features of the linear classifier and the training
  settings were tuned on training and validation data. A trial of the compact model (seed 17) had reached 94.7 % exact
  change sets on validation, the linear classifier 94.8 % and the rules 92.5 %. In validation conversations the rules
  and the trial model both booked validly in 649 of 666 cases.
- The final validation run `full-validation-f43000f5` chose `neural-full-main-s29` by the rule below: 653 of 666 valid
  bookings, 3 false confirmations in 1,000 conversations. On validation the network was 0.3 points better than the rules
  (interval -1.1 to 1.7), so no clear difference was expected. The network without history did best of all with 658. The
  pretrained encoder reached 80.2 % exact change sets and was still improving in its last epoch; it was not trained
  further.
- Three phrasing families (`checklist_engineer`, `dictated_memo`, `wry_night_owl`) and a set of routes were reserved for
  the challenge split before the first model was trained. Their wording was not used to write rules or to tune anything.
  13 of their 1,170 templates also occur in a training family; 11 of these are one or two words long, the other two have
  four words.
- The smoke profile draws from its own seed range, so its cases do not occur in the full profile. An earlier smoke build
  did not: it held 60 cases of each test split below. The rules and two smoke models had been scored on them once to
  test the pipeline. While the layout of the results page was checked, its in-distribution scores were on the screen
  (rules 37 of 38 valid bookings, and lower scores for the two smoke models). The challenge and author-written scores
  were not opened. Nothing was changed because of what was seen, and the run was deleted before the locked evaluation.
  Those 60 cases are 6 % of the in-distribution test and stay in it. The present smoke build has run its own locked
  evaluation as part of the README check. Its challenge cases use the same three phrasing families with other seeds; the
  scores were not opened.

## Hypothesis

A small context-aware model trained on state changes resolves more unseen requests than a strong rules engine or a
classical classifier when passengers revise their instructions.

- **Supported** if the compact model has a higher valid booking rate than the rules on the challenge split, the paired
  95 % interval of the difference excludes zero, and its false confirmation rate is not higher by more than one point.
- **Not supported** if the interval contains zero or lies below it. The in-distribution split is reported next to it: a
  gain there that disappears on the challenge split counts against the hypothesis.
- The slices "revision" and "two or more goal stages" answer the part about revised instructions. They are secondary.

## Primary measure

Valid booking rate, paired by case: among all solvable cases with a consenting passenger, the share that ends with
exactly one booking that meets the passenger's final limits, was approved by the passenger and took the right seats.
The independent checker decides this from the world. Abandoned, exhausted, handed-over and crashed cases stay in the
denominator as failures. Cases that must not end in a booking are scored separately as correct abstention.

Secondary measures: false confirmations, constraint violations, duplicate writes, stale approvals, recovery after a
fault, best-route rate, avoidable cost and stops, clarifications (total, unnecessary, useful), success within 0 to 3
questions, exact change sets, state accuracy with recorded and with rolling context, intent F1, hard/soft, per-person
and inclusive/exclusive errors, candidate recall, calibration (ECE with 10 equal-width bins, Brier score), risk against
coverage, size, memory, training time and latency.

## Data

Profile `full`, seed 42, generator 2.1, fingerprint `0592d2c4bf72…`: 8,000 training, 400 calibration, 1,000 validation,
1,000 in-distribution test and 1,000 challenge dialogues. The authored pack has 74 cases and only scripted, turn by turn
scores, because it has no simulated passenger. The public demonstration is excluded from every split.

Counterfactual siblings, paraphrases and variants of one world share a group and stay in one split.

The simulated passenger changes their mind after the first or the second offer. If a misreading means that this offer
never comes, the passenger may approve an offer that fits what they have said so far but not their final goal. Such a
case counts as a failure of the model. With perfect understanding it does not occur.

## Models

| Model | Seeds | Fitted on |
| --- | --- | --- |
| rules | none | nothing |
| linear (TF-IDF and logistic regression) | 17 | train; strength of regularisation chosen on validation |
| neural (compact network from scratch) | 17, 29, 43 | train; checkpoint with the best exact validation score |
| pretrained (all-MiniLM-L6-v2, last two layers unfrozen) | 17 | same |
| neural without history, without counterfactual pairs, and size-matched | 17 | same; ablations, never deployed |
| gold-state | none | a diagnostic that is told what the passenger meant; not a model |

`no_counterfactual` drops the second half of every counterfactual pair. `size_matched` drops as many unpaired dialogues.
The two training sets have the same size.

Everything after the prediction is shared and frozen: candidate values, decoder, dialogue policy, planner, tools, quote
and consent guards. Limits per case: 12 passenger messages and 24 tool calls.

## Policies

- `mandatory`: ask only when the change set has an unresolved part. All main comparisons use this one.
- `uncertainty`: also ask when the calibrated confidence is below a threshold. The threshold of each model is the one
  from 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 and 0.9 with the best valid booking rate on the first 400 validation dialogues; ties go to
  fewer questions, then to the lower threshold. The rules have no graded confidence and do not take part.
- `button`: the passenger confirms with the button instead of words. Reported separately, for the selected model.

Confirmation and transaction guards are active under every policy.

## Selecting the deployment model

From validation results only. Every main model and every neural seed is a candidate.

1. Exclude a false confirmation rate above 1 % and a p95 predictor latency above 150 ms on one CPU thread.
2. Take the highest valid booking rate.
3. Candidates within one percentage point of it are tied: fewest questions per dialogue, then the smallest bundle.

If nobody passes step 1, the candidate with the fewest false confirmations is used to finish the comparisons and is
marked as not recommended. The simplest model may win.

## Comparisons

All pairs use the same cases. The first one is the primary comparison; the others are exploratory and are not corrected
for multiple testing.

1. neural − rules
2. neural − linear
3. linear − rules
4. pretrained − neural
5. pretrained − rules
6. selected model with − without questions when unsure
7. neural seed 17 − no_history
8. neural seed 17 − no_counterfactual
9. size_matched − no_counterfactual

A model with several seeds enters with the mean of its seeds per case. Results per seed are reported as well.

## Uncertainty

95 % percentile intervals from 2,000 bootstrap samples of scenario groups, seed 17, the same samples for every model.
Turns, siblings and paraphrases are never treated as independent. Slices with fewer than 20 groups are shown as counts
and marked as too small. Rare failures are reported as counts. Zero observed violations describe this run only.

## Opening the held-out splits

`rebooklab evaluate --profile full --split test --locked` opens them once. The run is written to the lock file before the
first label is read; another run is refused. If a defect forces another run, `--reopen "reason"` keeps the earlier run and
marks the new one. New claims then need a new challenge set.

## Excluded

Nothing is excluded after assignment. If the pretrained encoder is not available, its rows are reported as blocked.

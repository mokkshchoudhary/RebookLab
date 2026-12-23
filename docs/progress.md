# Progress ledger

Work is split between an orchestrator (Claude: contracts, briefs, verification, the passenger simulator and dataset
generator) and Codex workers on `gpt-6-luna`, run in parallel through gaffer with `scripts/swarm.mjs`. Task briefs and
verdicts live in `.gaffer/` (ignored by git).

## Environment

- Windows 11, RTX 3060 Laptop 6 GiB, 32 GiB RAM (often under 4 GiB free), Docker 29.9.3, Node 24, uv 0.11.1, Python 3.12.13.
- Test database: container `rebooklab-test-db` on 127.0.0.1:5645.
- Published to a public GitHub repository on 2026-12-23 at the request of the owner.

## Milestones

| # | Milestone | Status |
| --- | --- | --- |
| 1 | World | done: memory, PostgreSQL and HTTP worlds, parity on fixtures and 60 random command streams |
| 2 | Benchmark | done: `smoke-42` (560 dialogues) and `full-42` (11,400 dialogues, 37,505 turns), dataset cards, authored pack of 74 |
| 3 | Baselines and planner | done: rules and linear rewritten after weak first versions, planner, independent checker |
| 4 | Compact contextual model | done: 3 seeds, 3 ablations, pretrained encoder, calibration, tiny-batch check |
| 5 | Agent and experiment | done: orchestration, selection, lock, CLI; validation and one locked run on the full profile, report, failures reproduced from the run id |
| 6 | Interactive application | done: API, six pages, 17 browser tests on the containers, screenshots, video |
| 7 | Reproduce and deliver | done: containers, CI file, CLI, README steps, promotion and rollback, cards, report, evidence index, CI green on GitHub |

## Checks run

| Date | Check | Outcome |
| --- | --- | --- |
| 2026-12-22 | gaffer smoke on gpt-6-luna, effort medium | ok |
| 2026-12-22 | planner against independent checker, 320 generated worlds | no disagreement |
| 2026-12-22 | world contract parity, 60 random command streams on three backends | 79 passed |
| 2026-12-22 | signature demo with the real rules predictor, in process | B, D, failed commit of D, E, "yes, D please" does not book, E booked at £75 |
| 2026-12-22 | gold labels decoded back through the shared decoder, 2,062 generated turns | all identical |
| 2026-12-22 | unit suites for data, evaluation, agent, dialogue, baselines | 617 passed |
| 2026-12-22 | smoke dataset, seed 42 | 560 dialogues, 0 candidate misses, all overlap lists empty |
| 2026-12-22 | rules on validation, exact change sets, 3,353 turns | 28.4 % at first, 92.5 % after the rewrite |
| 2026-12-22 | linear classifier on validation, all training data, 378 s | 94.8 % exact |
| 2026-12-22 | trial of the compact model, seed 17, 13 epochs, 28 min on the GPU | 94.7 % exact, 1,091,237 parameters |
| 2026-12-22 | two training families held out, word dropout 0.1 / 0.3 / 0.5 | unseen families 66.8 / 67.4 / 65.3 % exact, seen 90.8 / 86.9 / 85.2 %; 0.1 kept |
| 2026-12-22 | full validation conversations, rules and trial model | 649 of 666 valid bookings each |
| 2026-12-22 | smoke experiment from the command line, both splits, `verify --profile smoke` | 17 checks passed, 0 failed, service check skipped |
| 2026-12-22 | `demo` with oracle, rules and trial model | all three follow the reference; checker accepts the booking |
| 2026-12-22 | README steps from nothing with the new `smoke-42`, CPU only, while the GPU was busy | all exit 0, 12 min; runs `smoke-validation-81dd9450` and `smoke-locked-803cf6ad` |
| 2026-12-22 | `verify --profile smoke` with the containers running | 15 passed, 0 failed |
| 2026-12-22 | `demo` through the containers, rules | follows the reference, same booking after repeating the write |
| 2026-12-22 | restart of database, simulator and API in the middle of a conversation | the sandbox went on and booked once |
| 2026-12-22 | one batch of 33 varied turns learned by heart, compact network, diagnostic only | 100 % exact |
| 2026-12-22 | Playwright on the production containers | first run: 10 of 15 failed (see the defect below); after the fixes 15 passed |
| 2026-12-22 | full validation run `full-validation-f43000f5` | valid bookings of 666: rules 649, linear 640, network 649 / 653 / 650, pretrained 535, perfect reading 666; selected `neural-full-main-s29` |
| 2026-12-22 | locked run `full-locked-b630fc79`, once, 58 min | unseen wording, valid of 652: rules 579, linear 498, network 520 / 484 / 508, encoder 455. The hypothesis is not supported |
| 2026-12-22 | demonstration in process with every full model | rules, linear, network 17 and 43 and the encoder follow it. The promoted network, seed 29, asks twice about the party size and hands over |
| 2026-12-22 | `verify --profile full` with the containers running | 23 passed, 0 failed |
| 2026-12-22 | `promote`, `rollback` twice, `promote`, each with an API restart | the service showed the expected model every time |
| 2026-12-22 | Playwright on the containers, model rules | 17 passed |
| 2026-12-22 | the same with the trained network, seed 43 | 15 passed, 1 skipped, 1 failed: it misreads the opening sentence of the `price-jump` scenario |
| 2026-12-22 | cases `test_challenge-00117-a` and `-00257-p` replayed from the run id | identical |
| 2026-12-22 | smoke evaluation again with the present checker, held-out part reopened with a reason | `smoke-validation-76a403fb`, `smoke-locked-aa54e8af`; `verify` 15 passed, service check skipped |
| 2026-12-22 | whole Python suite with PostgreSQL | first 847 passed, 2 failed because they used the promoted model of this machine; tests isolated; then 849 passed |
| 2026-12-23 | CI on GitHub, Linux and Windows, run 51219118957 | all four jobs passed, browser job 15 passed and 2 skipped; of the five runs before it four failed and one was cancelled by the next push (see the defects below) |

## Defects found by review and fixed

- First data generator ignored the phrasing families, had no counterfactual pairs and invented the agent's side of the
  history. Rewritten: scripts now come from the real agent driven by perfect understanding.
- Conditional consent was rendered with the wording of plain consent, so "yes, book it" was labelled conditional.
- Evidence of short answers was lost unless the value came first in the sentence.
- A count such as "three" chosen as a stop limit crashed the shared decoder. It is now an unresolved slot.
- Predictor latency was reported as zero for confirming turns.
- "For the two of us" was said by parties of one, three and four.
- Phrasing families written by different agents were first near copies of each other. An originality check now rejects that.

- The linear classifier mixed the agent's words with the passenger's in one vocabulary and did not scale. Separate
  vocabularies and a warm-started search raised smoke accuracy from 41.7 to 52.9 % and made the full fit possible.
- Smoke and full profiles shared their first held-out cases. Smoke now draws from its own seed range.
- A visitor was locked out after four sandboxes in an hour. The oldest one now makes room.
- The first dashboard was one file of unformatted one-line components that printed raw JSON. Three workers replaced it; the
  results, failures and models pages were then rewritten once more (wrong units, a comparison that ignored the model,
  invented seat arithmetic, lost text after a failed send).
- The PostgreSQL store used the name of the scenario as the key of the world, so only one sandbox per scenario could
  exist and the second visitor got an error. The memory store did not do that and the parity tests made one world each.
  Found by the browser tests on the containers. All three stores now have a test with two worlds of one seed.
- Tests against PostgreSQL were skipped even when a configured database was down. They now fail in that case.
- Four read-only review workers (`w7-review-serving`, `-agent`, `-eval`, `-docs`) checked the finished code before the
  held-out run. Fixed after them: the checker accepted a booking whose price was below the fares when every record agreed
  on it; wishes for a person counted as abstentions; after a lost commit response and a lookup that timed out, the commit
  was sent again (same key, so never booked twice); the check of numbers in replies existed but nothing called it; a
  simulator that was down during clean-up left worlds behind; a stranger could briefly lock a sandbox whose id they
  knew; two sandboxes opened at once could pass the limit of twelve. A stored case can now be saved as a private
  development case. The full validation run was restarted from its last epoch with this code; no model file changed.
- A message after a booking was answered with "Booked option None."
- Results pages said "only second right" for cases where the average of three seeds was lower. Now "second ahead", with a
  note.
- The replay lab called two equal readings different because it compared the turn in which a limit was set.
- The first four finished CI runs failed, each for a reason that did not show on this machine: the type check read a Windows-only
  call on Linux; one test needed local data; the containers did not start from a fresh clone because two mounted folders
  were missing; and the test stack served the dashboard on port 3290 while its API only accepted port 3200.

## Notes on the specification

- The demo text says E arrives "five minutes" before the deadline. The deadline is 17:30 and E arrives at 17:20, so the
  application computes and shows ten minutes.

## Blocked or skipped

- No human-written cases exist. The import, the check and the review page are ready.
- On Linux only the CI jobs ran: tests, CPU smoke training, containers and browser. The full profile was trained on Windows.
- CI skips the comparison of two runs in the browser, because it stores one run, and the walkthrough video.

The full run stopped once at 06:33 together with the development API. Windows logged a GPU driver error
(nvlddmkm, event 153) in the same second, which is the likely cause. The repeated command continued from the last epoch.
It stopped again at 08:50 when the pretrained encoder started: transformers 5 tried to fetch a GPU kernel from its hub
although everything is set to offline. `USE_HUB_KERNELS=NO` in `models/pretrained.py` turns that off. By mistake two
copies of the run then worked at the same time for 15 minutes. Both were stopped, their unfinished encoder folders were
deleted, and one run was started at 09:07. No other model was in training during that time.

## Next action

None is open. Worth doing next: train and test the network with the asked question as part of the decision, on new unseen
styles (see the engineering report).

## Acceptance checklist of AGENTS.md

| Item | State |
| --- | --- |
| First-time user on Windows follows the README, smoke training, application, no paid service | done from nothing, 12 minutes, with a clean set of artifacts on this machine; not tried on another computer |
| API loads a trained checkpoint without internet or labels; models can be switched | done |
| Signature demonstration B, D, stale quote, E after fresh consent | done with the rules and four of five trained models. The promoted network does not complete it; recorded, not hidden |
| Races, unknown writes, changed prices, expired approvals, ambiguous replies, failed connections; checker finds corrupted worlds | automated tests; six kinds of damage found |
| Grouped splits, leakage tests, calibration, ablations, rolling context, paired comparisons | done, in `full-locked-b630fc79` |
| Inspect an error in the dashboard, replay it, change one phrase | done, browser test |
| Browser, integration, CPU smoke training, full training, restart, rollback | done, outcomes above |

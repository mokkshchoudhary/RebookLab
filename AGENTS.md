# RebookLab | Build, train and evaluate an AI agent for disrupted journeys

**Can an agent understand what a passenger changed, find a feasible alternative and recover when the last seats disappear?** Build a working answer and a reproducible experiment that shows where the answer breaks down.

This is a standalone portfolio project. All airlines, airports, inventory, fares, rules and customers are fictional. The system operates only in a local simulator. Its distinguishing feature is a model you actually train, evaluated inside a changing environment where actions have verifiable consequences.

## Start here in VS Code

Open the folder containing this file in VS Code. Give the coding agent this single instruction.

> Read AGENTS.md in full and implement all seven milestones of RebookLab in this workspace. Build the simulator, train and compare real models, run the experiments, ship the interactive application and verify the local release. Continue automatically between milestones. Diagnose failures, keep the evidence honest and finish with one report. Start coding now.

### Execution contract

- Inspect the workspace and available compute, state a short plan, then begin implementation. This is one complete assignment. A notebook, prompt, design, app mock-up or training script without a completed run is insufficient. Run each milestone's checks, fix failures and proceed automatically without intermediate approval.
- Work only in this repository. Preserve user changes. Do not read from or depend on other portfolio projects, resumes, private datasets or dissertation materials. Keep this specification. Record implementation progress, checks, experiment IDs, blocked work and next action in docs/progress.md. On resumption inspect the ledger and working tree, reproduce the last critical check and continue.
- Make routine decisions independently. Use local open-source tools and lock dependencies. No paid inference, external agents, real passenger data, real reservations, payment systems, remote deployment, package publication or Git pushes. The sole network needs should be dependency installation and an optional one-time download of a small public base model and tokenizer with documented licence and pinned revision. Disable remote code execution when loading models. Never upload cases or telemetry.
- Build the required path so it runs locally on Windows PowerShell and Linux. The development machine reported an RTX 3060 Laptop GPU with 6 GiB of VRAM. Recheck availability at runtime. Target modest memory use and measure peak usage. Use CPU training and inference when CUDA is unavailable. Use small batches, early stopping, gradient accumulation where helpful and bounded runs. Avoid dependence on a large language model server.
- If a service, GPU or model download is unavailable, implement all independent work and use the required offline CPU model. Retry blocked checks during release. Label exactly which tracks ran. Never replace a trained predictor with a script that recognises demonstration strings. Use isolated temporary databases for destructive tests.
- Every listed number is a fixture, hypothesis, target or constraint until measured. Report failed experiments and regressions. No invented human evaluation, adoption, performance claims or claims about actual airline operations.

## The engineering question

Test a falsifiable hypothesis. **Does a small, context-aware language model trained on state changes resolve more unseen requests than a strong rules engine or a classical classifier when passengers revise their instructions?** Measure whether improvements survive inventory changes and what they cost in latency, clarification burden and model size.

The agent has three separate responsibilities.

1. **Understand language.** Predict what was requested, which constraints are firm, what changed, what remains unchanged and whether the passenger authorised the current offer.
2. **Make a decision.** Search the changing world using typed tools. Compute feasible itineraries with a deterministic planner. Decide whether to clarify, propose, confirm, replan or escalate.
3. **Justify and verify the decision.** Explain it using actual tool results. Enforce constraints and approval at the write boundary. Score the resulting world using an independent evaluator.

Keep a clean interface between these responsibilities. Freeze the planner, tools, scenario seeds, policy and budgets when comparing language models. A rule that corrects the model's prediction must be visible as an intervention in the trace. Score predictions before intervention as well as final actions. A model that loses to a simple baseline is a useful result.

## Signature demo | The last two seats

An operator opens a two-pane replay. On one side they are a passenger changing plans. On the other they can inspect the agent's structured state, rejected options, model confidence, tool calls and the independently verified outcome. Use a single fictional service day, UTC and integer pence.

> My flight was cancelled. We're two people going from Alder to Bracken. We have to arrive by 6 pm and stay together. I can spend £60 extra for both of us. I'd prefer a direct flight.

Seed booking BK-1042 with two travellers on a cancelled service. The scenario starts at 08:00 UTC. All alternatives below leave after 09:00. Display real leg IDs, departure times, connection airports and layovers from the fixture. The listed price is the total extra for both travellers.

| Option | Arrival | Stops | Remaining seats on tightest leg | Extra total | Initial interpretation |
| --- | --- | ---: | ---: | ---: | --- |
| A | 16:10 | 0 | 1 | £10 | Cannot keep the party together |
| B | 17:40 | 1 | 3 | £40 | Only feasible option |
| C | 18:20 | 0 | 5 | £0 | Misses the deadline |
| D | 17:25 | 0 | 2 | £70 | Exceeds the initial budget |
| E | 17:20 | 1 | 4 | £75 | Exceeds the initial budget |

1. Offer B. Explain that keeping both passengers together and meeting the hard limits rules out every nonstop option. No seats have been booked.
2. The passenger says **"Actually we need to be there by 5:30 pm. I can stretch to £80 total. Everything else stays the same."** Show a state diff. The party size, origin, destination and direct preference are unchanged. Withdraw B. Offer D over E because nonstop is preferred.
3. The passenger says **"Yes, book that one."** Immediately before the conditional commit another simulated customer takes one seat on D. The atomic operation fails cleanly. The passenger still has exactly zero replacement bookings. Refresh availability, show why D is gone and offer E for £75.
4. The agent must obtain a new confirmation. Silence, a timeout, a question or approval of D cannot confirm E. A fresh **"Yes, book E for both of us for £75"** finalises E. Repeat the write with the same key. The booking ID must stay the same and inventory must change only once.
5. Show one replacement booking, both travellers on both legs of E, arrival at 17:20, five minutes to spare and £5 of unused budget. Display the earlier failed attempt separately. The verifier checks the result by reading the world, not by trusting the assistant's text.

Run this example through the actual predictor and normal tool interfaces. Store it in a public development suite. Exclude it and near-duplicates from scored test results. Offer a separate labelled oracle-state replay for diagnosing failures. Never blend oracle predictions into the model replay.

## Architecture and repository

~~~text
Passenger UI / evaluation runner
              ↓
Session service → state predictor → typed state delta → dialogue policy
                                                          ↓
                                                read-only search tools
                                                          ↓
                                            planner → grounded proposal
                                                          ↓
                                         versioned quote + fresh consent
                                                          ↓
                                transaction guard → independent simulator
                                                          ↓
World snapshots + redacted events → independent evaluator → experiment report
~~~

Use Python 3.11+, uv and pinned dependencies. Use PyTorch for the neural track, scikit-learn for baselines, Pydantic for contracts, FastAPI for serving, PostgreSQL with migrations for the persistent simulator and sessions, and a Next.js TypeScript dashboard. Use a fast isolated in-process world for bulk evaluation and a real persistent service for integration tests. Run contract parity tests on the same command streams. Use a fixed simulated clock, seeded randomness and a command-line entry point named rebooklab.

~~~text
AGENTS.md
README.md
pyproject.toml
uv.lock
compose.yaml
src/rebooklab/
  contracts/   world/       simulator_api/   tools/
  data/        baselines/   models/          training/
  planning/    dialogue/    serving/         evaluation/
  experiments/ cli/
apps/web/
configs/
fixtures/
migrations/
tests/
  unit/ property/ contract/ integration/ e2e/
artifacts/             # generated and ignored, except small sanitised evidence
docs/
  decisions/ reports/ runbooks/
.github/workflows/
~~~

Keep the evaluation oracle outside the serving dependency graph. Enforce the boundary in tests. No policy input, hidden prompt, metadata field or tool response may reveal a gold label, preferred solution, future fault, case family or evaluation verdict. The online API must keep working when evaluation data is absent.

## Milestone 1 | Build a world where decisions have consequences

Build a deterministic local airline simulator with bookings, routes, services, cabin inventory, quotes, clock events and an append-only record of actions. Use fictional airport names with stable IDs. An itinerary is a direct service or two distinct connected legs with a 30–180 minute transfer. Restrict the first release to one UTC service day with no overnight trips. Endpoints must connect exactly, all legs must be active, the first departure must be in the future and the whole party travels together.

- Give each leg a nonnegative per-passenger incremental fare in pence. Use even total pence for the two-person demo and choose component fares that sum exactly. Seat availability is the minimum across legs. No splitting, hidden charges, currency conversion or inferred fee changes. Treat "by" as inclusive and "before" as exclusive.
- Implement typed get_booking, search_services, issue_quote, commit_rebooking and get_operation tools. Expose only the current session's booking and visible inventory. Each result has a stable ID, effective time, version and a typed error where relevant. No tool accepts executable code or free-form database queries.
- Quotes do not reserve seats. Bind a quote to its booking version, passengers, ordered legs, inventory versions, amount, constraint revision and expiry. A ten-minute simulated lifetime is the default. An amended request supersedes earlier proposals. Confirmations are scoped to one active quote.
- In one transaction validate the latest versions, scoped approval, amount and seats, acquire leg locks in deterministic order, create exactly one replacement, decrement every leg and update the booking. An invalid leg rolls back the whole transaction. A booking can have at most one active replacement. Idempotency replay of an already committed request returns the original result even after quote expiry. A key reused with changed contents returns a conflict.
- Support deterministic shocks at named checkpoints. Include lost seats, cancelled connection, expired quote, price change, tool timeout and a successful commit with its response lost. Recover unknown writes by checking the original operation ID before attempting anything else. Never duplicate an economic action after a timeout.
- The simulator may validate observable booking facts and explicit consent. It must not read the hidden user's true budget to protect an agent that misunderstood the budget. Evaluate such mistakes separately against the hidden scenario after execution.

**Verify and continue.** Implement the five-option fixture. Race two parties for the last two seats and check exactly one succeeds. Test both-leg rollback, duplicate commands, expired quote, changed constraints, lost response and replay determinism. Run the same traces through both simulator implementations and compare normalised terminal states.

## Milestone 2 | Create a benchmark that resists shortcuts

### Define what the model predicts

Build an event-sourced dialogue state. For each turn the model sees the current utterance, bounded previous conversation, the last system question, public booking facts, active quote summary and its own prior state. It emits a validated change set. Use a small typed schema with set, keep, clear and ambiguous operations for each slot. "No longer important" clears a preference. Missing information normally preserves the previous value. Explicit contradictions trigger clarification.

~~~json
{
  "intent": "revise",
  "changes": [
    {"slot": "arrival_deadline", "operation": "set", "value": "17:30", "comparison": "inclusive"},
    {"slot": "max_extra_minor", "operation": "set", "value": 8000, "basis": "party"}
  ],
  "decision": "none",
  "unresolved": []
}
~~~

Support origin, destination, party size, earliest departure, latest arrival, budget, per-person versus whole-party amounts, hard nonstop requirement, soft nonstop preference, maximum stops and references to the active proposal. Never let language processing change immutable booking identity. Separate confirmation, rejection, question, correction, withdrawal, ambiguity and handoff. Treat "yes, if it costs less" as conditional. Identify the evidence span for extracted values. Keep raw tokens and normalised values distinguishable.

### Build the data pipeline

1. Write a seeded procedural generator that creates latent traveller goals, inventories, revisions, turns, acceptable outcomes and named environment shocks. Produce normal conversations and counterfactual pairs where one phrase changes the correct decision. Pair "£45 each" with "£45 altogether", "direct if possible" with "direct only" and "before 6" with "by 6". Include corrections, negations, indirect confirmations, references, irrelevant numbers, typos and impossible requests.
2. Generate utterances using multiple independent phrasing families. Derive labels from the latent scenario and character offsets from the renderer. Never label examples using the model being evaluated. Store stable IDs, seed, generator version, source family, split and content fingerprint. Remove source-only fields before model input. Validate every labelled span against its original text.
3. Freeze train, validation, in-distribution test and challenge test manifests before training. Group paraphrases, counterfactual siblings, skeletons of the same conversation and variants of the same world together. Hold out entire language families and route combinations for the challenge split. Keep all turns of each conversation together. Deduplicate normalised text and flag near-overlaps for inspection. Common replies such as "yes" are legitimate repeated utterances. Compare the full context for these cases.
4. Target 8,000 training dialogues, 1,000 validation, 1,000 in-distribution test and 1,000 challenge dialogues. Provide a much smaller deterministic smoke profile that exercises every label type. Record realised sizes, failed generations, exclusions, label frequencies, context lengths, ambiguous cases and split fingerprints. Include keyboard-entered examples through the UI as an optional separate evaluation set only with explicit local opt-in.
5. Create an author-written challenge pack with at least 40 scenarios phrased independently of the template renderer. Label agent-authored fixtures as such. Add an import format and review UI for future independently human-written cases. Never call synthetic or coding-agent-written cases a human benchmark. Do not use the small demo script for model selection.

### Evaluate complete conversations

Implement a hidden user simulator that can answer targeted clarification questions, accept a valid offer, reject an invalid one, amend a request and withdraw. Keep scripted language-understanding evaluation separate from interactive environments. In interactive tests, sample responses from a deterministic function of the hidden goal, dialogue action and scenario seed. Branches may differ across agents. Use the same initial worlds and shock rules, log each branch and cap encounters at 12 passenger turns and 24 tool calls. Exhaustion is a failed task, never an implicit success.

**Verify and continue.** Generate twice with identical seeds and compare hashes. Add tests for split overlap, label coverage, invalid times, ambiguous amounts, normalisation collisions, leaked inputs and counterfactual consistency. Ship a dataset card with examples of what the generator cannot represent.

## Milestone 3 | Establish baselines and a reliable planner

Build a shared interface for predictors. Supply identical observable inputs and the same postprocessing contract. Standardise candidate generation across models. For example, parse plausible times, amounts and locations into typed candidates, then use the predictor to assign the correct role, operation and modality. Record how often the correct candidate is absent. A missed candidate counts as a failure.

| ID | Predictor | Purpose |
| --- | --- | --- |
| Rules | Maintained regexes, time and money normalisation, negation patterns, contextual slot updates and explicit confirmation rules | Strong deterministic baseline |
| Linear | Word and character TF-IDF with trained logistic classifiers for intent, slot operations, candidate role, modality and consent | Low-compute statistical baseline |
| Neural | Trained contextual encoder with shared features and multiple prediction heads | Main research candidate in Milestone 4 |
| Gold-state | Inject verified structured constraints into the same downstream planner in a separate evaluation-only process | Diagnose downstream errors when parsing is perfect |

Build a deterministic decision layer with a typed action set. Enumerate feasible single- and two-leg itineraries over the visible schedule. Reject each infeasible result with a machine-readable reason and values. Among valid options, first satisfy explicit preferences in their declared order, then minimise total extra, arrival time, stops and stable route ID. State the tie-breaker publicly. Do not silently relax hard constraints. If no feasible route exists, explain the binding constraints and seek a specific passenger choice or offer a handoff.

Implement an independent checker using exhaustive enumeration of tiny test worlds and separate constraint code. Do not import the production filter, sort key or planner into the checker. For example, generate the Cartesian product of candidate leg IDs and validate against the written contract. Accept all tied best outcomes before the arbitrary ID tie-break. Keep this independent from the simulated user's decision logic. Test the checker with single-rule mutations, such as accepting a 29-minute connection.

**Verify and continue.** Run the rules and linear baselines on validation data, publish confusion matrices and candidate recall, compare the planner to the checker across generated worlds and exercise the entire signature demo in labelled oracle mode. Save at least five concrete failure examples where possible. Keep test splits sealed during tuning.

## Milestone 4 | Train a compact contextual model

This milestone requires an actual trained neural model, checkpoint and inference run. A hosted API wrapper cannot substitute for these artefacts.

### Required portable training track

- Train a compact PyTorch model from scratch. A suitable design combines a vocabulary fitted on training data, word embeddings, character or subword features, segment markers for context and current text, a bidirectional GRU, pooled dialogue features and candidate span representations. Use separate heads for intent, per-slot operation, candidate role, hard versus soft requirements, budget basis and consent. Use other architectures if justified in the report.
- Use the same candidate and normalisation pipeline as the linear baseline. Keep a dedicated missing-candidate or unresolved outcome. Mask irrelevant losses, handle padding correctly and maintain a mapping from model tokens to original text. Fit preprocessing only on the training split.
- Include a configurable training loop, checkpointing, fixed seeds, gradient clipping, early stopping and a validation selection metric. Log individual head losses, context truncation, throughput, peak memory and wall time. Demonstrate that the implementation can overfit a tiny varied batch as a diagnostic. Never report that run as model quality.
- Train the normal profile and two additional seeds for the main offline model when compute permits. Keep the best validation checkpoint per seed. Compare variance without selecting the luckiest test run. Save a manifest with architecture, weights checksum, preprocessing, label maps, code version, environment, split IDs and selected thresholds. Load the bundle in a clean inference process and check prediction parity.

### Pretrained comparison

Attempt a second track by fine-tuning a small public encoder that fits the available device. Inspect licence and provenance before download. Pin the revision, use safe model formats, cache once and run offline thereafter. Start with a frozen encoder and trained heads, then unfreeze the last layers if memory and time permit. Compare against the compact offline model using identical splits. If no compatible weights are locally available and retrieval fails, report the blocked comparison and finish the portable neural track. Do not silently relabel a frozen or randomly initialised model as fine-tuned.

### Confidence and context

Calibrate a confidence signal on a dedicated portion of validation data. Compare uncalibrated and calibrated reliability plots, expected calibration error with documented bins, Brier score and error versus coverage. For example, predict whether the *whole proposed change set* is correct using held-out head confidences and unresolved flags. Account for skipped slots and avoid treating raw softmax values as known probabilities of task success.

Run at least two controlled ablations. Remove dialogue history while preserving the current turn. Remove counterfactual training pairs while controlling for training-set size. Train comparable variants. Evaluate both teacher-forced context and rolling predicted state. Report cascading errors after the first incorrect turn. Decide on a deployment candidate from validation results using a predeclared trade-off between task success, false confirmation, interaction cost and latency. Permit the simpler model to win.

**Verify and continue.** Provide reproducible train, resume, evaluate and inference CLI commands. Run a real training job, inspect held-out validation predictions, confirm nonconstant outputs and test loading a saved checkpoint without training code or network access. Display actual training curves, model sizes and hardware notes. Never invent a score to fill a missing experiment.

## Milestone 5 | Build the agent and run a controlled experiment

### Implement the action loop

1. Load the active booking and previous observed dialogue state. Predict the current turn's state delta. Validate types, references and contradictions. Persist both the raw prediction and final applied state, including any guard intervention. Do not store private model reasoning. Use structured evidence, tool facts and short reason codes.
2. Decide whether to ask a targeted question, search, quote, seek consent, commit, check a pending operation, replan or hand off. When uncertainty affects a decision, ask about the most consequential unresolved slot. Avoid repeating a question. Record what was clarified and how often asking actually changed the option.
3. Treat preferences as soft unless clearly required. Distinguish "can I take D?" from "book D". Do not issue a write on ambiguous consent, stale references, a changed amount, a conditional response or a request that changes constraints in the same turn. Require an active quote and an affirmative decision. In the interactive UI include an explicit confirm control showing itinerary, party and amount. Report text-only benchmark and explicit-button paths separately.
4. Execute only typed tools. Apply timeouts and a bounded recovery policy. Cache a search only until its inventory version changes. On stale availability replan, show the difference and obtain fresh approval. On an unknown commit query the same operation. On rejection or withdrawal invalidate outstanding approval. Never let the model fabricate an itinerary, price or success response.
5. Render concise explanations from verified structured results using deterministic templates. Include rejected alternatives, changed facts and evidence references. Verify every displayed amount, time and route against a tool result. Use a finite action budget and surface an explicit unresolved state if exhausted.

### Run the evaluation

Freeze a protocol in docs/evaluation-plan.md before opening the test labels. Record the principal metric, splits, seeds, model IDs, checkpoint selection, exclusions, budgets, confidence thresholds and comparison pairs. Fit models, thresholds and routing only on training and validation data. Run all held-out variants under the frozen protocol. If an implementation defect requires reopening results, retain prior runs, label the change and reserve a fresh challenge set for new claims.

The primary result is paired **valid booking rate on solvable, consenting cases**, with all such assigned episodes in the denominator. Count a case only if the final booking satisfies the final passenger goal, is authorised, consumes the right inventory and is unique. Treat abandonment, timeout, unnecessary handoff and no-op as failures in this group. Separately score correct abstention on impossible, withdrawn and ambiguous cases. A model cannot win by refusing every request.

| Question | Required measures |
| --- | --- |
| Does it understand passengers? | Intent macro F1, value and operation exact match, joint dialogue state accuracy, hard/soft confusion, party-versus-person errors, candidate recall |
| Does it act correctly? | Valid booking rate, unauthorised actions, constraint violations, duplicate writes, stale approvals, recovery after seat loss, correct handoff |
| Is its choice good? | Fraction choosing an equally best route, avoidable extra cost among preference-equivalent routes and extra stops |
| When should it ask? | Clarifications per task, unnecessary clarification rate, false confirmation, risk–coverage curve and task success at equal clarification budgets |
| What does it cost? | Weight size, peak memory, training time, cold start, warm model p50/p95 latency, end-to-end latency, tool calls and throughput |
| Why did it fail? | First failure stage, error propagation, blocked interventions and final world mismatch, with inspectable example IDs |

- Compare rules, linear, neural and available pretrained variants. Include the gold-state diagnostic separately. Compare the chosen predictor with and without uncertainty-based clarification in the sandbox while retaining mandatory confirmation guards. Never disable transaction safeguards to improve a result.
- Use paired comparisons on the same original world groups. Compute 95% paired bootstrap intervals for differences by resampling independent scenario families or groups, keeping siblings together. Report sample counts, number of independent groups, variation across training seeds and any slices too small for a credible conclusion. Do not treat turns or paraphrases from one scenario as independent trials.
- Report in-distribution, challenge, independently phrased and optional human-authored results separately. Break out revisions, strict deadlines, changed prices, insufficient seats, ambiguous replies, negative formulations and lost responses. Report absolute counts for rare failures. Zero observed violations is a property of the run only.
- Provide one command that creates JSON, CSV and a readable local HTML report with linked failure replays. Preserve original settings, tool events, terminal snapshots, revision IDs and seed. Include cases won only by each baseline and cases all models missed if present. Handle empty slices truthfully.

**Verify and continue.** Run the complete portable experiment, produce the paired report, reproduce a chosen failure from its run ID and verify the checker catches an invalid booking even when the rendered message claims success. If the trained model loses, show the loss and investigate it.

## Milestone 6 | Ship an interactive engineering portfolio

Build a polished browser application with a visible "Fictional flights · local simulation" indicator. Start on a live disruption instead of a marketing page. Use a readable itinerary timeline, consistent time zones, compact comparison tables, clear consequences and accessible colour contrast. Do not display placeholder metrics. Include loading, empty, offline, conflict and retry states.

### Screens

- **Live desk.** Passenger conversation on the left. Structured constraints, last-turn changes, evidence spans, confidence, flight options and a time-scaled route timeline on the right. Let a visitor change one word and see how feasibility changes. Allow explicit approval of one named quote. Indicate simulated time and actual model bundle in use.
- **Replay lab.** Step through the same starting state with two selected predictors. Synchronise shared passenger events and mark the first divergence. Show later branches independently. Trigger a lost seat, changed fare or response timeout at deterministic checkpoints. Reset only the active sandbox. Offer a link to the terminal checker output.
- **Experiment results.** Compare completed run IDs, paired differences, denominators, uncertainty intervals, latency and clarification cost. Include confusion matrices, reliability plots and a risk–coverage control sourced from actual predictions. Filter by scenario attributes and jump from a metric to underlying examples.
- **Failure explorer.** Filter by parsing, planning, tool, approval or recovery errors. Show the extracted value, reference value, first incorrect action and actual consequence. Keep labels available only after a closed replay. Allow an operator to fork an example into a new private development case, preserving provenance and held-out exclusions.
- **Model and dataset cards.** Show training configuration, parameter count, checkpoint ID, source, limitations, language coverage, known weaknesses and split overlap checks. Include a short explanation of what was learned versus computed by rules.

### Service contracts

| API | Behaviour |
| --- | --- |
| POST /v1/sessions | Create an isolated simulated world with a named development scenario, seed and model |
| POST /v1/sessions/{id}/turns | Accept a bounded utterance and request ID. Return grounded answer, state diff, action and quote if any |
| POST /v1/sessions/{id}/confirm | Require exact quote ID, session revision and idempotency key. Reject mismatches |
| POST /v1/sessions/{id}/shocks | Inject a permitted fault only in the caller's sandbox |
| GET /v1/sessions/{id}/events | Stream ordered redacted events with resume cursor and polling fallback |
| GET /v1/runs and GET /v1/runs/{id} | Read immutable experiment manifests and actual aggregates |
| GET /v1/runs/{id}/cases/{case_id} | Return an authorised completed replay with score and evidence |
| GET /health/live and /health/ready | Distinguish a live server from loaded model, migrations and ready tools |

Scope all sessions to an opaque local identity. Reject cross-session reads and writes. Keep privileged evaluation routes separate from serving inputs. Limit message size, request rate, session lifetime and worker concurrency. No arbitrary file or model paths, dynamic code, external endpoints or uploaded checkpoints in the web interface. Do not retain free-form visitor data by default after expiry. Bind local ports to loopback. Suggested defaults are 3200 for web, 8200 for API and 5644 for development PostgreSQL. Make ports configurable.

**Verify and continue.** Use Playwright to exercise the final-seat scenario with a real predictor, inspect a failed case and compare two actual runs. Test a quote change in another tab, reconnection, empty results, narrow layout, keyboard use, per-session isolation and unsupported wording. Capture desktop and mobile screenshots and a short synthetic walkthrough. If a model fails the demo, surface it openly, fix general defects using development data and keep the reference replay labelled separately.

## Milestone 7 | Reproduce and deliver

### One local release

Provide a Docker Compose stack for PostgreSQL, migrations, simulator, API and dashboard. Run training on the host by default so it can use the detected GPU. Mount generated bundles read-only for inference. Pin the data generator, model and report versions. Keep the inference service CPU-capable. Use persistent volumes, health checks, a dedicated Compose project name and an isolated test profile. Include a documented fast tour using a real smoke-trained checkpoint and clearly identify whether displayed results come from smoke or full evaluation.

Implement and actually run a PowerShell workflow like this from the repository root. These are entry points for the coding agent to build. Record tested variants in README.md. Do not require the user to implement missing steps.

~~~powershell
uv sync --locked
uv run rebooklab doctor
uv run rebooklab data build --profile smoke --seed 42
uv run rebooklab train --profile smoke --models rules,linear,neural
uv run rebooklab evaluate --profile smoke --split validation
uv run rebooklab report --profile smoke
docker compose up --build -d --wait
uv run rebooklab demo --scenario last-two-seats
uv run rebooklab verify --profile smoke
docker compose stop
~~~

Also implement a single full experiment command such as uv run rebooklab experiment --config configs/full.yaml that creates all required data, fits and compares models, writes the selection record, runs the locked evaluation once and emits a navigable report. Cache successful steps by complete input fingerprint and support safe resume. Avoid replacing an existing report or silently reopening the locked suite. Provide an explicit promote command for the validated deployment bundle and a reversible rollback command. Document how to restart services with the full bundle.

### Validation, CI and documentation

- Use pytest, Hypothesis, Ruff, Python type checks, frontend lint and type checks, unit tests, clean production builds and Playwright. Add a GitHub Actions workflow for isolated CPU smoke training and validation on pull requests. Run the equivalent checks locally. Keep full evaluation opt-in. Keep all test data synthetic and reports sanitised.
- Include deterministic seeds, checksums, full experiment manifests, GPU/CPU notes, per-run elapsed time and model selection decisions. Verify a fresh inference process reproduces saved predictions within documented tolerance. Report sources of nondeterminism. Do not promise cross-hardware bitwise equality.
- Write an accessible README, architecture and sequence diagrams, API examples, evaluation protocol, model and dataset cards, a five-minute demo script and troubleshooting guide. Include a concise engineering report answering which method won, where it lost, the largest observed failure mode, what intervention helped and one experiment worth doing next. Link each conclusion to produced data.
- Provide a small evidence index linking the local HTML report, metrics JSON, checkpoint manifests, failure examples, browser screenshots, video and logs. Avoid committing large weights or raw reports. Provide instructions to regenerate them. No fictitious achievements or claims about real-world transport performance.

### Final acceptance checklist

- [ ] A first-time user can follow README.md on Windows to reproduce smoke training, run the app and access a fresh sandbox without paid services.
- [ ] The API can load a real locally trained checkpoint without internet or test labels. The model, rule baseline and linear baseline can be switched and identified.
- [ ] The complete signature demo shows B, then D, then a stale quote and E after fresh consent. Record the actual model outcome separately if it diverges. No special-case implementation or silent fallback.
- [ ] Races, unknown writes, changed prices, expired approvals, ambiguous replies and failed connections have automated checks. The verifier independently detects deliberately corrupted states.
- [ ] Grouped splits, leakage tests, calibration, ablations, rolling-context evaluation and paired comparisons run with recorded inputs. The evaluation report shows held-out results with denominators and limitations.
- [ ] A reviewer can inspect a model error from the dashboard, replay it, change one phrase and compare the new state. No page relies on invented scores.
- [ ] Browser checks, integration tests, CPU smoke training, full portable training, restart and rollback have actual outcomes recorded. Skips, partial runs and blocked comparisons are listed rather than counted as passes.

## Final response from the coding agent

Deliver one concise report with startup commands, local URLs, completed milestones, test counts, actual model comparison, the most instructive failure, evidence locations and any blockers. Distinguish synthetic results, measured inference costs, simulated outcomes and untested assumptions. Give precise retry commands for genuinely blocked checks after completing all other work. Do not ask for permission to proceed between milestones.

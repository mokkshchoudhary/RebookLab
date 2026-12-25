# RebookLab

An agent that rebooks a passenger after a cancelled flight, and an experiment that shows where it goes wrong.

A small neural network, trained here from scratch, reads what the passenger wants and what changed. A deterministic
planner finds the flights. A transaction guard books only what the passenger approved. A separate checker then reads the
world and decides whether the booking was right. The network has to beat a strong rules engine and a linear classifier on
the same cases. **It does not, and the project shows why.**

Everything is fictional: airlines, airports, fares, passengers. It runs on one machine, uses no paid service and sends
nothing anywhere.

**Who made it.** The owner of this repository directed the project. AI coding agents wrote the code, the tests, the
evaluation plan and these documents from the specification in [AGENTS.md](AGENTS.md): Claude Code planned and checked the
work, Codex agents did much of the writing. The [progress ledger](docs/progress.md) records the checks and the defects.

![The live desk after a booking: conversation, limits, options and route timeline](artifacts/evidence/screens/desk-booked.png)

[Download the 45-second video tour](https://github.com/mokkshchoudhary/RebookLab/raw/main/artifacts/evidence/screens/walkthrough.webm) (WebM, 6 MB).

## What came out

Valid bookings in simulated conversations. The full held-out evaluation ran once, after the plan, the models and the
thresholds were fixed. One exception: an early test build had already scored the rules and two small models on 60 cases of
each held-out set. Only the scores for familiar wording were seen, and nothing was changed because of them. The
[evaluation plan](docs/evaluation-plan.md) has the details.

| | Rules | Linear | Network, 3 seeds | Fine-tuned encoder |
| --- | ---: | ---: | ---: | ---: |
| Wording like the training data, 654 cases | 96.5 % | 97.1 % | 97.7 to 98.3 % | 82.6 % |
| **Styles nobody trained on, 652 cases** | **88.8 %** | 76.4 % | 74.2 to 79.8 % | 69.8 % |
| Booked without approval there, of 1,000 | 27 | 15 | 12 to 14 | 32 |
| Time per message, p95, one CPU thread | 5 ms | 15 ms | 40 to 49 ms | 92 ms |

- On new styles of writing the network is 11.5 points behind the rules (95 % interval 8.5 to 14.6). On familiar wording
  there is no clear difference.
- With perfect understanding every one of these cases is booked. All failures start with a misread message, none with the
  planner or the booking.
- The network is sure when it is wrong. It took "it is hard to tell right now" for an approval with 97 % confidence.
- It misreads the answers to its own questions as well, so asking more does not rescue it.
- The network chosen on validation data does not finish the project's own demonstration. It asks for the party size twice
  and hands over. The rules and the other two training runs of the network finish it.

The [engineering report](docs/reports/engineering-report.md) has the intervals, the failed cases and what helped. All text
comes from generators and coding agents, so nothing here is a claim about real passengers.

## Quick start on Windows

You need [uv](https://docs.astral.sh/uv/), Docker Desktop and about 12 GB of free disk space. A GPU is optional.

```powershell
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
```

Then open <http://127.0.0.1:3200>. The smoke profile trains small models on 320 dialogues. It proves that everything
works. It does not show how good a model can be, and every page and report made from it says so.

On Linux the same commands work in a shell.

## What to look at first

1. **Live desk.** Choose **rules** as the model, press "Use opening suggestion", send it, and watch the limits and
   options on the right. Then write "Actually we need to be there by 5:30 pm. I can stretch to £80 total." and approve the
   new offer. Another customer takes a seat just before the booking, so it fails cleanly and the agent has to ask again.
2. **Replay lab.** Two models get the same messages. The first difference is marked.
3. **Failures.** Pick a failed case and see what the model read, what was meant, and what it did to the booking. One
   link puts the sentence on the live desk, where you can change a word.
4. **Results.** Counts, paired differences, confidence and cost of a stored run.

[The five-minute tour](docs/demo-script.md) goes through the same screens with the sentences to use.

## Full experiment

```powershell
uv run rebooklab data build --profile full --seed 42
uv run rebooklab experiment --config configs/full.yaml
```

This trains three seeds of the network, three ablations, the linear classifier and a fine-tuned public encoder on 8,000
dialogues. It chooses the model to deploy on validation data and opens the held-out splits once. On a laptop with an
RTX 3060 it took about four hours of training and two of evaluation. An interrupted run continues when you repeat the command. The public encoder needs
[one download](docs/runbooks/troubleshooting.md#the-pretrained-encoder). Without it that model is reported as blocked
and the rest runs.

To use the chosen model in the application:

```powershell
uv run rebooklab promote --model <model id from the selection>
docker compose restart api
```

`uv run rebooklab rollback` undoes it.

## How it works

```text
passenger text → predictor → change set → dialogue policy → search → planner → offer
                 (learned)   (typed)      (rules)                    (exact)     ↓
                                                             approval of that one offer
                                                                                 ↓
 report ← independent checker ← snapshot of the world ← transaction guard → booking
```

| Learned from data | Computed by rules |
| --- | --- |
| Intent, what changed, which number is the budget or the deadline, firm or preferred, per person or in total, consent | Finding times, amounts and places in the text; feasible flights; the order of options; prices; what may be booked; every sentence of the agent |

- [Architecture](docs/architecture.md), with the sequence of the demonstration
- [Evaluation plan](docs/evaluation-plan.md), written before the held-out data was opened
- [Dataset card](docs/cards/dataset.md) and [model card](docs/cards/model.md)
- [Engineering report](docs/reports/engineering-report.md): which method won, where it lost, what helped
- [Evidence index](docs/reports/evidence.md): every number and where it comes from
- [API with examples](docs/api.md)
- [Operations](docs/runbooks/operations.md) and [troubleshooting](docs/runbooks/troubleshooting.md)

## Development

```powershell
uv run ruff check . ; uv run ruff format --check . ; uv run mypy
uv run pytest                                  # PostgreSQL tests are skipped without a test database
cd apps/web
npm ci ; npm run lint ; npm run typecheck ; npm test ; npm run build
npm run e2e                                    # needs the running stack
```

The PostgreSQL tests need an empty database in `REBOOKLAB_TEST_DATABASE_URL`. They create and delete their own data, so
never point them at a database that matters.

| Port | Service | Setting |
| --- | --- | --- |
| 3200 | dashboard | `REBOOKLAB_WEB_PORT` |
| 8200 | API | `REBOOKLAB_API_PORT` |
| 5644 | PostgreSQL | `REBOOKLAB_DB_PORT` |

All ports listen on this machine only.

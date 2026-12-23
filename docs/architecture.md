# Architecture

RebookLab has three parts that never share a shortcut: a **predictor** that reads what a passenger said, an **agent**
that decides and acts through typed tools, and an **evaluator** that looks at the world afterwards.

```mermaid
flowchart TB
    subgraph serving["Serving (src/rebooklab/serving, dialogue, tools, planning)"]
        web[Dashboard] --> api[Session API]
        api --> agent[Agent loop]
        agent --> predictor[Predictor<br/>rules, linear, neural or pretrained]
        predictor --> guard[Decoder and guards]
        guard --> agent
        agent --> planner[Planner]
        agent --> tools[Five typed tools]
    end
    tools --> world[(Simulated world<br/>memory, HTTP or PostgreSQL)]
    subgraph offline["Offline (data, training, evaluation, experiments)"]
        generator[Generator] --> records[Dialogues with hidden goals]
        records --> training[Training]
        training --> bundles[Model bundles]
        records --> passenger[Simulated passenger]
        passenger <--> agent2[The same agent loop]
        agent2 --> world2[(Isolated world)]
        world2 --> checker[Independent checker]
        checker --> report[Runs and reports]
    end
    bundles -. read only .-> predictor
    report -. read only .-> api
```

The dotted lines are files. The service starts and works when `artifacts/` holds neither models nor runs.

## Who may know what

| Component | Sees | Never sees |
| --- | --- | --- |
| Predictor | the message, six earlier messages, the last question, booking facts, the active offer, its own earlier state | goal, labels, split, tags, scheduled faults |
| Agent | the predictor's change set and the answers of its tools | the passenger's true limits |
| Simulator | bookings, seats, quotes, consent | the passenger's true limits |
| Checker | world before and after, the action log, the true goal | the agent's text, the planner's code |

`tests/unit/test_import_boundaries.py` reads the imports of every module. Serving code cannot reach `data`, `training`,
`evaluation`, `experiments` or the scenario contracts, and the checker cannot reach the planner.

## One message

```mermaid
sequenceDiagram
    actor P as Passenger
    participant A as Agent
    participant M as Predictor
    participant G as Decoder and guards
    participant T as Tools
    participant W as World
    P->>A: "Actually by 5:30 pm. I can stretch to £80 total."
    A->>M: message, history, state, active offer
    M->>G: probabilities for intent, slots and candidate values
    G->>A: change set, plus every intervention
    A->>A: fold the changes into the state, revision + 1
    A->>T: search_services
    T->>W: read the visible flights
    A->>A: planner: reject with reasons, rank the rest
    A->>T: issue_quote for the best route
    A->>P: Option D for £70, option B withdrawn, please confirm
    P->>A: "Yes, book that one."
    A->>T: commit_rebooking (quote, revision, approval, key)
    T->>W: one transaction: lock, compare versions, take seats
    W-->>T: insufficient_seats, nothing changed
    A->>T: search again, quote option E
    A->>P: D was not booked. Option E for £75, please confirm
```

A commit that times out is never repeated blindly. The agent asks for the operation with the same key first.

## Learned and computed

| Learned from data | Computed by fixed code |
| --- | --- |
| intent of the message | finding times, amounts, places, counts and option letters in the text |
| operation per constraint: set, clear, ambiguous | turning "5:30 pm" into 17:30 and "£45 each" into a limit for the party |
| role of each found value, or none | possible routes, transfers, seats, prices, ranking |
| inclusive or exclusive, each or in total, required or preferred | quotes, expiry, consent checks, transactions |
| approve, reject, conditional, ambiguous | wording of replies, from tool results only |

Every predictor gets the same candidate values and passes through the same decoder. A value the candidate finder misses
counts as a failure of the predictor's change set and is reported as candidate recall.

## Guards

A guard may block or question a prediction. It cannot add a value the predictor did not give. Each case is stored as an
intervention next to the raw prediction, and predictions are scored before guards.

| Code | When |
| --- | --- |
| `invalid_reference`, `stale_reference` | an unknown airport or option, or approval of another option than the active one |
| `no_active_quote` | approval while nothing is on offer |
| `change_with_approval` | the same message approves and changes something |
| `conditional_approval` | "yes, if it is cheaper" |
| `party_mismatch`, `contradiction` | another number of travellers than booked, or limits that cannot both hold |
| `low_confidence` | only under the `uncertainty` policy |

## Three worlds, one contract

`MemoryWorld` runs the bulk evaluation. `PostgresWorld` keeps sandboxes across restarts and locks rows in a fixed order.
`HttpWorld` puts the simulator behind its own service. `tests/contract/` sends the same random command streams to all
three and compares the final states.

## Folders

| Path | Content |
| --- | --- |
| `src/rebooklab/contracts` | frozen types shared by everything |
| `src/rebooklab/world`, `simulator_api`, `tools` | the simulator, its service and the agent's tools |
| `src/rebooklab/dialogue`, `planning` | candidates, decoder, state, agent, wording, planner |
| `src/rebooklab/baselines`, `models`, `training` | predictors and how they are fitted |
| `src/rebooklab/data` | generator, phrasing families, splits, authored cases |
| `src/rebooklab/evaluation` | simulated passenger, checker, metrics, replays, report |
| `src/rebooklab/experiments`, `cli` | orchestration, selection, lock, promotion, commands |
| `artifacts/` | generated: `data`, `cards`, `models`, `models-archive`, `runs`, `locks`, `experiments`, `promoted.json` |

Interface decisions: [0001 Module interfaces](decisions/0001-module-interfaces.md).

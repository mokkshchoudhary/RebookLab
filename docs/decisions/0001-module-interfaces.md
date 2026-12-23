# 0001 Module interfaces and ownership

Status: accepted. AGENTS.md is the specification. `src/rebooklab/contracts/` is the frozen type layer. This page fixes
who owns what and the public functions modules call across boundaries. Change a signature here before changing code.

## Rules for every module

- Python 3.11+, full type hints, ruff line length 120. Contracts are frozen pydantic models: use `model_copy(update=...)`.
- Do not edit `contracts/` from another module's task. If a contract is wrong, say so in the final summary.
- Times are integer minutes since midnight UTC, money is integer pence. `"HH:MM"` strings appear only in slot values.
- Deterministic: no wall clock, no unseeded randomness, no iteration over sets where order can leak into output.
- No special case for the demo: nothing may test for BK-1042, "Alder", or a demo sentence outside fixtures and tests.
- Never fall back silently. A blocked or guarded step is visible in data (an `Intervention`, an error, a report row).
- Tests go under `tests/unit/<module>/`, `tests/property/`, `tests/contract/`, `tests/integration/`. No `__init__.py` in
  test directories, so test file names must be unique across the repository.
- Run Python as `.venv\Scripts\python` on Windows. Do not run `uv sync`, `uv add` or `pip`.

## Dependency direction

```text
contracts <- world, simulator_api <- tools <- dialogue.agent <- serving
contracts <- dialogue.candidates / decoder / state <- baselines, models <- training
contracts <- planning <- dialogue.agent
evaluation, data, experiments may import anything except: evaluation.checker imports only contracts.world,
contracts.planning (types), contracts.base
serving, dialogue, tools, planning, baselines, models, world, simulator_api must NOT import
rebooklab.evaluation, rebooklab.data, rebooklab.experiments, rebooklab.training or contracts.scenario
```

`tests/unit/test_import_boundaries.py` enforces this by parsing imports.

## Public functions

| Module | API |
| --- | --- |
| `world.memory` | `MemoryWorldStore()` implements `WorldStore`; `MemoryWorld` implements `World` |
| `world.fixtures` | `load_seed(name: str) -> WorldSeed` reads `fixtures/worlds/<name>.json`; `list_seeds() -> list[str]` |
| `world.canonical` | `commit_fingerprint(request) -> str`; `normalise_snapshot(snapshot) -> dict` for parity comparison |
| `simulator_api.postgres` | `PostgresWorldStore(dsn)` implements `WorldStore`; `simulator_api.migrate.migrate(dsn)` applies `migrations/*.sql` |
| `simulator_api.app` | `create_app(store) -> FastAPI`, internal HTTP simulator; `simulator_api.client.HttpWorldStore(url)` implements `WorldStore` |
| `tools.toolbox` | `ToolBox(world, booking_id, max_calls)`: the five typed tools, scoped to one booking, recording `ToolEvent`s |
| `planning.planner` | `plan(legs, constraints, now) -> Plan`; `build_itinerary(legs, party_size) -> Itinerary` |
| `dialogue.candidates` | `generate_candidates(turn: TurnInput) -> tuple[Candidate, ...]` in text order |
| `dialogue.decoder` | `decode(turn, candidates, heads) -> ChangeSet`: the one postprocessor for all predictors |
| `dialogue.state` | `initial_state(facts)`, `apply_changes(state, changeset, turn_index) -> tuple[DialogueState, tuple[SlotDiff, ...]]`, `to_constraints(state) -> Constraints` |
| `dialogue.agent` | `Agent(predictor, toolbox, policy).handle_text(utterance) / .confirm_quote(quote_id, revision, key) -> AgentTurn` |
| `dialogue.render` | `render_reply(...) -> str` from verified structured results only |
| `baselines.rules` | `RulesPredictor()` implements `Predictor` |
| `baselines.linear` | `LinearPredictor.fit(examples)`, `.save(dir)`, `.load(dir)`; implements `Predictor` |
| `models.neural` | `NeuralPredictor.load(dir)`; implements `Predictor` |
| `models.calibration` | whole-change-set confidence model fitted on the calibration split |
| `data.generate` | `build_dataset(profile, seed, out_dir) -> Manifest` |
| `data.io` | `read_split(dir, split) -> Iterator[DialogueRecord]` |
| `evaluation.checker` | `check_itinerary(legs, constraints, now) -> list[str]`; `best_routes(all_legs, constraints, now) -> set[tuple[str, ...]]`; `verify_final_world(initial, final, booking_id, constraints, approvals) -> Verdict` |
| `evaluation.simulated_user` | `SimulatedUser(record).reply(agent_turn) -> str or None` |

## Interpretations fixed here

- **"By" and "from" are inclusive, "before" and "after" are exclusive.**
- **Per-person budgets** are stored as spoken with `basis=person` and multiplied by party size in `to_constraints`, so
  they rescale if the party changes. An amount with no stated basis and party size above one is unresolved
  (`AMBIGUOUS_BASIS`). With one passenger it means the party.
- **Party size** starts from the booking. The agent cannot add or drop travellers: a different number is
  `PARTY_MISMATCH` and leads to a clarification, then a handoff.
- **`max_stops=0` and `nonstop/hard` are equivalent** in `Constraints`. Clearing `nonstop` clears both hard and soft forms.
- **Changing origin or destination** is allowed for the replacement itinerary. The booking record keeps its identity.
- **Option letters** are assigned in route id order at first sight and stay stable for the session. New routes get the
  next free letters.
- **A failed commit** is recorded under its key. A new attempt after a failure needs a new quote, new consent and a new key.
- **Repeated success** with the same key returns the original operation, including after quote expiry.
